"""Classical & Neural Baseline Detectors (TF-IDF+SVM, TextCNN, BiLSTM-CRF) for Fair Stage 5 Comparison."""

from __future__ import annotations

from collections import Counter
import copy
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.evaluation.metrics import MulticlassClassificationMetrics
from src.evaluation.protocols import EvaluationSample
from src.models.heads import LinearChainCRF
from src.training.gips_pipeline import (
    LABELS,
    PassageExample,
    _compute_class_weights,
    _example_weight,
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def tokenize_vietnamese_words(text: str) -> List[str]:
    """Lowercased word/punctuation tokenizer without external word-segmentation dependencies."""
    return _TOKEN_RE.findall(text.casefold())


class SimpleVocab:
    """Bounded integer vocabulary built strictly from training sentences."""

    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, token_to_id: Dict[str, int]):
        self.token_to_id = token_to_id

    @classmethod
    def build(
        cls,
        sentences: Sequence[str],
        *,
        min_freq: int = 2,
        max_vocab: int = 40000,
    ) -> "SimpleVocab":
        counts: Counter[str] = Counter()
        for sent in sentences:
            counts.update(tokenize_vietnamese_words(sent))
        token_to_id: Dict[str, int] = {"<pad>": cls.PAD_ID, "<unk>": cls.UNK_ID}
        for tok, freq in counts.most_common():
            if freq < min_freq:
                continue
            if len(token_to_id) >= max_vocab:
                break
            token_to_id[tok] = len(token_to_id)
        return cls(token_to_id)

    def encode(self, sentence: str, max_words: int = 96) -> List[int]:
        ids = [self.token_to_id.get(tok, self.UNK_ID) for tok in tokenize_vietnamese_words(sentence)[:max_words]]
        return ids if ids else [self.UNK_ID]

    def __len__(self) -> int:
        return len(self.token_to_id)


def compute_char_ai_ratios(
    pred_labels: Sequence[int],
    sentence_lengths: Sequence[int],
) -> tuple[float, float]:
    """Compute length-weighted predicted G ratio and (P+G) assisted ratio."""
    weights = [max(1, int(w)) for w in sentence_lengths]
    total = sum(weights)
    if total <= 0:
        return 0.0, 0.0
    len_g = sum(w for y, w in zip(pred_labels, weights) if int(y) == LABELS["G"])
    len_assisted = sum(w for y, w in zip(pred_labels, weights) if int(y) in (LABELS["P"], LABELS["G"]))
    return float(len_g / total), float(len_assisted / total)


def _example_true_labels(ex: PassageExample) -> List[int]:
    if ex.sentence_labels and len(ex.sentence_labels) == len(ex.sentences):
        return [int(y) for y in ex.sentence_labels]
    return [int(ex.label)] * len(ex.sentences)


def _build_evaluation_samples(
    examples: Sequence[PassageExample],
    predictions: Sequence[List[int]],
    probabilities: Sequence[List[List[float]]],
) -> tuple[List[EvaluationSample], Dict[str, str], Dict[str, tuple[float, float]]]:
    samples: List[EvaluationSample] = []
    sample_patterns: Dict[str, str] = {}
    sample_pred_ratios: Dict[str, tuple[float, float]] = {}
    for ex, pred, probs in zip(examples, predictions, probabilities):
        lens = [max(1, len(s)) for s in ex.sentences]
        true_lbls = _example_true_labels(ex)
        sample = EvaluationSample(
            sample_id=ex.passage_id,
            document_id=ex.document_id,
            split=ex.split,
            topic=ex.topic or "unknown",
            generator_family=ex.model_name or "human",
            intervention_type=ex.intervention_type or ("human" if ex.label == LABELS["H"] else "unknown"),
            sentence_texts=list(ex.sentences),
            sentence_lengths=lens,
            true_labels=true_lbls,
            predicted_labels=list(pred),
            probabilities=list(probs),
        )
        samples.append(sample)
        sample_patterns[sample.sample_id] = ex.pattern
        sample_pred_ratios[sample.sample_id] = compute_char_ai_ratios(pred, lens)
    return samples, sample_patterns, sample_pred_ratios


class SentenceTfidfSvmDetector:
    """Baseline 1: TF-IDF (1-2 grams) + Calibrated LinearSVC per sentence."""

    def __init__(self, *, seed: int = 42, max_features: int = 50000):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as exc:
            raise RuntimeError(
                "SentenceTfidfSvmDetector requires 'scikit-learn'. Install scikit-learn in the active environment."
            ) from exc
        self.seed = seed
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=max_features,
        )
        self.classifier: Any = None
        self.classes_: List[int] = [0, 1, 2]

    def fit(self, train_examples: Sequence[PassageExample], dev_examples: Sequence[PassageExample] = ()) -> Dict[str, Any]:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import LinearSVC

        sents: List[str] = []
        labels: List[int] = []
        for ex in train_examples:
            sents.extend(ex.sentences)
            labels.extend(_example_true_labels(ex))
        x_train = self.vectorizer.fit_transform(sents)
        y_train = np.asarray(labels, dtype=np.int64)
        min_cls = min(Counter(labels).values()) if labels else 0
        base_svc = LinearSVC(class_weight="balanced", random_state=self.seed)
        if min_cls >= 2:
            self.classifier = CalibratedClassifierCV(base_svc, cv=min(3, min_cls), method="sigmoid")
            self.classifier.fit(x_train, y_train)
        else:
            base_svc.fit(x_train, y_train)
            self.classifier = base_svc
        self.classes_ = [int(c) for c in self.classifier.classes_]
        info: Dict[str, Any] = {"best_epoch": 1, "train_sentences": len(sents)}
        if dev_examples:
            dev_samples, _, _ = self.predict_samples(dev_examples)
            mc = MulticlassClassificationMetrics()
            mc.update(dev_samples)
            info["best_dev_macro_f1"] = float(mc.compute()["macro_f1"])
        return info

    def predict_samples(
        self,
        examples: Sequence[PassageExample],
    ) -> tuple[List[EvaluationSample], Dict[str, str], Dict[str, tuple[float, float]]]:
        flat_sents = [s for ex in examples for s in ex.sentences]
        x = self.vectorizer.transform(flat_sents)
        if hasattr(self.classifier, "predict_proba"):
            raw_probs = self.classifier.predict_proba(x)
        else:
            scores = self.classifier.decision_function(x)
            if scores.ndim == 1:
                scores = np.stack([-scores, scores], axis=1)
            exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            raw_probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        # Ensure 3-column [H, P, G] probability alignment even on tiny test fixtures
        aligned = np.zeros((len(flat_sents), 3), dtype=np.float64)
        for col_idx, cls_id in enumerate(self.classes_):
            if 0 <= cls_id < 3:
                aligned[:, cls_id] = raw_probs[:, col_idx]
        preds_all = np.argmax(aligned, axis=1).tolist()

        predictions: List[List[int]] = []
        probabilities: List[List[List[float]]] = []
        cursor = 0
        for ex in examples:
            n = len(ex.sentences)
            predictions.append([int(v) for v in preds_all[cursor:cursor + n]])
            probabilities.append([[float(x) for x in row] for row in aligned[cursor:cursor + n]])
            cursor += n
        return _build_evaluation_samples(examples, predictions, probabilities)


class _WordTextCNNEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        kernels: Tuple[int, ...] = (2, 3, 4, 5),
        num_filters: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=SimpleVocab.PAD_ID)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2)
            for k in kernels
        ])
        self.dropout = nn.Dropout(dropout)
        self.out_dim = num_filters * len(kernels)

    def forward(self, word_ids: torch.Tensor) -> torch.Tensor:
        # word_ids: [N_sent, W]
        valid_mask = word_ids != SimpleVocab.PAD_ID
        has_words = valid_mask.any(dim=1)
        emb = self.dropout(self.embedding(word_ids)) * valid_mask.unsqueeze(-1).to(self.embedding.weight.dtype)
        emb = emb.transpose(1, 2)  # [N_sent, E, W]
        seq_len = word_ids.size(1)
        mask_conv = valid_mask.unsqueeze(1)  # [N_sent, 1, W]
        pooled = []
        for conv in self.convs:
            act = F.relu(conv(emb))[:, :, :seq_len]
            act = act.masked_fill(~mask_conv, -1e9)
            maxed = act.amax(dim=-1)
            maxed = torch.where(has_words.unsqueeze(-1), maxed, torch.zeros_like(maxed))
            pooled.append(maxed)
        return self.dropout(torch.cat(pooled, dim=-1))


class SentenceTextCNNDetector(nn.Module):
    """Baseline 2: Word-level Multi-scale TextCNN (+ Linear-Chain CRF over sentences)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        kernels: Tuple[int, ...] = (2, 3, 4, 5),
        num_filters: int = 128,
        num_tags: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.sent_encoder = _WordTextCNNEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            kernels=kernels,
            num_filters=num_filters,
            dropout=dropout,
        )
        self.classifier = nn.Linear(self.sent_encoder.out_dim, num_tags)
        self.crf = LinearChainCRF(num_tags=num_tags)

    def forward(
        self,
        word_ids: torch.Tensor,
        sent_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        decode: bool = True,
    ) -> tuple[torch.Tensor, List[List[int]], Optional[torch.Tensor]]:
        bsz, max_sents, max_words = word_ids.shape
        flat_repr = self.sent_encoder(word_ids.view(bsz * max_sents, max_words))
        emissions = self.classifier(flat_repr).view(bsz, max_sents, -1)
        loss = (
            self.crf(emissions.float(), labels, mask=sent_mask, sample_weights=sample_weights)
            if labels is not None
            else None
        )
        preds = self.crf.decode(emissions.float(), mask=sent_mask) if decode else []
        return emissions, preds, loss


class SentenceBiLSTMCRFDetector(nn.Module):
    """Baseline 3: Hierarchical Word-BiLSTM + Sentence-BiLSTM + Linear-Chain CRF."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 200,
        word_hidden: int = 128,
        sent_hidden: int = 128,
        num_tags: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=SimpleVocab.PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.word_lstm = nn.LSTM(
            embed_dim,
            word_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        word_out_dim = word_hidden * 2
        self.word_attn = nn.Linear(word_out_dim, 1)
        self.sent_lstm = nn.LSTM(
            word_out_dim,
            sent_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.classifier = nn.Linear(sent_hidden * 2, num_tags)
        self.crf = LinearChainCRF(num_tags=num_tags)

    def forward(
        self,
        word_ids: torch.Tensor,
        sent_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        decode: bool = True,
    ) -> tuple[torch.Tensor, List[List[int]], Optional[torch.Tensor]]:
        bsz, max_sents, max_words = word_ids.shape
        flat_ids = word_ids.view(bsz * max_sents, max_words)
        emb = self.dropout(self.embedding(flat_ids))
        word_lens = (flat_ids != SimpleVocab.PAD_ID).sum(dim=1)
        valid_word_idx = word_lens > 0
        word_out = emb.new_zeros((flat_ids.size(0), max_words, self.word_lstm.hidden_size * 2))
        if valid_word_idx.any():
            packed_words = pack_padded_sequence(
                emb[valid_word_idx],
                word_lens[valid_word_idx].cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_word_out, _ = self.word_lstm(packed_words)
            unpacked_words, _ = pad_packed_sequence(
                packed_word_out,
                batch_first=True,
                total_length=max_words,
            )
            word_out[valid_word_idx] = unpacked_words
        # Masked additive attention pooling over word tokens
        word_mask = (flat_ids != SimpleVocab.PAD_ID).unsqueeze(-1)
        scores = self.word_attn(word_out).masked_fill(~word_mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        sent_repr = torch.sum(word_out * weights, dim=1).view(bsz, max_sents, -1)
        sent_repr = sent_repr * sent_mask.unsqueeze(-1).to(dtype=sent_repr.dtype)

        sent_lens = sent_mask.sum(dim=1).clamp_min(1)
        packed_sents = pack_padded_sequence(
            self.dropout(sent_repr),
            sent_lens.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_ctx, _ = self.sent_lstm(packed_sents)
        ctx_out, _ = pad_packed_sequence(
            packed_ctx,
            batch_first=True,
            total_length=max_sents,
        )
        emissions = self.classifier(self.dropout(ctx_out)) * sent_mask.unsqueeze(-1).to(dtype=ctx_out.dtype)
        loss = (
            self.crf(emissions.float(), labels, mask=sent_mask, sample_weights=sample_weights)
            if labels is not None
            else None
        )
        preds = self.crf.decode(emissions.float(), mask=sent_mask) if decode else []
        return emissions, preds, loss


def _encode_sequence_batch(
    batch: Sequence[PassageExample],
    vocab: SimpleVocab,
    *,
    max_words: int = 96,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    encoded = [[vocab.encode(s, max_words=max_words) for s in ex.sentences] for ex in batch]
    max_sents = max(len(seqs) for seqs in encoded)
    max_w = max(len(w) for seqs in encoded for w in seqs)
    word_ids = torch.full((bsz, max_sents, max_w), SimpleVocab.PAD_ID, dtype=torch.long)
    sent_mask = torch.zeros((bsz, max_sents), dtype=torch.bool)
    labels = torch.zeros((bsz, max_sents), dtype=torch.long)
    for i, (ex, seqs) in enumerate(zip(batch, encoded)):
        true_lbls = _example_true_labels(ex)
        for j, w_ids in enumerate(seqs):
            word_ids[i, j, :len(w_ids)] = torch.tensor(w_ids, dtype=torch.long)
            sent_mask[i, j] = True
            labels[i, j] = int(true_lbls[j])
    return word_ids.to(device), sent_mask.to(device), labels.to(device)


def predict_neural_baseline(
    model: nn.Module,
    examples: Sequence[PassageExample],
    vocab: SimpleVocab,
    *,
    batch_size: int = 32,
    max_words: int = 96,
    device: torch.device,
) -> tuple[List[EvaluationSample], Dict[str, str], Dict[str, tuple[float, float]]]:
    """Run batched inference for TextCNN or BiLSTM-CRF and build EvaluationSamples."""
    model.eval()
    predictions: List[List[int]] = []
    probabilities: List[List[List[float]]] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            word_ids, sent_mask, _ = _encode_sequence_batch(batch, vocab, max_words=max_words, device=device)
            emissions, preds, _ = model(word_ids, sent_mask, decode=True)
            probs = model.crf.marginal_probabilities(emissions.float(), sent_mask).detach().cpu().tolist()
            for row_idx, ex in enumerate(batch):
                n = len(ex.sentences)
                predictions.append([int(v) for v in preds[row_idx][:n]])
                probabilities.append([[float(x) for x in p] for p in probs[row_idx][:n]])
    return _build_evaluation_samples(examples, predictions, probabilities)


def train_neural_baseline(
    *,
    arch: str,
    train_examples: Sequence[PassageExample],
    dev_examples: Sequence[PassageExample],
    seed: int = 42,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 4,
    max_words: int = 96,
    device: str = "auto",
    balance_classes: bool = True,
) -> tuple[nn.Module, SimpleVocab, Dict[str, Any]]:
    """Train TextCNN or BiLSTM-CRF baseline with dev Macro-F1 early stopping."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    resolved = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    vocab = SimpleVocab.build([s for ex in train_examples for s in ex.sentences])

    if arch == "textcnn":
        model: nn.Module = SentenceTextCNNDetector(len(vocab)).to(resolved)
    elif arch == "bilstm_crf":
        model = SentenceBiLSTMCRFDetector(len(vocab)).to(resolved)
    else:
        raise ValueError(f"Unsupported neural baseline arch: {arch!r}")

    class_weights = _compute_class_weights(train_examples) if balance_classes else {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best_state = copy.deepcopy(model.state_dict())
    best_dev_f1 = -1.0
    best_epoch = 0
    stale = 0
    history: List[Dict[str, Any]] = []

    train_list = list(train_examples)
    for epoch in range(1, epochs + 1):
        model.train()
        rng = random.Random(seed + epoch)
        rng.shuffle(train_list)
        total_loss = 0.0
        steps = 0
        for start in range(0, len(train_list), batch_size):
            batch = train_list[start:start + batch_size]
            word_ids, sent_mask, labels = _encode_sequence_batch(batch, vocab, max_words=max_words, device=resolved)
            sample_weights = (
                torch.tensor([_example_weight(ex, class_weights) for ex in batch], dtype=torch.float32, device=resolved)
                if balance_classes
                else None
            )
            optimizer.zero_grad(set_to_none=True)
            _, _, loss = model(word_ids, sent_mask, labels=labels, sample_weights=sample_weights, decode=False)
            assert loss is not None
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(1, steps)
        dev_f1 = 0.0
        if dev_examples:
            dev_samples, _, _ = predict_neural_baseline(model, dev_examples, vocab, batch_size=batch_size, max_words=max_words, device=resolved)
            mc = MulticlassClassificationMetrics()
            mc.update(dev_samples)
            dev_f1 = float(mc.compute()["macro_f1"])

        history.append({"epoch": epoch, "train_loss": avg_loss, "dev_macro_f1": dev_f1})
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return model, vocab, {
        "best_epoch": best_epoch,
        "best_dev_macro_f1": best_dev_f1,
        "vocab_size": len(vocab),
        "balance_classes": bool(balance_classes),
        "probability_mode": "crf_marginals",
        "history": history,
    }
