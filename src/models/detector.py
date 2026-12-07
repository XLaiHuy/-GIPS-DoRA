"""Complete end-to-end GIPS-DoRA Vietnamese AI-text detector model."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .base import BaseDetectorModel, DetectorOutput
from .dora import build_adapter_linear
from .heads import BiSentenceTransformer, LinearChainCRF, SentenceAttentionPooling


class GIPSDoRADetector(BaseDetectorModel):
    """Sentence-level detector head over contextual embeddings from a chosen encoder."""

    def __init__(
        self,
        hidden_dim: int = 768,
        rank: int = 16,
        num_tags: int = 3,
        num_transformer_layers: int = 2,
        a_gips: Optional[torch.Tensor] = None,
        base_projection: Optional[nn.Linear] = None,
        adapter_mode: str = "gips_dora",
        adapter_seed: int = 42,
        sent_nhead: int = 4,
        sent_norm_first: bool = False,
    ):
        super().__init__()
        if sent_nhead < 1 or hidden_dim < sent_nhead or hidden_dim % sent_nhead != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be a positive multiple of sent_nhead={sent_nhead}"
            )
        if num_tags < 2:
            raise ValueError("num_tags must be at least 2")
        if num_transformer_layers < 1:
            raise ValueError("num_transformer_layers must be positive")
        self.hidden_dim = hidden_dim
        self.num_tags = num_tags
        self.adapter_mode = adapter_mode
        self.sent_nhead = int(sent_nhead)
        self.sent_norm_first = bool(sent_norm_first)

        # Keep the frozen base map neutral when the external encoder already
        # supplies contextual token representations. A random frozen projection
        # would erase useful backbone geometry before the trainable heads see it.
        if base_projection is None:
            base_projection = nn.Linear(hidden_dim, hidden_dim, bias=True)
            with torch.no_grad():
                nn.init.eye_(base_projection.weight)
                nn.init.zeros_(base_projection.bias)

        # Token projection with configured PEFT adapter mode (GIPS-DoRA or ablation baseline)
        self.dora_proj = build_adapter_linear(
            adapter_mode=adapter_mode,
            in_features=hidden_dim,
            out_features=hidden_dim,
            rank=rank,
            a_gips=a_gips,
            base_layer=base_projection,
            seed=adapter_seed,
        )

        # Sentence attention pooling
        self.sentence_pooler = SentenceAttentionPooling(hidden_dim=hidden_dim)

        # Bi-sentence Transformer
        self.sentence_transformer = BiSentenceTransformer(
            hidden_dim=hidden_dim,
            num_layers=num_transformer_layers,
            nhead=self.sent_nhead,
            norm_first=self.sent_norm_first,
        )

        # Emission linear layer
        self.emission_head = nn.Linear(hidden_dim, num_tags)

        # Linear-Chain CRF
        self.crf = LinearChainCRF(num_tags=num_tags)

    def forward(
        self,
        token_embeddings: torch.Tensor,
        sentence_spans: List[List[Tuple[int, int]]],
        labels: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        sentence_lengths: Optional[List[List[int]]] = None,
        decode: bool = True,
        weight_normalizer: Optional[torch.Tensor | float] = None,
    ) -> DetectorOutput:
        """Forward pass.

        Args:
            token_embeddings: [Batch, Seq_len, Hidden_dim]
            sentence_spans: List of spans per batch item
            labels: Optional ground-truth tags [Batch, Max_sentences]
            mask: Optional sentence-level mask [Batch, Max_sentences]
        """
        if (
            token_embeddings.ndim != 3
            or token_embeddings.size(0) < 1
            or token_embeddings.size(1) < 1
            or token_embeddings.size(-1) != self.hidden_dim
        ):
            raise ValueError(
                f"token_embeddings must have shape [batch, sequence, {self.hidden_dim}], "
                f"got {tuple(token_embeddings.shape)}"
            )
        batch_size, sequence_length, _ = token_embeddings.shape
        if len(sentence_spans) != batch_size:
            raise ValueError("sentence_spans must contain one span list per batch item")
        for batch_spans in sentence_spans:
            if not batch_spans:
                raise ValueError("Each batch item must contain at least one sentence span")
            for start, end in batch_spans:
                if start < 0 or end <= start or end > sequence_length:
                    raise ValueError(f"Invalid sentence span ({start}, {end}) for sequence length {sequence_length}")

        # Adapt token embeddings with GIPS-DoRA
        adapted_tokens = self.dora_proj(token_embeddings)

        # Pool into sentence embeddings
        sent_embeddings = self.sentence_pooler(adapted_tokens, sentence_spans)  # [B, N_sent, D]

        # Construct sentence mask before contextualization so padded sentences cannot affect valid ones.
        if mask is None:
            max_sents = sent_embeddings.size(1)
            mask = torch.zeros(batch_size, max_sents, dtype=torch.bool, device=token_embeddings.device)
            for b in range(batch_size):
                mask[b, :len(sentence_spans[b])] = True
        elif tuple(mask.shape) != tuple(sent_embeddings.shape[:2]):
            raise ValueError(
                f"mask must have shape {tuple(sent_embeddings.shape[:2])}, got {tuple(mask.shape)}"
            )
        else:
            mask = mask.to(device=token_embeddings.device, dtype=torch.bool)
        if not mask.any(dim=1).all():
            raise ValueError("Every batch item must contain at least one unmasked sentence")
        expected_sentence_counts = torch.tensor(
            [len(spans) for spans in sentence_spans],
            dtype=torch.long,
            device=mask.device,
        )
        if not torch.equal(mask.sum(dim=1), expected_sentence_counts):
            raise ValueError("mask must mark exactly the sentence spans provided for each batch item")

        # Contextualize sentences
        context_sent = self.sentence_transformer(sent_embeddings, mask=~mask)

        # Emissions [B, N_sent, Num_tags]
        emissions = self.emission_head(context_sent)

        # Compute loss if labels provided (CRF always evaluated in float32 for numerical safety)
        loss = None
        if labels is not None:
            if tuple(labels.shape) != tuple(mask.shape):
                raise ValueError(f"labels must have shape {tuple(mask.shape)}, got {tuple(labels.shape)}")
            if labels.dtype != torch.long:
                raise ValueError("labels must use torch.long tag IDs")
            if ((labels < 0) | (labels >= self.num_tags)).any():
                raise ValueError(f"labels must contain tag IDs in [0, {self.num_tags - 1}]")
            loss = self.crf(
                emissions.float(),
                labels,
                mask,
                sample_weights=sample_weights,
                weight_normalizer=weight_normalizer,
            )

        if not decode:
            return DetectorOutput(
                loss=loss,
                emissions=emissions,
                predictions=[],
                sentence_embeddings=sent_embeddings,
                ai_ratio_g=[],
                ai_ratio_assisted=[],
            )

        # Decode predictions via Viterbi (in float32)
        predictions = self.crf.decode(emissions.float(), mask)

        # Compute length-weighted composition ratios
        ratio_g_list = []
        ratio_assisted_list = []
        for b_idx, b_preds in enumerate(predictions):
            if not b_preds:
                ratio_g_list.append(0.0)
                ratio_assisted_list.append(0.0)
                continue
            if sentence_lengths is not None and b_idx < len(sentence_lengths):
                weights = [max(1, int(w)) for w in sentence_lengths[b_idx][:len(b_preds)]]
                if len(weights) != len(b_preds):
                    raise ValueError("sentence_lengths entry must match sentence count")
            else:
                weights = [max(1, end - start) for start, end in sentence_spans[b_idx][:len(b_preds)]]
            total_len = sum(weights)
            len_g = sum(w for p, w in zip(b_preds, weights) if p == 2)
            len_assisted = sum(w for p, w in zip(b_preds, weights) if p in (1, 2))
            ratio_g_list.append(float(len_g / total_len))
            ratio_assisted_list.append(float(len_assisted / total_len))

        return DetectorOutput(
            loss=loss,
            emissions=emissions,
            predictions=predictions,
            sentence_embeddings=sent_embeddings,
            ai_ratio_g=ratio_g_list,
            ai_ratio_assisted=ratio_assisted_list,
        )

    def predict_passage(self, sentences: List[str]) -> Dict[str, Any]:
        """Use the text pipeline wrapper when starting from raw sentence strings."""
        raise NotImplementedError(
            "This detector consumes token embeddings. Load GIPSDoRATextPipeline from "
            "src.training.gips_pipeline with the trained checkpoint and its configured backbone."
        )

    def predict_embeddings(
        self,
        token_embeddings: torch.Tensor,
        sentence_spans: List[List[Tuple[int, int]]],
        mask: Optional[torch.Tensor] = None,
        sentence_lengths: Optional[List[List[int]]] = None,
    ) -> Dict[str, Any]:
        """Run inference on real token embeddings and return tags and composition ratios."""
        out = self.forward(
            token_embeddings,
            sentence_spans,
            mask=mask,
            sentence_lengths=sentence_lengths,
        )
        return {
            "predictions": out.predictions,
            "ai_ratio_g": out.ai_ratio_g,
            "ai_ratio_assisted": out.ai_ratio_assisted,
        }
