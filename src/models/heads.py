"""Sequence classification and labeling heads: Attention Pooling, Bi-Sentence Transformer, Linear-Chain CRF."""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SentenceAttentionPooling(nn.Module):
    """Learns attention weights over token representations within sentence spans."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attn_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        token_embeddings: torch.Tensor,               # [Batch, Seq_len, Hidden_dim]
        spans: List[List[Tuple[int, int]]],           # Per batch item: list of (start_idx, end_idx)
    ) -> torch.Tensor:
        """Pools tokens into sentence embeddings [Batch, Max_sentences, Hidden_dim]."""
        batch_size, seq_len, _ = token_embeddings.shape
        max_sents = max((len(s) for s in spans), default=1)
        if max_sents == 0:
            return torch.zeros(
                batch_size, 1, self.hidden_dim,
                dtype=token_embeddings.dtype, device=token_embeddings.device,
            )

        starts = torch.zeros((batch_size, max_sents), dtype=torch.long)
        ends = torch.zeros((batch_size, max_sents), dtype=torch.long)
        for b, item_spans in enumerate(spans):
            for s_idx, (start, end) in enumerate(item_spans):
                if start < end and start < seq_len:
                    starts[b, s_idx] = max(0, int(start))
                    ends[b, s_idx] = min(seq_len, int(end))
        starts = starts.to(device=token_embeddings.device)
        ends = ends.to(device=token_embeddings.device)

        positions = torch.arange(seq_len, device=token_embeddings.device, dtype=torch.long).view(1, 1, seq_len)
        span_mask = (positions >= starts.unsqueeze(-1)) & (positions < ends.unsqueeze(-1))
        has_tokens = span_mask.any(dim=-1, keepdim=True)

        all_scores = self.attn_net(token_embeddings).squeeze(-1).float()  # [B, Seq_len]
        masked_scores = all_scores.unsqueeze(1).masked_fill(~span_mask, float("-inf"))
        masked_scores = masked_scores.masked_fill(~has_tokens, 0.0)
        weights = F.softmax(masked_scores, dim=-1) * has_tokens.to(dtype=all_scores.dtype)
        return torch.bmm(weights.to(dtype=token_embeddings.dtype), token_embeddings)


class BiSentenceTransformer(nn.Module):
    """Contextualizes sentence embeddings across the document using a lightweight Transformer encoder."""

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.1,
        use_positional_encoding: bool = True,
        norm_first: bool = False,
    ):
        super().__init__()
        if nhead < 1 or hidden_dim < nhead or hidden_dim % nhead != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be a positive multiple of nhead={nhead}"
            )
        self.hidden_dim = hidden_dim
        self.nhead = int(nhead)
        self.norm_first = bool(norm_first)
        self.use_positional_encoding = use_positional_encoding
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=self.nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=self.norm_first,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    @staticmethod
    def _positional_encoding(
        seq_len: int,
        hidden_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        position = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / hidden_dim)
        )
        pe = torch.zeros(1, seq_len, hidden_dim, device=device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        if hidden_dim > 1:
            pe[0, :, 1::2] = torch.cos(position * div_term[: hidden_dim // 2])
        return pe.to(dtype=dtype)

    def forward(self, sentence_embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_positional_encoding:
            seq_len = sentence_embeddings.size(1)
            pe = self._positional_encoding(
                seq_len,
                self.hidden_dim,
                sentence_embeddings.device,
                sentence_embeddings.dtype,
            )
            sentence_embeddings = sentence_embeddings + pe
        return self.encoder(sentence_embeddings, src_key_padding_mask=mask)


class LinearChainCRF(nn.Module):
    """Linear-Chain Conditional Random Field layer for H/P/G sequence labeling."""

    def __init__(self, num_tags: int = 3):
        super().__init__()
        self.num_tags = num_tags
        # transitions[i, j] is the score of transitioning from tag j to tag i
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

    def _forward_alg(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Computes the log-sum-exp score of all possible paths."""
        batch_size, seq_len, num_tags = emissions.shape
        init_alphas = self.start_transitions.unsqueeze(0) + emissions[:, 0]  # [B, num_tags]
        forward_var = init_alphas

        for i in range(1, seq_len):
            emit_score = emissions[:, i].unsqueeze(2)           # [B, num_tags, 1]
            trans_score = self.transitions.unsqueeze(0)         # [1, num_tags, num_tags]
            prev_score = forward_var.unsqueeze(1)               # [B, 1, num_tags]
            # logsumexp over previous tags
            next_tag_var = prev_score + trans_score + emit_score  # [B, num_tags, num_tags]
            next_forward = torch.logsumexp(next_tag_var, dim=2)  # [B, num_tags]

            mask_i = mask[:, i].unsqueeze(1)
            forward_var = torch.where(mask_i, next_forward, forward_var)

        terminal_vars = forward_var + self.end_transitions.unsqueeze(0)
        alpha = torch.logsumexp(terminal_vars, dim=1)
        return alpha

    def _score_sentence(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Scores a ground truth tag sequence."""
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for i in range(1, seq_len):
            mask_i = mask[:, i]
            trans_score = self.transitions[tags[:, i], tags[:, i - 1]]
            emit_score = emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1)
            score = score + (trans_score + emit_score) * mask_i.float()

        # Add end transition for last valid token
        seq_lengths = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, seq_lengths.unsqueeze(1)).squeeze(1)
        score = score + self.end_transitions[last_tags]
        return score

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        weight_normalizer: Optional[torch.Tensor | float] = None,
    ) -> torch.Tensor:
        """Computes negative log-likelihood loss for true tag sequences."""
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)

        forward_score = self._forward_alg(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask)
        nll = forward_score - gold_score
        if sample_weights is not None:
            weights = sample_weights.to(device=nll.device, dtype=nll.dtype).reshape(-1)
            if weights.numel() != nll.numel():
                raise ValueError(
                    f"sample_weights length ({weights.numel()}) must match batch size ({nll.numel()})"
                )
            denom = (
                torch.as_tensor(weight_normalizer, device=nll.device, dtype=nll.dtype).clamp_min(1e-8)
                if weight_normalizer is not None
                else weights.sum().clamp_min(1e-8)
            )
            return (nll * weights).sum() / denom
        if weight_normalizer is not None:
            denom = torch.as_tensor(weight_normalizer, device=nll.device, dtype=nll.dtype).clamp_min(1e-8)
            return nll.sum() / denom
        return nll.mean()

    def marginal_probabilities(
        self,
        emissions: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute exact CRF node marginal probabilities P(y_t = c | x) via log-space Forward-Backward."""
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        else:
            mask = mask.to(device=emissions.device, dtype=torch.bool)

        batch_size, seq_len, num_tags = emissions.shape
        if seq_len == 0:
            return torch.zeros((batch_size, 0, num_tags), dtype=torch.float32, device=emissions.device)

        emit = emissions.float()
        trans = self.transitions.float()
        start_t = self.start_transitions.float()
        end_t = self.end_transitions.float()

        alphas = emit.new_empty((batch_size, seq_len, num_tags))
        alpha_cur = start_t.unsqueeze(0) + emit[:, 0]
        alphas[:, 0] = alpha_cur
        for t in range(1, seq_len):
            next_alpha = torch.logsumexp(alpha_cur.unsqueeze(1) + trans.unsqueeze(0), dim=2) + emit[:, t]
            alpha_cur = torch.where(mask[:, t].unsqueeze(1), next_alpha, alpha_cur)
            alphas[:, t] = alpha_cur
        log_z = torch.logsumexp(alpha_cur + end_t.unsqueeze(0), dim=1)

        betas = emit.new_empty((batch_size, seq_len, num_tags))
        beta_cur = end_t.unsqueeze(0).expand(batch_size, num_tags).clone()
        betas[:, seq_len - 1] = beta_cur
        for t in range(seq_len - 2, -1, -1):
            rhs = (emit[:, t + 1] + beta_cur).unsqueeze(2)  # [B, C_next, 1]
            prev_beta = torch.logsumexp(trans.unsqueeze(0) + rhs, dim=1)  # [B, C_cur]
            beta_cur = torch.where(mask[:, t + 1].unsqueeze(1), prev_beta, beta_cur)
            betas[:, t] = beta_cur

        log_marginals = alphas + betas - log_z.view(batch_size, 1, 1)
        probs = torch.softmax(log_marginals, dim=-1)
        return probs * mask.unsqueeze(-1).to(dtype=probs.dtype)

    def decode(self, emissions: torch.Tensor, mask: Optional[torch.Tensor] = None) -> List[List[int]]:
        """Finds highest scoring tag sequence via batched Viterbi decoding."""
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        else:
            mask = mask.to(device=emissions.device, dtype=torch.bool)

        batch_size, seq_len, num_tags = emissions.shape
        if seq_len == 0:
            return [[] for _ in range(batch_size)]

        emit = emissions.float()
        trans = self.transitions.float()
        start_t = self.start_transitions.float()
        end_t = self.end_transitions.float()

        lengths = mask.long().sum(dim=1)
        if not bool((lengths > 0).any()):
            return [[] for _ in range(batch_size)]

        viterbi_vars = start_t.unsqueeze(0) + emit[:, 0]  # [B, C]
        backpointers = []
        for i in range(1, seq_len):
            next_tag_var = viterbi_vars.unsqueeze(1) + trans.unsqueeze(0)  # [B, C_next, C_prev]
            max_vars, bptrs = torch.max(next_tag_var, dim=2)
            cand_vars = max_vars + emit[:, i]
            mask_i = mask[:, i].unsqueeze(1)
            viterbi_vars = torch.where(mask_i, cand_vars, viterbi_vars)
            backpointers.append(bptrs)

        terminal_vars = viterbi_vars + end_t.unsqueeze(0)
        best_last_tags = torch.argmax(terminal_vars, dim=1)

        # Single device->CPU transfer per batch instead of O(B * L) blocking .item() syncs.
        lengths_cpu = lengths.cpu().tolist()
        best_last_cpu = best_last_tags.cpu().tolist()
        bptrs_cpu = (
            torch.stack(backpointers, dim=0).cpu().tolist()
            if backpointers
            else []
        )

        best_paths: List[List[int]] = []
        for b in range(batch_size):
            item_len = int(lengths_cpu[b])
            if item_len == 0:
                best_paths.append([])
                continue
            last_tag = int(best_last_cpu[b])
            path = [last_tag]
            for t in range(item_len - 2, -1, -1):
                last_tag = int(bptrs_cpu[t][b][last_tag])
                path.append(last_tag)
            path.reverse()
            best_paths.append(path)
        return best_paths
