"""Missingness-Aware Read-Write Mending modules.

Explicitly decouples valid sequence length (`valid`) from observed evidence (`observed`),
replaces unobserved positions with a learnable modality missing token + observation embedding,
reads observed evidence into compact queries, and performs Targeted Semantic Write-Back using
joint intra-modal and frozen-LLM cross-modal semantic memory.
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn


class MaskedAttentionPool(nn.Module):
    """Attention pooling over valid content positions, also returning normalized attention entropy."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, seq: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        safe_valid = valid | ~valid.any(dim=1, keepdim=True)
        logits = self.score(seq).squeeze(-1).masked_fill(~safe_valid, -1e4)
        weights = torch.softmax(logits, dim=1)
        pooled = (seq * weights.unsqueeze(-1)).sum(dim=1)

        lengths = safe_valid.sum(dim=1).float()
        raw_ent = -(weights * weights.clamp_min(1e-6).log()).sum(dim=1)
        denom = lengths.clamp_min(2.0).log()
        norm_ent = torch.where(lengths > 1.0, (raw_ent / denom).clamp(0.0, 1.0), torch.zeros_like(raw_ent))
        return pooled, norm_ent


class ReadBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_q2 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, seq: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        q = self.norm_q1(queries)
        kv = self.norm_kv(seq)
        queries = queries + self.cross_attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)[0]
        q2 = self.norm_q2(queries)
        queries = queries + self.self_attn(q2, q2, q2, need_weights=False)[0]
        return queries + self.ffn(self.norm_ffn(queries))


class SequenceInputEncoder(nn.Module):
    """Explicit missingness-aware local sequence encoder."""

    def __init__(self, in_dim: int, dim: int, max_len: int = 512, dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dim)
        self.in_norm = nn.LayerNorm(dim)
        self.missing_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.obs_embed = nn.Embedding(2, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.conv_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.missing_token, std=0.02)
        nn.init.trunc_normal_(self.obs_embed.weight, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        safe_valid = valid | ~valid.any(dim=1, keepdim=True)
        eff_obs = observed & safe_valid

        x_obs = x.masked_fill(~eff_obs.unsqueeze(-1), 0.0)
        proj = self.in_norm(self.in_proj(x_obs))
        seq = torch.where(eff_obs.unsqueeze(-1), proj, self.missing_token.expand(b, t, -1))
        seq = seq + self.obs_embed(eff_obs.long()) + self.pos_embed[:, :t]

        seq_valid = seq.masked_fill(~safe_valid.unsqueeze(-1), 0.0)
        conv_out = self.conv(seq_valid.transpose(1, 2)).transpose(1, 2)
        seq = self.conv_norm(seq + self.dropout(conv_out))
        return seq.masked_fill(~safe_valid.unsqueeze(-1), 0.0)


class MissingnessAwareMendingBlock(nn.Module):
    """Unified Read -> (LLM Reason) -> Targeted Semantic Write-Back module for one modality."""

    def __init__(
        self,
        in_dim: int,
        dim: int = 128,
        llm_dim: int = 2048,
        num_queries: int = 8,
        read_depth: int = 2,
        heads: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        max_len: int = 512,
        project_to_llm: bool = True,
        obs_gate_init: float = -1.5,
    ):
        super().__init__()
        self.dim = dim
        self.seq_encoder = SequenceInputEncoder(in_dim, dim, max_len=max_len, dropout=dropout)

        # Stage B: Read bottleneck
        self.read_queries = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.read_queries, std=0.02)
        self.read_blocks = nn.ModuleList(
            [ReadBlock(dim, heads=heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(read_depth)]
        )
        self.read_out_norm = nn.LayerNorm(dim)
        if project_to_llm:
            self.to_llm = nn.Sequential(
                nn.Linear(dim, 2 * dim),
                nn.GELU(),
                nn.Linear(2 * dim, llm_dim),
            )
        else:
            self.to_llm = None

        # Stage C: Targeted Semantic Write-Back
        self.sem_proj = nn.Linear(llm_dim, dim)
        self.sem_norm = nn.LayerNorm(dim)
        self.mem_type = nn.Parameter(torch.zeros(2, 1, 1, dim))
        nn.init.trunc_normal_(self.mem_type, std=0.02)

        self.write_q_norm = nn.LayerNorm(dim)
        self.write_kv_norm = nn.LayerNorm(dim)
        self.write_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.write_out_norm = nn.LayerNorm(dim)
        self.write_ffn_norm = nn.LayerNorm(dim)
        self.write_ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )
        self.obs_gate_logit = nn.Parameter(torch.tensor(float(obs_gate_init)))

        self.pool = MaskedAttentionPool(dim)
        self.utt_norm = nn.LayerNorm(dim)

    def encode_and_read(
        self, x: torch.Tensor, valid: torch.Tensor, observed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        safe_valid = valid | ~valid.any(dim=1, keepdim=True)
        seq = self.seq_encoder(x, safe_valid, observed)
        queries = self.read_queries.expand(x.size(0), -1, -1)
        for blk in self.read_blocks:
            queries = blk(queries, seq, key_padding_mask=~safe_valid)
        latent = self.read_out_norm(queries)
        z_llm = self.to_llm(latent) if self.to_llm is not None else None
        return seq, latent, z_llm

    def write_back(
        self,
        seq: torch.Tensor,
        latent: torch.Tensor,
        z_sem: Optional[torch.Tensor],
        valid: torch.Tensor,
        observed: torch.Tensor,
        skip_writeback: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        safe_valid = valid | ~valid.any(dim=1, keepdim=True)
        eff_obs = observed & safe_valid

        if skip_writeback:
            mended_seq = seq.masked_fill(~safe_valid.unsqueeze(-1), 0.0)
        else:
            if z_sem is None:
                mem = latent + self.mem_type[0]
            else:
                sem_prior = self.sem_norm(self.sem_proj(z_sem))
                mem = torch.cat([latent + self.mem_type[0], sem_prior + self.mem_type[1]], dim=1)

            q = self.write_q_norm(seq)
            kv = self.write_kv_norm(mem)
            written = self.write_attn(q, kv, kv, need_weights=False)[0]
            cand = self.write_out_norm(seq + written)
            cand = self.write_ffn_norm(cand + self.write_ffn(cand))

            obs_weight = torch.sigmoid(self.obs_gate_logit)
            blend = torch.where(eff_obs.unsqueeze(-1), obs_weight, torch.ones_like(obs_weight))
            mended_seq = (seq + blend * (cand - seq)).masked_fill(~safe_valid.unsqueeze(-1), 0.0)

        pooled, ent = self.pool(mended_seq, safe_valid)
        h_utt = self.utt_norm(pooled + latent.mean(dim=1))
        return h_utt, mended_seq, ent
