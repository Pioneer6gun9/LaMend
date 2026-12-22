"""Two-Level Reliability & Entropy-Aware Dynamic Fusion.

Dynamically weighs mended modalities [L, V, A] using explicit observation ratios and intra-modal
attention entropy, and calibrates global LLM semantic reliance via cross-modal Shannon entropy.
"""
import math

import torch
import torch.nn as nn


class ReliabilityEntropyFusion(nn.Module):
    def __init__(self, dim: int = 128, dropout: float = 0.0, zero_obs_penalty: float = -1.0, use_ref: bool = True):
        super().__init__()
        self.use_ref = bool(use_ref)
        self.mod_gate = nn.Sequential(
            nn.LayerNorm(dim + 2),
            nn.Linear(dim + 2, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )
        self.mod_bias = nn.Parameter(torch.zeros(3))
        self.zero_obs_penalty = nn.Parameter(torch.tensor(float(zero_obs_penalty)))
        nn.init.zeros_(self.mod_gate[-1].bias)

        sem_in_dim = 2 * dim + 5
        self.sem_gate = nn.Sequential(
            nn.LayerNorm(sem_in_dim),
            nn.Linear(sem_in_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        nn.init.zeros_(self.sem_gate[-1].bias)

    def forward(
        self,
        h_mods: torch.Tensor,
        h_s: torch.Tensor,
        obs_ratios: torch.Tensor,
        pool_ents: torch.Tensor,
    ) -> dict:
        if not self.use_ref:
            b = h_mods.size(0)
            mod_gates = torch.full((b, 3), 1.0 / 3.0, device=h_mods.device, dtype=h_mods.dtype)
            h_mod = h_mods.mean(dim=1)
            gamma = torch.full((b, 1), 0.5, device=h_mods.device, dtype=h_mods.dtype)
            h_fused = 0.5 * h_mod + 0.5 * h_s
            ent_mod = torch.ones(b, device=h_mods.device, dtype=h_mods.dtype)
            return {
                "h_fused": h_fused,
                "h_mod": h_mod,
                "mod_gates": mod_gates,
                "sem_gate": gamma.squeeze(-1),
                "ent_mod": ent_mod,
            }
        mod_in = torch.cat([h_mods, obs_ratios.unsqueeze(-1), pool_ents.unsqueeze(-1)], dim=-1)
        scores = self.mod_gate(mod_in).squeeze(-1) + self.mod_bias.unsqueeze(0)
        scores = scores + self.zero_obs_penalty * (obs_ratios <= 1e-6).float()

        mod_gates = torch.softmax(scores, dim=-1)
        h_mod = (mod_gates.unsqueeze(-1) * h_mods).sum(dim=1)
        ent_mod = -(mod_gates * mod_gates.clamp_min(1e-6).log()).sum(dim=-1) / math.log(3.0)

        miss_mean = 1.0 - obs_ratios.mean(dim=-1, keepdim=True)
        sem_in = torch.cat([h_mod, h_s, obs_ratios, ent_mod.unsqueeze(-1), miss_mean], dim=-1)
        gamma = torch.sigmoid(self.sem_gate(sem_in))

        h_fused = (1.0 - gamma) * h_mod + gamma * h_s
        return {
            "h_fused": h_fused,
            "h_mod": h_mod,
            "mod_gates": mod_gates,
            "sem_gate": gamma.squeeze(-1),
            "ent_mod": ent_mod,
        }
