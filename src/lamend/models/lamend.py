"""LaMend main architecture:
    Explicit Missingness Read -> Frozen LLM Semantic Reason -> Targeted Semantic Write-Back
    + Momentum Unimodal Teacher (for Clean-to-Masked Latent Inpainting)
    + Two-Level Reliability & Entropy-Aware Dynamic Fusion.
"""
import copy
import os
from typing import Optional

import torch
import torch.nn as nn

from .bert import BertTextEncoder
from .fusion import ReliabilityEntropyFusion
from .mending import MissingnessAwareMendingBlock
from .reasoner import LatentSemanticReasoner

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
UNK_ID = 100


class LaMend(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        fe = cfg["model"]["feature_extractor"]
        md = cfg["model"]["mending"]
        rs = cfg["model"]["reasoner"]
        fu = cfg["model"].get("fusion", {})
        reg_cfg = cfg["model"]["regression"]
        loss_cfg = cfg["train"]["loss"]

        self.d = int(fe["hidden_dim"])
        self.ema_decay = float(md.get("ema_decay", 0.995))
        ab = cfg["model"].get("ablation", {})
        self.no_dual_mask = bool(ab.get("no_dual_mask", False))
        self.no_llm = bool(ab.get("no_llm", False))
        self.no_writeback = bool(ab.get("no_writeback", False))
        self.no_ref = bool(ab.get("no_ref", False))
        self.use_inpaint = (float(loss_cfg.get("w_inpaint", 0.0)) > 0.0) and (not self.no_writeback)
        dropout = float(fe.get("dropout", 0.1))

        # Text encoder (BERT)
        self.bertmodel = BertTextEncoder(
            use_finetune=fe.get("bert_finetune", True),
            pretrained=fe["bert_pretrained"],
        )

        # Frozen LLM Latent Semantic Reasoner
        if self.no_llm:
            self.reasoner = None
            llm_dim = self.d
        else:
            self.reasoner = LatentSemanticReasoner(
                llm_path=rs["llm_path"],
                bert_tokenizer_path=fe["bert_pretrained"],
                dtype=rs.get("dtype", "bfloat16"),
                refine_steps=rs.get("refine_steps", 4),
                chunk_size=rs.get("chunk_size", 16),
                unk_marker=rs.get("unk_marker", "[UNK]"),
                max_text_tokens=rs.get("max_text_tokens", 96),
                language=cfg["dataset"].get("language", "en"),
                state_scale=rs.get("state_scale", "embed"),
            )
            llm_dim = self.reasoner.hidden_size

        in_dims = fe["input_dims"]
        in_lens = fe["input_length"]
        num_q = int(md.get("num_queries", 8))
        r_depth = int(md.get("read_depth", 2))
        heads = int(md.get("heads", 4))
        mlp_ratio = int(md.get("mlp_ratio", 4))

        self.mend_l = MissingnessAwareMendingBlock(
            in_dims[0], self.d, llm_dim, num_queries=num_q, read_depth=r_depth, heads=heads,
            mlp_ratio=mlp_ratio, dropout=dropout, max_len=in_lens[0], project_to_llm=False,
            obs_gate_init=float(md.get("obs_gate_init_text", -2.0)),
        )
        self.mend_v = MissingnessAwareMendingBlock(
            in_dims[1], self.d, llm_dim, num_queries=num_q, read_depth=r_depth, heads=heads,
            mlp_ratio=mlp_ratio, dropout=dropout, max_len=in_lens[1], project_to_llm=True,
            obs_gate_init=float(md.get("obs_gate_init_nonverbal", -1.0)),
        )
        self.mend_a = MissingnessAwareMendingBlock(
            in_dims[2], self.d, llm_dim, num_queries=num_q, read_depth=r_depth, heads=heads,
            mlp_ratio=mlp_ratio, dropout=dropout, max_len=in_lens[2], project_to_llm=True,
            obs_gate_init=float(md.get("obs_gate_init_nonverbal", -1.0)),
        )

        if self.use_inpaint:
            self.target_enc_l = copy.deepcopy(self.mend_l.seq_encoder)
            self.target_enc_v = copy.deepcopy(self.mend_v.seq_encoder)
            self.target_enc_a = copy.deepcopy(self.mend_a.seq_encoder)
            for mod in (self.target_enc_l, self.target_enc_v, self.target_enc_a):
                for p in mod.parameters():
                    p.requires_grad_(False)

        in_layers = [nn.LayerNorm(llm_dim)] if rs.get("norm_llm_out", False) else []
        if rs.get("sem_proj", "mlp") == "mlp":
            self.sem_head = nn.Sequential(
                *in_layers,
                nn.Linear(llm_dim, 4 * self.d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(4 * self.d, self.d),
                nn.LayerNorm(self.d),
            )
        else:
            self.sem_head = nn.Sequential(*in_layers, nn.Linear(llm_dim, self.d), nn.LayerNorm(self.d))

        self.fusion = ReliabilityEntropyFusion(
            dim=self.d,
            dropout=dropout,
            zero_obs_penalty=float(fu.get("zero_obs_penalty", -1.0)),
            use_ref=not self.no_ref,
        )

        self.register_buffer("v_mean", torch.zeros(1, 1, in_dims[1]))
        self.register_buffer("v_std", torch.ones(1, 1, in_dims[1]))
        self.register_buffer("a_mean", torch.zeros(1, 1, in_dims[2]))
        self.register_buffer("a_std", torch.ones(1, 1, in_dims[2]))
        self.register_buffer("has_input_stats", torch.tensor(False, dtype=torch.bool))
        self.norm_clip = float(fe.get("norm_clip", 15.0))

        out_dim = int(reg_cfg.get("out_dim", 1))
        if reg_cfg.get("type", "mlp") == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(self.d, self.d),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.d, out_dim),
            )
        else:
            self.classifier = nn.Linear(self.d, out_dim)

    @torch.no_grad()
    def set_input_stats(self, v_mean: torch.Tensor, v_std: torch.Tensor, a_mean: torch.Tensor, a_std: torch.Tensor):
        self.v_mean.copy_(v_mean.view(1, 1, -1).to(self.v_mean.device, self.v_mean.dtype))
        self.v_std.copy_(v_std.view(1, 1, -1).clamp_min(1e-6).to(self.v_std.device, self.v_std.dtype))
        self.a_mean.copy_(a_mean.view(1, 1, -1).to(self.a_mean.device, self.a_mean.dtype))
        self.a_std.copy_(a_std.view(1, 1, -1).clamp_min(1e-6).to(self.a_std.device, self.a_std.dtype))
        self.has_input_stats.fill_(True)

    def _normalize_nonverbal(self, x: torch.Tensor, obs: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        if not bool(self.has_input_stats.item()):
            return x
        normed = ((x - mean) / std).clamp(-self.norm_clip, self.norm_clip)
        return torch.where(obs.unsqueeze(-1), normed, torch.zeros_like(normed))

    @torch.no_grad()
    def update_momentum_targets(self):
        if not self.use_inpaint:
            return
        pairs = (
            (self.mend_l.seq_encoder, self.target_enc_l),
            (self.mend_v.seq_encoder, self.target_enc_v),
            (self.mend_a.seq_encoder, self.target_enc_a),
        )
        for online, target in pairs:
            for p_on, p_tg in zip(online.parameters(), target.parameters()):
                p_tg.data.mul_(self.ema_decay).add_(p_on.data, alpha=1.0 - self.ema_decay)

    @staticmethod
    def _infer_text_masks(text_m: torch.Tensor, valid_l: Optional[torch.Tensor] = None, obs_l: Optional[torch.Tensor] = None):
        ids = text_m[:, 0, :].long()
        attn = text_m[:, 1, :] > 0.5
        if valid_l is None:
            valid_l = attn
        if obs_l is None:
            obs_l = valid_l & (ids != UNK_ID) & (ids != 0)
        return valid_l.bool(), obs_l.bool()

    @staticmethod
    def _infer_nonverbal_masks(
        x_m: torch.Tensor,
        raw_nonzero: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        obs: Optional[torch.Tensor] = None,
    ):
        non_zero = (x_m.abs().sum(dim=-1) > 1e-8) if raw_nonzero is None else raw_nonzero.bool()
        if valid is None:
            has_any = non_zero.any(dim=1, keepdim=True)
            idx = torch.arange(x_m.size(1), device=x_m.device).unsqueeze(0)
            last_idx = (non_zero.long() * (idx + 1)).max(dim=1, keepdim=True)[0]
            valid = torch.where(has_any, idx < last_idx, torch.ones_like(non_zero))
        if obs is None:
            obs = valid.bool() & non_zero
        return valid.bool(), obs.bool()

    @staticmethod
    def _obs_ratio(valid: torch.Tensor, obs: torch.Tensor, exclude_cls_sep: Optional[torch.Tensor] = None) -> torch.Tensor:
        if exclude_cls_sep is not None:
            content = valid & exclude_cls_sep
            has_content = content.any(dim=1)
            num = (obs & content).sum(dim=1).float()
            den = content.sum(dim=1).clamp_min(1).float()
            return torch.where(has_content, num / den, torch.zeros_like(num))
        return (obs & valid).sum(dim=1).float() / valid.sum(dim=1).clamp_min(1).float()

    def forward(
        self,
        vision_m: torch.Tensor,
        audio_m: torch.Tensor,
        text_m: torch.Tensor,
        valid_v: Optional[torch.Tensor] = None,
        valid_a: Optional[torch.Tensor] = None,
        valid_l: Optional[torch.Tensor] = None,
        obs_v: Optional[torch.Tensor] = None,
        obs_a: Optional[torch.Tensor] = None,
        obs_l: Optional[torch.Tensor] = None,
        vision_c: Optional[torch.Tensor] = None,
        audio_c: Optional[torch.Tensor] = None,
        text_c: Optional[torch.Tensor] = None,
    ) -> dict:
        valid_l, obs_l = self._infer_text_masks(text_m, valid_l, obs_l)
        valid_v, obs_v = self._infer_nonverbal_masks(vision_m, valid=valid_v, obs=obs_v)
        valid_a, obs_a = self._infer_nonverbal_masks(audio_m, valid=valid_a, obs=obs_a)

        enc_obs_l = valid_l if self.no_dual_mask else obs_l
        enc_obs_v = valid_v if self.no_dual_mask else obs_v
        enc_obs_a = valid_a if self.no_dual_mask else obs_a

        vision_in = self._normalize_nonverbal(vision_m, obs_v, self.v_mean, self.v_std)
        audio_in = self._normalize_nonverbal(audio_m, obs_a, self.a_mean, self.a_std)

        bert_feat = self.bertmodel(text_m)
        seq_l, lat_l, _ = self.mend_l.encode_and_read(bert_feat, valid_l, enc_obs_l)
        seq_v, lat_v, z_v = self.mend_v.encode_and_read(vision_in, valid_v, enc_obs_v)
        seq_a, lat_a, z_a = self.mend_a.encode_and_read(audio_in, valid_a, enc_obs_a)

        if self.no_llm:
            Z = None
            h_s = torch.zeros(seq_l.size(0), self.d, device=seq_l.device, dtype=seq_l.dtype)
        else:
            Z = self.reasoner(text_m[:, 0, :].long(), z_v, z_a)
            h_s = self.sem_head(Z.mean(dim=1))

        h_l, mended_l, ent_l = self.mend_l.write_back(seq_l, lat_l, Z, valid_l, enc_obs_l, skip_writeback=self.no_writeback)
        h_v, mended_v, ent_v = self.mend_v.write_back(seq_v, lat_v, Z, valid_v, enc_obs_v, skip_writeback=self.no_writeback)
        h_a, mended_a, ent_a = self.mend_a.write_back(seq_a, lat_a, Z, valid_a, enc_obs_a, skip_writeback=self.no_writeback)

        ids = text_m[:, 0, :].long()
        not_special = (ids != 101) & (ids != 102)
        r_l = self._obs_ratio(valid_l, enc_obs_l, exclude_cls_sep=not_special)
        r_v = self._obs_ratio(valid_v, enc_obs_v)
        r_a = self._obs_ratio(valid_a, enc_obs_a)
        obs_ratios = torch.stack([r_l, r_v, r_a], dim=1)
        pool_ents = torch.stack([ent_l, ent_v, ent_a], dim=1)
        h_mods = torch.stack([h_l, h_v, h_a], dim=1)

        fus = self.fusion(h_mods, h_s, obs_ratios, pool_ents)
        h_final = fus["h_mod"] if self.no_llm else fus["h_fused"]
        preds = self.classifier(h_final)

        out = {
            "sentiment_preds": preds,
            "aux_mod_preds": self.classifier(fus["h_mod"]),
            "h_mod": fus["h_mod"],
            "mod_gates": fus["mod_gates"],
            "sem_gate": torch.zeros_like(fus["sem_gate"]) if self.no_llm else fus["sem_gate"],
            "ent_mod": fus["ent_mod"],
            "obs_ratios": obs_ratios,
        }
        if not self.no_llm:
            out["aux_sem_preds"] = self.classifier(h_s)
            out["h_s"] = h_s

        if self.training and self.use_inpaint and (vision_c is not None) and (audio_c is not None) and (text_c is not None):
            with torch.no_grad():
                bert_clean = self.bertmodel.model(
                    input_ids=text_c[:, 0, :].long(),
                    attention_mask=text_c[:, 1, :].float(),
                    token_type_ids=text_c[:, 2, :].long(),
                )[0]
                vision_c_norm = self._normalize_nonverbal(vision_c, valid_v, self.v_mean, self.v_std)
                audio_c_norm = self._normalize_nonverbal(audio_c, valid_a, self.a_mean, self.a_std)
                targ_l = self.target_enc_l(bert_clean, valid_l, valid_l)
                targ_v = self.target_enc_v(vision_c_norm, valid_v, valid_v)
                targ_a = self.target_enc_a(audio_c_norm, valid_a, valid_a)
            clean_not_unk = text_c[:, 0, :].long() != UNK_ID
            out["inpaint"] = {
                "mended": (mended_l, mended_v, mended_a),
                "target": (targ_l, targ_v, targ_a),
                "miss_mask": ((valid_l & ~obs_l) & clean_not_unk, valid_v & ~obs_v, valid_a & ~obs_a),
            }
        return out


def build_model(cfg: dict) -> LaMend:
    return LaMend(cfg)
