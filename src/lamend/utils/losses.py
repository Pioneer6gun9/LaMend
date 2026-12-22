"""LaMend training objective:
    - Task regression loss (L1 / Smooth-L1 / MSE + optional Pearson correlation term)
    - Auxiliary semantic & modality regression losses
    - Clean-to-Masked Latent Inpainting loss (on missing slots only)
    - Cross-branch semantic-modality cosine consistency loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def pearson_corr_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    p = preds.view(-1).float()
    t = targets.view(-1).float()
    if p.numel() < 4:
        return p.new_zeros(())
    p_c = p - p.mean()
    t_c = t - t.mean()
    denom = (p_c.norm() * t_c.norm()).clamp_min(1e-6)
    corr = (p_c * t_c).sum() / denom
    return (1.0 - corr).clamp(0.0, 2.0)


class LaMendLoss(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        c = cfg["train"]["loss"]
        reg_type = c.get("reg_loss", "smooth_l1")
        self.w_corr = float(c.get("w_corr", 0.0))
        if reg_type == "l1":
            self.reg = nn.L1Loss()
        elif reg_type == "smooth_l1":
            self.reg = nn.SmoothL1Loss(beta=float(c.get("beta", 0.35)))
        else:
            self.reg = nn.MSELoss()

        self.w_aux_sem = float(c.get("w_aux_sem", 0.5))
        self.w_aux_mod = float(c.get("w_aux_mod", 0.3))
        self.w_inpaint = float(c.get("w_inpaint", 0.4))
        self.w_cons = float(c.get("w_cons", 0.2))

    def _task_loss(self, preds: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        base = self.reg(preds, label)
        if self.w_corr > 0.0:
            base = base + self.w_corr * pearson_corr_loss(preds, label)
        return base

    @staticmethod
    def _masked_inpaint_loss(mended_list, target_list, mask_list) -> torch.Tensor:
        losses = []
        for mended, target, miss_mask in zip(mended_list, target_list, mask_list):
            if not miss_mask.any():
                continue
            pred = mended[miss_mask].float()
            targ = target[miss_mask].detach().float()
            d = pred.size(-1)
            cos_loss = (1.0 - F.cosine_similarity(pred, targ, dim=-1)).mean()
            l1_loss = F.smooth_l1_loss(F.layer_norm(pred, (d,)), F.layer_norm(targ, (d,)), beta=0.5)
            losses.append(0.5 * cos_loss + 0.5 * l1_loss)
        if not losses:
            return mended_list[0].new_zeros(())
        return sum(losses) / len(losses)

    def forward(self, out: dict, label: torch.Tensor) -> dict:
        l_reg = self._task_loss(out["sentiment_preds"], label)
        loss = l_reg
        logs = {"l_reg": l_reg.detach()}

        if self.w_aux_sem > 0 and "aux_sem_preds" in out:
            l_sem = self._task_loss(out["aux_sem_preds"], label)
            loss = loss + self.w_aux_sem * l_sem
            logs["l_sem"] = l_sem.detach()

        if self.w_aux_mod > 0 and "aux_mod_preds" in out:
            l_mod = self._task_loss(out["aux_mod_preds"], label)
            loss = loss + self.w_aux_mod * l_mod
            logs["l_mod"] = l_mod.detach()

        if self.w_inpaint > 0 and "inpaint" in out:
            inp = out["inpaint"]
            l_inp = self._masked_inpaint_loss(inp["mended"], inp["target"], inp["miss_mask"])
            loss = loss + self.w_inpaint * l_inp
            logs["l_inpaint"] = l_inp.detach()

        if self.w_cons > 0 and ("h_mod" in out) and ("h_s" in out):
            l_cons = (1.0 - F.cosine_similarity(out["h_mod"].float(), out["h_s"].float(), dim=-1)).mean()
            loss = loss + self.w_cons * l_cons
            logs["l_cons"] = l_cons.detach()

        logs["loss"] = loss
        return logs
