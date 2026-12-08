# =====================================================================
# File: loss_1.py
# Dự án: Driver Guardian - Module LiteFatV1Direct (Direct KSS 1-9)
# Tác vụ: Định nghĩa hàm mất mát DirectKSSLoss cho đầu ra hồi quy trực tiếp
#         (clip_kss [B], window_kss [B, W]) gồm: Clip Regression, Causal
#         Window Regression, Consistency, Window Smoothness, Dual-Boundary
#         Margin, Pairwise Ordinal Margin Ranking và Scalar-Regime DANN.
# =====================================================================
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import TrainConfig


class DirectKSSLoss(nn.Module):
    """
    Hàm mất mát hồi quy KSS trực tiếp dành cho LiteFatV1Direct:
      L = w_clip * L_clip_reg
        + w_win  * L_window_reg (trọng số nhân quả tăng dần theo thời gian)
        + w_cons * L_consistency (đồng thuận clip_kss <-> tổng có trọng số window_kss)
        + w_sm   * L_window_smooth (mượt giữa 2 cửa sổ trượt liên tiếp)
        + w_bnd  * L_boundary_margin (rào cản 4.20/4.70 & 6.20/6.70 trên cả clip và window)
        + w_rank * L_ordinal_rank (pairwise margin ranking bảo toàn QWK khi bỏ 9-class logits)
        + w_dann * L_domain (khi use_dann=True)
    """

    def __init__(
            self,
            kss_min: float = 1.0,
            kss_max: float = 9.0,
            clip_reg_weight: float = 1.0,
            window_loss_weight: float = 0.45,
            consistency_weight: float = 0.10,
            window_smooth_weight: float = 0.05,
            boundary_margin_weight: float = 0.15,
            rank_loss_weight: float = 0.15,
            rank_margin: float = 0.40,
            dann_weight: float = 0.15,
            huber_beta: float = 0.5,
            fps: int = 10,
            stride_sec: float = 45.0,
            smooth_margin: float = 1.0,
            uta_reg_mode: str = "point",
            uta_interval_center_weight: float = 0.50,
            boundary_drowsy_min: float = 6.70,
            boundary_nondrowsy_max: float = 6.20,
            use_alert_boundary_margin: bool = True,
            boundary_alert_max: float = 4.20,
            boundary_mid_min: float = 4.70,
    ):
        super().__init__()
        self.kss_min = float(kss_min)
        self.kss_max = float(kss_max)
        self.clip_reg_weight = float(clip_reg_weight)
        self.window_loss_weight = float(window_loss_weight)
        self.consistency_weight = float(consistency_weight)
        self.window_smooth_weight = float(window_smooth_weight)
        self.boundary_margin_weight = float(boundary_margin_weight)
        self.rank_loss_weight = float(rank_loss_weight)
        self.rank_margin = float(rank_margin)
        self.dann_weight = float(dann_weight)
        self.huber_beta = float(huber_beta)
        self.stride_size = max(1, int(round(float(stride_sec) * max(1, int(fps)))))
        self.smooth_margin = float(smooth_margin)
        self.uta_reg_mode = str(uta_reg_mode)
        self.uta_interval_center_weight = float(uta_interval_center_weight)
        self.boundary_drowsy_min = float(boundary_drowsy_min)
        self.boundary_nondrowsy_max = float(boundary_nondrowsy_max)
        self.use_alert_boundary_margin = bool(use_alert_boundary_margin)
        self.boundary_alert_max = float(boundary_alert_max)
        self.boundary_mid_min = float(boundary_mid_min)

    @classmethod
    def from_config(cls, cfg: TrainConfig) -> DirectKSSLoss:
        return cls(
            kss_min=float(cfg.kss_min),
            kss_max=float(cfg.kss_max),
            clip_reg_weight=float(cfg.clip_reg_weight),
            window_loss_weight=float(getattr(cfg, "direct_window_loss_weight", 0.45)),
            consistency_weight=float(getattr(cfg, "consistency_weight", 0.10)),
            window_smooth_weight=float(cfg.window_smooth_weight),
            boundary_margin_weight=float(cfg.boundary_margin_weight),
            rank_loss_weight=float(getattr(cfg, "rank_loss_weight", 0.15)),
            rank_margin=float(getattr(cfg, "rank_margin", 0.40)),
            dann_weight=float(cfg.dann_weight),
            huber_beta=float(cfg.huber_beta),
            fps=int(cfg.fps),
            stride_sec=float(cfg.stride_sec),
            smooth_margin=float(cfg.smooth_margin),
            uta_reg_mode=str(cfg.uta_reg_mode),
            uta_interval_center_weight=float(cfg.uta_interval_center_weight),
            boundary_drowsy_min=float(cfg.boundary_drowsy_min),
            boundary_nondrowsy_max=float(cfg.boundary_nondrowsy_max),
            use_alert_boundary_margin=bool(cfg.use_alert_boundary_margin),
            boundary_alert_max=float(cfg.boundary_alert_max),
            boundary_mid_min=float(cfg.boundary_mid_min),
        )

    @staticmethod
    def _weighted_mean(
            values: torch.Tensor,
            sample_weights: Optional[torch.Tensor] = None,
            valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        val = values.float()
        w = torch.ones_like(val)
        if sample_weights is not None:
            w = w * sample_weights.float().clamp(min=0.0).to(val.device)
        if valid_mask is not None:
            w = w * valid_mask.float().to(val.device)
        return (val * w).sum() / w.sum().clamp(min=1e-6)

    def _regression_loss_per_element(
            self,
            pred_kss: torch.Tensor,
            target_kss: torch.Tensor,
            domain_targets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p = pred_kss.float()
        t = target_kss.float()
        smooth_l1 = F.smooth_l1_loss(p, t, beta=self.huber_beta, reduction="none")
        loss_ul = 0.75 * smooth_l1 + 0.25 * F.mse_loss(p, t, reduction="none")

        if domain_targets is None or self.uta_reg_mode != "interval_fixed":
            return loss_ul

        dom = domain_targets.to(p.device).long().view(-1)
        while dom.dim() < p.dim():
            dom = dom.unsqueeze(-1)
        is_uta = (dom == 1).expand_as(p)
        if not is_uta.any():
            return loss_ul

        lo = torch.where(t >= 6.5, 6.5, torch.where(t >= 4.5, 4.5, 1.0))
        hi = torch.where(t >= 6.5, 9.0, torch.where(t >= 4.5, 6.5, 4.0))
        dist_out = F.relu(lo - p) + F.relu(p - hi)
        out_l1 = F.smooth_l1_loss(dist_out, torch.zeros_like(dist_out), beta=self.huber_beta, reduction="none")
        center_l1 = F.smooth_l1_loss(p, t, beta=self.huber_beta, reduction="none")
        loss_uta = (0.75 * out_l1 + 0.25 * dist_out.pow(2)) + self.uta_interval_center_weight * center_l1
        return torch.where(is_uta, loss_uta, loss_ul)

    def _boundary_margin_error_sq(self, pred_kss: torch.Tensor, target_kss: torch.Tensor) -> torch.Tensor:
        drowsy_err = torch.where(
            target_kss >= 6.5,
            F.relu(self.boundary_drowsy_min - pred_kss),
            torch.where(
                target_kss <= 6.0,
                F.relu(pred_kss - self.boundary_nondrowsy_max),
                torch.zeros_like(pred_kss),
            ),
        )
        err_sq = drowsy_err.pow(2)
        if self.use_alert_boundary_margin:
            alert_err = torch.where(
                target_kss <= 4.0,
                F.relu(pred_kss - self.boundary_alert_max),
                torch.where(
                    target_kss >= 5.0,
                    F.relu(self.boundary_mid_min - pred_kss),
                    torch.zeros_like(pred_kss),
                ),
            )
            err_sq = err_sq + alert_err.pow(2)
        return err_sq

    def _pairwise_ordinal_rank_loss(self, pred_kss: torch.Tensor, target_kss: torch.Tensor) -> torch.Tensor:
        B = pred_kss.size(0)
        if B < 2 or self.rank_loss_weight <= 0.0:
            return pred_kss.new_tensor(0.0, dtype=torch.float32)
        p = pred_kss.float()
        t = target_kss.float()
        diff_t = t.unsqueeze(1) - t.unsqueeze(0)
        abs_diff_t = diff_t.abs()
        pair_mask = abs_diff_t >= 1.0
        if not pair_mask.any():
            return pred_kss.new_tensor(0.0, dtype=torch.float32)
        sign_t = torch.sign(diff_t)
        diff_p = p.unsqueeze(1) - p.unsqueeze(0)
        req_margin = torch.clamp(self.rank_margin * abs_diff_t, max=2.5)
        pair_loss = F.relu(req_margin - sign_t * diff_p)
        return (pair_loss * pair_mask.float()).sum() / pair_mask.float().sum().clamp(min=1.0)

    def forward(
            self,
            predictions: Union[Dict[str, Any], Tuple[torch.Tensor, ...]],
            targets: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            sample_weights: Optional[torch.Tensor] = None,
            domain_targets: Optional[torch.Tensor] = None,
            return_dict: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        if isinstance(predictions, dict):
            c_kss = predictions["clip_kss"]
            w_kss = predictions.get("window_kss")
            w_valid_mask = predictions.get("window_valid_mask")
            w_weights = predictions.get("window_weights")
            d_logits = predictions.get("domain_logits")
            w_d_logits = predictions.get("window_domain_logits")
        else:
            c_kss, w_kss = predictions[:2]
            w_valid_mask = None
            w_weights = None
            d_logits = None
            w_d_logits = None

        dev = c_kss.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

        with torch.amp.autocast(dev_type, enabled=False):
            tgt = targets.to(dev).float().view(-1).clamp(min=self.kss_min, max=self.kss_max)
            c_kss_32 = c_kss.float()

            # 1. Clip Regression Loss
            if self.clip_reg_weight > 0:
                reg_vec = self._regression_loss_per_element(c_kss_32, tgt, domain_targets=domain_targets)
                loss_clip_reg = self._weighted_mean(reg_vec, sample_weights=sample_weights)
            else:
                loss_clip_reg = c_kss_32.new_tensor(0.0)

            # Chuẩn bị mask cho window_kss
            loss_window = c_kss_32.new_tensor(0.0)
            loss_smooth = c_kss_32.new_tensor(0.0)
            loss_consistency = c_kss_32.new_tensor(0.0)
            win_v = None

            if w_kss is not None and w_kss.size(1) > 0:
                w_kss_32 = w_kss.float()
                B_w, W_num = w_kss_32.shape
                if w_valid_mask is not None and w_valid_mask.shape == (B_w, W_num):
                    win_v = w_valid_mask.to(dev).bool()
                elif lengths is not None:
                    lens_w = lengths.to(dev).long()
                    ws_w = torch.arange(W_num, device=dev) * self.stride_size
                    win_v = lens_w.unsqueeze(1) > ws_w.unsqueeze(0)
                    win_v[:, 0] = win_v[:, 0] | (lens_w > 0)
                else:
                    win_v = torch.ones((B_w, W_num), dtype=torch.bool, device=dev)

                # 2. Window Regression Loss (trọng số nhân quả tăng dần 0.6 -> 1.0)
                if self.window_loss_weight > 0:
                    valid_w_counts = win_v.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                    w_idx = torch.arange(W_num, device=dev, dtype=torch.float32).unsqueeze(0)
                    w_ramp = torch.where(
                        valid_w_counts > 1.0,
                        0.6 + 0.4 * (w_idx / (valid_w_counts - 1.0).clamp(min=1.0)),
                        torch.ones((B_w, W_num), device=dev, dtype=torch.float32),
                    )
                    w_norm = (w_ramp * win_v.float())
                    w_norm = w_norm / w_norm.sum(dim=1, keepdim=True).clamp(min=1e-6)

                    tgt_w = tgt.unsqueeze(1).expand(B_w, W_num)
                    win_reg_mat = self._regression_loss_per_element(w_kss_32, tgt_w, domain_targets=domain_targets)
                    per_sample_win = (win_reg_mat * w_norm).sum(dim=1)
                    loss_window = self._weighted_mean(
                        per_sample_win,
                        sample_weights=sample_weights,
                        valid_mask=win_v.any(dim=1),
                    )

                # 3. Consistency Loss (clip_kss <-> weighted window_kss)
                if self.consistency_weight > 0:
                    if w_weights is not None and w_weights.shape == (B_w, W_num):
                        cw = w_weights.float() * win_v.float()
                    else:
                        cw = win_v.float()
                    cw = cw / cw.sum(dim=1, keepdim=True).clamp(min=1e-6)
                    win_agg = (w_kss_32 * cw).sum(dim=1).detach()
                    cons_err = F.smooth_l1_loss(c_kss_32, win_agg, beta=self.huber_beta, reduction="none")
                    loss_consistency = self._weighted_mean(
                        cons_err,
                        sample_weights=sample_weights,
                        valid_mask=win_v.any(dim=1),
                    )

                # 4. Window Smoothness Loss
                if W_num >= 2 and self.window_smooth_weight > 0:
                    pair_valid = win_v[:, 1:] & win_v[:, :-1]
                    if pair_valid.any():
                        diff = torch.abs(w_kss_32[:, 1:] - w_kss_32[:, :-1])
                        excess = torch.clamp(diff - self.smooth_margin, min=0.0).pow(2) * pair_valid.float()
                        per_sample_sm = excess.sum(dim=1) / pair_valid.float().sum(dim=1).clamp(min=1.0)
                        loss_smooth = self._weighted_mean(
                            per_sample_sm,
                            sample_weights=sample_weights,
                            valid_mask=pair_valid.any(dim=1),
                        )

            # 5. Dual-Boundary Margin Penalty
            if self.boundary_margin_weight > 0:
                loss_bnd_clip = self._weighted_mean(
                    self._boundary_margin_error_sq(c_kss_32, tgt),
                    sample_weights=sample_weights,
                )
                if w_kss is not None and win_v is not None and w_kss.size(1) > 0:
                    tgt_wb = tgt.unsqueeze(1).expand_as(w_kss.float())
                    bnd_w_sq = self._boundary_margin_error_sq(w_kss.float(), tgt_wb)
                    per_sample_bnd_w = (bnd_w_sq * win_v.float()).sum(dim=1) / win_v.float().sum(dim=1).clamp(min=1.0)
                    loss_bnd_win = self._weighted_mean(
                        per_sample_bnd_w,
                        sample_weights=sample_weights,
                        valid_mask=win_v.any(dim=1),
                    )
                    loss_boundary = 0.65 * loss_bnd_clip + 0.35 * loss_bnd_win
                else:
                    loss_boundary = loss_bnd_clip
            else:
                loss_boundary = c_kss_32.new_tensor(0.0)

            # 6. Pairwise Ordinal Margin Ranking Loss
            loss_rank = self._pairwise_ordinal_rank_loss(c_kss_32, tgt)

            # 7. Domain Adversarial Loss (DANN)
            loss_domain = c_kss_32.new_tensor(0.0)
            if self.dann_weight > 0 and domain_targets is not None and (d_logits is not None or w_d_logits is not None):
                dom_tgt = domain_targets.to(dev).long().view(-1)
                dom_valid = dom_tgt >= 0
                if dom_valid.any():
                    loss_d_clip = None
                    if d_logits is not None:
                        per_d_clip = F.cross_entropy(d_logits.float(), dom_tgt.clamp(min=0), reduction="none")
                        loss_d_clip = self._weighted_mean(per_d_clip, sample_weights=sample_weights, valid_mask=dom_valid)

                    loss_d_win = None
                    if w_d_logits is not None and w_d_logits.size(1) > 0 and win_v is not None:
                        Bw, Ww, Cw = w_d_logits.shape
                        tgt_wd = dom_tgt.clamp(min=0).unsqueeze(1).expand(Bw, Ww)
                        per_dw = F.cross_entropy(
                            w_d_logits.float().reshape(-1, Cw),
                            tgt_wd.reshape(-1),
                            reduction="none",
                        ).reshape(Bw, Ww)
                        per_sample_dw = (per_dw * win_v.float()).sum(dim=1) / win_v.float().sum(dim=1).clamp(min=1.0)
                        loss_d_win = self._weighted_mean(
                            per_sample_dw,
                            sample_weights=sample_weights,
                            valid_mask=win_v.any(dim=1) & dom_valid,
                        )
                    if loss_d_clip is not None and loss_d_win is not None:
                        loss_domain = 0.5 * loss_d_clip + 0.5 * loss_d_win
                    elif loss_d_clip is not None:
                        loss_domain = loss_d_clip
                    elif loss_d_win is not None:
                        loss_domain = loss_d_win

            total_loss = (
                self.clip_reg_weight * loss_clip_reg
                + self.window_loss_weight * loss_window
                + self.consistency_weight * loss_consistency
                + self.window_smooth_weight * loss_smooth
                + self.boundary_margin_weight * loss_boundary
                + self.rank_loss_weight * loss_rank
                + self.dann_weight * loss_domain
            )

        if return_dict:
            return total_loss, {
                "loss_total": float(total_loss.detach().item()),
                "loss_clip_reg": float(loss_clip_reg.detach().item()),
                "loss_window": float(loss_window.detach().item()),
                "loss_consistency": float(loss_consistency.detach().item()),
                "loss_smooth": float(loss_smooth.detach().item()),
                "loss_boundary": float(loss_boundary.detach().item()),
                "loss_rank": float(loss_rank.detach().item()),
                "loss_domain": float(loss_domain.detach().item()),
            }
        return total_loss


LiteFatDirectLoss = DirectKSSLoss
