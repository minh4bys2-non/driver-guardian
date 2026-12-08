# =====================================================================
# File: model_1.py
# Dự án: Driver Guardian - Module LiteFat_v1 Direct KSS (Landmark-Only)
# Tác vụ: Định nghĩa kiến trúc cải tiến LiteFatV1Direct dự đoán trực tiếp
#         điểm buồn ngủ KSS (1.0..9.0) cho tổng thể clip (clip_kss [B])
#         và từng cửa sổ trượt (window_kss [B, W]):
#           1. Loại bỏ hoàn toàn nhánh thị giác MobileNetV3 & FiLM.
#           2. Loại bỏ hoàn toàn 9-class logits và đầu ra frame_kss.
#           3. Cải tiến LandmarkGraphEmbedding (2-layer residual + 5-region embed),
#              MultiScaleCausalTCN, STGLBlock (DropPath), và DirectKSSHead
#              chống bão hòa biên [1.0, 9.0].
# =====================================================================
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


class MaskedBatchNorm2d(nn.Module):
    """
    BatchNorm2d có mặt nạ (Masked BatchNorm2d):
      - Khi training và có mask: chỉ tính mean/var và cập nhật running stats trên các vị trí hợp lệ (mask > 0.5),
        triệt tiêu hoàn toàn nhiễu từ các khung hình đệm (padding).
      - Khi eval hoặc không có mask: dùng running stats cố định và che lại đầu ra theo mask (bất biến batch_size & padding).
    """

    def __init__(
            self,
            num_features: int,
            eps: float = 1e-5,
            momentum: float = 0.01,
            affine: bool = True,
    ):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum, affine=affine)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if (not self.training) or (mask is None) or (not self.bn.track_running_stats):
            out = self.bn(x)
            if mask is not None:
                out = out * mask.to(dtype=out.dtype)
            return out

        B, C, H, W = x.shape
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            x_32 = x.float()
            m_broad = (mask > 0.5).float().expand(B, 1, H, W)
            valid_count = m_broad.sum()

            if valid_count.item() < 2.0:
                out_32 = F.batch_norm(
                    x_32,
                    self.bn.running_mean,
                    self.bn.running_var,
                    self.bn.weight.float() if self.bn.affine else None,
                    self.bn.bias.float() if self.bn.affine else None,
                    training=False,
                    momentum=0.0,
                    eps=self.bn.eps,
                ) * m_broad
            else:
                mean = (x_32 * m_broad).sum(dim=(0, 2, 3)) / valid_count
                mean_4d = mean.view(1, C, 1, 1)
                var = (((x_32 - mean_4d) * m_broad).pow(2)).sum(dim=(0, 2, 3)) / valid_count

                with torch.no_grad():
                    mom = float(self.bn.momentum) if self.bn.momentum is not None else 0.1
                    self.bn.num_batches_tracked.add_(1)
                    var_unbiased = var * (valid_count / (valid_count - 1.0))
                    self.bn.running_mean.mul_(1.0 - mom).add_(mean.detach() * mom)
                    self.bn.running_var.mul_(1.0 - mom).add_(var_unbiased.detach() * mom)

                inv_std = torch.rsqrt(var.view(1, C, 1, 1) + self.bn.eps)
                out_32 = (x_32 - mean_4d) * inv_std
                if self.bn.affine:
                    out_32 = (
                        out_32 * self.bn.weight.float().view(1, C, 1, 1)
                        + self.bn.bias.float().view(1, C, 1, 1)
                    )
                out_32 = out_32 * m_broad

        return out_32.to(x.dtype)


class KinematicFeatureExtractor(nn.Module):
    """
    Khối tiền xử lý chuẩn hóa động học 68 điểm mốc khuôn mặt (bảo toàn an toàn số học khi valid_count == 0):
      1. Chuẩn hóa hình thái đa cơ quan độc lập (mắt/lông mày theo khóe mắt + P85, miệng theo MAR,
         hàm/mũi khử hình thái tĩnh theo static_shape_ratio).
      2. Ổn định IOD nhân quả qua các cửa sổ trượt.
      3. Đạo hàm vận tốc d(nose)/iod và gia tốc bậc 2 đúng chuẩn giải tích, không sinh gai giả.
      4. Cân bằng năng lượng động học Soft-Ceiling trước MaskedBatchNorm2d(6).
    """

    def __init__(
            self,
            nose_idx: int = 30,
            left_eye_idx: int = 36,
            right_eye_idx: int = 45,
            eps: float = 1e-2,
            static_shape_ratio: float = 0.15,
            fps: float = 10.0,
            num_nodes: int = 68,
            eye_vel_smooth: bool = False,
            eye_y_scale_mode: str = "v6",
    ):
        super().__init__()
        if eye_y_scale_mode not in ("v6", "v7"):
            raise ValueError(f"eye_y_scale_mode không hợp lệ: {eye_y_scale_mode!r}. Chỉ nhận 'v6' hoặc 'v7'.")
        self.nose_idx = int(nose_idx)
        self.left_eye_idx = int(left_eye_idx)
        self.right_eye_idx = int(right_eye_idx)
        self.eps = float(eps)
        self.static_shape_ratio = float(static_shape_ratio)
        self.fps = float(max(fps, 1.0))
        self.num_nodes = int(num_nodes)
        self.eye_vel_smooth = bool(eye_vel_smooth)
        self.eye_y_scale_mode = str(eye_y_scale_mode)

        self.channel_norm = MaskedBatchNorm2d(6, momentum=0.01, affine=True)

    @staticmethod
    def build_temporal_mask(
            x: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            eps: float = 1e-6,
    ) -> torch.Tensor:
        """Tạo binary float mask kích thước (B, 1, T, 1) biểu diễn frame hợp lệ (1.0) và đệm (0.0)."""
        B = x.size(0)
        T = x.size(2) if x.dim() == 4 else x.size(1)
        device = x.device
        if lengths is not None:
            t_idx = torch.arange(T, device=device).unsqueeze(0)
            mask = (t_idx < lengths.to(device).unsqueeze(1)).float()
            return mask.view(B, 1, T, 1)
        frame_activity = (
            x[:, :2].abs().sum(dim=(1, 3), keepdim=True)
            if x.dim() == 4 and x.size(1) == 2
            else x.abs().sum(dim=(-2, -1), keepdim=True)
        )
        return (frame_activity > eps).float().view(B, 1, T, 1)

    def forward(
            self,
            x: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            kin_state: Optional[Dict[str, torch.Tensor]] = None,
            return_state: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """
        Input : (B, 2, T, V=68) - Tọa độ [0, 1] trong hệ tọa độ khung ảnh.
        Output: (B, 6, T, V=68) - [x_norm, y_norm, dx_norm, dy_norm, d2x_norm, d2y_norm].
        """
        if x.size(1) != 2:
            out_passthru = x * mask if mask is not None else x
            if return_state:
                return out_passthru, (kin_state if kin_state is not None else {})
            return out_passthru

        B, _, T, V = x.shape

        # 1. Khoảng cách giải phẫu 2 mắt (IOD giữa điểm 36 và 45)
        p_left_eye = x[:, :, :, self.left_eye_idx: self.left_eye_idx + 1]
        p_right_eye = x[:, :, :, self.right_eye_idx: self.right_eye_idx + 1]
        raw_iod = torch.norm(p_right_eye - p_left_eye, p=2, dim=1, keepdim=True).clamp(min=self.eps)

        if mask is not None:
            v_mask = mask.clamp(min=0.0, max=1.0)
            v_sum = v_mask.sum(dim=2, keepdim=True)
            has_valid = v_sum > 0.5
            raw_clip_iod = (raw_iod * v_mask).sum(dim=2, keepdim=True) / v_sum.clamp(min=1.0)
            cur_clip_iod = torch.where(has_valid, raw_clip_iod, raw_iod.new_full((B, 1, 1, 1), 0.15))
        else:
            has_valid = torch.ones((B, 1, 1, 1), dtype=torch.bool, device=x.device)
            cur_clip_iod = raw_iod.mean(dim=2, keepdim=True)
        cur_clip_iod = cur_clip_iod.clamp(min=self.eps)

        if kin_state is not None and "baseline_iod" in kin_state:
            ref_iod = kin_state["baseline_iod"].to(device=x.device, dtype=raw_iod.dtype).clamp(min=self.eps)
            next_iod = torch.where(has_valid, 0.90 * ref_iod + 0.10 * cur_clip_iod, ref_iod)
        else:
            ref_iod = cur_clip_iod
            next_iod = cur_clip_iod

        iod_scale = torch.maximum(0.5 * raw_iod + 0.5 * ref_iod, 0.65 * ref_iod).clamp(min=self.eps)

        # 2. Tọa độ chuẩn hóa theo Tâm Mũi (pos_norm)
        nose_pos = x[:, :, :, self.nose_idx: self.nose_idx + 1]
        pos_norm = torch.clamp((x - nose_pos) / iod_scale, min=-8.0, max=8.0)

        # 3. Chuẩn hóa hình thái đa cơ quan độc lập & P85 mở mắt
        c_left_eye = 0.5 * (x[:, :, :, 36:37] + x[:, :, :, 39:40])
        c_right_eye = 0.5 * (x[:, :, :, 42:43] + x[:, :, :, 45:46])
        c_mouth = 0.5 * (x[:, :, :, 48:49] + x[:, :, :, 54:55])

        w_left_eye = torch.norm(x[:, :, :, 39:40] - x[:, :, :, 36:37], p=2, dim=1, keepdim=True)
        w_right_eye = torch.norm(x[:, :, :, 45:46] - x[:, :, :, 42:43], p=2, dim=1, keepdim=True)
        w_mouth = torch.norm(x[:, :, :, 54:55] - x[:, :, :, 48:49], p=2, dim=1, keepdim=True)

        le_vert = 0.5 * (
            torch.abs(x[:, 1:2, :, 37:38] - x[:, 1:2, :, 41:42])
            + torch.abs(x[:, 1:2, :, 38:39] - x[:, 1:2, :, 40:41])
        )
        re_vert = 0.5 * (
            torch.abs(x[:, 1:2, :, 43:44] - x[:, 1:2, :, 47:48])
            + torch.abs(x[:, 1:2, :, 44:45] - x[:, 1:2, :, 46:47])
        )
        raw_eye_open = 0.5 * (le_vert + re_vert)
        eye_open_2d = raw_eye_open.view(B, T)

        if mask is not None:
            row_has_valid = (mask[:, 0, :, 0] > 0.5).any(dim=1)
            valid_open_2d = eye_open_2d.masked_fill(mask[:, 0, :, 0] <= 0.5, float("nan"))
            fallback_2d = (0.12 * ref_iod.view(B, 1)).expand_as(valid_open_2d)
            safe_open_2d = torch.where(row_has_valid.unsqueeze(1), valid_open_2d, fallback_2d)
            cur_eye_p85 = torch.nanquantile(safe_open_2d, 0.85, dim=1)
            cur_eye_p85 = torch.where(torch.isnan(cur_eye_p85), 0.12 * ref_iod.view(B), cur_eye_p85)
        else:
            cur_eye_p85 = torch.quantile(eye_open_2d, 0.85, dim=1)
        cur_eye_p85 = torch.clamp(cur_eye_p85.view(B, 1, 1, 1), min=0.045 * ref_iod, max=0.45 * ref_iod)

        if kin_state is not None and "baseline_eye_open" in kin_state:
            ref_eye_open = kin_state["baseline_eye_open"].to(device=x.device, dtype=raw_eye_open.dtype)
            next_eye_open = torch.where(has_valid, 0.85 * ref_eye_open + 0.15 * cur_eye_p85, ref_eye_open)
            eff_eye_open = torch.maximum(0.75 * ref_eye_open + 0.25 * cur_eye_p85, 0.045 * ref_iod)
        else:
            eff_eye_open = cur_eye_p85
            next_eye_open = cur_eye_p85

        scale_left_eye = torch.maximum(w_left_eye, 0.22 * iod_scale).clamp(min=self.eps)
        scale_right_eye = torch.maximum(w_right_eye, 0.22 * iod_scale).clamp(min=self.eps)
        scale_mouth = torch.maximum(w_mouth, 0.32 * iod_scale).clamp(min=self.eps)
        if self.eye_y_scale_mode == "v7":
            eye_y_scale_l = torch.maximum(eff_eye_open, 0.14 * scale_left_eye).clamp(min=self.eps)
            eye_y_scale_r = torch.maximum(eff_eye_open, 0.14 * scale_right_eye).clamp(min=self.eps)
        else:
            eye_y_scale_l = torch.maximum(
                0.65 * eff_eye_open + 0.35 * (0.32 * scale_left_eye), 0.045 * iod_scale
            ).clamp(min=self.eps)
            eye_y_scale_r = torch.maximum(
                0.65 * eff_eye_open + 0.35 * (0.32 * scale_right_eye), 0.045 * iod_scale
            ).clamp(min=self.eps)

        pos_feat = pos_norm.clone()
        pos_feat[:, :, :, 17:22] = (x[:, :, :, 17:22] - c_left_eye) / iod_scale
        pos_feat[:, :, :, 22:27] = (x[:, :, :, 22:27] - c_right_eye) / iod_scale

        rel_le = x[:, :, :, 36:42] - c_left_eye
        pos_feat[:, 0:1, :, 36:42] = rel_le[:, 0:1] / iod_scale
        pos_feat[:, 1:2, :, 36:42] = rel_le[:, 1:2] / eye_y_scale_l

        rel_re = x[:, :, :, 42:48] - c_right_eye
        pos_feat[:, 0:1, :, 42:48] = rel_re[:, 0:1] / iod_scale
        pos_feat[:, 1:2, :, 42:48] = rel_re[:, 1:2] / eye_y_scale_r

        rel_mo = x[:, :, :, 48:68] - c_mouth
        pos_feat[:, 0:1, :, 48:68] = rel_mo[:, 0:1] / iod_scale
        pos_feat[:, 1:2, :, 48:68] = rel_mo[:, 1:2] / (scale_mouth * 0.45)

        organ_indices = list(range(17, 27)) + list(range(48, 68))
        pos_org = pos_feat[:, :, :, organ_indices]
        if mask is not None:
            denom_org = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
            cur_org_mean = (pos_org * mask).sum(dim=2, keepdim=True) / denom_org
        else:
            cur_org_mean = pos_org.mean(dim=2, keepdim=True)

        jaw_nose_indices = list(range(0, 17)) + list(range(27, 36))
        pos_jn = pos_norm[:, :, :, jaw_nose_indices]
        if mask is not None:
            denom_jn = mask.sum(dim=2, keepdim=True).clamp(min=1.0)
            cur_jn_mean = (pos_jn * mask).sum(dim=2, keepdim=True) / denom_jn
        else:
            cur_jn_mean = pos_jn.mean(dim=2, keepdim=True)

        if kin_state is not None and "baseline_org_mean" in kin_state and "baseline_jn_mean" in kin_state:
            prev_org = kin_state["baseline_org_mean"].to(device=x.device, dtype=pos_org.dtype)
            prev_jn = kin_state["baseline_jn_mean"].to(device=x.device, dtype=pos_jn.dtype)
            if prev_org.shape[-1] == pos_org.shape[-1]:
                ref_org_mean = 0.65 * prev_org + 0.35 * cur_org_mean
                next_org_mean = torch.where(has_valid, 0.85 * prev_org + 0.15 * cur_org_mean, prev_org)
            else:
                ref_org_mean = cur_org_mean
                next_org_mean = cur_org_mean
            ref_jn_mean = 0.50 * prev_jn + 0.50 * cur_jn_mean
            next_jn_mean = torch.where(has_valid, 0.85 * prev_jn + 0.15 * cur_jn_mean, prev_jn)
        else:
            ref_org_mean = cur_org_mean
            ref_jn_mean = cur_jn_mean
            next_org_mean = cur_org_mean
            next_jn_mean = cur_jn_mean

        if self.static_shape_ratio < 0.999:
            axis_ratio = torch.tensor(
                [0.05, self.static_shape_ratio], device=x.device, dtype=pos_org.dtype
            ).view(1, 2, 1, 1)
            pos_feat[:, :, :, organ_indices] = (pos_org - ref_org_mean) + axis_ratio * ref_org_mean

        pos_feat[:, :, :, jaw_nose_indices] = (pos_jn - ref_jn_mean) + 0.05 * ref_jn_mean
        pos_feat[:, :, :, 36:48] = pos_feat[:, :, :, 36:48] * 1.8
        pos_feat[:, :, :, 48:68] = pos_feat[:, :, :, 48:68] * 1.4
        pos_feat = torch.clamp(pos_feat, min=-8.0, max=8.0)

        # 4. Vận tốc & Gia tốc giải tích trên tọa độ quy tâm cơ quan
        if T <= 1:
            vel_norm = torch.zeros_like(pos_norm)
            acc_norm = torch.zeros_like(pos_norm)
        else:
            pos_vel_base = pos_norm.clone()
            pos_vel_base[:, :, :, 17:22] = (x[:, :, :, 17:22] - c_left_eye) / iod_scale
            pos_vel_base[:, :, :, 22:27] = (x[:, :, :, 22:27] - c_right_eye) / iod_scale
            pos_vel_base[:, :, :, 36:42] = rel_le / iod_scale
            pos_vel_base[:, :, :, 42:48] = rel_re / iod_scale
            pos_vel_base[:, :, :, 48:68] = rel_mo / iod_scale
            vel_local = torch.diff(pos_vel_base, n=1, dim=2)

            delta_nose = torch.diff(nose_pos, n=1, dim=2)
            iod_mid = 0.5 * (iod_scale[:, :, 1:, :] + iod_scale[:, :, :-1, :])
            nose_vel = torch.clamp(delta_nose / iod_mid.clamp(min=self.eps), min=-4.0, max=4.0)
            vel_local = vel_local.clone()
            vel_local[:, :, :, self.nose_idx: self.nose_idx + 1] = nose_vel

            if mask is not None:
                pair_valid = mask[:, :, 1:, :] * mask[:, :, :-1, :]
                vel_local = vel_local * pair_valid

            if self.eye_vel_smooth and vel_local.size(2) >= 2:
                eye_vel = vel_local[:, :, :, 36:48].clone()
                if mask is not None:
                    prev_valid = pair_valid[:, :, :-1, :]
                    cur_valid = pair_valid[:, :, 1:, :]
                    vel_local[:, :, 1:, 36:48] = torch.where(
                        prev_valid > 0.5,
                        0.5 * (eye_vel[:, :, 1:, :] + eye_vel[:, :, :-1, :]),
                        eye_vel[:, :, 1:, :],
                    ) * cur_valid
                else:
                    vel_local[:, :, 1:, 36:48] = 0.5 * (eye_vel[:, :, 1:, :] + eye_vel[:, :, :-1, :])

            if T >= 3:
                acc_raw = torch.diff(vel_local, n=1, dim=2)
                if mask is not None:
                    triplet_valid = mask[:, :, 2:, :] * mask[:, :, 1:-1, :] * mask[:, :, :-2, :]
                    acc_raw = acc_raw * triplet_valid
                acc_raw = torch.clamp(acc_raw, min=-4.0, max=4.0)
                acc_norm = F.pad(acc_raw, (0, 0, 2, 0), mode="constant", value=0.0)
            else:
                acc_norm = torch.zeros_like(pos_norm)

            vel_norm = torch.clamp(F.pad(vel_local, (0, 0, 1, 0), mode="constant", value=0.0), min=-4.0, max=4.0)

        # 5. Soft-Ceiling Kinematic Normalization
        if mask is not None:
            m_valid = mask.clamp(min=0.0, max=1.0)
            n_valid = m_valid.sum(dim=(2, 3), keepdim=True).clamp(min=1.0) * float(V)
            vel_rms = torch.sqrt((vel_norm.pow(2) * m_valid).sum(dim=(2, 3), keepdim=True) / n_valid + 1e-6)
            acc_rms = torch.sqrt((acc_norm.pow(2) * m_valid).sum(dim=(2, 3), keepdim=True) / n_valid + 1e-6)
        else:
            vel_rms = torch.sqrt(vel_norm.pow(2).mean(dim=(2, 3), keepdim=True) + 1e-6)
            acc_rms = torch.sqrt(acc_norm.pow(2).mean(dim=(2, 3), keepdim=True) + 1e-6)

        dt_scale = 10.0 / self.fps
        vel_ref = 0.012 * dt_scale
        acc_ref = 0.009 * dt_scale
        vel_ceil = 2.5 * vel_ref
        acc_ceil = 2.5 * acc_ref
        vel_denom = vel_ref * torch.pow(torch.clamp(vel_rms / vel_ceil, min=1.0), 0.7)
        acc_denom = acc_ref * torch.pow(torch.clamp(acc_rms / acc_ceil, min=1.0), 0.7)
        vel_norm = torch.clamp(vel_norm / vel_denom, min=-6.0, max=6.0)
        acc_norm = torch.clamp(acc_norm / acc_denom, min=-6.0, max=6.0)

        out = torch.cat([pos_feat, vel_norm, acc_norm], dim=1)
        out = torch.nan_to_num(out, nan=0.0, posinf=4.0, neginf=-4.0)

        # 6. MaskedBatchNorm2d(6) và nhân mặt nạ triệt tiêu frame không hợp lệ
        out = self.channel_norm(out, mask=mask)
        if mask is not None:
            out = out * mask.to(dtype=out.dtype)

        if return_state:
            new_kin_state = {
                "baseline_iod": next_iod.detach(),
                "baseline_org_mean": next_org_mean.detach(),
                "baseline_jn_mean": next_jn_mean.detach(),
                "baseline_eye_open": next_eye_open.detach(),
            }
            return out, new_kin_state
        return out


class LandmarkGraphEmbedding(nn.Module):
    """
    Khối nhúng đồ thị thuần điểm mốc (Landmark-Only, bỏ hoàn toàn nhánh thị giác & FiLM):
      1. Trích xuất 6 kênh động học [x, y, dx, dy, d2x, d2y] qua KinematicFeatureExtractor.
      2. Chiếu phi tuyến 2 tầng có kết nối phần dư (6 -> D -> D).
      3. Cộng đồng thời Node Positional Embedding [1, 1, N, D] và Region Embedding cho 5 vùng giải phẫu
         (hàm, lông mày, mũi, mắt, miệng).
    """

    def __init__(
            self,
            num_features: int = 6,
            feature_dim: int = 64,
            num_nodes: int = 68,
            nose_idx: int = 30,
            left_eye_idx: int = 36,
            right_eye_idx: int = 45,
            eps: float = 1e-2,
            static_shape_ratio: float = 0.15,
            fps: float = 10.0,
            eye_vel_smooth: bool = False,
            eye_y_scale_mode: str = "v6",
    ):
        super().__init__()
        self.left_eye_idx = int(left_eye_idx)
        self.right_eye_idx = int(right_eye_idx)
        self.feature_dim = int(feature_dim)
        self.num_nodes = int(num_nodes)

        self.kinematic = KinematicFeatureExtractor(
            nose_idx=nose_idx,
            left_eye_idx=left_eye_idx,
            right_eye_idx=right_eye_idx,
            eps=eps,
            static_shape_ratio=static_shape_ratio,
            fps=fps,
            num_nodes=num_nodes,
            eye_vel_smooth=eye_vel_smooth,
            eye_y_scale_mode=eye_y_scale_mode,
        )

        self.in_proj = nn.Sequential(
            nn.Linear(num_features, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )
        self.refine_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

        self.node_embed = nn.Parameter(torch.randn(1, 1, num_nodes, feature_dim) * 0.02)
        self.region_embed = nn.Parameter(torch.randn(1, 1, 5, feature_dim) * 0.02)
        self.register_buffer("node_region_ids", self._build_region_ids(num_nodes))

    @staticmethod
    def _build_region_ids(num_nodes: int) -> torch.Tensor:
        """Ánh xạ mỗi đỉnh về 1 trong 5 vùng giải phẫu: 0=hàm, 1=lông mày, 2=mũi, 3=mắt, 4=miệng."""
        if num_nodes == 68:
            ids = torch.zeros(68, dtype=torch.long)
            ids[0:17] = 0
            ids[17:27] = 1
            ids[27:36] = 2
            ids[36:48] = 3
            ids[48:68] = 4
            return ids
        return (torch.arange(num_nodes, dtype=torch.long) * 5) // max(1, num_nodes)

    def detect_missing_mask(self, coords: torch.Tensor) -> torch.Tensor:
        p_left = coords[:, :, self.left_eye_idx, :]
        p_right = coords[:, :, self.right_eye_idx, :]
        raw_iod = torch.norm(p_right - p_left, p=2, dim=-1, keepdim=True).unsqueeze(-1)
        all_ones = (coords >= 0.999).all(dim=-1, keepdim=True).all(dim=-2, keepdim=True)
        all_zeros = (coords <= 0.001).all(dim=-1, keepdim=True).all(dim=-2, keepdim=True)
        return (raw_iod < 1e-2) | all_ones | all_zeros

    def forward(
            self,
            coords: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            kin_state: Optional[Dict[str, torch.Tensor]] = None,
            return_kin_state: bool = False,
            return_mask: bool = False,
    ) -> Union[torch.Tensor, Tuple[Any, ...]]:
        """
        Args:
            coords: [B, T, N, 2] (hoặc [B, 2, T, N]).
            mask: Temporal float mask [B, 1, T, 1].
        Returns:
            X: [B, D, N, T]
        """
        if coords.dim() == 4:
            if coords.size(-1) >= 2:
                coords_xy = coords[..., :2]
            elif coords.size(1) >= 2:
                coords_xy = coords[:, :2, :, :].permute(0, 2, 3, 1).contiguous()
            else:
                coords_xy = coords
        else:
            coords_xy = coords

        orig_dtype = coords.dtype
        dev = coords.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            coords_32 = coords_xy.float()
            is_missing = self.detect_missing_mask(coords_32)
            valid_mask = (~is_missing).permute(0, 3, 1, 2).float()
            temporal_mask = (mask.float() * valid_mask) if mask is not None else valid_mask

            x_in = coords_32.permute(0, 3, 1, 2).contiguous()  # [B, 2, T, N]
            feat_kin, next_kin_state = self.kinematic(
                x_in,
                mask=temporal_mask,
                kin_state=kin_state,
                return_state=True,
            )  # [B, 6, T, N]
            c_kin = feat_kin.permute(0, 2, 3, 1).contiguous()  # [B, T, N, 6]

            h0 = self.in_proj(c_kin)
            h_kin = h0 + 0.5 * self.refine_proj(h0)
            reg_emb = self.region_embed[:, :, self.node_region_ids, :]
            h = h_kin + self.node_embed + reg_emb
            h = torch.nan_to_num(h, nan=0.0)
            h = h * temporal_mask.permute(0, 2, 3, 1)
            x_graph = h.permute(0, 3, 2, 1).contiguous()  # [B, D, N, T]

        out_x = x_graph.to(orig_dtype)
        frame_valid_mask = temporal_mask[:, 0, :, 0] > 0.5
        if return_kin_state and return_mask:
            return out_x, next_kin_state, frame_valid_mask
        if return_kin_state:
            return out_x, next_kin_state
        if return_mask:
            return out_x, frame_valid_mask
        return out_x


class SelfAdaptiveAdjacency(nn.Module):
    """
    Ma trận kề kết hợp Cấu trúc Giải phẫu Khuôn mặt (A_prior) và Tự thích nghi (A_adp):
        A_total = A_prior + tanh(alpha) * softmax(ReLU(E1 @ E2^T / sqrt(d)))
    """

    def __init__(
            self,
            num_nodes: int = 68,
            embed_dim: int = 16,
            vertical_pairs: Optional[List[Tuple[int, int]]] = None,
            cross_region_pairs: Optional[List[Tuple[int, int]]] = None,
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.embed_dim = int(embed_dim)

        a_prior = self._build_anatomical_prior(self.num_nodes, vertical_pairs, cross_region_pairs)
        self.register_buffer("A_prior", a_prior)

        self.E1 = nn.Parameter(torch.randn(self.num_nodes, self.embed_dim) * 0.1)
        self.E2 = nn.Parameter(torch.randn(self.num_nodes, self.embed_dim) * 0.1)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def _build_anatomical_prior(
            num_nodes: int,
            vertical_pairs: Optional[List[Tuple[int, int]]],
            cross_region_pairs: Optional[List[Tuple[int, int]]],
    ) -> torch.Tensor:
        A = np.zeros((num_nodes, num_nodes), dtype=np.float32)

        for i in range(min(16, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        for i in range(17, min(21, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        for i in range(22, min(26, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        for i in range(27, min(30, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        for i in range(31, min(35, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        if num_nodes > 33:
            A[30, 33] = A[33, 30] = 1.0

        for i in range(36, min(41, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        if num_nodes > 41:
            A[41, 36] = A[36, 41] = 1.0
        for i in range(42, min(47, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        if num_nodes > 47:
            A[47, 42] = A[42, 47] = 1.0

        for i in range(48, min(59, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        if num_nodes > 59:
            A[59, 48] = A[48, 59] = 1.0
        for i in range(60, min(67, num_nodes - 1)):
            A[i, i + 1] = A[i + 1, i] = 1.0
        if num_nodes > 67:
            A[67, 60] = A[60, 67] = 1.0

        v_pairs = vertical_pairs or [
            (37, 41), (38, 40), (43, 47), (44, 46),
            (50, 58), (51, 57), (52, 56), (61, 67), (62, 66), (63, 65),
        ]
        for u, v in v_pairs:
            if u < num_nodes and v < num_nodes:
                A[u, v] = A[v, u] = 1.0

        cr_pairs = cross_region_pairs or [
            (19, 37), (24, 44), (30, 39), (30, 42), (57, 8), (51, 33),
        ]
        for u, v in cr_pairs:
            if u < num_nodes and v < num_nodes:
                A[u, v] = A[v, u] = 1.0

        A = A + np.eye(num_nodes, dtype=np.float32)
        degrees = np.sum(A, axis=1)
        d_inv_sqrt = np.power(np.maximum(degrees, 1e-8), -0.5)
        D_inv_sqrt = np.diag(d_inv_sqrt)
        A_norm = D_inv_sqrt @ A @ D_inv_sqrt
        return torch.from_numpy(A_norm).float()

    def forward(self) -> torch.Tensor:
        orig_dtype = self.E1.dtype
        scale = 1.0 / math.sqrt(self.embed_dim)
        spatial_weights = F.relu(torch.matmul(self.E1.float(), self.E2.float().transpose(0, 1)) * scale)
        a_adp = F.softmax(spatial_weights, dim=-1)
        alpha_bounded = torch.tanh(self.alpha.float())
        a_total = self.A_prior.float() + alpha_bounded * a_adp
        return a_total.to(orig_dtype)


class SpatialGCNLayer(nn.Module):
    """Tầng Tích chập Đồ thị Không gian (GCN) chạy float32 chống tràn số AMP."""

    def __init__(
            self,
            in_dim: int = 64,
            hidden_dim: int = 64,
            out_dim: int = 64,
            dropout: float = 0.2,
    ):
        super().__init__()
        self.W0 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.W1 = nn.Linear(hidden_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.res_proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, a_adp: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            x_perm = x.float().permute(0, 3, 2, 1).contiguous()  # [B, T, N, D]
            a_f32 = a_adp.float()
            h1 = torch.matmul(a_f32, self.W0(x_perm))
            h1 = self.dropout(F.relu(h1))
            h2 = torch.matmul(a_f32, self.W1(h1))
            z = F.gelu(self.norm(h2)) + self.res_proj(x_perm)
        return z.to(orig_dtype).permute(0, 3, 2, 1).contiguous()


class MultiScaleCausalTCN(nn.Module):
    """
    Tích chập Thời gian Nhân quả Đa tỷ lệ (Multi-Scale Gated Dilated Causal TCN):
      - Nhánh chính giãn nở `dilation` bắt xu hướng dài hạn (PERCLOS/ngáp dài).
      - Khi `dilation > 1`, bổ sung nhánh depthwise-separable nhân quả ngắn hạn `kernel=3, dilation=1`
        để bảo toàn tín hiệu nháy mắt nhanh (0.1–0.3s) ở các tầng sâu.
    """

    def __init__(
            self,
            in_channels: int = 64,
            dilation_channels: int = 64,
            kernel_size: int = 3,
            dilation: int = 1,
    ):
        super().__init__()
        self.causal_padding = (kernel_size - 1) * dilation
        self.theta_1 = nn.Conv2d(
            in_channels,
            dilation_channels,
            kernel_size=(1, kernel_size),
            dilation=(1, dilation),
            bias=True,
        )
        self.theta_2 = nn.Conv2d(
            in_channels,
            dilation_channels,
            kernel_size=(1, kernel_size),
            dilation=(1, dilation),
            bias=True,
        )
        self.use_short_branch = int(dilation) > 1
        if self.use_short_branch:
            self.short_conv = nn.Sequential(
                nn.Conv2d(in_channels, dilation_channels, kernel_size=(1, 3), bias=True),
                nn.GELU(),
            )
            self.short_scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x, (self.causal_padding, 0, 0, 0))
        out_main = torch.tanh(self.theta_1(x_pad)) * torch.sigmoid(self.theta_2(x_pad))
        if self.use_short_branch:
            x_short = F.pad(x, (2, 0, 0, 0))
            out_short = self.short_conv(x_short)
            return out_main + self.short_scale.to(out_main.dtype) * out_short
        return out_main


class DropPath(nn.Module):
    """Stochastic Depth theo chiều mẫu batch giúp giảm overfit khi tập train nhỏ."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(max(0.0, min(0.95, drop_prob)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.drop_prob <= 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand_mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * rand_mask


class STGLBlock(nn.Module):
    """Khối Không gian - Thời gian STGLBlock cải tiến với MultiScaleCausalTCN và DropPath."""

    def __init__(
            self,
            residual_channels: int = 64,
            dilation_channels: int = 64,
            skip_channels: int = 128,
            kernel_size: int = 3,
            dilation: int = 1,
            dropout: float = 0.2,
            drop_path: float = 0.0,
            use_residual_out: bool = True,
    ):
        super().__init__()
        self.use_residual_out = bool(use_residual_out)
        self.gated_tcn = MultiScaleCausalTCN(
            in_channels=residual_channels,
            dilation_channels=dilation_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.spatial_gcn = SpatialGCNLayer(
            in_dim=dilation_channels,
            hidden_dim=residual_channels,
            out_dim=residual_channels,
            dropout=dropout,
        )
        self.skip_conv = nn.Conv2d(residual_channels, skip_channels, kernel_size=(1, 1))
        self.bn = MaskedBatchNorm2d(residual_channels, momentum=0.01)
        self.res_scale = nn.Parameter(torch.ones(1))
        self.drop_path = DropPath(drop_path)
        if not self.use_residual_out:
            self.bn.bn.weight.requires_grad_(False)
            self.bn.bn.bias.requires_grad_(False)
            self.res_scale.requires_grad_(False)

    def _core_tcn_gcn(
            self,
            x: torch.Tensor,
            a_adp: torch.Tensor,
            t_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h_tcn = self.gated_tcn(x)
        if t_mask is not None:
            h_tcn = h_tcn * t_mask.to(dtype=h_tcn.dtype)
        h_gcn = self.spatial_gcn(h_tcn, a_adp)
        if t_mask is not None:
            h_gcn = h_gcn * t_mask.to(dtype=h_gcn.dtype)
        return h_gcn

    def forward(
            self,
            x: torch.Tensor,
            a_adp: torch.Tensor,
            t_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = x
        if self.training and torch.is_grad_enabled() and x.requires_grad:
            if t_mask is not None:
                h_gcn = grad_checkpoint(self._core_tcn_gcn, x, a_adp, t_mask, use_reentrant=False)
            else:
                h_gcn = grad_checkpoint(lambda _x, _a: self._core_tcn_gcn(_x, _a, None), x, a_adp, use_reentrant=False)
        else:
            h_gcn = self._core_tcn_gcn(x, a_adp, t_mask)
        skip = self.skip_conv(h_gcn)
        if self.use_residual_out:
            x_res = self.bn(self.drop_path(self.res_scale * h_gcn) + residual, mask=t_mask)
        else:
            x_res = residual
        if t_mask is not None:
            skip = skip * t_mask.to(dtype=skip.dtype)
        return x_res, skip


class CrossWindowFeatureAccumulator(nn.Module):
    """
    Khối Tích lũy Đặc trưng Kép qua các Cửa sổ Trượt:
      1. Overlap Frame Gated Fusion: Dung hợp đặc trưng khung hình ở vùng chồng lấp.
      2. Cross-Window Gated GRU Memory: Cập nhật trạng thái tích lũy cấp cửa sổ có bảo vệ active_mask.
      3. Causal Window Attention: Tổng hợp chuỗi trạng thái thành biểu diễn toàn mẫu và trả kèm trọng số cửa sổ.
    """

    def __init__(self, feature_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.feature_dim = int(feature_dim)

        self.overlap_norm_cur = nn.LayerNorm(feature_dim)
        self.overlap_norm_prev = nn.LayerNorm(feature_dim)
        self.overlap_gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid(),
        )

        self.input_norm = nn.LayerNorm(feature_dim)
        self.state_norm = nn.LayerNorm(feature_dim)
        self.gru_cell = nn.GRUCell(feature_dim, feature_dim)
        self.mem_gate = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(feature_dim)

        self.window_attn_gate = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def fuse_overlap_frames(
            self,
            cur_frame_feat: torch.Tensor,
            prev_tail_feat: Optional[torch.Tensor],
            cur_lengths: Optional[torch.Tensor] = None,
            prev_tail_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if prev_tail_feat is None or prev_tail_feat.size(1) == 0 or cur_frame_feat.size(1) == 0:
            return cur_frame_feat

        L_ov = min(cur_frame_feat.size(1), prev_tail_feat.size(1))
        cur_ov = cur_frame_feat[:, :L_ov, :]
        prev_ov = prev_tail_feat[:, :L_ov, :]

        orig_dtype = cur_frame_feat.dtype
        dev = cur_frame_feat.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

        with torch.amp.autocast(dev_type, enabled=False):
            cur_ov_32 = cur_ov.float()
            prev_ov_32 = prev_ov.float()
            gate_in = torch.cat([self.overlap_norm_cur(cur_ov_32), self.overlap_norm_prev(prev_ov_32)], dim=-1)
            gate = self.overlap_gate(gate_in)
            fused_ov = gate * cur_ov_32 + (1.0 - gate) * prev_ov_32

            valid_ov = None
            if cur_lengths is not None:
                valid_ov = (
                    torch.arange(L_ov, device=dev).unsqueeze(0) < cur_lengths.to(dev).unsqueeze(1)
                ).unsqueeze(-1).float()
            if prev_tail_lengths is not None:
                valid_prev = (
                    torch.arange(L_ov, device=dev).unsqueeze(0) < prev_tail_lengths.to(dev).unsqueeze(1)
                ).unsqueeze(-1).float()
                valid_ov = valid_prev if valid_ov is None else (valid_ov * valid_prev)
            if valid_ov is not None:
                fused_ov = fused_ov * valid_ov + cur_ov_32 * (1.0 - valid_ov)

        fused_ov = fused_ov.to(orig_dtype)
        if L_ov < cur_frame_feat.size(1):
            return torch.cat([fused_ov, cur_frame_feat[:, L_ov:, :]], dim=1)
        return fused_ov

    def update_window_memory(
            self,
            window_feat: torch.Tensor,
            prev_memory: Optional[torch.Tensor] = None,
            active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_dtype = window_feat.dtype
        dev = window_feat.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

        with torch.amp.autocast(dev_type, enabled=False):
            w_32 = window_feat.float()
            p_32 = prev_memory.float() if prev_memory is not None else torch.zeros_like(w_32)
            z = self.input_norm(w_32)
            h_prev = self.state_norm(p_32) if prev_memory is not None else p_32
            h_gru = self.gru_cell(z, h_prev)
            alpha = self.mem_gate(torch.cat([z, h_prev, h_gru], dim=-1))
            h_new = self.out_norm(alpha * h_gru + (1.0 - alpha) * w_32)
            if prev_memory is not None and active_mask is not None:
                mask_col = active_mask.view(-1, 1).bool().to(dev)
                h_new = torch.where(mask_col, h_new, p_32)

        return h_new.to(orig_dtype)

    def aggregate_window_states(
            self,
            window_states: torch.Tensor,
            window_valid_mask: Optional[torch.Tensor] = None,
            return_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, W_num, _ = window_states.shape
        dev = window_states.device
        if W_num == 1:
            if return_weights:
                w_one = (
                    window_valid_mask.float().to(dev)
                    if window_valid_mask is not None
                    else window_states.new_ones((B, 1), dtype=torch.float32)
                )
                return window_states[:, 0, :], w_one
            return window_states[:, 0, :]

        orig_dtype = window_states.dtype
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

        with torch.amp.autocast(dev_type, enabled=False):
            ws_32 = window_states.float()
            if window_valid_mask is not None:
                valid_bool = window_valid_mask.bool().to(dev)
                last_idx = valid_bool.long().sum(dim=1).clamp(min=1) - 1
                batch_idx = torch.arange(B, device=dev)
                last_state = ws_32[batch_idx, last_idx, :]
            else:
                valid_bool = torch.ones((B, W_num), dtype=torch.bool, device=dev)
                last_idx = torch.full((B,), W_num - 1, dtype=torch.long, device=dev)
                last_state = ws_32[:, -1, :]

            valid_w_counts = valid_bool.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            w_idx = torch.arange(W_num, device=dev, dtype=ws_32.dtype).unsqueeze(0)
            recency_bias = torch.where(
                valid_w_counts > 1.0,
                -0.2 + 0.4 * (w_idx / (valid_w_counts - 1.0).clamp(min=1.0)),
                torch.zeros((B, W_num), device=dev, dtype=ws_32.dtype),
            )
            scores = self.window_attn_gate(ws_32).squeeze(-1) + recency_bias
            scores = scores.masked_fill(~valid_bool, -1e9)
            attn_w = F.softmax(scores, dim=1) * valid_bool.float()
            attn_w = attn_w / attn_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            attn_state = (ws_32 * attn_w.unsqueeze(-1)).sum(dim=1)

            final_state = 0.45 * last_state + 0.55 * attn_state
            if return_weights:
                last_onehot = torch.zeros((B, W_num), device=dev, dtype=ws_32.dtype)
                last_onehot.scatter_(1, last_idx.unsqueeze(1), 1.0)
                win_comb_w = (0.45 * last_onehot + 0.55 * attn_w) * valid_bool.float()
                win_comb_w = win_comb_w / win_comb_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
                return final_state.to(orig_dtype), win_comb_w

        return final_state.to(orig_dtype)


class DirectKSSHead(nn.Module):
    """
    Đầu hồi quy trực tiếp điểm KSS [kss_min, kss_max] (bỏ hoàn toàn 9-class logits & frame_kss):
      1. Nhánh Cửa sổ (window_kss): dự đoán từ đặc trưng ghép [local_feat z_w, memory_feat h_w].
      2. Nhánh Tổng thể (clip_kss): kết hợp nhánh hồi quy toàn cục trên final_feat với
         trung bình có trọng số của chuỗi window_kss (theo window_weights).
      3. Dùng Margin-Stretched Tanh + Straight-Through Clamp để giữ gradient khỏe ở hai cực 1.0 & 9.0.
    """

    def __init__(
            self,
            in_channels: int = 256,
            kss_min: float = 1.0,
            kss_max: float = 9.0,
            dropout: float = 0.3,
            stretch_margin: float = 0.50,
            scale_tau: float = 1.50,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.kss_min = float(kss_min)
        self.kss_max = float(kss_max)
        self.stretch_margin = float(max(0.0, stretch_margin))
        self.scale_tau = float(max(1e-2, scale_tau))

        self.win_in_norm = nn.LayerNorm(self.in_channels * 2)
        self.win_mlp = nn.Sequential(
            nn.Linear(self.in_channels * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

        self.clip_in_norm = nn.LayerNorm(self.in_channels)
        self.clip_mlp = nn.Sequential(
            nn.Linear(self.in_channels, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.overall_mix_logit = nn.Parameter(torch.tensor(0.4))

    def _bounded_kss(self, raw_delta: torch.Tensor) -> torch.Tensor:
        """Ánh xạ mở [kss_min - margin, kss_max + margin] kèm Straight-Through Clamp về [kss_min, kss_max]."""
        center = 0.5 * (self.kss_max + self.kss_min)
        half_span = 0.5 * (self.kss_max - self.kss_min)
        stretched = center + (half_span + self.stretch_margin) * torch.tanh(raw_delta.float() / self.scale_tau)
        clamped = torch.clamp(stretched, min=self.kss_min, max=self.kss_max)
        return stretched + (clamped - stretched).detach()

    def forward_window(self, local_feat: torch.Tensor, memory_feat: torch.Tensor) -> torch.Tensor:
        """Dự đoán KSS trực tiếp cho 1 cửa sổ từ [local_feat z_w, memory_feat h_w] -> [B]."""
        dev = local_feat.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            joint = self.win_in_norm(torch.cat([local_feat.float(), memory_feat.float()], dim=-1))
            raw = self.win_mlp(joint).squeeze(-1)
            kss = self._bounded_kss(raw)
        return kss

    def forward_overall(
            self,
            final_feat: torch.Tensor,
            window_kss: torch.Tensor,
            window_weights: torch.Tensor,
            window_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Dự đoán KSS tổng thể [B] từ final_feat kết hợp window_kss có trọng số."""
        dev = final_feat.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            w = window_weights.float()
            if window_valid_mask is not None:
                w = w * window_valid_mask.float().to(dev)
            w_norm = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            win_agg_kss = (window_kss.float() * w_norm).sum(dim=1)

            global_raw = self.clip_mlp(self.clip_in_norm(final_feat.float())).squeeze(-1)
            global_kss = self._bounded_kss(global_raw)

            alpha = torch.sigmoid(self.overall_mix_logit.float())
            clip_kss = alpha * global_kss + (1.0 - alpha) * win_agg_kss
            clip_kss = torch.clamp(clip_kss, min=self.kss_min, max=self.kss_max)
        return clip_kss


class GradientReversalFn(torch.autograd.Function):
    """Lớp đảo ngược gradient (GRL) cho Domain-Adversarial Training."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Module bọc GradientReversalFn."""

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = float(alpha)

    def forward(self, x: torch.Tensor, alpha: Optional[float] = None) -> torch.Tensor:
        eff_alpha = self.alpha if alpha is None else float(alpha)
        return GradientReversalFn.apply(x, eff_alpha)


class ScalarRegimeConditionedDANN(nn.Module):
    """
    Bộ phân biệt miền có điều kiện từ điểm KSS vô hướng (không dùng 9-class logits):
      - Quy đổi trực tiếp scalar `kss` (detached) sang phân phối 3 vùng [Alert, Mid, Drowsy].
    """

    def __init__(
            self,
            in_dim: int = 256,
            hidden_dim: int = 64,
            num_domains: int = 2,
            dropout: float = 0.2,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_domains = int(num_domains)
        self.grl = GradientReversalLayer(alpha=0.0)
        self.net = nn.Sequential(
            nn.LayerNorm(self.in_dim + 3),
            nn.Linear(self.in_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_domains),
        )

    @staticmethod
    def kss_to_regime_probs(kss: torch.Tensor, temp: float = 0.35) -> torch.Tensor:
        """Quy đổi điểm KSS liên tục sang xác suất mềm 3 vùng: Alert (<4.5), Mid (4.5..6.5), Drowsy (>6.5)."""
        k = kss.detach().float().unsqueeze(-1)
        t = float(max(1e-2, temp))
        p_alert = torch.sigmoid((4.5 - k) / t)
        p_drowsy = torch.sigmoid((k - 6.5) / t)
        p_mid = (1.0 - p_alert - p_drowsy).clamp(min=0.0)
        probs = torch.cat([p_alert, p_mid, p_drowsy], dim=-1)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    def forward(
            self,
            feat: torch.Tensor,
            kss: torch.Tensor,
            alpha: Optional[float] = None,
    ) -> torch.Tensor:
        dev = feat.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            feat_rev = self.grl(feat.float(), alpha=alpha)
            regime_probs = self.kss_to_regime_probs(kss).to(dev)
            cond_in = torch.cat([feat_rev, regime_probs], dim=-1)
            domain_logits = self.net(cond_in)
        return domain_logits


class LiteFatV1Direct(nn.Module):
    """
    Mô hình LiteFatV1Direct (Landmark-Only, Direct KSS Regression):
      - Loại bỏ hoàn toàn nhánh thị giác MobileNetV3, FiLM và toàn bộ đầu ra 9-class logits / frame_kss.
      - Dự đoán trực tiếp điểm KSS tổng thể `clip_kss [B]` và từng cửa sổ trượt `window_kss [B, W]`.
      - Đảm bảo bất biến tuyệt đối với batch padding và độ dài chuỗi qua cửa sổ trượt nhân quả.
    """

    def __init__(
            self,
            num_nodes: int = 68,
            feature_dim: int = 64,
            node_embed_dim: int = 16,
            residual_channels: int = 64,
            dilation_channels: int = 64,
            skip_channels: int = 128,
            end_channels: int = 256,
            kss_min: float = 1.0,
            kss_max: float = 9.0,
            fps: int = 10,
            window_sec: float = 60.0,
            stride_sec: float = 45.0,
            num_blocks: int = 3,
            layers_per_block: int = 4,
            kernel_size: int = 3,
            dropout: float = 0.35,
            drop_path_rate: float = 0.10,
            kss_stretch_margin: float = 0.50,
            kss_scale_tau: float = 1.50,
            vertical_pairs: Optional[List[Tuple[int, int]]] = None,
            cross_region_pairs: Optional[List[Tuple[int, int]]] = None,
            static_shape_ratio: float = 0.15,
            use_dann: bool = False,
            num_domains: int = 2,
            eye_vel_smooth: bool = False,
            eye_y_scale_mode: str = "v6",
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.feature_dim = int(feature_dim)
        self.end_channels = int(end_channels)
        self.kss_min = float(kss_min)
        self.kss_max = float(kss_max)
        self.fps = int(max(1, fps))
        self.window_sec = float(window_sec)
        self.stride_sec = float(stride_sec)
        self.window_size = max(1, int(round(self.window_sec * self.fps)))
        self.stride_size = max(1, int(round(self.stride_sec * self.fps)))
        self.overlap_size = max(0, self.window_size - self.stride_size)
        self.num_blocks = int(num_blocks)
        self.layers_per_block = int(layers_per_block)
        self.kernel_size = int(kernel_size)
        self.static_shape_ratio = float(static_shape_ratio)
        self.use_dann = bool(use_dann)
        self.num_domains = int(max(2, num_domains))
        self.dann_alpha = 0.0

        # 1. Nhúng đồ thị động học thuần Landmark (không MobileNet/FiLM)
        self.embedding = LandmarkGraphEmbedding(
            num_features=6,
            feature_dim=self.feature_dim,
            num_nodes=self.num_nodes,
            static_shape_ratio=self.static_shape_ratio,
            fps=float(self.fps),
            eye_vel_smooth=eye_vel_smooth,
            eye_y_scale_mode=eye_y_scale_mode,
        )

        # 2. Ma trận kề giải phẫu + tự thích nghi
        self.adaptive_adj = SelfAdaptiveAdjacency(
            num_nodes=self.num_nodes,
            embed_dim=node_embed_dim,
            vertical_pairs=vertical_pairs,
            cross_region_pairs=cross_region_pairs,
        )

        # 3. Tầng chiếu đầu vào & chuỗi STGLBlocks
        self.start_conv = nn.Conv2d(self.feature_dim, residual_channels, kernel_size=(1, 1))
        self.stgl_blocks = nn.ModuleList()
        total_stgl_layers = self.num_blocks * self.layers_per_block
        dp_rates = torch.linspace(0.0, float(max(0.0, drop_path_rate)), steps=max(1, total_stgl_layers)).tolist()
        layer_global_idx = 0
        for _ in range(self.num_blocks):
            dilation = 1
            for _ in range(self.layers_per_block):
                self.stgl_blocks.append(
                    STGLBlock(
                        residual_channels=residual_channels,
                        dilation_channels=dilation_channels,
                        skip_channels=skip_channels,
                        kernel_size=self.kernel_size,
                        dilation=dilation,
                        dropout=dropout,
                        drop_path=dp_rates[layer_global_idx],
                        use_residual_out=(layer_global_idx < total_stgl_layers - 1),
                    )
                )
                dilation *= 2
                layer_global_idx += 1

        self.end_conv_1 = nn.Conv2d(skip_channels, self.end_channels, kernel_size=(1, 1))

        # 4. Attentive Spatial Node Pooling (68 đỉnh -> 1 vector khung hình)
        self.node_gate = nn.Sequential(
            nn.Conv2d(self.end_channels, 64, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=(1, 1)),
        )
        node_prior = torch.zeros(1, 1, self.num_nodes, 1)
        if self.num_nodes >= 68:
            node_prior[:, :, 36:48, :] = 1.50
            node_prior[:, :, 48:68, :] = 0.75
        self.register_buffer("node_prior_bias", node_prior)

        # 5. Attentive Temporal Pooling (không phụ thuộc logits)
        self.temp_norm = nn.LayerNorm(self.end_channels)
        self.temporal_gate = nn.Sequential(
            nn.Linear(self.end_channels, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.temp_scale = nn.Parameter(torch.tensor(2.0))

        # 6. Tích lũy đặc trưng kép qua các cửa sổ trượt
        self.accumulator = CrossWindowFeatureAccumulator(
            feature_dim=self.end_channels,
            dropout=dropout,
        )

        # 7. Đầu hồi quy KSS trực tiếp cho từng cửa sổ và tổng thể
        self.kss_head = DirectKSSHead(
            in_channels=self.end_channels,
            kss_min=self.kss_min,
            kss_max=self.kss_max,
            dropout=dropout,
            stretch_margin=kss_stretch_margin,
            scale_tau=kss_scale_tau,
        )

        # 8. Nhánh DANN điều kiện theo KSS vô hướng (chỉ chạy khi training và use_dann=True)
        self.domain_discriminator = ScalarRegimeConditionedDANN(
            in_dim=self.end_channels,
            hidden_dim=64,
            num_domains=self.num_domains,
            dropout=min(0.3, dropout),
        )
        self.set_dann_enabled(self.use_dann)

    @classmethod
    def from_config(cls, cfg: Any) -> LiteFatV1Direct:
        """Khởi tạo trực tiếp LiteFatV1Direct từ TrainConfig trong config.py."""
        return cls(
            num_nodes=int(getattr(cfg, "num_nodes", 68)),
            feature_dim=int(getattr(cfg, "feature_dim", 64)),
            node_embed_dim=int(getattr(cfg, "node_embed_dim", 16)),
            residual_channels=int(getattr(cfg, "residual_channels", 64)),
            dilation_channels=int(getattr(cfg, "dilation_channels", 64)),
            skip_channels=int(getattr(cfg, "skip_channels", 128)),
            end_channels=int(getattr(cfg, "end_channels", 256)),
            kss_min=float(getattr(cfg, "kss_min", 1.0)),
            kss_max=float(getattr(cfg, "kss_max", 9.0)),
            fps=int(getattr(cfg, "fps", 10)),
            window_sec=float(getattr(cfg, "window_sec", 60.0)),
            stride_sec=float(getattr(cfg, "stride_sec", 45.0)),
            num_blocks=int(getattr(cfg, "num_blocks", 3)),
            layers_per_block=int(getattr(cfg, "layers_per_block", 4)),
            kernel_size=int(getattr(cfg, "kernel_size", 3)),
            dropout=float(getattr(cfg, "dropout", 0.35)),
            drop_path_rate=float(getattr(cfg, "drop_path_rate", 0.10)),
            kss_stretch_margin=float(getattr(cfg, "kss_stretch_margin", 0.50)),
            kss_scale_tau=float(getattr(cfg, "kss_scale_tau", 1.50)),
            vertical_pairs=getattr(cfg, "vertical_pairs", None),
            cross_region_pairs=getattr(cfg, "cross_region_pairs", None),
            static_shape_ratio=float(getattr(cfg, "static_shape_ratio", 0.15)),
            use_dann=bool(getattr(cfg, "use_dann", False)),
            eye_vel_smooth=bool(getattr(cfg, "eye_vel_smooth", False)),
            eye_y_scale_mode=str(getattr(cfg, "eye_y_scale_mode", "v6")),
        )

    @staticmethod
    def _build_sliding_window_ranges(
            total_frames: int,
            window_size: int,
            stride_size: int,
            min_tail_frames: int = 50,
    ) -> List[Tuple[int, int]]:
        """Tạo danh sách khoảng (start, end) cho các cửa sổ trượt kích thước tối đa window_size."""
        if total_frames <= window_size:
            return [(0, total_frames)]

        starts = list(range(0, max(1, total_frames - window_size + 1), stride_size))
        if not starts:
            starts = [0]

        rem = total_frames - (starts[-1] + window_size)
        if rem > 0:
            last_start = total_frames - window_size
            if rem >= int(max(1, min_tail_frames)):
                if last_start > starts[-1]:
                    starts.append(last_start)
            else:
                if len(starts) == 1 or last_start > starts[-2]:
                    starts[-1] = last_start

        return [(s, s + window_size) for s in starts]

    @staticmethod
    def _normalize_landmarks_shape(landmarks: torch.Tensor) -> torch.Tensor:
        """Chuẩn hóa tensor landmarks về dạng [B, T, N, C]."""
        if landmarks.dim() == 4:
            if landmarks.size(-1) in (2, 3):
                return landmarks
            if landmarks.size(1) in (2, 3):
                return landmarks.permute(0, 2, 3, 1).contiguous()
        return landmarks

    def _extract_window_frame_features(
            self,
            x: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Chạy đồ thị STGL và Attentive Spatial Node Pooling cho 1 cửa sổ -> frame_feat [B, T, end_channels]."""
        a_adp = self.adaptive_adj()
        h = self.start_conv(x)

        B, _, _, T = x.shape
        t_mask = None
        if frame_mask is not None:
            t_mask = frame_mask.to(device=x.device).float().view(B, 1, 1, T)
            if lengths is not None:
                t_idx = torch.arange(T, device=x.device).unsqueeze(0)
                len_mask = (t_idx < lengths.to(x.device).unsqueeze(1)).float().view(B, 1, 1, T)
                t_mask = t_mask * len_mask
        elif lengths is not None:
            t_idx = torch.arange(T, device=x.device).unsqueeze(0)
            t_mask = (t_idx < lengths.to(x.device).unsqueeze(1)).float().view(B, 1, 1, T)

        skip_sum = None
        for block in self.stgl_blocks:
            h, skip = block(h, a_adp, t_mask=t_mask)
            skip_sum = skip if skip_sum is None else (skip_sum + skip)

        out = F.relu(skip_sum)
        h_end = F.relu(self.end_conv_1(out))  # [B, end_channels, N, T]

        node_attn = self.node_gate(h_end) + self.node_prior_bias
        gate = F.softmax(node_attn, dim=2)
        pooled_node_feat = (h_end * gate).sum(dim=2)  # [B, end_channels, T]
        return pooled_node_feat.permute(0, 2, 1).contiguous()  # [B, T, end_channels]

    def _pool_window_temporal_features(
            self,
            frame_feat: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            frame_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gom tụ đặc trưng thời gian đa nhánh (0.50*Attn + 0.30*TopK + 0.20*Mean) cho 1 cửa sổ."""
        B, T, _ = frame_feat.shape
        dev = frame_feat.device
        dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

        with torch.amp.autocast(dev_type, enabled=False):
            ff_32 = frame_feat.float()
            feat_norm = self.temp_norm(ff_32)
            temp_scores = self.temporal_gate(feat_norm) * self.temp_scale.float()  # [B, T, 1]

            if lengths is not None or frame_mask is not None:
                if lengths is not None:
                    len_bool = (
                        torch.arange(T, device=dev).unsqueeze(0) < lengths.to(dev).unsqueeze(1)
                    ).unsqueeze(-1)
                else:
                    len_bool = torch.ones((B, T, 1), dtype=torch.bool, device=dev)

                if frame_mask is not None:
                    fm_bool = frame_mask.to(dev).bool().view(B, T, 1)
                    raw_valid_bool = len_bool & fm_bool
                    has_any_valid = raw_valid_bool.any(dim=1, keepdim=True)
                    valid_bool = torch.where(has_any_valid, raw_valid_bool, len_bool)
                else:
                    valid_bool = len_bool

                valid_mask = valid_bool.float()
                denom = valid_mask.sum(dim=1).clamp(min=1.0)

                masked_scores = temp_scores.masked_fill(~valid_bool, -1e9)
                temp_weights = F.softmax(masked_scores, dim=1) * valid_mask
                temp_weights = temp_weights / temp_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)

                feat_mean = (ff_32 * valid_mask).sum(dim=1) / denom
                feat_attn = (ff_32 * temp_weights).sum(dim=1)

                scores_2d = masked_scores.squeeze(-1)
                valid_counts = valid_bool.squeeze(-1).long().sum(dim=1)
                k_per = (valid_counts.float() * 0.25).round().clamp(min=1.0).long()
                ranks = scores_2d.argsort(dim=1, descending=True).argsort(dim=1)
                topk_mask = (ranks < k_per.unsqueeze(1)) & valid_bool.squeeze(-1)
                feat_topk = (
                    (ff_32 * topk_mask.unsqueeze(-1).float()).sum(dim=1)
                    / topk_mask.sum(dim=1, keepdim=True).clamp(min=1.0).float()
                )

                pooled_window_feat = 0.50 * feat_attn + 0.30 * feat_topk + 0.20 * feat_mean
                active_col = (
                    (lengths > 0) if lengths is not None else valid_bool.squeeze(-1).any(dim=1)
                ).to(dev).view(B, 1).float()
                pooled_window_feat = pooled_window_feat * active_col
            else:
                temp_weights = F.softmax(temp_scores, dim=1)
                feat_mean = ff_32.mean(dim=1)
                feat_attn = (ff_32 * temp_weights).sum(dim=1)

                k_val = max(1, int(round(T * 0.25)))
                topk_idx = torch.topk(temp_scores.squeeze(-1), k=k_val, dim=1).indices
                batch_indices = torch.arange(B, device=dev).unsqueeze(1).expand(-1, k_val)
                feat_topk = ff_32[batch_indices, topk_idx, :].mean(dim=1)

                pooled_window_feat = 0.50 * feat_attn + 0.30 * feat_topk + 0.20 * feat_mean

        return pooled_window_feat.to(frame_feat.dtype), temp_weights.to(frame_feat.dtype)

    def _extract_overlap_tail(
            self,
            frame_feat: torch.Tensor,
            lengths: Optional[torch.Tensor],
            stride_size: Union[int, torch.Tensor],
            overlap_size: Union[int, torch.Tensor],
            prev_tail: Optional[torch.Tensor] = None,
            prev_tail_len: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Trích xuất vùng đặc trưng khung hình chồng lấp cho cửa sổ kế tiếp."""
        B, T_w, D = frame_feat.shape
        dev = frame_feat.device

        if isinstance(stride_size, torch.Tensor) or isinstance(overlap_size, torch.Tensor):
            st_vec = (
                stride_size.to(dev).long()
                if isinstance(stride_size, torch.Tensor)
                else torch.full((B,), int(stride_size), dtype=torch.long, device=dev)
            )
            ov_vec = (
                overlap_size.to(dev).long()
                if isinstance(overlap_size, torch.Tensor)
                else torch.full((B,), int(overlap_size), dtype=torch.long, device=dev)
            )
            max_ov = int(ov_vec.max().item()) if ov_vec.numel() > 0 else 0
            if max_ov <= 0:
                return None, None

            overlap_tail = frame_feat.new_zeros((B, max_ov, D))
            tail_lens = torch.zeros((B,), dtype=torch.long, device=dev)
            for b in range(B):
                st_b = int(st_vec[b].item())
                ov_b = int(ov_vec[b].item())
                len_b = int(lengths[b].item()) if lengths is not None else T_w
                if len_b > 0 and ov_b > 0 and T_w > st_b:
                    end_b = min(T_w, len_b, st_b + ov_b)
                    if end_b > st_b:
                        n_cp = end_b - st_b
                        overlap_tail[b, :n_cp, :] = frame_feat[b, st_b:end_b, :]
                        tail_lens[b] = n_cp
                elif len_b <= 0 and prev_tail is not None:
                    copy_len = min(max_ov, prev_tail.size(1))
                    overlap_tail[b, :copy_len, :] = prev_tail[b, :copy_len, :].to(overlap_tail.dtype)
                    if prev_tail_len is not None:
                        tail_lens[b] = min(copy_len, int(prev_tail_len[b].item()))
                    else:
                        tail_lens[b] = copy_len
            return overlap_tail, tail_lens

        ov_int = int(overlap_size)
        st_int = int(stride_size)
        if ov_int <= 0:
            return None, None

        if T_w > st_int:
            raw_tail = frame_feat[:, st_int:min(T_w, st_int + ov_int), :]
            cur_len = raw_tail.size(1)
            overlap_tail = F.pad(raw_tail, (0, 0, 0, ov_int - cur_len)) if cur_len < ov_int else raw_tail
            if lengths is not None:
                valid_tail_len = (lengths.to(dev) - st_int).clamp(min=0, max=ov_int)
                tail_mask = (
                    torch.arange(ov_int, device=dev).unsqueeze(0) < valid_tail_len.unsqueeze(1)
                ).unsqueeze(-1).type_as(overlap_tail)
                overlap_tail = overlap_tail * tail_mask
                tail_lens = valid_tail_len
            else:
                tail_lens = torch.full((B,), min(cur_len, ov_int), dtype=torch.long, device=dev)
        else:
            overlap_tail = frame_feat.new_zeros((B, ov_int, D))
            tail_lens = torch.zeros((B,), dtype=torch.long, device=dev)

        if prev_tail is not None and lengths is not None and prev_tail.size(1) == ov_int:
            active_col = (lengths.to(dev) > 0).view(B, 1, 1)
            overlap_tail = torch.where(active_col, overlap_tail, prev_tail.to(overlap_tail.dtype))
            if prev_tail_len is not None:
                tail_lens = torch.where(lengths.to(dev) > 0, tail_lens, prev_tail_len.to(dev))

        return overlap_tail, tail_lens

    def forward_single_window(
            self,
            x_graph: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            prev_state: Optional[Dict[str, Any]] = None,
            overlap_size: Optional[Union[int, torch.Tensor]] = None,
            stride_size: Optional[Union[int, torch.Tensor]] = None,
            kin_state: Optional[Dict[str, torch.Tensor]] = None,
            frame_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Xử lý 1 cửa sổ từ X_graph [B, D, N, T_w] -> trả về win_kss [B], memory_feat [B, D], state."""
        eff_stride = self.stride_size if stride_size is None else (
            stride_size.clamp(min=1) if isinstance(stride_size, torch.Tensor) else int(max(1, stride_size))
        )
        eff_overlap = self.overlap_size if overlap_size is None else (
            overlap_size.clamp(min=0) if isinstance(overlap_size, torch.Tensor) else int(max(0, overlap_size))
        )

        frame_feat = self._extract_window_frame_features(x_graph, lengths=lengths, frame_mask=frame_mask)

        prev_tail = prev_state.get("overlap_tail_feat") if prev_state is not None else None
        prev_tail_len = prev_state.get("overlap_tail_len") if prev_state is not None else None
        if prev_tail is not None:
            frame_feat = self.accumulator.fuse_overlap_frames(
                frame_feat,
                prev_tail,
                cur_lengths=lengths,
                prev_tail_lengths=prev_tail_len,
            )

        pooled_window_feat, _ = self._pool_window_temporal_features(
            frame_feat,
            lengths=lengths,
            frame_mask=frame_mask,
        )

        prev_mem = prev_state.get("memory_feat") if prev_state is not None else None
        active_mask = (lengths > 0) if lengths is not None else None
        memory_feat = self.accumulator.update_window_memory(
            pooled_window_feat,
            prev_memory=prev_mem,
            active_mask=active_mask,
        )

        win_kss = self.kss_head.forward_window(pooled_window_feat, memory_feat)
        if prev_state is not None and "last_win_kss" in prev_state and active_mask is not None:
            prev_wk = prev_state["last_win_kss"].to(win_kss.device, dtype=win_kss.dtype)
            win_kss = torch.where(active_mask.to(win_kss.device), win_kss, prev_wk)

        win_domain_logits = None
        if self.use_dann and self.training:
            win_domain_logits = self.domain_discriminator(
                memory_feat,
                win_kss,
                alpha=self.dann_alpha,
            )

        overlap_tail_feat, overlap_tail_len = self._extract_overlap_tail(
            frame_feat=frame_feat,
            lengths=lengths,
            stride_size=eff_stride,
            overlap_size=eff_overlap,
            prev_tail=prev_tail,
            prev_tail_len=prev_tail_len,
        )
        new_state: Dict[str, Any] = {
            "memory_feat": memory_feat,
            "overlap_tail_feat": overlap_tail_feat,
            "overlap_tail_len": overlap_tail_len,
            "window_feat": pooled_window_feat,
            "last_win_kss": win_kss.detach(),
        }
        if kin_state is not None:
            new_state["kin_state"] = kin_state
        elif prev_state is not None and "kin_state" in prev_state:
            new_state["kin_state"] = prev_state["kin_state"]

        return {
            "win_kss": win_kss,
            "memory_feat": memory_feat,
            "domain_logits": win_domain_logits,
            "state": new_state,
        }

    def forward_sliding_windows(
            self,
            landmarks: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
            window_size: Optional[int] = None,
            stride_size: Optional[int] = None,
            prev_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Chạy cơ chế cửa sổ trượt độc lập theo độ dài thực từng mẫu, trả về clip_kss & window_kss."""
        lm_norm = self._normalize_landmarks_shape(landmarks)
        B, T, N_lm, C_lm = lm_norm.shape
        dev = lm_norm.device

        win_size = self.window_size if window_size is None else int(max(1, window_size))
        str_size = self.stride_size if stride_size is None else int(max(1, stride_size))

        if mask is None and lengths is not None:
            mask = KinematicFeatureExtractor.build_temporal_mask(
                lm_norm.permute(0, 3, 1, 2),
                lengths=lengths,
            )

        if lengths is not None:
            sample_lens = [max(0, min(T, int(lengths[b].item()))) for b in range(B)]
            per_sample_ranges: List[List[Tuple[int, int]]] = [
                self._build_sliding_window_ranges(L_b, win_size, str_size) if L_b > 0 else []
                for L_b in sample_lens
            ]
        else:
            shared_ranges = self._build_sliding_window_ranges(T, win_size, str_size)
            per_sample_ranges = [shared_ranges for _ in range(B)]

        max_windows = max(1, max((len(r) for r in per_sample_ranges), default=1))

        state = prev_state
        kin_state = prev_state.get("kin_state") if prev_state is not None else None
        window_memories: List[torch.Tensor] = []
        window_kss_list: List[torch.Tensor] = []
        window_valid_list: List[torch.Tensor] = []
        window_domain_logits_list: List[torch.Tensor] = []

        for w_idx in range(max_windows):
            win_spans: List[Tuple[int, int, bool]] = []
            sub_len_span = 1
            for b in range(B):
                if w_idx < len(per_sample_ranges[b]):
                    s_b, e_b = per_sample_ranges[b][w_idx]
                    win_spans.append((s_b, e_b, True))
                    sub_len_span = max(sub_len_span, e_b - s_b)
                else:
                    win_spans.append((0, 0, False))

            active_mask = torch.tensor([sp[2] for sp in win_spans], dtype=torch.bool, device=dev)
            sub_len_list = [(sp[1] - sp[0]) if sp[2] else 0 for sp in win_spans]
            sub_lengths = torch.tensor(sub_len_list, dtype=torch.long, device=dev)

            uniform_slice = (
                all(sp[2] for sp in win_spans)
                and len({(sp[0], sp[1]) for sp in win_spans}) == 1
            )
            if uniform_slice:
                s0, e0, _ = win_spans[0]
                sub_landmarks = lm_norm[:, s0:e0]
                sub_mask = (
                    mask[:, :, s0:e0, :]
                    if mask is not None
                    else KinematicFeatureExtractor.build_temporal_mask(
                        sub_landmarks.permute(0, 3, 1, 2),
                        lengths=sub_lengths,
                    )
                )
            else:
                sub_landmarks = lm_norm.new_ones((B, sub_len_span, N_lm, C_lm))
                sub_mask = lm_norm.new_zeros((B, 1, sub_len_span, 1), dtype=torch.float32)
                for b, (s_b, e_b, is_act) in enumerate(win_spans):
                    if not is_act:
                        continue
                    len_b = e_b - s_b
                    sub_landmarks[b, :len_b] = lm_norm[b, s_b:e_b]
                    if mask is not None:
                        sub_mask[b, :, :len_b, :] = mask[b, :, s_b:e_b, :]
                    else:
                        sub_mask[b, :, :len_b, :] = 1.0

            prev_kin_state = kin_state
            x_sub, next_kin_state, sub_frame_mask = self.embedding(
                sub_landmarks,
                mask=sub_mask,
                kin_state=prev_kin_state,
                return_kin_state=True,
                return_mask=True,
            )
            if prev_kin_state is not None and not bool(active_mask.all().item()):
                for k_kin, v_new in list(next_kin_state.items()):
                    if k_kin in prev_kin_state and prev_kin_state[k_kin].shape == v_new.shape:
                        act_view = active_mask.view(B, *([1] * (v_new.dim() - 1)))
                        next_kin_state[k_kin] = torch.where(act_view, v_new, prev_kin_state[k_kin])
            kin_state = next_kin_state

            tail_strides: List[int] = []
            tail_overlaps: List[int] = []
            for b, (s_b, e_b, is_act) in enumerate(win_spans):
                if is_act and (w_idx + 1 < len(per_sample_ranges[b])):
                    next_s_b = per_sample_ranges[b][w_idx + 1][0]
                    tail_strides.append(max(1, next_s_b - s_b))
                    tail_overlaps.append(max(0, e_b - next_s_b))
                else:
                    tail_strides.append(str_size)
                    tail_overlaps.append(0)

            stride_arg: Union[int, torch.Tensor] = (
                tail_strides[0]
                if len(set(tail_strides)) == 1
                else torch.tensor(tail_strides, dtype=torch.long, device=dev)
            )
            overlap_arg: Union[int, torch.Tensor] = (
                tail_overlaps[0]
                if len(set(tail_overlaps)) == 1
                else torch.tensor(tail_overlaps, dtype=torch.long, device=dev)
            )

            prev_state_cur = state
            win_out = self.forward_single_window(
                x_sub,
                lengths=sub_lengths,
                prev_state=prev_state_cur,
                overlap_size=overlap_arg,
                stride_size=stride_arg,
                kin_state=kin_state,
                frame_mask=sub_frame_mask,
            )
            state = win_out["state"]
            if prev_state_cur is not None and not bool(active_mask.all().item()):
                if "window_feat" in prev_state_cur and prev_state_cur["window_feat"] is not None:
                    state["window_feat"] = torch.where(
                        active_mask.view(B, 1),
                        state["window_feat"],
                        prev_state_cur["window_feat"],
                    )

            window_memories.append(win_out["memory_feat"])
            window_kss_list.append(win_out["win_kss"])
            window_valid_list.append(active_mask)
            if win_out.get("domain_logits") is not None:
                window_domain_logits_list.append(win_out["domain_logits"])

        window_states = torch.stack(window_memories, dim=1)  # [B, W, D]
        window_kss = torch.stack(window_kss_list, dim=1)  # [B, W]
        window_valid_mask = torch.stack(window_valid_list, dim=1)  # [B, W]

        final_feat, window_weights = self.accumulator.aggregate_window_states(
            window_states,
            window_valid_mask=window_valid_mask,
            return_weights=True,
        )
        clip_kss = self.kss_head.forward_overall(
            final_feat,
            window_kss=window_kss,
            window_weights=window_weights,
            window_valid_mask=window_valid_mask,
        )

        clip_domain_logits = None
        window_domain_logits = None
        if self.use_dann and self.training:
            clip_domain_logits = self.domain_discriminator(
                final_feat,
                clip_kss,
                alpha=self.dann_alpha,
            )
            if window_domain_logits_list:
                window_domain_logits = torch.stack(window_domain_logits_list, dim=1)

        return {
            "clip_kss": clip_kss,
            "window_kss": window_kss,
            "window_valid_mask": window_valid_mask,
            "window_weights": window_weights,
            "window_ranges": per_sample_ranges,
            "domain_logits": clip_domain_logits,
            "window_domain_logits": window_domain_logits,
            "state": state,
        }

    def forward(
            self,
            landmarks: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
            return_dict: bool = False,
            use_sliding_window: Optional[bool] = None,
            window_sec: Optional[float] = None,
            stride_sec: Optional[float] = None,
            prev_state: Optional[Dict[str, Any]] = None,
            return_state: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]], Dict[str, Any]]:
        """
        Dự đoán trực tiếp điểm buồn ngủ KSS (1.0..9.0) cho tổng thể clip và từng cửa sổ trượt.

        Returns:
          - return_dict=False: `(clip_kss [B], window_kss [B, W])` (hoặc kèm `state` nếu `return_state=True`).
          - return_dict=True : dict gồm `clip_kss`, `window_kss`, `window_valid_mask`,
                               `window_weights`, `window_ranges`, `domain_logits`, `window_domain_logits`, `state`.
        """
        if landmarks is None:
            raise ValueError("Tham số 'landmarks' [B, T, N, 2] bắt buộc phải được cung cấp!")

        lm_norm = self._normalize_landmarks_shape(landmarks)
        B, T_target = lm_norm.shape[:2]
        dev = lm_norm.device

        win_frames = self.window_size if window_sec is None else max(1, int(round(float(window_sec) * self.fps)))
        str_frames = self.stride_size if stride_sec is None else max(1, int(round(float(stride_sec) * self.fps)))
        ov_frames = max(0, win_frames - str_frames)

        run_sliding = (T_target > win_frames) if use_sliding_window is None else bool(use_sliding_window)

        if run_sliding:
            out_dict = self.forward_sliding_windows(
                landmarks=lm_norm,
                lengths=lengths,
                mask=mask,
                window_size=win_frames,
                stride_size=str_frames,
                prev_state=prev_state,
            )
        else:
            if mask is None and lengths is not None:
                mask = KinematicFeatureExtractor.build_temporal_mask(
                    lm_norm.permute(0, 3, 1, 2),
                    lengths=lengths,
                )

            in_kin_state = prev_state.get("kin_state") if prev_state is not None else None
            x_graph, next_kin_state, frame_valid_mask = self.embedding(
                lm_norm,
                mask=mask,
                kin_state=in_kin_state,
                return_kin_state=True,
                return_mask=True,
            )
            win_out = self.forward_single_window(
                x_graph,
                lengths=lengths,
                prev_state=prev_state,
                overlap_size=ov_frames,
                stride_size=str_frames,
                kin_state=next_kin_state,
                frame_mask=frame_valid_mask,
            )

            window_kss = win_out["win_kss"].unsqueeze(1)  # [B, 1]
            window_valid_mask = (
                (lengths.to(dev) > 0).unsqueeze(1)
                if lengths is not None
                else torch.ones((B, 1), dtype=torch.bool, device=dev)
            )
            window_states = win_out["memory_feat"].unsqueeze(1)  # [B, 1, D]
            final_feat, window_weights = self.accumulator.aggregate_window_states(
                window_states,
                window_valid_mask=window_valid_mask,
                return_weights=True,
            )
            clip_kss = self.kss_head.forward_overall(
                final_feat,
                window_kss=window_kss,
                window_weights=window_weights,
                window_valid_mask=window_valid_mask,
            )

            clip_domain_logits = None
            if self.use_dann and self.training:
                clip_domain_logits = self.domain_discriminator(
                    final_feat,
                    clip_kss,
                    alpha=self.dann_alpha,
                )

            per_ranges: List[List[Tuple[int, int]]] = [
                [(0, max(0, min(T_target, int(lengths[b].item()))))] if lengths is not None else [(0, T_target)]
                for b in range(B)
            ]
            out_dict = {
                "clip_kss": clip_kss,
                "window_kss": window_kss,
                "window_valid_mask": window_valid_mask,
                "window_weights": window_weights,
                "window_ranges": per_ranges,
                "domain_logits": clip_domain_logits,
                "window_domain_logits": (
                    win_out["domain_logits"].unsqueeze(1)
                    if win_out.get("domain_logits") is not None
                    else None
                ),
                "state": win_out["state"],
            }

        if return_dict:
            return out_dict

        if return_state:
            return out_dict["clip_kss"], out_dict["window_kss"], out_dict["state"]
        return out_dict["clip_kss"], out_dict["window_kss"]

    @torch.no_grad()
    def forward_window_step(
            self,
            landmarks: torch.Tensor,
            lengths: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
            prev_state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Suy luận cuốn chiếu thời gian thực cho 1 cửa sổ mới, trả về (window_kss_step [B], state)."""
        out = self.forward(
            landmarks=landmarks,
            lengths=lengths,
            mask=mask,
            return_dict=True,
            use_sliding_window=False,
            prev_state=prev_state,
        )
        return out["window_kss"][:, 0], out["state"]

    def set_dann_enabled(self, enabled: bool) -> None:
        self.use_dann = bool(enabled)
        for param in self.domain_discriminator.parameters():
            param.requires_grad = self.use_dann

    def set_dann_alpha(self, alpha: float) -> None:
        self.dann_alpha = float(max(0.0, alpha))

    def get_trainable_params_count(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        by_module = {
            "embedding": sum(p.numel() for p in self.embedding.parameters()),
            "adaptive_adj": sum(p.numel() for p in self.adaptive_adj.parameters()),
            "stgl_blocks": sum(p.numel() for p in self.stgl_blocks.parameters()),
            "accumulator": sum(p.numel() for p in self.accumulator.parameters()),
            "kss_head": sum(p.numel() for p in self.kss_head.parameters()),
            "domain_discriminator": sum(p.numel() for p in self.domain_discriminator.parameters()),
        }
        return {
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
            "mobilenet_params": 0,
            "by_module": by_module,
        }


LiteFatV1 = LiteFatV1Direct
LiteFat_1 = LiteFatV1Direct
