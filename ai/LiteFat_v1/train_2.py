# =====================================================================
# File: train_2.py
# Dự án: Driver Guardian - Module LiteFatV1Direct (Direct KSS 1-9)
# Tác vụ:
#   1. Tái sử dụng & tối ưu dataset trên RAM (CompactLandmarkDataset +
#      LandmarkDataModule): nạp/nén 1 lần từ dataset.py & cache .pt,
#      dùng lại tức thì (< 2ms) giữa train / debug / overfit / multi-seed.
#   2. DirectKSSLoss import từ loss_1.py cho đầu ra trực tiếp (clip_kss [B], window_kss [B, W]).
#   3. LiteFatTrainerV2 & LiteFatDebugger điều phối trực tiếp qua TrainConfig
#      trong config.py (không dùng giao diện CLI).
# =====================================================================
from __future__ import annotations

import csv
import datetime
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2

try:
    cv2.setNumThreads(0)
except Exception:
    pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import TrainConfig
from dataset import LiteFatDataset
from loss_1 import DirectKSSLoss
from model_1 import LiteFatV1Direct
from ultis import (
    FLIP_MAP_68,
    ModelEMA,
    atomic_save,
    binary_auc,
    compute_kss_metrics,
    configure_logging,
    load_checkpoint,
    quadratic_weighted_kappa,
    seed_everything,
)

# Kho RAM Singleton dùng chung xuyên suốt giữa mọi phiên train / debug / overfit
_RAM_LANDMARK_STORE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


# =====================================================================
# 1. TỐI ƯU TÁI SỬ DỤNG DATASET & AUGMENTATION THUẦN LANDMARK
# =====================================================================
def augment_landmarks_fast(
        landmarks: torch.Tensor,
        flip_prob: float = 0.5,
        scale_jitter: float = 0.08,
        shift_jitter: float = 0.05,
        roll_deg: float = 12.0,
        temporal_dropout: float = 0.05,
        landmark_noise_std: float = 0.0003,
) -> torch.Tensor:
    """Tăng cường dữ liệu thuần tọa độ 68 mốc (không cấp phát ảnh/hộp cắt)."""
    lms = landmarks.clone()
    valid_pts = (lms < 0.999).all(dim=-1, keepdim=True)

    if flip_prob > 0 and random.random() < flip_prob:
        lms[..., 0] = torch.where(valid_pts.squeeze(-1), 1.0 - lms[..., 0], lms[..., 0])
        flip_idx = torch.as_tensor(FLIP_MAP_68, dtype=torch.long, device=lms.device)
        lms = lms[:, flip_idx, :]

    if roll_deg > 0 and random.random() < 0.5:
        angle_deg = random.uniform(-roll_deg, roll_deg)
        theta = math.radians(angle_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        valid_coords = lms[valid_pts.squeeze(-1)]
        if valid_coords.numel() > 0:
            cx = float(valid_coords[:, 0].mean().item())
            cy = float(valid_coords[:, 1].mean().item())
            dx = lms[..., 0] - cx
            dy = lms[..., 1] - cy
            rot_x = torch.clamp(dx * cos_t - dy * sin_t + cx, 0.0, 1.0)
            rot_y = torch.clamp(dx * sin_t + dy * cos_t + cy, 0.0, 1.0)
            lms[..., 0] = torch.where(valid_pts.squeeze(-1), rot_x, lms[..., 0])
            lms[..., 1] = torch.where(valid_pts.squeeze(-1), rot_y, lms[..., 1])

    if scale_jitter > 0 or shift_jitter > 0:
        base_scale = 1.0 + random.uniform(-scale_jitter, scale_jitter)
        aspect_ratio = 1.0 + random.uniform(-0.015, 0.015)
        sx, sy = base_scale, base_scale * aspect_ratio
        shx = random.uniform(-shift_jitter, shift_jitter)
        shy = random.uniform(-shift_jitter, shift_jitter)
        valid_coords = lms[valid_pts.squeeze(-1)]
        if valid_coords.numel() > 0:
            cx = float(valid_coords[:, 0].mean().item())
            cy = float(valid_coords[:, 1].mean().item())
            nx = torch.clamp((lms[..., 0] - cx) * sx + cx + shx, 0.0, 1.0)
            ny = torch.clamp((lms[..., 1] - cy) * sy + cy + shy, 0.0, 1.0)
            lms[..., 0] = torch.where(valid_pts.squeeze(-1), nx, lms[..., 0])
            lms[..., 1] = torch.where(valid_pts.squeeze(-1), ny, lms[..., 1])

    if landmark_noise_std > 0:
        raw_noise = torch.randn_like(lms) * landmark_noise_std
        if lms.shape[0] >= 3:
            noise = 0.5 * raw_noise
            noise[1:-1] += 0.25 * (raw_noise[:-2] + raw_noise[2:])
            noise[0] += 0.25 * raw_noise[0]
            noise[-1] += 0.25 * raw_noise[-1]
        else:
            noise = raw_noise
        noise[:, 36, :] = 0.0
        noise[:, 45, :] = 0.0
        noisy_lms = torch.clamp(lms + noise, 0.0, 1.0)
        lms = torch.where(valid_pts, noisy_lms, lms)

    if temporal_dropout > 0 and random.random() < 0.3:
        t_len = lms.shape[0]
        num_drop = min(max(1, int(round(t_len * temporal_dropout))), 4)
        if t_len > num_drop:
            start_drop = random.randint(0, t_len - num_drop)
            lms[start_drop:start_drop + num_drop] = 1.0

    return lms


class CompactLandmarkDataset(Dataset):
    """Dataset gọn nhẹ giữ toàn bộ chuỗi landmarks [T, 68, 2] trong RAM, không xử lý ảnh."""

    def __init__(
            self,
            records: List[Dict[str, Any]],
            split: str,
            augment: bool = False,
            dataset_window_sec: Optional[float] = None,
            flip_prob: float = 0.5,
            scale_jitter: float = 0.08,
            shift_jitter: float = 0.05,
            roll_deg: float = 12.0,
            temporal_dropout: float = 0.05,
            landmark_noise_std: float = 0.0003,
    ):
        self.records = records
        self.split = str(split).lower()
        self.augment = bool(augment) and (self.split == "train")
        self.dataset_window_sec = dataset_window_sec
        self.flip_prob = float(flip_prob)
        self.scale_jitter = float(scale_jitter)
        self.shift_jitter = float(shift_jitter)
        self.roll_deg = float(roll_deg)
        self.temporal_dropout = float(temporal_dropout)
        self.landmark_noise_std = float(landmark_noise_std)
        self.samples: List[Dict[str, Any]] = [r["info"] for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[index]
        lms: torch.Tensor = rec["landmarks"]
        t_len = int(lms.shape[0])
        cache_dt = float(rec.get("cache_dt", 0.1))

        if self.split == "train" and self.dataset_window_sec is None and cache_dt > 0:
            min_keep = int(round(65.0 / cache_dt))
            max_offset = min(int(round(25.0 / cache_dt)), max(0, t_len - min_keep))
            if max_offset > 0:
                start_pos = random.randint(0, max_offset)
                lms = lms[start_pos:]

        if self.augment:
            lms = augment_landmarks_fast(
                lms,
                flip_prob=self.flip_prob,
                scale_jitter=self.scale_jitter,
                shift_jitter=self.shift_jitter,
                roll_deg=self.roll_deg,
                temporal_dropout=self.temporal_dropout,
                landmark_noise_std=self.landmark_noise_std,
            )

        return (
            lms,
            torch.tensor(rec["label"], dtype=torch.float32),
            torch.tensor(rec["sample_weight"], dtype=torch.float32),
            torch.tensor(rec["domain_id"], dtype=torch.long),
            torch.tensor(index, dtype=torch.long),
        )


def collate_landmarks_fast(
        batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gom batch thuần tensor, đệm landmarks bằng 1.0 (khớp detect_missing_mask)."""
    lengths = [int(item[0].shape[0]) for item in batch]
    max_len = max(1, max(lengths))
    num_nodes = int(batch[0][0].shape[1])
    num_coords = int(batch[0][0].shape[2])
    dtype = batch[0][0].dtype

    batch_landmarks = torch.ones((len(batch), max_len, num_nodes, num_coords), dtype=dtype)
    for idx, (lm, _, _, _, _) in enumerate(batch):
        cur_len = lm.shape[0]
        batch_landmarks[idx, :cur_len] = lm

    batch_labels = torch.stack([item[1] for item in batch], dim=0)
    batch_lengths = torch.tensor(lengths, dtype=torch.long)
    batch_weights = torch.stack([item[2] for item in batch], dim=0)
    batch_domains = torch.stack([item[3] for item in batch], dim=0)
    batch_indices = torch.stack([item[4] for item in batch], dim=0)
    return batch_landmarks, batch_labels, batch_lengths, batch_weights, batch_domains, batch_indices


def _make_synthetic_landmark_records(
        num_samples: int,
        split: str,
        fps: int = 10,
        seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sinh dữ liệu 68 điểm mốc tổng hợp có tín hiệu EAR/MAR tỷ lệ KSS phục vụ debug/overfit."""
    rng = np.random.default_rng(seed + {"train": 0, "val": 100, "test": 200}.get(split, 300))
    records: List[Dict[str, Any]] = []
    lengths_pool = [450, 600, 1050, 1500]
    kss_pool = [1, 2, 3, 4, 5, 6, 7, 8, 9]

    # Khung mặt chuẩn hóa quanh (0.5, 0.5)
    base = np.zeros((68, 2), dtype=np.float32)
    angles_jaw = np.linspace(np.pi * 0.95, np.pi * 0.05, 17)
    base[0:17, 0] = 0.5 + 0.16 * np.cos(angles_jaw)
    base[0:17, 1] = 0.52 + 0.22 * np.sin(angles_jaw)
    base[17:22, 0] = np.linspace(0.37, 0.46, 5)
    base[17:22, 1] = 0.36
    base[22:27, 0] = np.linspace(0.54, 0.63, 5)
    base[22:27, 1] = 0.36
    base[27:31, 0] = 0.50
    base[27:31, 1] = np.linspace(0.40, 0.52, 4)
    base[31:36, 0] = np.linspace(0.46, 0.54, 5)
    base[31:36, 1] = 0.54

    base[36] = [0.39, 0.42]
    base[39] = [0.45, 0.42]
    base[42] = [0.55, 0.42]
    base[45] = [0.61, 0.42]
    base[48] = [0.43, 0.62]
    base[54] = [0.57, 0.62]

    for idx in range(num_samples):
        kss = kss_pool[idx % len(kss_pool)]
        t_len = lengths_pool[idx % len(lengths_pool)]
        ds_name = "UL-DD" if (idx % 2 == 0) else "UTA-RLDD"
        if ds_name == "UTA-RLDD":
            kss = 2 if kss <= 4 else (6 if kss <= 6 else 8)
        sub_id = f"{'uldd' if ds_name == 'UL-DD' else 'uta'}_S{(idx % 4) + 1}"

        # Mức mở mắt giảm dần & ngáp tăng nhẹ theo KSS
        fatigue = (float(kss) - 1.0) / 8.0
        eye_h = 0.024 - 0.016 * fatigue
        mouth_h = 0.012 + 0.025 * max(0.0, fatigue - 0.4)

        seq = np.repeat(base[None, :, :], t_len, axis=0)
        t_axis = np.linspace(0.0, float(t_len) / float(max(1, fps)), t_len, dtype=np.float32)

        # Thêm dao động nháy mắt + gật đầu tỷ lệ theo độ buồn ngủ
        blink = np.maximum(0.0, np.sin(2.0 * np.pi * (0.35 + 0.4 * fatigue) * t_axis)) * (0.008 * fatigue)
        cur_eye = np.clip(eye_h - blink, 0.003, 0.030)[:, None]
        seq[:, [37, 38], 0] = np.array([0.41, 0.43], dtype=np.float32)
        seq[:, [41, 40], 0] = np.array([0.41, 0.43], dtype=np.float32)
        seq[:, [37, 38], 1] = 0.42 - cur_eye
        seq[:, [41, 40], 1] = 0.42 + cur_eye

        seq[:, [43, 44], 0] = np.array([0.57, 0.59], dtype=np.float32)
        seq[:, [47, 46], 0] = np.array([0.57, 0.59], dtype=np.float32)
        seq[:, [43, 44], 1] = 0.42 - cur_eye
        seq[:, [47, 46], 1] = 0.42 + cur_eye

        yawn = np.maximum(0.0, np.sin(2.0 * np.pi * 0.12 * t_axis)) * mouth_h
        seq[:, 48:60, 0] = np.linspace(0.43, 0.57, 12, dtype=np.float32)
        seq[:, 48:55, 1] = 0.62 - yawn[:, None] * 0.5
        seq[:, 55:60, 1] = 0.62 + yawn[:, None] * 0.5
        seq[:, 60:68, 0] = np.linspace(0.44, 0.56, 8, dtype=np.float32)
        seq[:, 60:64, 1] = 0.62 - yawn[:, None] * 0.3
        seq[:, 64:68, 1] = 0.62 + yawn[:, None] * 0.3

        nod_y = (0.015 * fatigue * np.sin(2.0 * np.pi * 0.25 * t_axis)).astype(np.float32)
        seq[:, :, 1] += nod_y[:, None]
        seq += rng.normal(0.0, 0.0008, size=seq.shape).astype(np.float32)
        seq = np.clip(seq, 0.02, 0.98)

        info = {
            "key": f"syn/{split}/{ds_name}_{idx:03d}.mp4",
            "dataset": ds_name,
            "domain_id": 0 if ds_name == "UL-DD" else 1,
            "subject_id": sub_id,
            "video_id": f"syn_{split}_{idx:03d}",
            "label": int(kss),
            "sample_weight": 1.0,
            "fps": float(fps),
            "duration_sec": float(t_len) / float(max(1, fps)),
        }
        records.append({
            "landmarks": torch.from_numpy(seq).contiguous(),
            "label": float(kss),
            "sample_weight": 1.0,
            "domain_id": info["domain_id"],
            "cache_dt": 1.0 / float(max(1, fps)),
            "info": info,
        })
    return records


class LandmarkDataModule:
    """
    Trình quản lý và tái sử dụng Dataset Landmark trên RAM:
      - Nạp & nén một lần duy nhất từ dataset.py + cache_pt/*.pt (hoặc synthetic khi debug_synthetic=True).
      - Lưu vào kho _RAM_LANDMARK_STORE dùng chung cho mọi phiên debug / overfit / multi-seed train.
      - Tạo lại (train_loader, val_loader, test_loader) kèm WeightedRandomSampler trong < 2ms.
    """

    def __init__(self, cfg: TrainConfig, force_reload: bool = False):
        self.cfg = cfg
        self.last_load_sec = 0.0
        self.last_rebuild_ms = 0.0
        self.cache_hit = False

        ds_dir = str(Path(cfg.dataset_dir).resolve()) if (not cfg.debug_synthetic and Path(cfg.dataset_dir).exists()) else str(cfg.dataset_dir)
        c_dir = str(Path(cfg.cache_dir).resolve()) if (cfg.cache_dir and Path(cfg.cache_dir).exists()) else str(cfg.cache_dir)
        sel_ds = tuple(cfg.selected_datasets) if isinstance(cfg.selected_datasets, (list, tuple)) else cfg.selected_datasets

        self.store_key: Tuple[Any, ...] = (
            ds_dir,
            str(cfg.manifest_filename),
            c_dir,
            bool(cfg.use_cache),
            float(cfg.time_interval),
            cfg.dataset_window_sec,
            str(cfg.eval_window_mode),
            sel_ds,
            bool(cfg.drop_single_class_subjects),
            bool(cfg.debug_synthetic),
        )

        if force_reload or (self.store_key not in _RAM_LANDMARK_STORE):
            t0 = time.perf_counter()
            if cfg.debug_synthetic:
                splits_data = {
                    "train": _make_synthetic_landmark_records(24, "train", fps=cfg.fps, seed=cfg.seed),
                    "val": _make_synthetic_landmark_records(8, "val", fps=cfg.fps, seed=cfg.seed),
                    "test": _make_synthetic_landmark_records(8, "test", fps=cfg.fps, seed=cfg.seed),
                }
            else:
                splits_data = self._extract_compact_splits_from_dataset(cfg)
            _RAM_LANDMARK_STORE[self.store_key] = splits_data
            self.last_load_sec = time.perf_counter() - t0
            self.cache_hit = False
        else:
            self.cache_hit = True

        self.splits = _RAM_LANDMARK_STORE[self.store_key]

    @staticmethod
    def _extract_compact_splits_from_dataset(cfg: TrainConfig) -> Dict[str, List[Dict[str, Any]]]:
        """Dùng LiteFatDataset đọc manifest/cache_pt một lần, rút trích duy nhất landmarks [T, 68, 2] vào RAM."""
        splits_out: Dict[str, List[Dict[str, Any]]] = {}
        shared_extractor = None

        for sp in ("train", "val", "test"):
            ds = LiteFatDataset(
                dataset_dir=cfg.dataset_dir,
                split=sp,
                time_interval=cfg.time_interval,
                window_sec=cfg.dataset_window_sec,
                manifest_filename=cfg.manifest_filename,
                letterbox_size=cfg.letterbox_size,
                face_size=cfg.face_size,
                use_cache=cfg.use_cache,
                cache_dir=cfg.cache_dir,
                extractor=shared_extractor,
                pipnet_backbone=cfg.pipnet_backbone,
                conf_threshold=cfg.conf_threshold,
                nms_threshold=cfg.nms_threshold,
                bbox_margin=cfg.bbox_margin,
                box_smooth_alpha=cfg.box_smooth_alpha,
                extract_crops_only=True,
                selected_datasets=cfg.selected_datasets,
                use_visual_context=False,
                augment_train=False,
                eval_window_mode=cfg.eval_window_mode,
                drop_single_class_subjects=cfg.drop_single_class_subjects,
                return_meta=True,
            )
            if shared_extractor is None and ds.extractor is not None:
                shared_extractor = ds.extractor

            cache_dt = float(ds.cache_meta.get("time_interval", cfg.time_interval or 0.1))
            recs: List[Dict[str, Any]] = []
            for idx, s in enumerate(ds.samples):
                key = s["key"]
                ds_name = str(s.get("dataset", "unknown"))
                domain_id = 0 if ds_name.upper().startswith("UL") else 1

                if (
                    ds.cached_data is not None
                    and key in ds.cached_data
                    and cfg.dataset_window_sec is None
                    and abs(float(cfg.time_interval) - cache_dt) < 1e-5
                ):
                    raw_lm = ds.cached_data[key]["landmarks"][..., :2]
                    lm_tensor = torch.as_tensor(raw_lm, dtype=torch.float32).contiguous()
                else:
                    _, lm_raw, _, _ = ds[idx]
                    lm_tensor = torch.as_tensor(lm_raw[..., :2], dtype=torch.float32).contiguous()

                info = {
                    "key": key,
                    "dataset": ds_name,
                    "domain_id": domain_id,
                    "subject_id": str(s.get("subject_id", "unknown")),
                    "video_id": str(s.get("video_id", "")),
                    "label": int(s.get("label", 1)),
                    "sample_weight": max(1e-6, float(s.get("sample_weight", 1.0))),
                    "fps": float(s.get("fps", 30.0)),
                    "duration_sec": float(s.get("duration_sec", float(lm_tensor.shape[0]) * cache_dt)),
                }
                recs.append({
                    "landmarks": lm_tensor,
                    "label": float(info["label"]),
                    "sample_weight": float(info["sample_weight"]),
                    "domain_id": domain_id,
                    "cache_dt": cache_dt,
                    "info": info,
                })
            splits_out[sp] = recs
        return splits_out

    def _build_train_sampler(self, train_records: List[Dict[str, Any]], seed: int) -> Optional[WeightedRandomSampler]:
        if not train_records:
            return None
        infos = [r["info"] for r in train_records]
        gen = torch.Generator()
        gen.manual_seed(int(seed))

        if self.cfg.subject_balanced_sampling:
            ds_label_counts: Counter = Counter()
            sub_label_counts: Counter = Counter()
            ds_reg_classes: Dict[Tuple[str, int], set] = defaultdict(set)
            for s in infos:
                ds_name = str(s.get("dataset", "unknown"))
                sub = str(s.get("subject_id", "unknown"))
                lbl = int(s.get("label", 1))
                reg = 0 if lbl <= 4 else (1 if lbl <= 6 else 2)
                ds_label_counts[(ds_name, lbl)] += 1
                sub_label_counts[(ds_name, sub, lbl)] += 1
                ds_reg_classes[(ds_name, reg)].add(lbl)

            exps = tuple(getattr(self.cfg, "sampler_weight_exponents", (1.0, 1.0, 0.5)))
            exp_ds_lbl, exp_reg_cls, exp_sub_lbl = float(exps[0]), float(exps[1]), float(exps[2])
            raw_weights: List[float] = []
            ds_totals: Counter = Counter()
            for s in infos:
                ds_name = str(s.get("dataset", "unknown"))
                sub = str(s.get("subject_id", "unknown"))
                lbl = int(s.get("label", 1))
                reg = 0 if lbl <= 4 else (1 if lbl <= 6 else 2)
                n_cls_in_reg = max(1, len(ds_reg_classes[(ds_name, reg)]))
                w = 1.0 / (
                    (float(max(1, ds_label_counts[(ds_name, lbl)])) ** exp_ds_lbl)
                    * (float(n_cls_in_reg) ** exp_reg_cls)
                    * (float(max(1, sub_label_counts[(ds_name, sub, lbl)])) ** exp_sub_lbl)
                )
                raw_weights.append(w)
                ds_totals[ds_name] += w

            present_ds = list(ds_totals.keys())
            ds_quota: Dict[str, float] = {}
            uta_quota = min(0.95, max(0.05, float(getattr(self.cfg, "sampler_uta_quota", 0.40))))
            ul_quota = 1.0 - uta_quota
            if len(present_ds) == 2 and any(d.upper().startswith("UL") for d in present_ds):
                for d in present_ds:
                    ds_quota[d] = ul_quota if d.upper().startswith("UL") else uta_quota
            else:
                for d in present_ds:
                    ds_quota[d] = 1.0 / float(max(1, len(present_ds)))

            sample_weights = [
                ds_quota[str(s.get("dataset", "unknown"))]
                * (w / max(1e-12, float(ds_totals[str(s.get("dataset", "unknown"))])))
                for s, w in zip(infos, raw_weights)
            ]
            return WeightedRandomSampler(
                weights=torch.as_tensor(sample_weights, dtype=torch.double),
                num_samples=len(sample_weights),
                replacement=True,
                generator=gen,
            )

        if self.cfg.use_manifest_sample_weights:
            sample_weights = [max(1e-6, float(s.get("sample_weight", 1.0))) for s in infos]
            return WeightedRandomSampler(
                weights=torch.as_tensor(sample_weights, dtype=torch.double),
                num_samples=len(sample_weights),
                replacement=True,
                generator=gen,
            )
        return None

    def get_dataloaders(
            self,
            batch_size: Optional[int] = None,
            seed: Optional[int] = None,
            num_workers: Optional[int] = None,
            augment_train: Optional[bool] = None,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Khởi tạo lại bộ 3 DataLoader trực tiếp từ kho RAM trong vài milli-giây."""
        t0 = time.perf_counter()
        eff_bs = int(self.cfg.batch_size if batch_size is None else batch_size)
        eff_seed = int(self.cfg.seed if seed is None else seed)
        eff_workers = int(self.cfg.num_workers if num_workers is None else num_workers)
        eff_aug = bool(self.cfg.augment_train if augment_train is None else augment_train)

        train_ds = CompactLandmarkDataset(
            records=self.splits["train"],
            split="train",
            augment=eff_aug,
            dataset_window_sec=self.cfg.dataset_window_sec,
            flip_prob=self.cfg.flip_prob,
            scale_jitter=self.cfg.scale_jitter,
            shift_jitter=self.cfg.shift_jitter,
            roll_deg=self.cfg.roll_deg,
            temporal_dropout=self.cfg.temporal_dropout,
            landmark_noise_std=self.cfg.landmark_noise_std,
        )
        val_ds = CompactLandmarkDataset(
            records=self.splits["val"],
            split="val",
            augment=False,
            dataset_window_sec=self.cfg.dataset_window_sec,
        )
        test_ds = CompactLandmarkDataset(
            records=self.splits["test"],
            split="test",
            augment=False,
            dataset_window_sec=self.cfg.dataset_window_sec,
        )

        train_sampler = self._build_train_sampler(self.splits["train"], seed=eff_seed)
        pin_mem = bool(self.cfg.pin_memory) and torch.cuda.is_available()

        train_loader = DataLoader(
            train_ds,
            batch_size=eff_bs,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=eff_workers,
            pin_memory=pin_mem,
            collate_fn=collate_landmarks_fast,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=eff_bs,
            shuffle=False,
            num_workers=eff_workers,
            pin_memory=pin_mem,
            collate_fn=collate_landmarks_fast,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=eff_bs,
            shuffle=False,
            num_workers=eff_workers,
            pin_memory=pin_mem,
            collate_fn=collate_landmarks_fast,
        )
        self.last_rebuild_ms = (time.perf_counter() - t0) * 1000.0
        return train_loader, val_loader, test_loader

    def get_summary(self) -> Dict[str, Any]:
        """Thống kê kích thước RAM, phân bố độ dài & số lượng window_slides trên từng split."""
        win_frames = max(1, int(round(self.cfg.window_sec * self.cfg.fps)))
        str_frames = max(1, int(round(self.cfg.stride_sec * self.cfg.fps)))

        def _count_windows(total_frames: int) -> int:
            if total_frames <= win_frames:
                return 1
            starts = list(range(0, max(1, total_frames - win_frames + 1), str_frames)) or [0]
            rem = total_frames - (starts[-1] + win_frames)
            if rem >= 50 and (total_frames - win_frames) > starts[-1]:
                starts.append(total_frames - win_frames)
            return len(starts)

        summary: Dict[str, Any] = {"cache_hit": self.cache_hit, "load_sec": round(self.last_load_sec, 3), "splits": {}}
        total_bytes = 0
        for sp, recs in self.splits.items():
            lens = [int(r["landmarks"].shape[0]) for r in recs]
            n_wins = [_count_windows(l) for l in lens]
            mem_b = sum(r["landmarks"].numel() * r["landmarks"].element_size() for r in recs)
            total_bytes += mem_b
            summary["splits"][sp] = {
                "num_samples": len(recs),
                "min_frames": min(lens) if lens else 0,
                "max_frames": max(lens) if lens else 0,
                "mean_frames": round(float(np.mean(lens)), 1) if lens else 0.0,
                "total_windows": int(sum(n_wins)),
                "ram_mb": round(mem_b / (1024.0 ** 2), 2),
            }
        summary["total_ram_mb"] = round(total_bytes / (1024.0 ** 2), 2)
        return summary


# =====================================================================
# 2. CHỈ SỐ CỬA SỔ TRƯỢT & NẠP WARM-START TƯƠNG THÍCH
# =====================================================================
def kss_to_drowsy_prob(pred_kss: np.ndarray, threshold: float = 6.5, temp: float = 0.75) -> np.ndarray:
    """Quy đổi điểm KSS dự đoán trực tiếp sang xác suất buồn ngủ (KSS >= 7)."""
    x = np.asarray(pred_kss, dtype=np.float64)
    z = np.clip((x - float(threshold)) / max(1e-3, float(temp)), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_window_kss_metrics(
        targets: np.ndarray,
        window_kss_list: List[np.ndarray],
        window_valid_list: List[np.ndarray],
        kss_min: float = 1.0,
        kss_max: float = 9.0,
) -> Dict[str, float]:
    """Tính MAE, RMSE, Within-1, QWK và độ trôi liên cửa sổ (win_drift) trên mọi window_slides hợp lệ."""
    flat_targets: List[float] = []
    flat_preds: List[float] = []
    drifts: List[float] = []

    for tgt_val, w_arr, v_arr in zip(targets, window_kss_list, window_valid_list):
        valid_vals = np.asarray(w_arr, dtype=np.float64)[np.asarray(v_arr, dtype=bool)]
        if valid_vals.size == 0:
            continue
        flat_targets.extend([float(tgt_val)] * int(valid_vals.size))
        flat_preds.extend(valid_vals.tolist())
        if valid_vals.size >= 2:
            drifts.extend(np.abs(np.diff(valid_vals)).tolist())

    if not flat_targets:
        return {
            "win_mae": 0.0,
            "win_rmse": 0.0,
            "win_within_1_acc": 0.0,
            "win_qwk": 0.0,
            "win_drift": 0.0,
            "num_windows": 0,
        }

    wt = np.asarray(flat_targets, dtype=np.float64)
    wp = np.asarray(flat_preds, dtype=np.float64)
    abs_err = np.abs(wp - wt)
    min_int = int(round(kss_min))
    max_int = int(round(kss_max))
    return {
        "win_mae": float(np.mean(abs_err)),
        "win_rmse": float(np.sqrt(np.mean((wp - wt) ** 2))),
        "win_within_1_acc": float(np.mean(abs_err <= 1.0)),
        "win_qwk": float(quadratic_weighted_kappa(wt, wp, min_rating=min_int, max_rating=max_int)),
        "win_drift": float(np.mean(drifts)) if drifts else 0.0,
        "num_windows": int(len(wt)),
    }


def load_pretrained_compatible(
        pretrained_path: Union[str, Path],
        model: nn.Module,
        device: Optional[Union[str, torch.device]] = None,
        logger: Optional[Any] = None,
) -> Set[str]:
    """Nạp trọng số warm-start từ checkpoint model_1.py hoặc model.py (ánh xạ fusion -> embedding)."""
    p = Path(pretrained_path)
    if not p.is_file():
        if logger is not None:
            logger.warning(f"Không tìm thấy tệp pretrained_from tại '{p}'. Bỏ qua warm-start.")
        return set()

    map_loc = device if device is not None else next(model.parameters()).device
    ckpt = torch.load(p, map_location=map_loc, weights_only=False)
    saved_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    curr_dict = model.state_dict()

    matched: List[str] = []
    loaded_names: Set[str] = set()
    with torch.no_grad():
        for name, curr_p in curr_dict.items():
            candidates = [name]
            if name.startswith("embedding."):
                candidates.append("fusion." + name[len("embedding."):])
                if name.startswith("embedding.in_proj."):
                    candidates.append("fusion.kin_proj." + name[len("embedding.in_proj."):])

            src_name = next((c for c in candidates if c in saved_dict and saved_dict[c].shape == curr_p.shape), None)
            if src_name is not None:
                curr_p.copy_(saved_dict[src_name].to(curr_p.device))
                matched.append(name)
                loaded_names.add(name)

    if logger is not None:
        logger.info(f"[Warm-Start] Đã nạp tương thích {len(matched)}/{len(curr_dict)} tensor từ {p.name}.")
    return loaded_names


# =====================================================================
# 4. BỘ CÔNG CỤ DEBUG MÔ HÌNH (SANITY, PADDING-INVARIANCE, OVERFIT, DIAGNOSE)
# =====================================================================
class LiteFatDebugger:
    """Bộ kiểm tra & debug mô hình LiteFatV1Direct điều phối trực tiếp qua TrainConfig."""

    def __init__(
            self,
            cfg: Optional[TrainConfig] = None,
            datamodule: Optional[LandmarkDataModule] = None,
    ):
        self.cfg = cfg if cfg is not None else TrainConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.datamodule = datamodule if datamodule is not None else LandmarkDataModule(self.cfg)

    def run_all(self) -> Dict[str, Any]:
        """Chạy kiểm định kiến trúc, Sliding Window, Padding-Invariance và Gradient Flow."""
        seed_everything(self.cfg.seed)
        model = LiteFatV1Direct.from_config(self.cfg).to(self.device)
        criterion = DirectKSSLoss.from_config(self.cfg).to(self.device)
        stats = model.get_trainable_params_count()

        assert stats["mobilenet_params"] == 0, "Phát hiện tham số MobileNet còn tồn tại!"
        sd_keys = list(model.state_dict().keys())
        assert not any(("context_encoder" in k or "film_" in k) for k in sd_keys), "Phát hiện key thị giác cũ!"

        print("=" * 72)
        print(f"[DEBUG 1] LiteFatV1Direct | Device={self.device} | Params={stats['total_params']:,}")
        print(f"  Phân rã tham số: {stats['by_module']} | MobileNet={stats['mobilenet_params']}")

        # 1. Kiểm tra đa cửa sổ trượt & đầu ra trực tiếp
        model.eval()
        win_frames = model.window_size
        str_frames = model.stride_size
        t_long = win_frames + 2 * str_frames  # mặc định 600 + 2*450 = 1500 frames (3 cửa sổ)
        syn_rec = _make_synthetic_landmark_records(2, "val", fps=self.cfg.fps, seed=self.cfg.seed)
        x_long = torch.stack([
            syn_rec[0]["landmarks"][:t_long] if syn_rec[0]["landmarks"].shape[0] >= t_long
            else F.pad(syn_rec[0]["landmarks"], (0, 0, 0, 0, 0, t_long - syn_rec[0]["landmarks"].shape[0]), value=0.5),
            syn_rec[1]["landmarks"][:t_long] if syn_rec[1]["landmarks"].shape[0] >= t_long
            else F.pad(syn_rec[1]["landmarks"], (0, 0, 0, 0, 0, t_long - syn_rec[1]["landmarks"].shape[0]), value=0.5),
        ], dim=0).to(self.device)
        lens_long = torch.tensor([t_long, t_long], dtype=torch.long, device=self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out_dict = model(landmarks=x_long, lengths=lens_long, return_dict=True)
            clip_t, win_t = model(landmarks=x_long, lengths=lens_long, return_dict=False)
        fwd_ms = (time.perf_counter() - t0) * 1000.0 / 2.0

        assert set(out_dict.keys()) == {
            "clip_kss", "window_kss", "window_valid_mask", "window_weights",
            "window_ranges", "domain_logits", "window_domain_logits", "state",
        }, f"Keys đầu ra không khớp: {set(out_dict.keys())}"
        assert out_dict["clip_kss"].shape == (2,)
        assert out_dict["window_kss"].dim() == 2 and out_dict["window_kss"].shape[0] == 2
        assert torch.allclose(clip_t, out_dict["clip_kss"], atol=1e-6)
        assert torch.allclose(win_t, out_dict["window_kss"], atol=1e-6)
        assert float(clip_t.min()) >= self.cfg.kss_min - 1e-5 and float(clip_t.max()) <= self.cfg.kss_max + 1e-5
        assert float(win_t.min()) >= self.cfg.kss_min - 1e-5 and float(win_t.max()) <= self.cfg.kss_max + 1e-5

        expected_w = len(LiteFatV1Direct._build_sliding_window_ranges(t_long, win_frames, str_frames))
        assert out_dict["window_kss"].shape[1] == expected_w
        print(
            f"  Sliding Window Check: T={t_long} -> W={expected_w} ranges={out_dict['window_ranges'][0]} | "
            f"Forward={fwd_ms:.2f}ms/call"
        )

        # 2. Kiểm tra Bất biến Batch Padding (Padding-Invariance)
        short_len = min(480, win_frames - 10) if win_frames > 20 else max(10, win_frames // 2)
        x_single = x_long[:1, :short_len].clone()
        len_single = torch.tensor([short_len], dtype=torch.long, device=self.device)

        x_padded_batch = torch.ones((2, t_long, self.cfg.num_nodes, 2), dtype=x_long.dtype, device=self.device)
        x_padded_batch[0, :short_len] = x_single[0]
        x_padded_batch[1, :t_long] = x_long[1]
        lens_mixed = torch.tensor([short_len, t_long], dtype=torch.long, device=self.device)

        with torch.no_grad():
            out_single = model(landmarks=x_single, lengths=len_single, return_dict=True)
            out_mixed = model(landmarks=x_padded_batch, lengths=lens_mixed, return_dict=True)

        clip_diff = float((out_single["clip_kss"][0] - out_mixed["clip_kss"][0]).abs().item())
        win0_diff = float((out_single["window_kss"][0, 0] - out_mixed["window_kss"][0, 0]).abs().item())
        expected_mask = [True] + [False] * (expected_w - 1)
        actual_mask = out_mixed["window_valid_mask"][0].cpu().tolist()
        assert clip_diff < 1e-5, f"Lỗi Padding-Invariance trên clip_kss: {clip_diff:.6e}"
        assert win0_diff < 1e-5, f"Lỗi Padding-Invariance trên window_kss[0]: {win0_diff:.6e}"
        assert actual_mask == expected_mask, f"window_valid_mask sai: {actual_mask} vs {expected_mask}"
        print(
            f"  Padding-Invariance Check: clip_diff={clip_diff:.2e} | win0_diff={win0_diff:.2e} | "
            f"valid_mask[0]={actual_mask} [PASS]"
        )

        # Giải phóng cache từ pha eval trước khi chạy backward check (tránh OOM trên GPU VRAM <= 4GB)
        del out_dict, clip_t, win_t, out_single, out_mixed, x_single, len_single
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # 3. Kiểm tra Gradient Flow qua tất cả các nhánh (cả nhãn cực trị 1.0 & 9.0)
        model.train()
        model.zero_grad(set_to_none=True)
        low_vram = self.device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < (6 * (1024 ** 3))
        if low_vram:
            x_grad = x_padded_batch  # B=2: 1 mẫu ngắn + 1 mẫu dài đa cửa sổ
            l_grad = lens_mixed
            y_grad = torch.tensor([1.0, 9.0], dtype=torch.float32, device=self.device)
            d_grad = torch.tensor([0, 1], dtype=torch.long, device=self.device)
        else:
            x_grad = torch.cat([x_padded_batch, x_long], dim=0)  # B=4
            l_grad = torch.tensor([short_len, t_long, t_long, short_len], dtype=torch.long, device=self.device)
            y_grad = torch.tensor([1.0, 2.0, 6.0, 9.0], dtype=torch.float32, device=self.device)
            d_grad = torch.tensor([0, 1, 0, 1], dtype=torch.long, device=self.device)

        amp_on = bool(self.cfg.use_amp) and self.device.type == "cuda"
        with torch.amp.autocast(device_type=self.device.type, enabled=amp_on):
            out_g = model(landmarks=x_grad, lengths=l_grad, return_dict=True)
            loss_g, loss_det = criterion(out_g, y_grad, lengths=l_grad, domain_targets=d_grad, return_dict=True)
        loss_g.backward()

        grad_norms: Dict[str, float] = {}
        zero_grad_params: List[str] = []
        nan_grad_params: List[str] = []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                zero_grad_params.append(pname)
                continue
            if not torch.isfinite(p.grad).all():
                nan_grad_params.append(pname)
                continue
            gn = float(p.grad.detach().float().norm().item())
            mod_prefix = pname.split(".")[0]
            grad_norms[mod_prefix] = grad_norms.get(mod_prefix, 0.0) + gn
            if gn == 0.0:
                zero_grad_params.append(pname)

        assert not nan_grad_params, f"Gradient NaN/Inf ở: {nan_grad_params}"
        assert grad_norms.get("kss_head", 0.0) > 0.0 and grad_norms.get("stgl_blocks", 0.0) > 0.0
        print(f"  Gradient Flow Check: loss={loss_det['loss_total']:.4f} | norms={ {k: round(v, 3) for k, v in grad_norms.items()} }")
        if zero_grad_params:
            print(f"  [Lưu ý] Tham số grad=0 (do layer cuối không dùng res_out): {zero_grad_params}")

        # 4. Benchmark tái sử dụng LandmarkDataModule
        _, _, _ = self.datamodule.get_dataloaders(seed=self.cfg.seed)
        rebuild_ms = self.datamodule.last_rebuild_ms
        dm_summary = self.datamodule.get_summary()
        print(f"  LandmarkDataModule Reuse: rebuild={rebuild_ms:.2f}ms | RAM={dm_summary['total_ram_mb']} MB")
        print("=" * 72)

        del model, criterion, x_long, lens_long, x_padded_batch, lens_mixed, x_grad, l_grad, y_grad, d_grad, out_g, loss_g
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "params": stats,
            "forward_ms": fwd_ms,
            "clip_padding_diff": clip_diff,
            "win_padding_diff": win0_diff,
            "grad_norms": grad_norms,
            "zero_grad_params": zero_grad_params,
            "loss_details": loss_det,
            "datamodule_summary": dm_summary,
            "rebuild_ms": rebuild_ms,
        }

    def run_overfit_batch(self, steps: Optional[int] = None, lr: float = 2e-3) -> Dict[str, Any]:
        """Kiểm chứng hội tụ hồi quy trực tiếp trên 1 batch (tái sử dụng LandmarkDataModule)."""
        seed_everything(self.cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        eff_steps = int(steps if steps is not None else getattr(self.cfg, "overfit_steps", 50))
        low_vram = self.device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < (6 * (1024 ** 3))
        ov_bs = min(4, len(self.datamodule.splits["train"])) if not low_vram else min(2, len(self.datamodule.splits["train"]))
        train_loader, _, _ = self.datamodule.get_dataloaders(
            batch_size=max(2, ov_bs),
            seed=self.cfg.seed,
            augment_train=False,
        )
        rebuild_ms = self.datamodule.last_rebuild_ms
        batch = next(iter(train_loader))
        b_lm, b_lbl, b_len, _, b_dom, _ = batch
        b_lm = b_lm.to(self.device)
        b_lbl = b_lbl.to(self.device)
        b_len = b_len.to(self.device)
        b_dom = b_dom.to(self.device)

        model = LiteFatV1Direct.from_config(self.cfg).to(self.device)
        model.set_dann_enabled(False)
        criterion = DirectKSSLoss.from_config(self.cfg).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        history: List[Dict[str, float]] = []
        print("=" * 72)
        print(
            f"[DEBUG 2] Overfit 1 Batch | B={b_lm.size(0)} | T_max={b_lm.size(1)} | "
            f"Targets={b_lbl.cpu().tolist()} | DataLoader rebuild={rebuild_ms:.2f}ms"
        )

        model.train()
        last_out: Dict[str, Any] = {}
        for step in range(1, eff_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            out = model(landmarks=b_lm, lengths=b_len, return_dict=True)
            loss, det = criterion(out, b_lbl, lengths=b_len, domain_targets=b_dom, return_dict=True)
            assert torch.isfinite(loss), f"Overfit sinh NaN tại step {step}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            c_pred = out["clip_kss"].detach().cpu().numpy()
            y_np = b_lbl.detach().cpu().numpy()
            w_m = compute_window_kss_metrics(
                y_np,
                list(out["window_kss"].detach().cpu().numpy()),
                list(out["window_valid_mask"].detach().cpu().numpy()),
                kss_min=self.cfg.kss_min,
                kss_max=self.cfg.kss_max,
            )
            c_mae = float(np.mean(np.abs(c_pred - y_np)))
            row = {
                "step": float(step),
                "loss": float(det["loss_total"]),
                "loss_clip_reg": float(det["loss_clip_reg"]),
                "loss_window": float(det["loss_window"]),
                "loss_rank": float(det["loss_rank"]),
                "clip_mae": c_mae,
                "win_mae": float(w_m["win_mae"]),
                "pred_min": float(np.min(c_pred)),
                "pred_max": float(np.max(c_pred)),
            }
            history.append(row)
            last_out = out
            if step == 1 or step == eff_steps or step % max(1, eff_steps // 5) == 0:
                print(
                    f"  Step {step:03d}/{eff_steps:03d}: Loss={row['loss']:.4f} | "
                    f"ClipMAE={row['clip_mae']:.4f} | WinMAE={row['win_mae']:.4f} | "
                    f"Pred=[{row['pred_min']:.2f}..{row['pred_max']:.2f}]"
                )

        print("=" * 72)
        return {
            "history": history,
            "targets": b_lbl.detach().cpu().numpy(),
            "clip_preds": last_out["clip_kss"].detach().cpu().numpy(),
            "window_preds": last_out["window_kss"].detach().cpu().numpy(),
            "window_valid": last_out["window_valid_mask"].detach().cpu().numpy(),
            "rebuild_ms": rebuild_ms,
        }

    @torch.no_grad()
    def diagnose_checkpoint(
            self,
            checkpoint_path: Optional[Union[str, Path]] = None,
            splits: Tuple[str, ...] = ("val", "test"),
            use_ema: bool = True,
    ) -> Dict[str, Any]:
        """Chẩn đoán sâu sai số Overall & Window Trajectory cho checkpoint của model_1.py."""
        ckpt_p = Path(checkpoint_path) if checkpoint_path is not None else (Path(self.cfg.checkpoint_dir) / "best.pt")
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_p}")

        ckpt = torch.load(ckpt_p, map_location=self.device, weights_only=False)
        model = LiteFatV1Direct.from_config(self.cfg).to(self.device)
        sd = ckpt["ema_state_dict"] if (use_ema and "ema_state_dict" in ckpt) else ckpt.get("model_state_dict", ckpt)
        if isinstance(sd, dict) and "shadow" in sd and isinstance(sd["shadow"], dict):
            sd = sd["shadow"]
        model.load_state_dict(sd, strict=False)
        model.eval()

        _, val_loader, test_loader = self.datamodule.get_dataloaders(seed=self.cfg.seed)
        loader_map = {"val": val_loader, "test": test_loader}
        report: Dict[str, Any] = {"checkpoint": str(ckpt_p), "epoch": int(ckpt.get("epoch", -1)), "splits": {}}

        for sp in splits:
            loader = loader_map[sp]
            infos = loader.dataset.samples
            targets_all, preds_all, win_kss_all, win_val_all, win_wt_all = [], [], [], [], []
            for b_lm, b_lbl, b_len, _, _, _ in loader:
                out = model(landmarks=b_lm.to(self.device), lengths=b_len.to(self.device), return_dict=True)
                targets_all.extend(b_lbl.numpy().tolist())
                preds_all.extend(out["clip_kss"].float().cpu().numpy().tolist())
                for wk, wv, ww in zip(
                    out["window_kss"].float().cpu().numpy(),
                    out["window_valid_mask"].cpu().numpy(),
                    out["window_weights"].float().cpu().numpy(),
                ):
                    win_kss_all.append(wk)
                    win_val_all.append(wv)
                    win_wt_all.append(ww)

            yt = np.asarray(targets_all, dtype=np.float64)
            yp = np.asarray(preds_all, dtype=np.float64)
            ov = compute_kss_metrics(yt, yp, kss_min=self.cfg.kss_min, kss_max=self.cfg.kss_max)
            ov.update(compute_window_kss_metrics(yt, win_kss_all, win_val_all, self.cfg.kss_min, self.cfg.kss_max))

            records: List[Dict[str, Any]] = []
            for i in range(len(yt)):
                s = infos[i] if i < len(infos) else {}
                v_mask = np.asarray(win_val_all[i], dtype=bool)
                records.append({
                    "key": str(s.get("key", "")),
                    "dataset": str(s.get("dataset", "unknown")),
                    "subject_id": str(s.get("subject_id", "")),
                    "target_kss": float(yt[i]),
                    "pred_kss": float(yp[i]),
                    "abs_err": float(abs(yp[i] - yt[i])),
                    "window_kss": np.asarray(win_kss_all[i], dtype=np.float64)[v_mask].tolist(),
                    "window_weights": np.asarray(win_wt_all[i], dtype=np.float64)[v_mask].tolist(),
                })

            per_ds: Dict[str, Any] = {}
            for ds_name in sorted({r["dataset"] for r in records}):
                idx_d = [i for i, r in enumerate(records) if r["dataset"] == ds_name]
                dm = compute_kss_metrics(yt[idx_d], yp[idx_d], kss_min=self.cfg.kss_min, kss_max=self.cfg.kss_max)
                dm.update(compute_window_kss_metrics(
                    yt[idx_d],
                    [win_kss_all[i] for i in idx_d],
                    [win_val_all[i] for i in idx_d],
                    self.cfg.kss_min,
                    self.cfg.kss_max,
                ))
                reg_t = np.where(yt[idx_d] >= 6.5, 2, np.where(yt[idx_d] >= 4.5, 1, 0))
                reg_p = np.where(yp[idx_d] >= 6.5, 2, np.where(yp[idx_d] >= 4.5, 1, 0))
                cm = [[int(np.sum((reg_t == r) & (reg_p == c))) for c in (0, 1, 2)] for r in (0, 1, 2)]
                per_ds[ds_name] = {"metrics": dm, "regime_cm": cm}

            worst = sorted(records, key=lambda r: r["abs_err"], reverse=True)[:5]
            print(
                f"[DIAGNOSE {sp.upper()}] MAE={ov['mae']:.4f} | QWK={ov['qwk']:.4f} | AUC={ov['auc']:.4f} | "
                f"WinMAE={ov['win_mae']:.4f} | WinQWK={ov['win_qwk']:.4f} | WinDrift={ov['win_drift']:.4f}"
            )
            for ds_name, d_info in per_ds.items():
                dm = d_info["metrics"]
                print(
                    f"  [{ds_name}] MAE={dm['mae']:.4f} | QWK={dm['qwk']:.4f} | "
                    f"WinMAE={dm['win_mae']:.4f} | RegimeCM={d_info['regime_cm']}"
                )
            report["splits"][sp] = {"overall": ov, "per_dataset": per_ds, "records": records, "worst": worst}
        return report


# =====================================================================
# 5. TRÌNH HUẤN LUYỆN LITEFATTRAINERV2 (DIRECT KSS + WINDOW METRICS)
# =====================================================================
class LiteFatTrainerV2:
    """Pipeline huấn luyện, đánh giá & lưu checkpoint cho LiteFatV1Direct dùng chung TrainConfig."""

    def __init__(
            self,
            config: Optional[TrainConfig] = None,
            datamodule: Optional[LandmarkDataModule] = None,
    ):
        self.cfg = config if config is not None else TrainConfig()
        seed_everything(self.cfg.seed)

        self.save_dir = Path(self.cfg.checkpoint_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.logger = configure_logging(self.save_dir, logger_name="DriverGuardian.LiteFatV2")
        self.cfg.save_json(self.save_dir / "config.json")
        self._write_run_meta()

        log_path = Path(self.cfg.log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_path))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.grad_accum_steps = max(1, int(getattr(self.cfg, "grad_accum_steps", 1)))

        self.logger.info("=" * 72)
        self.logger.info(f"KHỞI TẠO LITEFAT_V1 DIRECT TRAINER (Device={self.device}, Landmark-Only)")
        self.logger.info(
            f"Window={self.cfg.window_sec}s / Stride={self.cfg.stride_sec}s @ {self.cfg.fps} FPS | "
            f"Batch={self.cfg.batch_size} x {self.grad_accum_steps}"
        )

        self.datamodule = datamodule if datamodule is not None else LandmarkDataModule(self.cfg)
        self.train_loader, self.val_loader, self.test_loader = self.datamodule.get_dataloaders(seed=self.cfg.seed)
        dm_sum = self.datamodule.get_summary()
        self.logger.info(
            f"Dataset RAM (cache_hit={dm_sum['cache_hit']}, rebuild={self.datamodule.last_rebuild_ms:.2f}ms, "
            f"RAM={dm_sum['total_ram_mb']}MB): Train={len(self.train_loader.dataset)} | "
            f"Val={len(self.val_loader.dataset)} | Test={len(self.test_loader.dataset)}"
        )

        self.model = LiteFatV1Direct.from_config(self.cfg).to(self.device)
        self.model.set_dann_enabled(bool(getattr(self.cfg, "use_dann", False)))
        self.ema = ModelEMA(self.model, decay=self.cfg.ema_decay)
        self.early_stop_counter = 0

        stats = self.model.get_trainable_params_count()
        self.logger.info(
            f"Tham số mô hình: {stats['total_params']:,} | Khả học: {stats['trainable_params']:,} "
            f"| MobileNet: {stats['mobilenet_params']}"
        )

        if getattr(self.cfg, "run_sanity_check_on_init", True):
            self._quick_init_sanity_check()

        self.criterion = DirectKSSLoss.from_config(self.cfg).to(self.device)

        self.start_epoch = 1
        self.best_val_score = -1.0
        self.best_val_mae = float("inf")
        self.best_val_f1 = -1.0
        self.best_epoch = -1
        self.history: List[Dict[str, Any]] = []
        self.pretrained_param_names: Set[str] = set()

        if self.cfg.pretrained_from and not self.cfg.resume:
            self.pretrained_param_names = load_pretrained_compatible(
                self.cfg.pretrained_from, self.model, device=self.device, logger=self.logger
            )

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        amp_enabled = bool(self.cfg.use_amp) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        if self.cfg.resume:
            self.load_checkpoint(self.cfg.resume)

    @torch.no_grad()
    def _quick_init_sanity_check(self) -> None:
        was_training = self.model.training
        self.model.eval()
        t_chk = min(self.model.window_size, 60)
        dummy = torch.full((1, t_chk, self.cfg.num_nodes, 2), 0.5, dtype=torch.float32, device=self.device)
        out = self.model(landmarks=dummy, return_dict=True)
        assert torch.isfinite(out["clip_kss"]).all() and torch.isfinite(out["window_kss"]).all()
        self.model.train(was_training)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        no_decay_kw = (
            "norm", "bn", "node_embed", "region_embed", "E1", "E2",
            "alpha", "temp_scale", "overall_mix_logit", "res_scale", "short_scale",
        )
        buckets: Dict[str, List[torch.Tensor]] = {
            "pre_decay": [], "pre_no": [], "new_decay": [], "new_no": [],
        }
        pre_scale = float(self.cfg.pretrained_lr_scale)
        has_pre = bool(self.pretrained_param_names) and (pre_scale < 1.0)

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            is_no = (param.ndim <= 1) or name.endswith(".bias") or any(k in name for k in no_decay_kw)
            prefix = "pre" if (has_pre and name in self.pretrained_param_names) else "new"
            buckets[f"{prefix}_{'no' if is_no else 'decay'}"].append(param)

        param_groups: List[Dict[str, Any]] = []
        for k, lr_v, wd_v, gname in (
            ("pre_decay", self.cfg.lr * pre_scale, self.cfg.weight_decay, "pretrained_decay"),
            ("pre_no", self.cfg.lr * pre_scale, 0.0, "pretrained_no_decay"),
            ("new_decay", self.cfg.lr, self.cfg.weight_decay, "graph_decay"),
            ("new_no", self.cfg.lr, 0.0, "graph_no_decay"),
        ):
            if buckets[k]:
                param_groups.append({"params": buckets[k], "lr": lr_v, "weight_decay": wd_v, "name": gname})
        return torch.optim.AdamW(param_groups)

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        warmup_epochs = max(0, int(self.cfg.warmup_epochs))
        total_epochs = max(1, int(self.cfg.epochs))

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return float(epoch + 1) / float(max(1, warmup_epochs))
            progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def load_checkpoint(self, checkpoint_path: str | Path) -> Dict[str, Any]:
        info = load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            ema=self.ema,
            save_dir=self.save_dir,
            cfg=self.cfg,
            device=self.device,
            logger=self.logger,
            strict=False,
        )
        self.start_epoch = info["start_epoch"]
        self.best_epoch = info["best_epoch"]
        self.best_val_score = info["best_val_score"]
        self.best_val_mae = info["best_val_mae"]
        self.best_val_f1 = info["best_val_f1"]
        self.early_stop_counter = int(info.get("early_stop_counter", 0))
        if info.get("scheduler") is not None:
            self.scheduler = info["scheduler"]
        if isinstance(info.get("history"), list):
            self.history = info["history"]
        return info

    def _step_optimizer(self) -> None:
        if self.cfg.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.ema.update(self.model)
        self.optimizer.zero_grad(set_to_none=True)

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        comp_sums = {
            "loss_clip_reg": 0.0, "loss_window": 0.0, "loss_consistency": 0.0,
            "loss_smooth": 0.0, "loss_boundary": 0.0, "loss_rank": 0.0, "loss_domain": 0.0,
        }
        all_targets: List[float] = []
        all_pred_kss: List[float] = []
        all_win_kss: List[np.ndarray] = []
        all_win_val: List[np.ndarray] = []

        total_batches = len(self.train_loader)
        num_batches = max(1, total_batches)
        total_train_steps = max(1, int(self.cfg.epochs) * num_batches)
        use_dann = bool(getattr(self.cfg, "use_dann", False))
        dann_max_alpha = float(getattr(self.cfg, "dann_max_alpha", 0.25))
        use_sample_weights = bool(getattr(self.cfg, "use_manifest_sample_weights", True)) and (
            not bool(getattr(self.cfg, "subject_balanced_sampling", False))
        )
        accum_steps = self.grad_accum_steps
        valid_steps = 0
        opt_steps = 0
        accum_count = 0
        current_accum_target = min(accum_steps, num_batches)
        start_time = time.time()

        self.optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:02d}/{self.cfg.epochs:02d} [Train]", dynamic_ncols=True, leave=False)

        for batch_idx, (b_lm, b_lbl, b_len, b_w, b_dom, _) in enumerate(pbar):
            if accum_count == 0:
                current_accum_target = min(accum_steps, max(1, total_batches - batch_idx))

            if use_dann:
                progress = min(1.0, max(0.0, float((epoch - 1) * num_batches + batch_idx) / float(total_train_steps)))
                self.model.set_dann_alpha(dann_max_alpha * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0))
            else:
                self.model.set_dann_alpha(0.0)

            b_lm = b_lm.to(self.device, non_blocking=True)
            b_lbl = b_lbl.to(self.device, non_blocking=True)
            b_len = b_len.to(self.device, non_blocking=True)
            w_arg = b_w.to(self.device, non_blocking=True) if use_sample_weights else None
            d_arg = b_dom.to(self.device, non_blocking=True) if use_dann else None

            with torch.amp.autocast(device_type=self.device.type, enabled=self.scaler.is_enabled()):
                out_dict = self.model(landmarks=b_lm, lengths=b_len, return_dict=True)
                loss, loss_details = self.criterion(
                    out_dict, b_lbl, lengths=b_len, sample_weights=w_arg, domain_targets=d_arg, return_dict=True
                )

            if not torch.isfinite(loss):
                self.logger.warning(f"Epoch {epoch:02d} | Batch {batch_idx + 1}: Loss không hữu hạn. Bỏ qua.")
                del out_dict, loss, loss_details, b_lm, b_lbl, b_len, w_arg, d_arg
                continue

            loss_scaled = loss if current_accum_target == 1 else (loss / float(current_accum_target))
            self.scaler.scale(loss_scaled).backward()
            accum_count += 1

            last_loss = float(loss.item())
            valid_steps += 1
            total_loss += last_loss
            for k in comp_sums:
                comp_sums[k] += float(loss_details.get(k, 0.0))

            all_pred_kss.extend(out_dict["clip_kss"].detach().float().cpu().numpy().tolist())
            all_targets.extend(b_lbl.detach().float().cpu().numpy().tolist())
            for wk, wv in zip(
                out_dict["window_kss"].detach().float().cpu().numpy(),
                out_dict["window_valid_mask"].detach().cpu().numpy(),
            ):
                all_win_kss.append(wk)
                all_win_val.append(wv)

            del out_dict, loss, loss_details, loss_scaled, b_lm, b_lbl, b_len, w_arg, d_arg

            if accum_count >= current_accum_target:
                self._step_optimizer()
                accum_count = 0
                opt_steps += 1

            pbar.set_postfix({
                "loss": f"{last_loss:.4f}",
                "avg": f"{total_loss / valid_steps:.4f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
            })

        if accum_count > 0:
            self._step_optimizer()
            opt_steps += 1

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        targets_np = np.asarray(all_targets, dtype=np.float64)
        preds_np = np.asarray(all_pred_kss, dtype=np.float64)
        metrics = compute_kss_metrics(targets_np, preds_np, kss_min=self.cfg.kss_min, kss_max=self.cfg.kss_max)
        metrics.update(compute_window_kss_metrics(targets_np, all_win_kss, all_win_val, self.cfg.kss_min, self.cfg.kss_max))
        denom = max(1, valid_steps)
        metrics["loss"] = total_loss / denom
        for k, v in comp_sums.items():
            metrics[k] = v / denom
        metrics["opt_steps"] = float(opt_steps)
        metrics["time"] = time.time() - start_time
        return metrics

    @torch.no_grad()
    def _evaluate_epoch(
            self,
            dataloader: Any,
            split_name: str = "val",
            epoch: Optional[int] = None,
            return_raw: bool = False,
            use_ema: bool = False,
    ) -> Any:
        backup = self.ema.apply_shadow(self.model) if (use_ema and hasattr(self, "ema")) else None
        self.model.eval()

        total_loss = 0.0
        all_targets: List[float] = []
        all_pred_kss: List[float] = []
        all_win_kss: List[np.ndarray] = []
        all_win_val: List[np.ndarray] = []
        all_win_weights: List[np.ndarray] = []
        start_time = time.time()

        desc = f"Epoch {epoch:02d}/{self.cfg.epochs:02d} [{split_name.capitalize()}]" if epoch is not None else f"[{split_name.capitalize()}]"
        pbar = tqdm(dataloader, desc=desc, dynamic_ncols=True, leave=False)

        try:
            for b_lm, b_lbl, b_len, _, _, _ in pbar:
                b_lm = b_lm.to(self.device, non_blocking=True)
                b_lbl = b_lbl.to(self.device, non_blocking=True)
                b_len = b_len.to(self.device, non_blocking=True)

                with torch.amp.autocast(device_type=self.device.type, enabled=self.scaler.is_enabled()):
                    out_dict = self.model(landmarks=b_lm, lengths=b_len, return_dict=True)
                    loss = self.criterion(out_dict, b_lbl, lengths=b_len)

                total_loss += float(loss.item())
                all_pred_kss.extend(out_dict["clip_kss"].float().cpu().numpy().tolist())
                all_targets.extend(b_lbl.float().cpu().numpy().tolist())
                for wk, wv, ww in zip(
                    out_dict["window_kss"].float().cpu().numpy(),
                    out_dict["window_valid_mask"].cpu().numpy(),
                    out_dict["window_weights"].float().cpu().numpy(),
                ):
                    all_win_kss.append(wk)
                    all_win_val.append(wv)
                    all_win_weights.append(ww)
        finally:
            if backup is not None:
                self.ema.restore(self.model, backup)

        targets_np = np.asarray(all_targets, dtype=np.float64)
        pred_kss_np = np.asarray(all_pred_kss, dtype=np.float64)
        metrics = compute_kss_metrics(targets_np, pred_kss_np, kss_min=self.cfg.kss_min, kss_max=self.cfg.kss_max)
        metrics.update(compute_window_kss_metrics(targets_np, all_win_kss, all_win_val, self.cfg.kss_min, self.cfg.kss_max))
        metrics["loss"] = total_loss / max(1, len(dataloader))
        metrics["time"] = time.time() - start_time

        samples = getattr(dataloader.dataset, "samples", [])
        per_dataset_metrics: Dict[str, Dict[str, float]] = {}
        if len(samples) == len(targets_np) and len(samples) > 0:
            ds_arr = np.array([str(s.get("dataset", "unknown")) for s in samples])
            for d_name in np.unique(ds_arr):
                idx_d = np.where(ds_arr == d_name)[0]
                d_m = compute_kss_metrics(targets_np[idx_d], pred_kss_np[idx_d], kss_min=self.cfg.kss_min, kss_max=self.cfg.kss_max)
                d_wm = compute_window_kss_metrics(
                    targets_np[idx_d],
                    [all_win_kss[i] for i in idx_d],
                    [all_win_val[i] for i in idx_d],
                    self.cfg.kss_min,
                    self.cfg.kss_max,
                )
                per_dataset_metrics[str(d_name)] = {
                    "mae": d_m["mae"],
                    "rmse": d_m["rmse"],
                    "within_1_acc": d_m["within_1_acc"],
                    "qwk": d_m["qwk"],
                    "auc": d_m["auc"],
                    "f1": d_m["f1"],
                    "win_mae": d_wm["win_mae"],
                    "win_qwk": d_wm["win_qwk"],
                    "num_samples": int(len(idx_d)),
                }
        metrics["per_dataset_metrics"] = per_dataset_metrics

        if return_raw:
            return metrics, targets_np, pred_kss_np, all_win_kss, all_win_val, all_win_weights
        return metrics

    def _log_tensorboard(self, epoch: int, train_m: Dict[str, float], val_m: Dict[str, float], lr: float) -> None:
        self.writer.add_scalar("Loss/Train", train_m["loss"], epoch)
        self.writer.add_scalar("Loss/Val", val_m["loss"], epoch)
        for comp in ("loss_clip_reg", "loss_window", "loss_consistency", "loss_smooth", "loss_boundary", "loss_rank", "loss_domain"):
            if comp in train_m:
                self.writer.add_scalar(f"Loss/{comp}", train_m[comp], epoch)

        self.writer.add_scalar("KSS_MAE/Train", train_m["mae"], epoch)
        self.writer.add_scalar("KSS_MAE/Val", val_m["mae"], epoch)
        self.writer.add_scalar("KSS_QWK/Train", train_m["qwk"], epoch)
        self.writer.add_scalar("KSS_QWK/Val", val_m["qwk"], epoch)
        self.writer.add_scalar("KSS_Within1/Val", val_m["within_1_acc"], epoch)
        self.writer.add_scalar("KSS_RegimeAcc/Val", val_m["regime_acc"], epoch)
        self.writer.add_scalar("Drowsy_AUC/Val", val_m["auc"], epoch)
        self.writer.add_scalar("Score/Val", val_m["val_score"], epoch)

        self.writer.add_scalar("Window_MAE/Train", train_m["win_mae"], epoch)
        self.writer.add_scalar("Window_MAE/Val", val_m["win_mae"], epoch)
        self.writer.add_scalar("Window_QWK/Val", val_m["win_qwk"], epoch)
        self.writer.add_scalar("Window_Drift/Val", val_m["win_drift"], epoch)
        self.writer.add_scalar("LR", lr, epoch)

        for d_name, d_m in val_m.get("per_dataset_metrics", {}).items():
            self.writer.add_scalar(f"KSS_MAE/Val_{d_name}", d_m["mae"], epoch)
            self.writer.add_scalar(f"KSS_QWK/Val_{d_name}", d_m["qwk"], epoch)
            self.writer.add_scalar(f"Window_MAE/Val_{d_name}", d_m["win_mae"], epoch)

    def train(self) -> Dict[str, float]:
        if self.start_epoch > self.cfg.epochs:
            test_m = self.evaluate_test()
            self.close()
            return test_m

        self.logger.info("\n>>> BẮT ĐẦU HUẤN LUYỆN LITEFAT_V1 DIRECT KSS <<<")
        for epoch in range(self.start_epoch, self.cfg.epochs + 1):
            train_m = self._train_epoch(epoch)
            val_m = self._evaluate_epoch(self.val_loader, split_name="val", epoch=epoch, use_ema=self.cfg.use_ema_eval)

            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            per_ds_str = " | ".join(
                f"{k}(MAE={v['mae']:.3f}, QWK={v['qwk']:.3f}, WinMAE={v['win_mae']:.3f})"
                for k, v in val_m.get("per_dataset_metrics", {}).items()
            )
            self.logger.info(
                f"Epoch [{epoch:02d}/{self.cfg.epochs:02d}]\n"
                f"  Train: Loss={train_m['loss']:.4f} | MAE={train_m['mae']:.4f} | QWK={train_m['qwk']:.4f} | "
                f"WinMAE={train_m['win_mae']:.4f} | Pred=[{train_m['pred_min']:.2f}..{train_m['pred_max']:.2f}]\n"
                f"  Val  : Loss={val_m['loss']:.4f} | MAE={val_m['mae']:.4f} | Within1={val_m['within_1_acc']*100:.1f}% | "
                f"QWK={val_m['qwk']:.4f} | AUC={val_m['auc']:.4f} | Score={val_m['val_score']:.4f} | "
                f"WinMAE={val_m['win_mae']:.4f} | WinQWK={val_m['win_qwk']:.4f} | Drift={val_m['win_drift']:.3f} | "
                f"Pred=[{val_m['pred_min']:.2f}..{val_m['pred_max']:.2f}]\n"
                f"  Val Per-Dataset: {per_ds_str or 'N/A'} | LR={current_lr:.2e} | Time={train_m['time']:.1f}s"
            )

            self._log_tensorboard(epoch, train_m, val_m, current_lr)
            self.history.append({"epoch": epoch, "train": train_m, "val": val_m, "lr": current_lr})

            cur_val_score = float(val_m["val_score"])
            is_new_best = cur_val_score > self.best_val_score
            if is_new_best:
                self.best_val_score = cur_val_score
                self.best_val_mae = float(val_m["mae"])
                self.best_val_f1 = float(val_m["f1"])
                self.best_epoch = epoch
                self.early_stop_counter = 0
            else:
                self.early_stop_counter += 1

            payload = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "ema_state_dict": self.ema.shadow,
                "ema_num_updates": self.ema.num_updates,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "best_epoch": self.best_epoch,
                "best_val_score": self.best_val_score,
                "best_val_mae": self.best_val_mae,
                "best_val_f1": self.best_val_f1,
                "early_stop_counter": self.early_stop_counter,
                "val_metrics": val_m,
                "train_metrics": train_m,
                "history": self.history,
                "config": self.cfg.to_dict(),
            }
            atomic_save(payload, self.save_dir / "last.pt")
            if self.cfg.save_freq > 0 and (epoch % self.cfg.save_freq == 0):
                atomic_save(payload, self.save_dir / f"epoch_{epoch:02d}.pt")
            if is_new_best:
                atomic_save(payload, self.save_dir / "best.pt")
                with open(self.save_dir / "best_metrics.json", "w", encoding="utf-8") as f:
                    json.dump({"best_epoch": epoch, "metrics": val_m}, f, indent=2)
                self.logger.info(
                    f"===> ĐÃ LƯU BEST.PT TẠI EPOCH {epoch} (Score={self.best_val_score:.4f} | MAE={self.best_val_mae:.4f})"
                )

            if self.early_stop_counter >= int(self.cfg.early_stop_patience):
                self.logger.info(f"===> DỪNG SỚM tại Epoch {epoch}.")
                break

        test_metrics = self.evaluate_test()
        self.close()
        return test_metrics

    def evaluate_test(self, checkpoint_path: Optional[str | Path] = None) -> Dict[str, Any]:
        ckpt_target = Path(checkpoint_path) if checkpoint_path is not None else (self.save_dir / "best.pt")
        if not ckpt_target.is_file():
            ckpt_target = self.save_dir / "last.pt"
        if not ckpt_target.is_file():
            return {}

        checkpoint = torch.load(ckpt_target, map_location=self.device, weights_only=False)
        eval_epoch = int(checkpoint.get("epoch", self.best_epoch))

        if self.cfg.use_ema_eval and "ema_state_dict" in checkpoint:
            sd = checkpoint["ema_state_dict"]
            if isinstance(sd, dict) and "shadow" in sd and isinstance(sd["shadow"], dict):
                sd = sd["shadow"]
            self.model.load_state_dict(sd, strict=False)
        elif "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)

        test_m, test_t, test_p, test_wk, test_wv, test_ww = self._evaluate_epoch(
            self.test_loader, split_name="test", return_raw=True, use_ema=False
        )
        self.logger.info(
            f"[TEST Ep {eval_epoch}] MAE={test_m['mae']:.4f} | RMSE={test_m['rmse']:.4f} | "
            f"W1={test_m['within_1_acc']*100:.2f}% | QWK={test_m['qwk']:.4f} | AUC={test_m['auc']:.4f} | "
            f"WinMAE={test_m['win_mae']:.4f} | WinQWK={test_m['win_qwk']:.4f} | Drift={test_m['win_drift']:.4f}"
        )

        test_samples = getattr(self.test_loader.dataset, "samples", [])
        per_sub_test: Dict[str, Dict[str, float]] = {}
        if len(test_samples) == len(test_t) and len(test_samples) > 0:
            test_ds_arr = np.array([str(s.get("dataset", "unknown")) for s in test_samples])
            test_sub_arr = np.array([str(s.get("subject_id", "unknown")) for s in test_samples])
            for sub_id in np.unique(test_sub_arr):
                m_s = (test_sub_arr == sub_id)
                s_ds = test_ds_arr[m_s][0]
                s_m = compute_kss_metrics(test_t[m_s], test_p[m_s], kss_min=self.cfg.kss_min, kss_max=self.cfg.kss_max)
                per_sub_test[f"{s_ds}:{sub_id}"] = {
                    "mae": s_m["mae"], "within_1_acc": s_m["within_1_acc"],
                    "qwk": s_m["qwk"], "auc": s_m["auc"], "num_samples": int(np.sum(m_s)),
                }

        output_payload = {
            "best_epoch": self.best_epoch if self.best_epoch > 0 else eval_epoch,
            "checkpoint": str(ckpt_target),
            "test_metrics": test_m,
            "per_subject_test": per_sub_test,
            "bootstrap_ci_95": self._compute_bootstrap_ci(test_t, test_p, test_samples),
        }
        with open(self.save_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(output_payload, f, indent=2)

        self._save_predictions_csv(
            self.save_dir / "test_predictions.csv",
            samples=test_samples, targets_np=test_t, pred_kss_np=test_p,
            win_kss_list=test_wk, win_val_list=test_wv, win_wt_list=test_ww,
        )

        if self.val_loader is not None and len(getattr(self.val_loader, "dataset", [])) > 0:
            _, val_t, val_p, val_wk, val_wv, val_ww = self._evaluate_epoch(
                self.val_loader, split_name="val", return_raw=True, use_ema=False
            )
            self._save_predictions_csv(
                self.save_dir / "val_predictions.csv",
                samples=getattr(self.val_loader.dataset, "samples", []),
                targets_np=val_t, pred_kss_np=val_p,
                win_kss_list=val_wk, win_val_list=val_wv, win_wt_list=val_ww,
            )

        return test_m

    def _save_predictions_csv(
            self,
            out_path: Path,
            samples: List[Dict[str, Any]],
            targets_np: np.ndarray,
            pred_kss_np: np.ndarray,
            win_kss_list: List[np.ndarray],
            win_val_list: List[np.ndarray],
            win_wt_list: List[np.ndarray],
    ) -> None:
        drowsy_probs = kss_to_drowsy_prob(pred_kss_np)
        min_int = int(round(self.cfg.kss_min))
        max_int = int(round(self.cfg.kss_max))
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "index", "key", "dataset", "subject_id", "video_id",
                "target_kss", "pred_kss", "abs_err", "pred_kss_int", "drowsy_prob",
                "num_windows", "window_kss_mean", "window_kss_seq", "window_weights_seq",
            ])
            for i in range(len(targets_np)):
                s = samples[i] if i < len(samples) else {}
                t_val = float(targets_np[i])
                p_val = float(pred_kss_np[i])
                p_int = int(np.clip(np.rint(p_val), min_int, max_int))
                vmask = np.asarray(win_val_list[i], dtype=bool)
                w_vals = np.asarray(win_kss_list[i], dtype=np.float64)[vmask]
                w_wts = np.asarray(win_wt_list[i], dtype=np.float64)[vmask]
                w_mean = float(np.mean(w_vals)) if w_vals.size > 0 else p_val
                w_seq_str = "|".join(f"{v:.4f}" for v in w_vals.tolist())
                w_wt_str = "|".join(f"{v:.4f}" for v in w_wts.tolist())
                writer.writerow([
                    i, str(s.get("key", "")), str(s.get("dataset", "")), str(s.get("subject_id", "")),
                    str(s.get("video_id", "")), f"{t_val:.4f}", f"{p_val:.4f}", f"{abs(p_val - t_val):.4f}",
                    p_int, f"{float(drowsy_probs[i]):.6f}", int(w_vals.size), f"{w_mean:.4f}", w_seq_str, w_wt_str,
                ])

    def _compute_bootstrap_ci(
            self,
            targets_np: np.ndarray,
            pred_kss_np: np.ndarray,
            samples: List[Dict[str, Any]],
            n_boot: int = 1000,
    ) -> Dict[str, Any]:
        n = len(targets_np)
        if n == 0:
            return {}
        drowsy_probs = kss_to_drowsy_prob(pred_kss_np)
        min_int = int(round(self.cfg.kss_min))
        max_int = int(round(self.cfg.kss_max))
        rng = np.random.default_rng(int(self.cfg.seed))

        def _boot_slice(mask: np.ndarray) -> Dict[str, Any]:
            y, p, pr = targets_np[mask], pred_kss_np[mask], drowsy_probs[mask]
            m_n = len(y)
            if m_n == 0:
                return {}
            maes, qwks, aucs = [], [], []
            for _ in range(n_boot):
                idx = rng.integers(0, m_n, size=m_n)
                yb, pb, prb = y[idx], p[idx], pr[idx]
                maes.append(float(np.mean(np.abs(pb - yb))))
                qwks.append(quadratic_weighted_kappa(yb, pb, min_rating=min_int, max_rating=max_int))
                ybin = (yb >= 7.0).astype(int)
                if len(np.unique(ybin)) > 1:
                    aucs.append(binary_auc(ybin, prb))
            return {
                "n": int(m_n), "n_boot": int(n_boot),
                "mae": [float(x) for x in np.percentile(maes, [2.5, 97.5])],
                "qwk": [float(x) for x in np.percentile(qwks, [2.5, 97.5])],
                "auc": [float(x) for x in np.percentile(aucs, [2.5, 97.5])] if aucs else None,
            }

        res: Dict[str, Any] = {"overall": _boot_slice(np.ones(n, dtype=bool)), "per_dataset": {}}
        if len(samples) == n:
            ds_arr = np.array([str(s.get("dataset", "unknown")) for s in samples])
            for d_name in np.unique(ds_arr):
                res["per_dataset"][str(d_name)] = _boot_slice(ds_arr == d_name)
        return res

    def _write_run_meta(self) -> None:
        repo_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
        git_commit = None
        try:
            r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True, timeout=3)
            if r.returncode == 0:
                git_commit = r.stdout.strip()
        except Exception:
            pass
        meta = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "model_class": "LiteFatV1Direct",
            "git_commit": git_commit,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "seed": int(self.cfg.seed),
            "config": self.cfg.to_dict(),
        }
        with open(self.save_dir / "run_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def close(self) -> None:
        if hasattr(self, "writer") and self.writer is not None:
            try:
                self.writer.close()
            except Exception:
                pass
        if hasattr(self, "logger") and self.logger is not None:
            for h in list(self.logger.handlers):
                try:
                    h.close()
                except Exception:
                    pass
                self.logger.removeHandler(h)


def main() -> None:
    """Điểm vào điều phối hoàn toàn qua TrainConfig trong config.py (không dùng CLI)."""
    config = TrainConfig()
    if config.run_mode == "debug":
        LiteFatDebugger(config).run_all()
    elif config.run_mode == "overfit":
        LiteFatDebugger(config).run_overfit_batch()
    elif config.run_mode == "eval":
        trainer = LiteFatTrainerV2(config)
        trainer.evaluate_test()
        trainer.close()
    else:
        trainer = LiteFatTrainerV2(config)
        trainer.train()


if __name__ == "__main__":
    main()
