"""Pixel-level reddish-brown dust segmentation on a warped solar panel.

Uses CIE LAB (a*, b*) and normalized BGR chromaticity relative to the
panel's own clean blue-cell baseline, making it invariant to global
brightness, shadows, and warm/cool lighting shifts.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DustConfig:
    """Tunable thresholds for reddish-brown/tan dust segmentation."""
    border_margin: int = 10
    ref_percentile: float = 5.0
    delta_rb_thresh: float = 0.095
    delta_rb_scale: float = 0.26
    delta_b_thresh: float = 6.5
    delta_b_scale: float = 20.0
    delta_a_thresh: float = 2.0
    delta_a_scale: float = 16.0
    w_rb: float = 0.60
    w_b: float = 0.40
    w_a: float = 0.15
    strong_thresh: float = 0.37
    weak_thresh: float = 0.27
    grow_kernel: int = 9
    close_kernel: int = 5
    open_kernel: int = 3
    dark_l_frac: float = 0.42
    grid_bright_offset: float = 8.0
    grid_s_max: int = 55
    exclude_grid: bool = True
    grid_inherit_surrounding: bool = False
    filter_warm_dust: bool = False


@dataclass
class DustResult:
    mask: np.ndarray          # uint8 (0 or 255) binary dust mask
    score_map: np.ndarray     # float32 [0, 1] soft dust likelihood
    dust_pct: float           # percentage of panel pixels covered by dust
    grid_mask: np.ndarray     # uint8 (0 or 255) detected white gridlines


def normalize_panel_brightness(warped_bgr: np.ndarray, target_mean: float = 120.0, target_std: float = 45.0) -> np.ndarray:
    """Normalize panel luminance (LAB L*) and white balance so Before and After share consistent lighting."""
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    # Neutralize lighting color cast using bright low-saturation pixels (white gridlines)
    p85_l = float(np.percentile(l_ch, 85))
    wb_mask = (l_ch >= p85_l) & (hsv[:, :, 1] < 50)
    if int(np.count_nonzero(wb_mask)) >= 50:
        da = float(np.median(lab[:, :, 1][wb_mask])) - 128.0
        db = float(np.median(lab[:, :, 2][wb_mask])) - 128.0
        lab[:, :, 1] = np.clip(lab[:, :, 1] - da, 0.0, 255.0)
        lab[:, :, 2] = np.clip(lab[:, :, 2] - db, 0.0, 255.0)
    mean = float(l_ch.mean())
    std = max(float(l_ch.std()), 1.0)
    lab[:, :, 0] = np.clip((l_ch - mean) * (target_std / std) + target_mean, 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def detect_white_grid(warped_bgr: np.ndarray, cfg: DustConfig | None = None) -> np.ndarray:
    """Detect printed white/silver gridlines & dots, even inside shadows."""
    c = cfg or DustConfig()
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
    s = hsv[:, :, 1]
    l_ch = lab[:, :, 0].astype(np.float32)
    a_off = np.abs(lab[:, :, 1].astype(np.int16) - 128)
    b_off = np.abs(lab[:, :, 2].astype(np.int16) - 128)
    local_l = cv2.GaussianBlur(l_ch, (21, 21), 0)
    brighter_local = l_ch > (local_l + c.grid_bright_offset)
    neutral_raw = ((s < c.grid_s_max) & (a_off < 12) & (b_off < 14) & brighter_local).astype(np.uint8) * 255
    opened = cv2.morphologyEx(neutral_raw, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return cv2.subtract(neutral_raw, opened)


def detect_reddish_dust(
    warped_bgr: np.ndarray,
    border_margin: int | None = None,
    config: DustConfig | None = None,
) -> DustResult:
    """Segment reddish-brown dust on a perspective-corrected solar panel."""
    if warped_bgr is None or warped_bgr.size == 0:
        raise ValueError("Empty panel image passed to detect_reddish_dust")

    cfg = config or DustConfig()
    margin = cfg.border_margin if border_margin is None else border_margin

    blurred = cv2.GaussianBlur(warped_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_ch, g_ch, r_ch = cv2.split(blurred.astype(np.float32))

    # Normalized redness-vs-blueness (shadow/exposure invariant)
    rgb_sum = b_ch + g_ch + r_ch + 1e-3
    rb_norm = (r_ch - b_ch) / rgb_sum

    a_val = lab[:, :, 1] - 128.0
    b_val = lab[:, :, 2] - 128.0

    grid_mask = detect_white_grid(warped_bgr, cfg)
    valid_cells = (grid_mask == 0) if cfg.exclude_grid else np.ones(warped_bgr.shape[:2], dtype=bool)
    if not np.any(valid_cells):
        valid_cells = np.ones(warped_bgr.shape[:2], dtype=bool)

    # Estimate the clean blue-cell baseline in this photo's lighting (5th percentile
    # so even heavily dusted panels still anchor to their cleanest blue cells).
    ref_rb = float(np.clip(np.percentile(rb_norm[valid_cells], cfg.ref_percentile), -0.70, -0.20))
    ref_b = float(np.clip(np.percentile(b_val[valid_cells], cfg.ref_percentile), -42.0, -10.0))
    ref_a = float(np.clip(np.percentile(a_val[valid_cells], cfg.ref_percentile), -12.0, 10.0))

    delta_rb = rb_norm - ref_rb
    delta_b = b_val - ref_b
    delta_a = a_val - ref_a

    # Combine relative shifts toward reddish-brown or greyish-tan dust:
    # (delta_rb, delta_b) capture both red-brown and neutral/tan dust; delta_a adds a bonus for redder dust.
    s_rb = np.clip((delta_rb - cfg.delta_rb_thresh) / max(cfg.delta_rb_scale, 1e-4), 0.0, 1.0)
    s_b = np.clip((delta_b - cfg.delta_b_thresh) / max(cfg.delta_b_scale, 1e-4), 0.0, 1.0)
    s_a = np.clip((delta_a - cfg.delta_a_thresh) / max(cfg.delta_a_scale, 1e-4), 0.0, 1.0)
    raw_score = np.clip(cfg.w_rb * s_rb + cfg.w_b * s_b + cfg.w_a * s_a, 0.0, 1.0)

    if cfg.filter_warm_dust:
        hsv_b = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        s_val = hsv_b[:, :, 1]
        l_val = lab[:, :, 0]
        warm_dust = (b_val >= 1.0) | ((rb_norm >= 0.01) & (a_val >= 0.0))
        neutral_white = (l_val > 155.0) & (s_val < 38) & (b_val < 2.0) & (np.abs(a_val) < 8.0)
        color_ok = warm_dust & (~neutral_white)
    else:
        color_ok = np.ones(warped_bgr.shape[:2], dtype=bool)

    strong = (raw_score >= cfg.strong_thresh) & color_ok
    if ref_rb > -0.30 and cfg.grow_kernel > 0:
        # On lower-saturation real panels, grow patchy dust (>= weak_thresh) within grow_kernel of strong seeds.
        k_grow = cfg.grow_kernel | 1
        near_strong = cv2.dilate(strong.astype(np.uint8), np.ones((k_grow, k_grow), np.uint8)) > 0
        binary = (strong | (near_strong & (raw_score >= cfg.weak_thresh) & color_ok)).astype(np.uint8) * 255
    else:
        binary = strong.astype(np.uint8) * 255

    # Fill tiny 1-px grain pinholes inside dust patches, then drop isolated 1-2 px speckles
    if cfg.close_kernel > 0:
        k_close = cfg.close_kernel | 1
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    if cfg.open_kernel > 0:
        k_open = cfg.open_kernel | 1
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))

    # Exclude deeply-shadowed dark blue clean cells, optional gridlines, and outer panel rim
    p75_l = float(np.percentile(lab[:, :, 0][valid_cells], 75))
    wet_or_dark_clean = (lab[:, :, 0] < cfg.dark_l_frac * p75_l) & (rb_norm < -0.15) & (b_val < -5.0)
    binary[wet_or_dark_clean] = 0
    if cfg.grid_inherit_surrounding:
        # Gridlines take the dust/clean label of their surrounding non-grid surface
        non_grid = (grid_mask == 0).astype(np.float32)
        dust_ng = ((binary > 0) & (grid_mask == 0)).astype(np.float32)
        k = np.ones((15, 15), dtype=np.float32)
        ng_sum = cv2.filter2D(non_grid, -1, k)
        dust_sum = cv2.filter2D(dust_ng, -1, k)
        grid_is_dust = (grid_mask > 0) & (ng_sum > 0) & ((dust_sum / np.maximum(ng_sum, 1.0)) >= 0.45)
        binary[grid_mask > 0] = 0
        binary[grid_is_dust] = 255
    elif cfg.exclude_grid:
        binary[grid_mask > 0] = 0

    if margin > 0 and min(binary.shape[:2]) > 4 * margin:
        binary[:margin, :] = 0
        binary[-margin:, :] = 0
        binary[:, :margin] = 0
        binary[:, -margin:] = 0

    dust_pct = float(np.count_nonzero(binary)) / float(binary.size) * 100.0
    return DustResult(
        mask=binary,
        score_map=raw_score.astype(np.float32),
        dust_pct=round(dust_pct, 2),
        grid_mask=grid_mask,
    )
