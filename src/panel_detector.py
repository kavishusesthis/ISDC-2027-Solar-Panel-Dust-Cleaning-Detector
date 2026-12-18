"""Automatic solar panel corner detector and perspective warper.

Combines blue solar-cell color cues (HSV + LAB) with edge/contour geometry
to locate the 4 corners of the flex-banner panel without user clicks.
Refuses to guess if the panel is missing or unreliable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class PanelConfig:
    """Tunable thresholds for automatic solar panel detection."""
    blue_b_minus_r: int = 4
    hsv_h_min: int = 80
    hsv_h_max: int = 142
    hsv_s_min: int = 20
    hsv_v_min: int = 20
    lab_b_max: int = 125
    min_area_frac: float = 0.010
    max_area_frac: float = 0.96
    min_side_px: float = 24.0
    max_aspect: float = 3.2
    min_angle_deg: float = 58.0
    max_angle_deg: float = 126.0
    min_opp_ratio: float = 0.52
    min_solidity: float = 0.70
    require_grid: bool = True
    blue_frac_min: float = 0.008
    blue_recall_min: float = 0.45
    blue_precision_min: float = 0.09
    frame_support_min: float = 0.40
    edge_support_min: float = 0.45
    cell_frac_min: float = 0.28
    trim_white_frame: bool = True
    allow_full_frame: bool = False
    full_frame_cell_frac_min: float = 0.60


@dataclass
class PanelDetection:
    found: bool
    corners: np.ndarray | None  # (4, 2) float32: tl, tr, br, bl in input image coords
    warped: np.ndarray | None   # top-down BGR image of the panel
    confidence: float
    reason: str


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points clockwise: top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    # Sort clockwise in image coords (y grows downward => increasing atan2)
    cw = pts[np.argsort(angles)]
    # Rotate so top-left (smallest x + y) is first
    tl_idx = int(np.argmin(cw.sum(axis=1)))
    return np.roll(cw, -tl_idx, axis=0)


def _blue_panel_mask(bgr: np.ndarray, cfg: PanelConfig) -> np.ndarray:
    """Detect blue/charcoal solar-cell pixels even under shadows or warm/cool lighting."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    b, g, r = cv2.split(bgr)
    # Blue cells have B > R (unlike reddish-brown ground/dust where R > B)
    b_dom = (b.astype(np.int16) - r.astype(np.int16)) > cfg.blue_b_minus_r

    # HSV blue/cyan range (tolerant to dim/bright lighting)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hsv_blue = (h >= cfg.hsv_h_min) & (h <= cfg.hsv_h_max) & (s >= cfg.hsv_s_min) & (v >= cfg.hsv_v_min)

    # LAB b* < lab_b_max indicates cool/blue shift
    lab_blue = lab[:, :, 2] < cfg.lab_b_max

    mask = ((hsv_blue & b_dom) | (lab_blue & b_dom)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask


def _local_white_frame_mask(bgr: np.ndarray, blur_k: int = 25) -> np.ndarray:
    """Detect white/silver panel frame using local brightness contrast (shadow & sunlight invariant)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    s_ch = hsv[:, :, 1]
    a_off = np.abs(lab[:, :, 1].astype(np.int16) - 128)
    b_off = np.abs(lab[:, :, 2].astype(np.int16) - 128)
    local_l = cv2.GaussianBlur(l_ch, (blur_k, blur_k), 0)
    mask = (
        (l_ch > (local_l + 15.0)) & (l_ch > 110.0) & (s_ch < 42) & (a_off < 11) & (b_off < 11)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def _white_frame_mask(
    bgr: np.ndarray,
    l_min: int = 165,
    open_k: int = 7,
    s_max: int = 40,
    ab_max: int = 11,
) -> np.ndarray:
    """Detect bright neutral aluminum/white panel frames."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    s_ch = hsv[:, :, 1]
    a_off = np.abs(lab[:, :, 1].astype(np.int16) - 128)
    b_off = np.abs(lab[:, :, 2].astype(np.int16) - 128)
    mask = ((l_ch > l_min) & (s_ch < s_max) & (a_off < ab_max) & (b_off < ab_max)).astype(np.uint8) * 255
    # Remove thin internal gridlines while preserving outer panel frames
    if open_k > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return mask


def _is_valid_quad(quad: np.ndarray, img_h: int, img_w: int, cfg: PanelConfig) -> tuple[bool, str]:
    """Check geometric sanity of a 4-point quadrilateral."""
    rect = order_corners(quad)
    area = float(cv2.contourArea(rect))
    img_area = float(img_h * img_w)
    if area < cfg.min_area_frac * img_area:
        return False, "quad_too_small"
    if area > cfg.max_area_frac * img_area:
        return False, "quad_too_large"
    if not cv2.isContourConvex(rect.astype(np.int32)):
        return False, "quad_not_convex"

    # Side lengths and aspect ratio (rulebook: 0.4m - 1.0m each side => max ~2.5:1)
    w_top = float(np.linalg.norm(rect[1] - rect[0]))
    w_bot = float(np.linalg.norm(rect[2] - rect[3]))
    h_right = float(np.linalg.norm(rect[2] - rect[1]))
    h_left = float(np.linalg.norm(rect[3] - rect[0]))

    avg_w = 0.5 * (w_top + w_bot)
    avg_h = 0.5 * (h_right + h_left)
    if min(avg_w, avg_h) < cfg.min_side_px:
        return False, "quad_too_narrow"

    aspect = max(avg_w, avg_h) / max(min(avg_w, avg_h), 1e-6)
    if aspect > cfg.max_aspect:
        return False, "bad_aspect_ratio"

    # Opposite side length ratios (relax when a corner is clipped at the image border)
    touches_border = bool(
        np.any((rect[:, 0] <= 3.0) | (rect[:, 0] >= img_w - 4.0) | (rect[:, 1] <= 3.0) | (rect[:, 1] >= img_h - 4.0))
    )
    min_opp = 0.35 if touches_border else cfg.min_opp_ratio
    opp_w = min(w_top, w_bot) / max(w_top, w_bot, 1e-6)
    opp_h = min(h_right, h_left) / max(h_right, h_left, 1e-6)
    if min(opp_w, opp_h) < min_opp:
        return False, "bad_opposite_sides"

    # Interior corner angles (relax slightly when a corner is clipped at the image border)
    min_ang = 45.0 if touches_border else cfg.min_angle_deg
    max_ang = 135.0 if touches_border else cfg.max_angle_deg
    for i in range(4):
        v1 = rect[(i - 1) % 4] - rect[i]
        v2 = rect[(i + 1) % 4] - rect[i]
        cos_a = float(np.dot(v1, v2)) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6)
        ang = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
        if ang < min_ang or ang > max_ang:
            return False, "bad_corner_angles"

    return True, "ok"


def _has_grid_pattern(bgr: np.ndarray, quad: np.ndarray, require_both_axes: bool = False) -> bool:
    """Check whether the warped candidate quad contains a regular solar-cell grid pattern."""
    warped = warp_panel(bgr, quad, target_size=(200, 160))
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    _, otsu = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h_open = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (14, 1)))
    v_open = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 12)))
    hp = h_open.mean(axis=1) / 255.0
    vp = v_open.mean(axis=0) / 255.0
    h_peaks = sum(1 for i in range(4, 156) if hp[i] > 0.045 and hp[i] >= hp[i - 1] and hp[i] >= hp[i + 1])
    v_peaks = sum(1 for i in range(4, 196) if vp[i] > 0.045 and vp[i] >= vp[i - 1] and vp[i] >= vp[i + 1])
    if require_both_axes:
        return h_peaks >= 2 and v_peaks >= 2
    return (h_peaks >= 5) or (v_peaks >= 5) or (h_peaks >= 2 and v_peaks >= 2)


def _intersect_lines(l1: tuple[float, float, float, float], l2: tuple[float, float, float, float]) -> np.ndarray | None:
    """Intersect two lines given as (vx, vy, x0, y0)."""
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    dx, dy = x2 - x1, y2 - y1
    t = (dx * (-vy2) - dy * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def _fit_quad_from_white_frame_lines(contour: np.ndarray, white_frame: np.ndarray) -> np.ndarray:
    """Fit a line to each of the 4 white-frame sides and intersect them for exact corners."""
    box = order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))

    # Collect white-frame pixels near this contour
    c_mask = np.zeros(white_frame.shape, dtype=np.uint8)
    cv2.drawContours(c_mask, [cv2.convexHull(contour)], -1, 255, thickness=12)
    ys, xs = np.where((white_frame > 0) & (c_mask > 0))
    if len(xs) < 20:
        return _fit_quad_from_contour(contour)

    pts = np.column_stack([xs, ys]).astype(np.float32)

    # Distance from each point to each of the 4 box edges
    edge_dists = []
    edge_proj = []
    for i in range(4):
        p0, p1 = box[i], box[(i + 1) % 4]
        v = p1 - p0
        length = float(np.linalg.norm(v))
        if length < 1e-3:
            return _fit_quad_from_contour(contour)
        u = v / length
        rel = pts - p0
        proj = (rel @ u) / length  # [0, 1] along edge
        perp = np.abs(rel[:, 0] * (-u[1]) + rel[:, 1] * u[0])
        edge_dists.append(perp)
        edge_proj.append(proj)

    dists_mat = np.column_stack(edge_dists)  # (N, 4)
    nearest_edge = np.argmin(dists_mat, axis=1)

    lines: list[tuple[float, float, float, float]] = []
    for i in range(4):
        p0, p1 = box[i], box[(i + 1) % 4]
        v = p1 - p0
        length = float(np.linalg.norm(v))
        # Use points assigned to edge i, away from the corners (0.12..0.88) and within 10px
        sel = (nearest_edge == i) & (edge_proj[i] >= 0.12) & (edge_proj[i] <= 0.88) & (dists_mat[:, i] <= 12.0)
        if int(np.count_nonzero(sel)) >= 8:
            vx, vy, x0, y0 = cv2.fitLine(pts[sel], cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            lines.append((float(vx), float(vy), float(x0), float(y0)))
        else:
            u = v / max(length, 1e-6)
            lines.append((float(u[0]), float(u[1]), float(p0[0]), float(p0[1])))

    corners = []
    for i in range(4):
        pt = _intersect_lines(lines[(i - 1) % 4], lines[i])
        if pt is None or not np.all(np.isfinite(pt)):
            return _fit_quad_from_contour(contour)
        corners.append(pt)

    quad = order_corners(np.array(corners, dtype=np.float32))
    # Sanity check: fitted quad must be convex and shouldn't explode far outside the box
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return _fit_quad_from_contour(contour)
    if cv2.contourArea(quad) > 2.2 * max(cv2.contourArea(box), 1.0):
        return _fit_quad_from_contour(contour)
    return quad


def _fit_quad_from_contour(contour: np.ndarray) -> np.ndarray:
    """Fit a 4-corner polygon to a contour, falling back to minAreaRect."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05, 0.06, 0.015):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_corners(approx.reshape(4, 2))
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    return order_corners(box)


def draw_panel_overlay(bgr: np.ndarray, panel: PanelDetection) -> np.ndarray:
    """Draw the detected panel quad and corners onto the original image."""
    vis = bgr.copy()
    if not panel.found or panel.corners is None:
        return vis

    pts = panel.corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [pts], True, (0, 255, 120), 3, cv2.LINE_AA)

    for label, pt in zip(("TL", "TR", "BR", "BL"), panel.corners):
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(vis, (cx, cy), 6, (0, 220, 255), -1)
        cv2.putText(vis, label, (cx + 8, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
    return vis


def warp_panel(bgr: np.ndarray, corners: np.ndarray, target_size: tuple[int, int] | None = None) -> np.ndarray:
    """Warp the detected panel quad to a flat top-down view."""
    rect = order_corners(corners)
    (tl, tr, br, bl) = rect

    if target_size is None:
        w_a = float(np.linalg.norm(br - bl))
        w_b = float(np.linalg.norm(tr - tl))
        h_a = float(np.linalg.norm(tr - br))
        h_b = float(np.linalg.norm(tl - bl))
        out_w = max(200, int(round(max(w_a, w_b))))
        out_h = max(200, int(round(max(h_a, h_b))))
    else:
        out_w, out_h = target_size

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(bgr, H, (out_w, out_h), flags=cv2.INTER_LINEAR)


def _trim_white_frame(
    bgr: np.ndarray,
    corners: np.ndarray,
    warped: np.ndarray,
    target_size: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop inward past any white/silver outer frame so only the solar-cell area remains."""
    h, w = warped.shape[:2]
    wf_mask = cv2.bitwise_or(_white_frame_mask(warped), _local_white_frame_mask(warped, blur_k=25))
    wf = (wf_mask > 0).astype(np.float32)

    max_y = int(0.16 * h)
    max_x = int(0.16 * w)
    x0, x1 = int(0.10 * w), int(0.90 * w)
    y0, y1 = int(0.10 * h), int(0.90 * h)

    def _find_inner_edge(scores: np.ndarray) -> int:
        # Find the deepest border index (from 0 inward) that is part of a thick white frame strip
        hits = np.where(scores >= 0.50)[0]
        if len(hits) < 8:
            return 0
        return min(int(hits[-1]) + 3, len(scores))

    top_trim = _find_inner_edge(wf[:max_y, x0:x1].mean(axis=1))
    bot_trim = _find_inner_edge(wf[h - max_y : h, x0:x1][::-1].mean(axis=1))
    left_trim = _find_inner_edge(wf[y0:y1, :max_x].mean(axis=0))
    right_trim = _find_inner_edge(wf[y0:y1, w - max_x : w][:, ::-1].mean(axis=0))

    if top_trim == 0 and bot_trim == 0 and left_trim == 0 and right_trim == 0:
        return corners, warped

    nx0, nx1 = float(left_trim), float(w - 1 - right_trim)
    ny0, ny1 = float(top_trim), float(h - 1 - bot_trim)
    if (nx1 - nx0) < 0.6 * w or (ny1 - ny0) < 0.6 * h:
        return corners, warped

    rect = order_corners(corners)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H_inv = cv2.getPerspectiveTransform(dst, rect)
    inner_pts = np.array([[[nx0, ny0]], [[nx1, ny0]], [[nx1, ny1]], [[nx0, ny1]]], dtype=np.float32)
    new_corners = order_corners(cv2.perspectiveTransform(inner_pts, H_inv).reshape(4, 2))
    new_warped = warp_panel(bgr, new_corners, target_size=target_size)
    return new_corners, new_warped


def detect_panel(
    bgr: np.ndarray,
    target_size: tuple[int, int] | None = (600, 480),
    config: PanelConfig | None = None,
) -> PanelDetection:
    """Automatically detect the solar panel and return its 4 corners and warped view."""
    if bgr is None or bgr.size == 0:
        return PanelDetection(False, None, None, 0.0, "empty_image")

    cfg = config or PanelConfig()
    orig_h, orig_w = bgr.shape[:2]
    scale = 600.0 / max(orig_h, orig_w)
    if scale < 1.0:
        small = cv2.resize(bgr, (int(round(orig_w * scale)), int(round(orig_h * scale))))
    else:
        scale = 1.0
        small = bgr.copy()

    sh, sw = small.shape[:2]
    blue_mask = _blue_panel_mask(small, cfg)
    wf_local_25 = _local_white_frame_mask(small, blur_k=25)
    wf_local_41 = _local_white_frame_mask(small, blur_k=41)
    wf_bright = _white_frame_mask(small, l_min=205, open_k=3)
    white_frame = cv2.bitwise_or(wf_local_25, wf_bright)
    blue_frac_total = float(np.count_nonzero(blue_mask)) / float(blue_mask.size)

    # Merge nearby blue solar cells across dust bands and white gridlines
    k_close = max(15, int(round(min(sh, sw) * 0.06)) | 1)
    merged = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))

    candidates: list[np.ndarray] = []

    def _add_candidate(q: np.ndarray, contour: np.ndarray | None = None, check_solidity: bool = True) -> None:
        if contour is not None and check_solidity:
            c_area = float(cv2.contourArea(contour))
            h_area = float(cv2.contourArea(cv2.convexHull(contour)))
            if h_area > 0 and (c_area / h_area) < cfg.min_solidity:
                return
        ok, _ = _is_valid_quad(q, sh, sw, cfg)
        if ok:
            candidates.append(q)

    # Candidate 1: Quadrilateral(s) from the merged blue region
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        _add_candidate(_fit_quad_from_contour(largest), largest)
        sig = [c for c in contours if cv2.contourArea(c) >= 0.005 * sh * sw]
        if len(sig) > 1:
            _add_candidate(_fit_quad_from_contour(np.vstack(sig)))

    # Candidate 2: Bright/white panel frame contours (tight 25x25 + shadow-bridging 41x41 + bright-white)
    for wf_mask, close_k in ((wf_local_25, 9), (wf_local_41, 13), (wf_bright, 13)):
        wf_closed = cv2.morphologyEx(wf_mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
        f_contours, _ = cv2.findContours(wf_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(f_contours, key=lambda cnt: cv2.contourArea(cv2.convexHull(cnt)), reverse=True)[:12]:
            if cv2.contourArea(cv2.convexHull(c)) < cfg.min_area_frac * sh * sw:
                continue
            _add_candidate(_fit_quad_from_white_frame_lines(c, wf_mask), c, check_solidity=False)
            _add_candidate(_fit_quad_from_contour(c), c, check_solidity=False)

    # Candidate 3: Edge-based quads (sharper corners)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (5, 5), 0)
    edge_union = np.zeros((sh, sw), dtype=np.uint8)
    for lo, hi in ((40, 140), (60, 180)):
        edges = cv2.Canny(blur, lo, hi)
        edge_union = cv2.bitwise_or(edge_union, edges)
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        e_contours, _ = cv2.findContours(closed_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(e_contours, key=cv2.contourArea, reverse=True)[:12]:
            if cv2.contourArea(c) < cfg.min_area_frac * sh * sw:
                continue
            _add_candidate(_fit_quad_from_contour(c), c)

    edge_band = cv2.dilate(edge_union, np.ones((7, 7), np.uint8), iterations=1) > 0
    total_blue = float(np.count_nonzero(blue_mask))

    # Neutral/dark solar-cell mask (charcoal/slate cells, even under warm light or light dust)
    b_ch, g_ch, r_ch = cv2.split(small.astype(np.int16))
    cell_like = ((blue_mask > 0) | (((b_ch - r_ch) >= -14) & (gray < 155))).astype(np.uint8)

    best_quad = None
    best_score = -1.0

    for q in candidates:
        q_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillConvexPoly(q_mask, q.astype(np.int32), 255)
        q_area = float(np.count_nonzero(q_mask))
        if q_area <= 0:
            continue

        # Boundary support: how well do the 4 edges align with image edges / white frame?
        border_mask = np.zeros((sh, sw), dtype=np.uint8)
        cv2.polylines(border_mask, [q.astype(np.int32)], True, 255, thickness=5)
        b_pixels = border_mask > 0
        edge_support = float(np.count_nonzero(edge_band & b_pixels)) / max(float(np.count_nonzero(b_pixels)), 1.0)
        frame_support = float(np.count_nonzero((white_frame > 0) & b_pixels)) / max(float(np.count_nonzero(b_pixels)), 1.0)

        inside_blue = float(np.count_nonzero((blue_mask > 0) & (q_mask > 0)))
        blue_recall = inside_blue / max(total_blue, 1.0)
        blue_precision = inside_blue / q_area

        # Interior cell-like fraction (rejects pure reddish-brown dirt/rocks)
        cell_frac = float(np.count_nonzero((cell_like > 0) & (q_mask > 0))) / q_area

        has_blue_evidence = (blue_frac_total >= cfg.blue_frac_min) and (
            (blue_recall >= cfg.blue_recall_min and blue_precision >= cfg.blue_precision_min)
            or (blue_recall >= 0.25 and blue_precision >= 0.25)
        )
        has_frame_evidence = (
            (frame_support >= cfg.frame_support_min)
            and (edge_support >= cfg.edge_support_min)
            and (cell_frac >= cfg.cell_frac_min)
        )

        if not (has_blue_evidence or has_frame_evidence):
            continue

        if cfg.require_grid and not _has_grid_pattern(small, q, require_both_axes=(frame_support < 0.25)):
            continue

        # Per-edge white-frame presence check
        edge_wf_scores: list[float] = []
        q_int = q.astype(np.int32)
        for ei in range(4):
            e_mask = np.zeros((sh, sw), dtype=np.uint8)
            cv2.line(e_mask, tuple(q_int[ei]), tuple(q_int[(ei + 1) % 4]), 255, thickness=7)
            ep = e_mask > 0
            edge_wf_scores.append(
                float(np.count_nonzero((white_frame > 0) & ep)) / max(float(np.count_nonzero(ep)), 1.0)
            )
        min_edge_wf = min(edge_wf_scores)

        if has_blue_evidence:
            prec_norm = min(blue_precision / 0.18, 1.0)
            score = (
                0.25 * blue_recall
                + 0.15 * prec_norm
                + 0.15 * cell_frac
                + 0.15 * edge_support
                + 0.20 * frame_support
                + 0.10 * min_edge_wf
            )
        else:
            score = 0.40 * edge_support + 0.30 * frame_support + 0.15 * min_edge_wf + 0.15 * cell_frac

        # Penalize confidence if any edge lacks white-frame support when frame is present
        if frame_support >= 0.20 and min_edge_wf < 0.15:
            score *= 0.80 + 0.20 * (min_edge_wf / 0.15)

        if score > best_score:
            best_score = score
            best_quad = q

    if best_quad is None:
        if cfg.allow_full_frame and blue_frac_total >= cfg.blue_frac_min:
            full_cell_frac = float(np.count_nonzero(cell_like)) / float(cell_like.size)
            if full_cell_frac >= cfg.full_frame_cell_frac_min:
                full_quad = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)
                corners_orig = order_corners(full_quad / scale)
                warped = warp_panel(bgr, corners_orig, target_size=target_size)
                conf = float(np.clip(0.50 * full_cell_frac + 0.50 * min(blue_frac_total / 0.05, 1.0), 0.0, 1.0))
                return PanelDetection(
                    found=True,
                    corners=corners_orig,
                    warped=warped,
                    confidence=round(conf, 3),
                    reason="ok_full_frame",
                )
        reason = "no_blue_panel_region" if blue_frac_total < cfg.blue_frac_min else "low_panel_evidence"
        return PanelDetection(False, None, None, 0.0, reason)

    # Rescale corners back to original image coordinates
    corners_orig = order_corners(best_quad / scale)
    warped = warp_panel(bgr, corners_orig, target_size=target_size)
    if cfg.trim_white_frame:
        corners_orig, warped = _trim_white_frame(bgr, corners_orig, warped, target_size)
    return PanelDetection(
        found=True,
        corners=corners_orig,
        warped=warped,
        confidence=round(float(np.clip(best_score, 0.0, 1.0)), 3),
        reason="ok",
    )


if __name__ == "__main__":
    synth_dir = Path(__file__).resolve().parents[1] / "data" / "synthetic"
    for case_dir in sorted(synth_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        for fname in ("before.png", "after.png"):
            img = cv2.imread(str(case_dir / fname))
            res = detect_panel(img)
            print(f"{case_dir.name}/{fname}: found={res.found}, conf={res.confidence:.3f}, reason={res.reason}")
