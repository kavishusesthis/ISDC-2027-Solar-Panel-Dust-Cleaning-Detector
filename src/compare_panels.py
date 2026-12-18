"""Before/after solar panel alignment, cleaning percentage, and annotated outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

from dust_detector import DustConfig, detect_reddish_dust, detect_white_grid, normalize_panel_brightness
from panel_detector import PanelDetection, detect_panel, order_corners

MASK_ALPHA = 0.20  # Opacity of mask color overlays (0.20 color + 0.80 original image)


@dataclass
class ComparisonResult:
    reliable: bool
    reason: str
    cleaned_pct: float | None
    dust_before_pct: float | None
    dust_after_pct: float | None
    alignment_mode: str
    before_confidence: float
    after_confidence: float
    output_files: list[str]
    green_px: int = 0
    red_px: int = 0
    blue_px: int = 0
    yellow_px: int = 0
    total_px: int = 0
    new_dust_pct: float = 0.0
    pixel_sum_ok: bool = False
    before_blur: float = 0.0
    after_blur: float = 0.0
    grid_align_score: float = 0.0


def _refine_alignment_orb(
    ref_bgr: np.ndarray,
    mov_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fine-align `mov_bgr` to `ref_bgr` using CLAHE + ORB + RANSAC homography.

    Returns (aligned_mov, valid_mask, mode). Falls back to `quad_only` if ORB
    matches are too few or produce an unstable warp.
    """
    h, w = ref_bgr.shape[:2]
    full_valid = np.full((h, w), 255, dtype=np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g_ref = clahe.apply(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY))
    g_mov = clahe.apply(cv2.cvtColor(mov_bgr, cv2.COLOR_BGR2GRAY))

    orb = cv2.ORB_create(2000)
    kp1, des1 = orb.detectAndCompute(g_ref, None)
    kp2, des2 = orb.detectAndCompute(g_mov, None)
    if des1 is None or des2 is None or len(kp1) < 15 or len(kp2) < 15:
        return mov_bgr, full_valid, "quad_only"

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
    good = [m for m in matches if m.distance < 55][: max(20, int(len(matches) * 0.25))]
    if len(good) < 15:
        return mov_bgr, full_valid, "quad_only"

    src_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
    if H is None or inliers is None or int(inliers.sum()) < 12:
        return mov_bgr, full_valid, "quad_only"

    # Sanity-check homography: corners must stay close to the image frame
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners, H).reshape(4, 2)
    shifts = np.linalg.norm(warped_corners - corners.reshape(4, 2), axis=1)
    warped_area = float(cv2.contourArea(warped_corners.astype(np.float32)))
    area_ratio = warped_area / float(w * h)
    if float(shifts.max()) > 0.12 * max(w, h) or not (0.75 <= area_ratio <= 1.33):
        return mov_bgr, full_valid, "quad_only"

    aligned = cv2.warpPerspective(mov_bgr, H, (w, h), flags=cv2.INTER_LINEAR)
    valid_mask = cv2.warpPerspective(full_valid, H, (w, h), flags=cv2.INTER_NEAREST)
    return aligned, valid_mask, "orb_refined"


def _draw_panel_outline(bgr: np.ndarray, det: PanelDetection, label: str) -> np.ndarray:
    """Draw the detected 4-corner panel outline on the original photo."""
    vis = bgr.copy()
    if det.found and det.corners is not None:
        pts = det.corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (0, 255, 120), 4, cv2.LINE_AA)
        for pt in det.corners.astype(np.int32):
            cv2.circle(vis, tuple(pt), 7, (0, 220, 255), -1, cv2.LINE_AA)
        txt = f"{label}: Panel Found (conf={det.confidence:.2f})"
        color = (0, 255, 120)
    else:
        txt = f"{label}: PANEL NOT FOUND ({det.reason})"
        color = (0, 60, 255)
    cv2.rectangle(vis, (12, 12), (min(vis.shape[1] - 12, 720), 56), (15, 20, 30), -1)
    cv2.putText(vis, txt, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return vis


def _is_uncertain_quad(corners: np.ndarray | None, img_shape: tuple[int, int]) -> bool:
    """Return True if panel corners are border-clipped, skewed, or non-rectangular."""
    if corners is None:
        return True
    h, w = img_shape
    r = order_corners(corners)
    if np.any((r[:, 0] <= 3.0) | (r[:, 0] >= w - 4.0) | (r[:, 1] <= 3.0) | (r[:, 1] >= h - 4.0)):
        return True
    sides = [float(np.linalg.norm(r[(i + 1) % 4] - r[i])) for i in range(4)]
    opp_w = min(sides[0], sides[2]) / max(sides[0], sides[2], 1e-6)
    opp_h = min(sides[1], sides[3]) / max(sides[1], sides[3], 1e-6)
    if min(opp_w, opp_h) < 0.58:
        return True
    for i in range(4):
        v1 = r[(i - 1) % 4] - r[i]
        v2 = r[(i + 1) % 4] - r[i]
        cos_a = float(np.dot(v1, v2)) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6)
        ang = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
        if ang < 60.0 or ang > 120.0:
            return True
    return False


def _grid_alignment_scores(before_warped: np.ndarray, after_warped: np.ndarray) -> tuple[float, float]:
    """Measure how well white gridlines overlap between corner-aligned Before and After panels."""
    gb = detect_white_grid(before_warped) > 0
    ga = detect_white_grid(after_warped) > 0
    nb, na = int(np.count_nonzero(gb)), int(np.count_nonzero(ga))
    if nb < 200 or na < 200:
        return 0.0, 0.0
    k = np.ones((13, 13), np.uint8)
    ga_d = cv2.dilate(ga.astype(np.uint8), k) > 0
    gb_d = cv2.dilate(gb.astype(np.uint8), k) > 0
    r1 = float(np.count_nonzero(ga_d & gb)) / float(nb)
    r2 = float(np.count_nonzero(gb_d & ga)) / float(na)
    return min(r1, r2), max(r1, r2)


def _best_rotation_align(before_warped: np.ndarray, after_warped: np.ndarray) -> tuple[np.ndarray, str]:
    """Check 0/90/180/270 orientations and safe ORB refinement without border artifacts."""
    h, w = before_warped.shape[:2]
    best_img = after_warped
    best_score = _grid_alignment_scores(before_warped, after_warped)
    best_tag = "four_corners"

    rot_candidates: list[tuple[np.ndarray, str]] = [
        (cv2.rotate(after_warped, cv2.ROTATE_180), "four_corners_rot180"),
        (cv2.resize(cv2.rotate(after_warped, cv2.ROTATE_90_CLOCKWISE), (w, h)), "four_corners_rot90"),
        (cv2.resize(cv2.rotate(after_warped, cv2.ROTATE_90_COUNTERCLOCKWISE), (w, h)), "four_corners_rot270"),
    ]
    for cand, tag in rot_candidates:
        g_min, g_max = _grid_alignment_scores(before_warped, cand)
        if (g_min + g_max) > (best_score[0] + best_score[1]) + 0.05:
            best_score = (g_min, g_max)
            best_img = cand
            best_tag = tag

    orb_img, valid_m, orb_mode = _refine_alignment_orb(before_warped, best_img)
    if orb_mode == "orb_refined" and int(np.count_nonzero(valid_m == 0)) <= 0.02 * h * w:
        o_min, o_max = _grid_alignment_scores(before_warped, orb_img)
        if (o_min + o_max) > (best_score[0] + best_score[1]) + 0.02:
            return orb_img, "orb_refined"
    return best_img, best_tag


def _blend_mask(
    img: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = MASK_ALPHA,
    outline: bool = True,
) -> np.ndarray:
    """Blend only masked pixels at `alpha` opacity and draw a 1 px contour outline."""
    out = img.copy()
    idx = mask > 0
    if np.any(idx):
        tint = np.empty_like(out)
        tint[:, :] = color
        out[idx] = cv2.addWeighted(out[idx], 1.0 - alpha, tint[idx], alpha, 0)
        if outline:
            contours, _ = cv2.findContours(idx.astype(np.uint8) * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, thickness=1, lineType=cv2.LINE_AA)
    return out


def _tint_dust_clean(bgr: np.ndarray, dust_mask: np.ndarray) -> np.ndarray:
    """Blend red = dust and green = clean at MASK_ALPHA with 1 px region outlines."""
    dust_u8 = (dust_mask > 0).astype(np.uint8) * 255
    clean_u8 = (dust_mask == 0).astype(np.uint8) * 255
    out = _blend_mask(bgr, clean_u8, (40, 210, 60), alpha=MASK_ALPHA, outline=True)
    out = _blend_mask(out, dust_u8, (30, 60, 235), alpha=MASK_ALPHA, outline=True)
    return out


def _build_annotated_panel(
    before_warped: np.ndarray,
    after_aligned: np.ndarray,
    dust_b_mask: np.ndarray,
    dust_a_mask: np.ndarray,
    cleaned_mask: np.ndarray,
    remaining_mask: np.ndarray,
    already_clean_mask: np.ndarray,
    new_dust_mask: np.ndarray,
    cleaned_pct: float | None,
    dust_before_pct: float,
    dust_after_pct: float,
    new_dust_pct: float,
    reliable: bool,
    reason: str,
) -> np.ndarray:
    """Create a 3-tile comparison image: Before (red/green), After (red/green), Green = Cleaned Dust."""
    h, w = before_warped.shape[:2]

    before_vis = _tint_dust_clean(before_warped, dust_b_mask)
    after_vis = _tint_dust_clean(after_aligned, dust_a_mask)

    # Third panel: After image background, highlight only cleaned pixels in green at MASK_ALPHA
    overlay = _blend_mask(after_aligned, cleaned_mask, (40, 210, 60), alpha=MASK_ALPHA, outline=True)

    def _tile(img: np.ndarray, title: str) -> np.ndarray:
        t = img.copy()
        cv2.rectangle(t, (0, 0), (w, 34), (18, 24, 34), -1)
        cv2.putText(t, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 244, 248), 2, cv2.LINE_AA)
        return t

    t1 = _tile(before_vis, f"Before (Dust:{dust_before_pct:.1f}% | Red=Dust Grn=Clean)")
    t2 = _tile(after_vis, f"After (Dust:{dust_after_pct:.1f}% | Red=Dust Grn=Clean)")
    t3 = _tile(overlay, "Green = Cleaned Dust")

    row = np.hstack([t1, t2, t3])
    banner = np.full((64, row.shape[1], 3), (18, 24, 34), dtype=np.uint8)
    if dust_before_pct <= 0.0:
        cleaned_str = "N/A"
    elif dust_after_pct > dust_before_pct:
        cleaned_str = "No net cleaning"
    elif cleaned_pct is not None:
        cleaned_str = f"{cleaned_pct:.1f}%"
    else:
        cleaned_str = "N/A"

    metrics_str = (
        f"Before:{dust_before_pct:.1f}% | After:{dust_after_pct:.1f}% | "
        f"New:{new_dust_pct:.1f}% | Cleaned:{cleaned_str}"
    )
    if reliable:
        summary = f"{metrics_str} | Status: RELIABLE"
        s_col = (80, 235, 120)
    else:
        summary = f"{metrics_str} | Status: UNRELIABLE ({reason})"
        s_col = (60, 100, 255)
    cv2.putText(banner, summary, (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, s_col, 2, cv2.LINE_AA)
    return np.vstack([row, banner])


def compare_before_after(
    before_path: str | Path,
    after_path: str | Path,
    output_dir: str | Path,
    image_name: str = "comparison.png",
    save_outlines: bool = False,
    save_masks: bool = True,
    save_align_debug: bool = False,
) -> ComparisonResult:
    """Run the full automatic pipeline on a Before/After image pair."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    before_bgr = cv2.imread(str(before_path))
    after_bgr = cv2.imread(str(after_path))
    if before_bgr is None or after_bgr is None:
        return ComparisonResult(
            reliable=False,
            reason="failed_to_read_images",
            cleaned_pct=None,
            dust_before_pct=None,
            dust_after_pct=None,
            alignment_mode="none",
            before_confidence=0.0,
            after_confidence=0.0,
            output_files=[],
        )

    det_b = detect_panel(before_bgr, target_size=(600, 480))
    det_a = detect_panel(after_bgr, target_size=(600, 480))

    if save_outlines:
        p1 = out_dir / "01_before_panel_outline.png"
        p2 = out_dir / "02_after_panel_outline.png"
        cv2.imwrite(str(p1), _draw_panel_outline(before_bgr, det_b, "Before"))
        cv2.imwrite(str(p2), _draw_panel_outline(after_bgr, det_a, "After"))
        saved_files.extend([str(p1), str(p2)])

    if not det_b.found or det_b.warped is None:
        return ComparisonResult(
            reliable=False,
            reason=f"before_panel_not_found:{det_b.reason}",
            cleaned_pct=None,
            dust_before_pct=None,
            dust_after_pct=None,
            alignment_mode="none",
            before_confidence=det_b.confidence,
            after_confidence=det_a.confidence,
            output_files=saved_files,
        )

    if not det_a.found or det_a.warped is None:
        return ComparisonResult(
            reliable=False,
            reason=f"after_panel_not_found:{det_a.reason}",
            cleaned_pct=None,
            dust_before_pct=None,
            dust_after_pct=None,
            alignment_mode="none",
            before_confidence=det_b.confidence,
            after_confidence=det_a.confidence,
            output_files=saved_files,
        )

    # Align Before and After using the four panel corners (with rotation check + safe ORB refinement)
    aligned_after, align_mode = _best_rotation_align(det_b.warped, det_a.warped)

    # Normalize brightness and white balance identically before running the same dust settings on both
    norm_b = normalize_panel_brightness(det_b.warped)
    norm_a = normalize_panel_brightness(aligned_after)

    dust_cfg = DustConfig(
        border_margin=0,
        grid_inherit_surrounding=True,
        strong_thresh=0.33,
        weak_thresh=0.24,
    )
    dust_b = detect_reddish_dust(norm_b, config=dust_cfg)
    dust_a = detect_reddish_dust(norm_a, config=dust_cfg)

    dusty_before = dust_b.mask > 0
    clean_before = ~dusty_before
    dusty_after = dust_a.mask > 0
    clean_after = ~dusty_after

    cleaned_mask = dusty_before & clean_after       # green
    remaining_mask = dusty_before & dusty_after     # red
    already_clean_mask = clean_before & clean_after # blue
    new_dust_mask = clean_before & dusty_after      # yellow

    total_px = int(det_b.warped.shape[0] * det_b.warped.shape[1])
    green_px = int(np.count_nonzero(cleaned_mask))
    red_px = int(np.count_nonzero(remaining_mask))
    blue_px = int(np.count_nonzero(already_clean_mask))
    yellow_px = int(np.count_nonzero(new_dust_mask))
    pixel_sum_ok = (green_px + red_px + blue_px + yellow_px) == total_px
    assert pixel_sum_ok, "Four comparison categories must partition all panel pixels"

    dusty_before_px = green_px + red_px
    dusty_after_px = int(np.count_nonzero(dusty_after))
    dust_before_pct = dusty_before_px / total_px * 100.0
    dust_after_pct = dusty_after_px / total_px * 100.0
    new_dust_pct = round(yellow_px / total_px * 100.0, 2)
    if dusty_before_px == 0 or dusty_after_px > dusty_before_px:
        cleaned_pct = None
    else:
        cleaned_pct = round((dusty_before_px - dusty_after_px) / dusty_before_px * 100.0, 2)

    before_blur = float(cv2.Laplacian(cv2.cvtColor(det_b.warped, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    after_blur = float(cv2.Laplacian(cv2.cvtColor(aligned_after, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    grid_min, grid_max = _grid_alignment_scores(det_b.warped, aligned_after)

    fail_reasons: list[str] = []
    if before_blur < 8.0 or after_blur < 8.0:
        fail_reasons.append("too_blurry")
    if (
        det_b.confidence < 0.60
        or det_a.confidence < 0.60
        or _is_uncertain_quad(det_b.corners, before_bgr.shape[:2])
        or _is_uncertain_quad(det_a.corners, after_bgr.shape[:2])
    ):
        fail_reasons.append("uncertain_corners")
    if grid_min < 0.25 or grid_max < 0.45:
        fail_reasons.append("gridlines_misaligned")
    if new_dust_pct > 5.0:
        fail_reasons.append("high_new_dust")
    if dusty_before_px == 0:
        fail_reasons.append("no_initial_dust")

    reliable = len(fail_reasons) == 0
    reason = "ok" if reliable else ";".join(fail_reasons)

    if save_align_debug:
        ad_dir = out_dir / "align_debug"
        ad_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_name).stem
        blend = cv2.addWeighted(det_b.warped, 0.5, aligned_after, 0.5, 0)
        cb = det_b.warped.copy()
        yy, xx = np.indices(det_b.warped.shape[:2])
        cb_m = ((yy // 60) + (xx // 60)) % 2 == 1
        cb[cb_m] = aligned_after[cb_m]
        for tag, img in (("before_warped", det_b.warped), ("after_aligned", aligned_after), ("blend50", blend), ("checkerboard", cb)):
            ap = ad_dir / f"{stem}_{tag}.png"
            cv2.imwrite(str(ap), img)
            saved_files.append(str(ap))

    if save_masks:
        masks_dir = out_dir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_name).stem
        mb = masks_dir / f"{stem}_before_mask.png"
        ma = masks_dir / f"{stem}_after_mask.png"
        cv2.imwrite(str(mb), dust_b.mask)
        cv2.imwrite(str(ma), dust_a.mask)
        saved_files.extend([str(mb), str(ma)])

    p3 = out_dir / image_name
    annotated = _build_annotated_panel(
        det_b.warped,
        aligned_after,
        dust_b.mask,
        dust_a.mask,
        cleaned_mask.astype(np.uint8) * 255,
        remaining_mask.astype(np.uint8) * 255,
        already_clean_mask.astype(np.uint8) * 255,
        new_dust_mask.astype(np.uint8) * 255,
        cleaned_pct,
        dust_before_pct,
        dust_after_pct,
        new_dust_pct,
        reliable,
        reason,
    )
    cv2.imwrite(str(p3), annotated)
    saved_files.append(str(p3))

    return ComparisonResult(
        reliable=reliable,
        reason=reason,
        cleaned_pct=cleaned_pct,
        dust_before_pct=round(dust_before_pct, 2),
        dust_after_pct=round(dust_after_pct, 2),
        alignment_mode=align_mode,
        before_confidence=det_b.confidence,
        after_confidence=det_a.confidence,
        output_files=saved_files,
        green_px=green_px,
        red_px=red_px,
        blue_px=blue_px,
        yellow_px=yellow_px,
        total_px=total_px,
        new_dust_pct=new_dust_pct,
        pixel_sum_ok=pixel_sum_ok,
        before_blur=round(before_blur, 2),
        after_blur=round(after_blur, 2),
        grid_align_score=round(grid_min, 3),
    )
