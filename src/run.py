"""CLI entry point for the ISDC 2027 solar panel cleaning measurement tool."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

from compare_panels import MASK_ALPHA, _blend_mask, _is_uncertain_quad, compare_before_after
from panel_detector import detect_panel

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def _natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    """Sort key that orders embedded numbers numerically and text case-insensitively."""
    parts = re.split(r"(\d+)", path.name.lower())
    return [(0, int(p)) if p.isdigit() else (1, p) for p in parts if p]


def _list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=_natural_sort_key,
    )


def _list_videos(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS),
        key=_natural_sort_key,
    )


def _pair_key(stem: str, prefix: str) -> str:
    """Normalize stem for pairing: exact stem or stripping leading 'before_'/'after_' prefix."""
    low = stem.lower()
    if low.startswith(prefix):
        rest = low[len(prefix) :].lstrip("_- ")
        if rest:
            return rest
    return low


def _discover_pairs(before_dir: Path, after_dir: Path) -> list[tuple[str, Path, Path]]:
    """Pair images by stem or before_/after_ key, falling back to sorted positional order."""
    before_imgs = _list_images(before_dir)
    after_imgs = _list_images(after_dir)
    if not before_imgs or not after_imgs:
        return []

    if len(before_imgs) == 1 and len(after_imgs) == 1:
        return [(before_imgs[0].stem, before_imgs[0], after_imgs[0])]

    after_exact = {p.stem.lower(): p for p in after_imgs}
    after_keyed = {_pair_key(p.stem, "after"): p for p in after_imgs}

    pairs: list[tuple[str, Path, Path]] = []
    for bp in before_imgs:
        ap = after_exact.get(bp.stem.lower()) or after_keyed.get(_pair_key(bp.stem, "before"))
        if ap is not None:
            pairs.append((_pair_key(bp.stem, "before"), bp, ap))

    if not pairs:
        pairs = [(str(idx), bp, ap) for idx, (bp, ap) in enumerate(zip(before_imgs, after_imgs), start=1)]
    return pairs


def _select_sharpest_frame(src_dir: Path, scratch_dir: Path, tag: str) -> Path | None:
    """Pick the sharpest frame with all 4 panel corners visible from images or a video in src_dir."""
    imgs = _list_images(src_dir)
    candidates: list[tuple[float, float, Path]] = []

    if not imgs:
        vids = _list_videos(src_dir)
        if vids:
            cap = cv2.VideoCapture(str(vids[0]))
            scratch_dir.mkdir(parents=True, exist_ok=True)
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % 3 == 0:
                    det = detect_panel(frame, target_size=(600, 480))
                    if det.found and det.warped is not None and not _is_uncertain_quad(det.corners, frame.shape[:2]):
                        blur = float(cv2.Laplacian(cv2.cvtColor(det.warped, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                        fp = scratch_dir / f"{tag}_f{idx:05d}.jpg"
                        cv2.imwrite(str(fp), frame)
                        candidates.append((blur, det.confidence, fp))
                idx += 1
            cap.release()
    else:
        for p in imgs:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            det = detect_panel(bgr, target_size=(600, 480))
            if det.found and det.warped is not None and not _is_uncertain_quad(det.corners, bgr.shape[:2]):
                blur = float(cv2.Laplacian(cv2.cvtColor(det.warped, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                candidates.append((blur, det.confidence, p))

    if not candidates:
        return imgs[0] if imgs else None

    high_conf = [c for c in candidates if c[1] >= 0.72]
    pool = high_conf if high_conf else [c for c in candidates if c[1] >= 0.60] or candidates
    pool.sort(key=lambda x: x[0], reverse=True)
    best_blur, best_conf, best_path = pool[0]
    print(f"Selected sharpest {tag}: {best_path.name} (blur={best_blur:.1f}, conf={best_conf:.3f})")
    return best_path


def _write_reports(out_dir: Path, summary: list[dict]) -> None:
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_fields = [
        "pair",
        "before",
        "after",
        "reliable",
        "reason",
        "cleaned_pct",
        "dust_before_pct",
        "dust_after_pct",
        "new_dust_pct",
        "green_px",
        "red_px",
        "blue_px",
        "yellow_px",
        "total_px",
        "pixel_sum_ok",
        "before_conf",
        "after_conf",
        "before_blur",
        "after_blur",
        "grid_align_score",
        "alignment_mode",
    ]
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in summary:
            out_row = {k: row[k] for k in csv_fields}
            if row["dust_before_pct"] in (None, 0, 0.0):
                out_row["cleaned_pct"] = "N/A"
            elif row["dust_after_pct"] is not None and row["dust_after_pct"] > row["dust_before_pct"]:
                out_row["cleaned_pct"] = "No net cleaning"
            elif row["cleaned_pct"] is None:
                out_row["cleaned_pct"] = "N/A"
            else:
                out_row["cleaned_pct"] = row["cleaned_pct"]
            out_row["dust_before_pct"] = "" if row["dust_before_pct"] is None else row["dust_before_pct"]
            out_row["dust_after_pct"] = "" if row["dust_after_pct"] is None else row["dust_after_pct"]
            writer.writerow(out_row)


def build_final_result(out_dir: Path, after_dir: Path, summary: list[dict]) -> dict | None:
    """Aggregate 3rd-panel cleaned masks (majority vote) and median cleaned % into output/finalresult/."""
    masks_dir = out_dir / "masks"
    reliable_rows = [r for r in summary if r.get("reliable")]
    pool_label = "reliable"
    selected = reliable_rows
    if not selected:
        pool_label = "aligned_sharp"
        selected = [
            r
            for r in summary
            if "too_blurry" not in str(r.get("reason", ""))
            and "uncertain_corners" not in str(r.get("reason", ""))
            and "gridlines_misaligned" not in str(r.get("reason", ""))
            and "not_found" not in str(r.get("reason", ""))
        ]
    if not selected:
        pool_label = "all_found"
        selected = [r for r in summary if "not_found" not in str(r.get("reason", ""))]
    if not selected:
        return None

    acc = np.zeros((480, 600), dtype=np.float32)
    used = 0
    pcts: list[float] = []
    best_after_row = None
    best_after_blur = -1.0

    for r in selected:
        pair_name = str(r["pair"])
        bm = cv2.imread(str(masks_dir / f"{pair_name}_before_mask.png"), cv2.IMREAD_GRAYSCALE)
        am = cv2.imread(str(masks_dir / f"{pair_name}_after_mask.png"), cv2.IMREAD_GRAYSCALE)
        if bm is None or am is None:
            continue
        if bm.shape != (480, 600):
            bm = cv2.resize(bm, (600, 480), interpolation=cv2.INTER_NEAREST)
        if am.shape != (480, 600):
            am = cv2.resize(am, (600, 480), interpolation=cv2.INTER_NEAREST)
        acc += ((bm > 0) & (am == 0)).astype(np.float32)
        used += 1

        cp = r.get("cleaned_pct")
        if isinstance(cp, (int, float)):
            pcts.append(float(cp))
        ab = float(r.get("after_blur") or 0.0)
        if ab > best_after_blur:
            best_after_blur = ab
            best_after_row = r

    if used == 0 or best_after_row is None:
        return None

    consensus_mask = ((acc / float(used)) >= 0.50).astype(np.uint8) * 255
    consensus_area_pct = round(float(np.count_nonzero(consensus_mask)) / float(consensus_mask.size) * 100.0, 2)
    median_cleaned_pct = round(float(np.median(pcts)), 2) if pcts else None

    all_numeric_pcts = [float(r["cleaned_pct"]) for r in summary if isinstance(r.get("cleaned_pct"), (int, float))]
    all_median_pct = round(float(np.median(all_numeric_pcts)), 2) if all_numeric_pcts else None

    # Render finalresult.png using the sharpest After warped panel as background
    after_bgr = cv2.imread(str(after_dir / str(best_after_row["after"])))
    det_a = detect_panel(after_bgr, target_size=(600, 480)) if after_bgr is not None else None
    bg = det_a.warped if (det_a is not None and det_a.found and det_a.warped is not None) else np.full((480, 600, 3), 40, dtype=np.uint8)

    vis = _blend_mask(bg, consensus_mask, (40, 210, 60), alpha=MASK_ALPHA, outline=True)
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 34), (18, 24, 34), -1)
    cv2.putText(
        vis,
        f"Final Consensus Cleaned Area ({used} {pool_label} pairs)",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )

    banner = np.full((56, w, 3), (18, 24, 34), dtype=np.uint8)
    med_str = f"{median_cleaned_pct:.1f}%" if median_cleaned_pct is not None else "N/A"
    cv2.putText(
        banner,
        f"Median Cleaned: {med_str}  |  Consensus Area: {consensus_area_pct:.1f}%",
        (14, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (80, 235, 120),
        2,
        cv2.LINE_AA,
    )
    final_img = np.vstack([vis, banner])

    final_dir = out_dir / "finalresult"
    final_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(final_dir / "finalresult.png"), final_img)
    cv2.imwrite(str(final_dir / "finalresult_mask.png"), consensus_mask)

    meta = {
        "pool_used": pool_label,
        "pairs_used": used,
        "median_cleaned_pct": median_cleaned_pct,
        "all_numeric_median_cleaned_pct": all_median_pct,
        "consensus_cleaned_area_pct": consensus_area_pct,
        "background_after_frame": best_after_row["after"],
    }
    (final_dir / "finalresult.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved final consensus result to: {final_dir / 'finalresult.png'} (median={med_str}, consensus_area={consensus_area_pct:.1f}%, pairs={used})")
    return meta


def _to_entry(name: str, bp: Path, ap: Path, res, dt: float) -> dict:
    return {
        "pair": name,
        "before": bp.name,
        "after": ap.name,
        "elapsed_sec": round(dt, 3),
        "reliable": res.reliable,
        "reason": res.reason,
        "cleaned_pct": res.cleaned_pct,
        "dust_before_pct": res.dust_before_pct,
        "dust_after_pct": res.dust_after_pct,
        "new_dust_pct": res.new_dust_pct,
        "green_px": res.green_px,
        "red_px": res.red_px,
        "blue_px": res.blue_px,
        "yellow_px": res.yellow_px,
        "total_px": res.total_px,
        "pixel_sum_ok": res.pixel_sum_ok,
        "before_conf": res.before_confidence,
        "after_conf": res.after_confidence,
        "before_blur": res.before_blur,
        "after_blur": res.after_blur,
        "grid_align_score": res.grid_align_score,
        "alignment_mode": res.alignment_mode,
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="ISDC 2027 Solar Panel Cleaning Measurement Tool")
    parser.add_argument("--before", type=Path, help="Path to a single Before photo")
    parser.add_argument("--after", type=Path, help="Path to a single After photo")
    parser.add_argument("--before-dir", type=Path, default=project_root / "input" / "before", help="Folder of Before frames/video")
    parser.add_argument("--after-dir", type=Path, default=project_root / "input" / "after", help="Folder of After frames/video")
    parser.add_argument("--output", type=Path, default=project_root / "output", help="Output comparison directory")
    parser.add_argument("--sharpest", action="store_true", help="Only compare the single sharpest valid Before/After frame")
    parser.add_argument("--align-debug", action="store_true", help="Save unmasked warps, 50/50 blend, and checkerboard")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    if args.before and args.after:
        t0 = time.perf_counter()
        res = compare_before_after(args.before, args.after, args.output, save_align_debug=args.align_debug)
        dt = time.perf_counter() - t0
        entry = _to_entry("single", args.before, args.after, res, dt)
        _write_reports(args.output, [entry])
        print(json.dumps(entry, indent=2))
        return 0 if res.reliable else 2

    if args.sharpest:
        best_b = _select_sharpest_frame(args.before_dir, args.output / "align_debug" / "frames", "before")
        best_a = _select_sharpest_frame(args.after_dir, args.output / "align_debug" / "frames", "after")
        if best_b is None or best_a is None:
            print(f"Could not find valid before/after frames in '{args.before_dir}' and '{args.after_dir}'.")
            return 1
        t0 = time.perf_counter()
        res = compare_before_after(
            best_b,
            best_a,
            args.output,
            image_name="comparison.png",
            save_align_debug=True,
        )
        dt = time.perf_counter() - t0
        entry = _to_entry("sharpest", best_b, best_a, res, dt)
        _write_reports(args.output, [entry])
        print(json.dumps(entry, indent=2))
        return 0 if res.reliable else 2

    pairs = _discover_pairs(args.before_dir, args.after_dir)
    if not pairs:
        print(f"No matching before/after pairs found in '{args.before_dir}' and '{args.after_dir}'.")
        return 1

    summary = []
    for name, bp, ap in pairs:
        t0 = time.perf_counter()
        res = compare_before_after(bp, ap, args.output, image_name=f"{name}.png", save_align_debug=args.align_debug)
        dt = time.perf_counter() - t0
        entry = _to_entry(name, bp, ap, res, dt)
        summary.append(entry)
        if entry["dust_before_pct"] in (None, 0, 0.0):
            pct_disp = "N/A"
        elif entry["dust_after_pct"] is not None and entry["dust_after_pct"] > entry["dust_before_pct"]:
            pct_disp = "No net cleaning"
        else:
            pct_disp = f"{res.cleaned_pct}%" if res.cleaned_pct is not None else "N/A"
        print(f"{name}: reliable={res.reliable}, cleaned={pct_disp}, new_dust={res.new_dust_pct}%, reason={res.reason} ({dt:.2f}s)")

    _write_reports(args.output, summary)
    build_final_result(args.output, args.after_dir, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
