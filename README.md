# ISDC 2027 — Solar Panel Dust Cleaning Detector (Team UGV-DTU)

An automated **OpenCV + NumPy** computer vision pipeline that measures how much dust was cleaned from a solar flex-banner panel by comparing **Before** and **After** drone/camera photos or videos.

---

## What This Project Does

Given Before and After images (or videos) of a blue solar panel on reddish/Martian-style terrain, the tool automatically:

1. **Detects the Solar Panel & Corrects Perspective (`src/panel_detector.py`):**
   - Locates the 4 corners of the panel using blue solar-cell color cues (HSV + CIE LAB), local white-frame contrast, Canny edge contours, and solar-cell grid verification.
   - Trims any outer white/silver border and warps the solar-cell area to a flat top-down **`600 × 480`** view.
   - Refuses to guess if the panel is missing or geometry is invalid.

2. **Aligns Before & After Views (`src/compare_panels.py`):**
   - Checks `0°`, `90°`, `180°`, and `270°` orientations against the printed white cell gridlines so rotated captures still align.
   - Optionally refines alignment with **CLAHE + ORB + RANSAC homography** when doing so improves grid overlap without distorting the frame.

3. **Normalizes Lighting & Segments Dust (`src/dust_detector.py`):**
   - Normalizes panel white balance and luminance (`L*`) between Before and After images.
   - Detects printed white gridlines (`detect_white_grid`) and segments reddish-brown/tan dust (`detect_reddish_dust`) using normalized `(R - B) / (R + G + B)` chromaticity and CIE LAB (`a*`, `b*`) shifts relative to each photo's own clean blue-cell baseline.

4. **Computes Cleaning Percentage & Quality Checks (`src/compare_panels.py`, `src/run.py`):**
   - Partitions all `288,000` (`600 × 480`) panel pixels into 4 mutually exclusive classes:
     - **Green (`green_px`):** Dusty Before → Clean After *(cleaned)*
     - **Red (`red_px`):** Dusty Before → Dusty After *(remaining dust)*
     - **Blue (`blue_px`):** Clean Before → Clean After *(already clean)*
     - **Yellow (`yellow_px`):** Clean Before → Dusty After *(new dust / artifact)*
   - Calculates net cleaning percentage (reported as `N/A` if initial dust is `0` or `"No net cleaning"` if after-dust exceeds before-dust):

$$\text{Cleaned \%} = \frac{\text{dusty\_before\_px} - \text{dusty\_after\_px}}{\text{dusty\_before\_px}} \times 100$$

   - Flags unreliable comparisons (blurry warps, clipped/skewed corners, misaligned gridlines, high new dust, or no initial dust).
   - In batch mode, aggregates a majority-vote consensus cleaned mask and median cleaned % across valid pairs into `output/finalresult/`.

---

## Project Structure

```text
final project openCV/
├── input/
│   ├── before/              # Before images (e.g., before_1.jpg ...) or video
│   └── after/               # After images (e.g., after_1.jpg ...) or video
├── output/                  # Generated comparisons, masks, CSV/JSON, and final consensus
│   ├── <pair>.png           # 3-panel visual comparison per pair
│   ├── masks/               # Binary Before/After dust masks per pair
│   ├── finalresult/         # Consensus mask, finalresult.png, and finalresult.json
│   ├── results.csv          # Tabular metrics for all pairs
│   └── summary.json         # Full JSON metrics for all pairs
├── src/
│   ├── run.py               # CLI entry point (batch, single-pair, sharpest-frame, reports)
│   ├── panel_detector.py    # 4-corner panel detection, white-frame trimming, perspective warp
│   ├── dust_detector.py     # Lighting normalization, grid detection, dust segmentation
│   └── compare_panels.py    # Alignment, pixel metrics, reliability gates, annotated visuals
├── requirements.txt         # Python dependencies (opencv-python, numpy)
└── README.md
```

---

## Setup on a New Device

### Prerequisites
- **Python 3.10+** (tested on Python 3.14)
- **Git**

> **Note if copying this folder across devices/OSes:** Do not reuse a `.venv/` created on another OS (for example, a Windows `.venv/Scripts/` folder will not work on Linux/macOS). Delete `.venv` and create a fresh one using the steps below.

### 1. Clone the Repository
```bash
git clone https://github.com/kavishusesthis/ISDC-dust-perc.-detector.git
cd ISDC-dust-perc.-detector
```
*(If your repo clone places the project inside a subfolder such as `final project openCV`, `cd` into the folder containing `requirements.txt` and `src/`.)*

### 2. Create & Activate a Virtual Environment

**Linux / macOS (bash/zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

**Windows (Command Prompt / cmd):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 3. Install Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This installs:
- `opencv-python>=4.8.0`
- `numpy>=1.24.0`

### 4. Verify Installation
```bash
python src/run.py --help
```
You should see the CLI usage and available options printed without errors.

---

## Preparing Your Input Data

- **Supported image formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`
- **Supported video formats (for `--sharpest` mode):** `.mp4`, `.mov`, `.avi`, `.mkv`

### How Batch Pairing Works (`input/before/` & `input/after/`)
When running in default batch mode, `src/run.py` automatically pairs images from `--before-dir` and `--after-dir`:
1. **Single image in each folder:** Pairs them directly.
2. **Matching names or `before_` / `after_` prefixes (recommended):** Pairs `before_1.jpg` with `after_1.jpg`, `before_frame5.png` with `after_frame5.png`, or identical filenames (`panel_a.jpg` ↔ `panel_a.jpg`).
3. **Positional fallback:** If names do not match, pairs images in natural-sorted order (`1, 2, ..., 10`).

---

## Commands Reference

Run all commands from the project root directory (with your virtual environment activated).

> **Important:** Run the script via `python src/run.py` (do **not** use `python -m src.run`, because `src/run.py` imports sibling modules directly from `src/`).

### 1. Run Batch Mode on Default Folders (`input/before` & `input/after`)
Processes every Before/After pair, writes per-pair images and masks, saves `results.csv` and `summary.json`, and builds `output/finalresult/`:
```bash
python src/run.py
```

### 2. Run Batch Mode with Custom Folders
```bash
python src/run.py --before-dir "path/to/before_photos" --after-dir "path/to/after_photos" --output "path/to/output_dir"
```

### 3. Run on a Single Before / After Image Pair
Compares two specific photos and saves `comparison.png`, masks, `results.csv`, and `summary.json`:
```bash
python src/run.py --before "input/before/before_1.jpg" --after "input/after/after_1.jpg" --output "output_single"
```

### 4. Auto-Pick the Sharpest Valid Frame from Images or Video (`--sharpest`)
Scans all images (or samples every 3rd frame of the first video) in `--before-dir` and `--after-dir`, selects the sharpest frame with all 4 panel corners clearly visible, compares them, and automatically enables alignment debug images:
```bash
python src/run.py --sharpest
```
With custom directories:
```bash
python src/run.py --sharpest --before-dir "path/to/before_video_or_imgs" --after-dir "path/to/after_video_or_imgs" --output "output_sharpest"
```

### 5. Save Alignment Debug Overlays (`--align-debug`)
Saves unmasked warps (`*_before_warped.png`, `*_after_aligned.png`), a 50/50 overlay (`*_blend50.png`), and a checkerboard overlay (`*_checkerboard.png`) under `<output>/align_debug/` to visually verify corner/grid alignment:
```bash
python src/run.py --align-debug
```
Can be combined with single-pair mode too:
```bash
python src/run.py --before "before.jpg" --after "after.jpg" --output "output_single" --align-debug
```

### CLI Flags Summary

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--before PATH` | `None` | Path to a single Before image (must be paired with `--after`) |
| `--after PATH` | `None` | Path to a single After image (must be paired with `--before`) |
| `--before-dir DIR` | `input/before` | Folder of Before images or a Before video |
| `--after-dir DIR` | `input/after` | Folder of After images or an After video |
| `--output DIR` | `output` | Directory where all outputs and reports are written |
| `--sharpest` | `False` | Compare only the single sharpest valid Before/After frame |
| `--align-debug` | `False` | Save warped, 50/50 blend, and checkerboard alignment debug images |

---

## Understanding the Outputs

After running, `<output>/` contains:

- **`<pair>.png` (or `comparison.png`):** 3-tile side-by-side image showing:
  1. **Before** warped panel (`Red` = Dust, `Green` = Clean)
  2. **After** aligned panel (`Red` = Dust, `Green` = Clean)
  3. **Green = Cleaned Dust** overlay + summary banner (`Before %`, `After %`, `New %`, `Cleaned %`, `Status: RELIABLE / UNRELIABLE`)
- **`masks/<pair>_before_mask.png` & `masks/<pair>_after_mask.png`:** Binary (`0`/`255`) dust masks at `600 × 480`.
- **`results.csv` & `summary.json`:** Per-pair metrics including `reliable`, `reason`, `cleaned_pct`, `dust_before_pct`, `dust_after_pct`, `new_dust_pct`, pixel counts (`green_px`, `red_px`, `blue_px`, `yellow_px`), detection confidences, blur scores, `grid_align_score`, and `alignment_mode`.
- **`finalresult/` (batch mode only):**
  - `finalresult.png`: Visual consensus overlay of cleaned regions across reliable pairs (falls back to sharp/aligned or all found pairs if none pass every gate) using the sharpest After frame as background.
  - `finalresult_mask.png`: Majority-vote (`>= 50%` agreement) binary cleaned mask.
  - `finalresult.json`: Consensus metadata (`pool_used`, `pairs_used`, `median_cleaned_pct`, `consensus_cleaned_area_pct`, `background_after_frame`).

### Reliability Gate Reasons
A pair is marked `reliable: false` if any of these checks fail:
- `before_panel_not_found:<reason>` / `after_panel_not_found:<reason>` — Panel corners could not be confidently detected.
- `too_blurry` — Laplacian variance of either warped panel is `< 8.0`.
- `uncertain_corners` — Panel confidence `< 0.60`, corners clipped at image border, opposite-side ratio `< 0.58`, or corner angles outside `60°–120°`.
- `gridlines_misaligned` — White gridline overlap between Before and After warps is too low (`min < 0.25` or `max < 0.45`).
- `high_new_dust` — `new_dust_pct > 5.0%` (often indicates lighting artifacts, shadows, or misregistration).
- `no_initial_dust` — Zero dust pixels detected in the Before image.

### Process Exit Codes
- `0`: Completed successfully (and reliable in single-pair / sharpest mode).
- `1`: No matching Before/After pairs or valid frames found.
- `2`: Single-pair or `--sharpest` run completed, but `reliable` is `false`.

---

## Troubleshooting on a New Device

- **`.venv/bin/python: No such file or directory` (or Windows/Linux mismatch):**
  Remove the existing `.venv` directory (`rm -rf .venv` on Linux/macOS or `rmdir /s /q .venv` on Windows) and recreate it following [Setup on a New Device](#setup-on-a-new-device).
- **`ModuleNotFoundError: No module named 'compare_panels'`:**
  Ensure you run `python src/run.py` rather than `python -m src.run`.
- **OpenCV shared library error on headless Linux servers (e.g., `libGL.so.1` missing):**
  Replace `opencv-python` with `opencv-python-headless` in the virtual environment (`pip uninstall -y opencv-python && pip install opencv-python-headless>=4.8.0`).
