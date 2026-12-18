# ISDC 2027 — Solar Panel Cleaning Measurement Tool (Team UGV-DTU)

Automatic OpenCV + NumPy pipeline for measuring solar panel dust mitigation from **Before** and **After** drone photos (ISDC 2027 Rulebook §3.3).

## Features
- **Automatic Panel Detection (`src/panel_detector.py`):** Finds the 4 corners of the blue solar flex-banner on reddish Martian terrain using HSV/LAB color cues + quadrilateral geometry, then warps to a flat top-down view. Refuses to output a number if the panel is missing or unreliable.
- **Reddish-Brown Dust Segmentation (`src/dust_detector.py`):** Separates fine reddish-brown dust from blue solar cells and printed white gridlines using self-referenced CIE LAB (`a*`, `b*`) and normalized `(R - B) / (R + G + B)` chromaticity, invariant to shadows and global lighting shifts.
- **Before/After Alignment & Metric (`src/compare_panels.py`):** Fine-aligns the After view to the Before view with CLAHE + ORB + RANSAC homography and computes:
  $$\text{Cleaned \%} = \frac{\text{pixels dusty before AND clean after}}{\text{pixels dusty before}} \times 100$$
- **Annotated Evidence Package:** Saves `01_before_panel_outline.png`, `02_after_panel_outline.png`, `03_comparison_annotated.png` (green = cleaned, red = remaining dust, yellow = panel border), and `result.json`.
- **Synthetic Benchmark (`src/synthetic_gen.py`):** Generates synthetic flex-banner test pairs with tilt, shadows, lighting changes, and exact ground-truth masks.

## Quick Start (Windows PowerShell)

```powershell
# 1. Activate the virtual environment
& "final project openCV\.venv\Scripts\Activate.ps1"

# 2. Run on real photos (place before.jpg and after.jpg in data\real\)
python src\run.py

# Or specify paths explicitly:
python src\run.py --before "data\real\before.jpg" --after "data\real\after.jpg" --output "outputs\run1"

# 3. Run the synthetic benchmark
python src\run.py --benchmark
```

## Synthetic Benchmark Results

Tested on 6 synthetic scenarios (tilt, `bright_sun -> dim_overcast`, `warm_evening -> cool_shade`, shadows, heavy/light dust, and a no-panel negative):
- All 5 panel cases passed within **±3.0 percentage points** of ground truth (target: ±5 points), running in **~0.25 s** per pair.
- The no-panel negative case was cleanly rejected (`reliable: false`).
- **Note:** Synthetic results verify pipeline logic and lighting invariance on simulated images only; thresholds should be validated on real SIYI A2 Mini photos of the actual printed flex banner and dust before competition day.

## Credits & Licenses
- **LiteObject/doc-scanner** (`corner founder/`): Inspired the 4-corner quadrilateral ordering and perspective warp workflow. *(No license file in repo; re-implemented from scratch.)*
- **raisulislam0516/solarguard** (`dust finder/`): Inspired the HSV color-space solar soiling concept. *(MIT License.)*
- **rahulraghavendrar/solar-panel-dust-detection-snn-fpga** (`compare/`): Inspired the CLAHE + ORB + RANSAC homography alignment and open-before-close morphological cleanup. *(No license file in repo; re-implemented from scratch.)*
