# OpenCV Document Scanner

A phone-style document scanner (find the page → fix the perspective → clean black-and-white scan) built with classic computer vision, **plus a benchmark that measures it**: 820 synthetic photos with **exactly known page corners**, three detectors with different failure modes, and a ground-truth-free selector that picks the best one per photo.

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green) ![tests](https://img.shields.io/badge/tests-pytest-green)

## Why this project

Most document-scanner tutorials show one nice photo where `findContours` happens to work. They never say **how often** it works, or **what breaks it**. Measuring that needs photos where the true page corners are known to the pixel, which real photos rarely provide.

So this project generates them. Every result below is a success rate or a pixel error against ground truth, with 95% confidence intervals.

## The synthetic benchmark

`docscan/synth.py` renders a flat A4 page (title, paragraphs, a table), places it on a 3D plane and projects it through a pinhole camera (f = 900 px, 960 × 720 photo). The four corners in the photo are therefore exact. Then it adds the things that break real scanners:

| Nuisance | Range (base set) |
|---|---|
| Camera tilt / yaw / in-plane roll | 0–40° / ±12° / ±25° |
| Desk background | colour gradient, texture, 6–12 clutter objects (pens, mugs, folders) |
| Lighting gradient | 65–110% brightness across the frame |
| Cast shadow (hand / phone) | 40% of photos, 20–45% darker, soft edge |
| Pen lying across a page edge | 30% of photos |
| Second light sheet (receipt / napkin) | 30% of photos |
| Blur, sensor noise, JPEG | σ 0–1.2 px, σ 0–12 grey levels, quality 60–95 |

The nuisances are applied after the geometry, so they never move the ground-truth corners. Three subsets are generated: **300 random photos** (the base set), a **tilt sweep** (0°–60°, 40 photos per level) and a **noise sweep** (σ = 0–50, 40 photos per level), 820 photos in total.

## Detectors

| Detector | Idea | Typical failure |
|---|---|---|
| **Contour (Canny)** | Canny edges → largest contour that simplifies to 4 vertices | Any gap or bridge in the page outline (a pen, a touching object) breaks the closed contour |
| **Segmentation** | "Bright and unsaturated" pixels (V − S in HSV) → Otsu → largest blob → convex hull → 4 corners | Merges the page with another light object |
| **Hough lines** | Standard Hough transform → two orientation families → best line quadruple | Steep perspective, where lines from one family are far from parallel |
| **Ensemble** | Run all three and keep the outline with the best **boundary score** | When all three are wrong |

### The boundary score (no ground truth needed)

A true page outline must do two things. It must **sit on image edges**, and it must **separate paper from non-paper**. That second condition is what makes this work. In my first version the Hough detector and the selector used edge alignment only, and they kept choosing the table's horizontal rules and dense text rows instead of the page border. On a 60-photo pilot, Hough reached 13% and the ensemble 53%. A table rule is a perfect straight edge, but it has **paper on both sides**. The fix was a one-sided contrast check:

```
score = edge_support(outline) × mean_side_contrast(paperness inside − outside) × fraction_of_sides_with_contrast
```

Adding this score to the selector raised the ensemble to 87% on the same pilot. The same idea then fixed Hough itself. I switched to the standard Hough transform, so a broken edge still collects all its votes, and ranked candidate lines by the length along which one side looks like paper and the other does not. That raised Hough to 88% and the ensemble to 92% on the pilot.

## Results

### Base set: 300 random photos

A photo counts as a success if **all four corners** are within 18 px (1.5% of the image diagonal).

| Detector | Success rate (95% CI) | No detection | Median worst-corner error (95% CI) | Time / photo* |
|---|---|---|---|---|
| **Ensemble** | **92.7%** (89.1–95.1) | 0.0% | **2.1 px** (2.0–2.3) | 76 ms |
| Hough lines | 88.3% (84.2–91.5) | 0.3% | 2.2 px (2.1–2.3) | 57 ms |
| Segmentation | 70.0% (64.6–74.9) | 0.0% | 4.0 px (3.6–4.4) | 7 ms |
| Contour (Canny) | 64.0% (58.4–69.2) | 15.7% | 2.8 px (2.7–3.0) | 6 ms |

\*Single-threaded on a 2-core cloud CPU; the ensemble time includes all three detectors.

- **The selector is close to its ceiling.** At least one of the three detectors was right on 96.0% (93.1–97.7) of photos, and the ensemble picked a correct one on 92.7%. Its choices were Hough 48%, Contour 37% and Segmentation 14%.
- **The classic tutorial recipe is the least reliable.** Contour finds nothing at all on 15.7% of photos. When it does succeed, it is precise (2.8 px).

![Success rates](results/figures/success_rates.png)

### What breaks each detector

Success rate with and without each nuisance (base set):

| Detector | Pen across edge: no → yes | Second light sheet: no → yes | Shadow: no → yes |
|---|---|---|---|
| **Ensemble** | 93.3% → 91.2% | 97.5% → 83.2% | 92.9% → 92.4% |
| Hough lines | 89.5% → 85.7% | 93.0% → 79.2% | 88.5% → 88.1% |
| Segmentation | 67.9% → 74.7% | 78.4% → 53.5% | 70.9% → 68.6% |
| Contour (Canny) | **74.2% → 40.7%** | 70.4% → 51.5% | 63.2% → 65.3% |

(n = 209 / 91 photos without / with a pen, 199 / 101 without / with a second sheet, 182 / 118 without / with a shadow.)

- **A pen across one edge roughly halves Contour's success**, because it splits the closed outline. Hough barely notices: the broken edge's pieces still vote for the same line.
- **A second light sheet is the hardest case for everyone.** It drags Segmentation down by 25 points and is the main remaining failure of the ensemble.
- **Shadows do not matter** for any detector. All of them work on relative contrast, not absolute brightness.

### Robustness sweeps

![Robustness](results/figures/robustness.png)

| | 0° | 30° | 60° tilt | | σ = 0 | σ = 30 | σ = 50 noise |
|---|---|---|---|---|---|---|---|
| **Ensemble** | 100.0% | 97.5% | 90.0% | | 92.5% | 97.5% | 85.0% |
| Hough lines | 92.5% | 87.5% | **52.5%** | | 92.5% | 92.5% | 70.0% |
| Segmentation | 77.5% | 67.5% | 70.0% | | 67.5% | 65.0% | 65.0% |
| Contour (Canny) | 57.5% | 47.5% | 75.0% | | 62.5% | 55.0% | **30.0%** |

- **Hough degrades with steep perspective.** At 60° the two "parallel" sides of the page converge strongly, so the line families separate less cleanly.
- **Contour degrades with noise.** Speckle fragments the Canny edge map.
- **The ensemble stays at 82.5% or above at every level of both sweeps.** The detectors fail in different situations, so one of them is usually still right.
- With 40 photos per level, each point carries roughly ±10 percentage points of uncertainty. Read the trends, not individual steps.

### Error distribution and examples

![Corner error ECDF](results/figures/corner_error_ecdf.png)

The curves rise steeply around 2–4 px. Each detector's plateau after the 18 px threshold shows its share of photos that were simply wrong, not slightly off. Contour's curve stops at 84%: the remaining 16% are photos where it found nothing.

![Examples](results/figures/examples.png)

The last row is the worst ensemble failure. A straight clutter line in the background runs on across the page, and Hough took that line as the page's bottom edge. In the same photo the pen broke the outline, so Contour found nothing, and Segmentation merged the page with the light background. That left the wrong Hough outline as the best candidate. This pattern is typical: in 21 of the ensemble's 22 failures, the selected outline came from Hough.

### Scan quality

On successful photos, the rectified page has a median SSIM of **0.63** against the clean render (ensemble). The same photos rectified with the **true** corners reach **0.71**. That gap is the cost of a ~2 px corner error. SSIM is very sensitive to 1–2 px misregistration of thin text strokes. The ceiling of 0.71 itself is set by blur, noise and JPEG compression, not by geometry.

## Limitations

- **Synthetic data.** The renderer uses OpenCV's Hershey fonts, flat pages and simple clutter. Real photos add page curl, folds, glare, motion blur and lens distortion, none of which are modelled. The success rates measure the methods under controlled conditions, not a promise about real phone photos.
- **One page per photo, fully in frame.** Cropped pages, multiple pages and pages that fill the whole frame are not covered.
- **The 18 px success threshold is a choice.** The ECDF figure shows the full error distribution, so other thresholds can be read off directly.
- **Hand-tuned parameters** (Canny sigma, Hough threshold, contrast thresholds) were set on a separate 60-photo pilot (seeds 1000–1059), not on the reported photos. They are not tuned per photo.
- **Timing** is single-image, single-threaded Python on a small cloud CPU and will differ on other machines.

## How to run

```bash
git clone https://github.com/bahargoktas/opencv-document-scanner.git
cd opencv-document-scanner
pip install -r requirements.txt

python -m docscan benchmark                          # full benchmark, ~1.5 min on 2 cores
python -m docscan scan my_photo.jpg --out scan.png --debug detected.png   # scan your own photo
python -m docscan demo                               # synthetic photo -> scan, written to demo/
pytest -q                                            # 14 tests
```

`benchmark` writes `results/metrics.json` (all numbers above), `results/records.csv` (one row per photo and detector) and the figures. Everything is seeded (`--seed 42`). Use `--method contour|segment|hough` with `scan` to try a single detector, or `--color` to skip binarisation.

## Project structure

```
opencv-document-scanner/
├── docscan/
│   ├── synth.py       # synthetic photos with exact corner ground truth
│   ├── geometry.py    # corner ordering, edge maps, paperness, boundary score
│   ├── detect.py      # contour, segmentation, Hough detectors + ensemble selector
│   ├── rectify.py     # perspective warp, illumination flattening, adaptive threshold
│   ├── metrics.py     # corner error, success threshold, SSIM, Wilson / bootstrap CIs
│   ├── benchmark.py   # base set + sweeps, parallel evaluation, summary
│   ├── plots.py       # README figures
│   └── __main__.py    # CLI: benchmark | scan | demo
├── tests/test_docscan.py
├── results/           # metrics, per-photo records and figures from the last run
└── requirements.txt
```

## License

MIT, see [LICENSE](LICENSE).
