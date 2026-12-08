# CAD vs Real – Missing Part Detector  (AI Developer Intern – Problem 1)

Given a **CAD render**, its **part-label mask** + **JSON part list**, and a **real photo**,
decide for every listed part whether it is **PRESENT** or **ABSENT** in the real image,
and highlight the result.

## Data layout (as found in the supplied folder)
| Role | File in sample | Notes |
|---|---|---|
| Real photo | `BG_00*.png` | `BG_00_TestImage*.png` are variants with parts removed/edited |
| CAD render | `FG_00.png` | |
| Part mask | `Mask_00_00.bmp` | part id stored in the **red channel** |
| Part list | `0000.json` | `{mask file: [{Name, StencilValue}, …]}` |

## Quick start
```bash
pip install -r requirements.txt
./run_demo.sh                       # runs all bundled samples -> outputs/
# or a single case
python check_parts.py --real data/sample1/BG_00_TestImage.png \
  --cad data/sample1/FG_00.png --mask data/sample1/Mask_00_00.bmp \
  --json data/sample1/0000.json --out outputs/demo
```

## Outputs (per run, in `--out`)
* `real_present_absent.jpg` – real photo: **green = present, red = absent** (red box + "MISSING: name")
* `cad_present_absent.jpg`  – same colouring on the CAD image
* `absent_only.jpg`         – only the absent parts highlighted
* `side_by_side.jpg`        – real + CAD next to each other
* `results.csv` / `results.json` – per part: status, NCC, contrast, pixel area

Status values: `PRESENT`, `ABSENT`, `NOT_VISIBLE` (the part has < 400 px in the CAD mask – hidden,
a sliver or on the far side – so it **cannot be judged from this view**; we say so instead of guessing).

## Method (classical CV, no training needed)
CAD and photo differ hugely in colour/texture, so we compare **structure**, not pixels.
1. Blurred log-Sobel *edge-energy* maps of both images.
2. Per part: take the CAD edge map under the part's mask (largest visible blob + margin),
   slide it ±60 px over the real edge map (absorbs small pose error) → best **NCC** (shape match).
3. **Contrast cue**: edge energy of the real image under the part ÷ edge energy of the bare plate.
   Fasteners are far "busier" than smooth steel (≥1.9×); a removed one drops to 0.1–0.8×.
4. **Peer-flatness cue** (`rel_std`): intensity spread under the part ÷ median of ≥4 similar-sized peer parts.
   Below 0.55 → demoted to ABSENT. Catches a bolt head painted over while its washer remains.
5. `PRESENT` ⇔ NCC ≥ 0.20 **and** contrast ≥ 1.70 **and** rel_std ≥ 0.55
   (large structural parts such as the box use NCC only; rel_std is skipped when < 4 peers exist).
6. Optional `--align`: ECC affine alignment of the photo to the CAD view, applied only if edge correlation improves.

Thresholds are CLI flags (`--present-thr`, `--contrast-thr`, `--min-pixels`).

## Results on the bundled data
| Image | Ground truth (visual) | Detected absent |
|---|---|---|
| `BG_00` | all present | none ✔ |
| `BG_00_TestImage` | top-right bolt + washer removed | `large_washer_1`, `…BRep_1.021` ✔ |
| `BG_00_TestImage2` | top-right bolt shifted/distorted but present | none ✔ |
| `BG_00_TestImage3` | top-left bolt head painted out | `…BRep_1.017` ✔ (via peer-flatness cue) |
| `sample2/BG_00` (different view) | two top bolts missing | `Bolts_M8_1`, `Bolts_M8_2` ✔ |

### Demo 3 overall result

The pre-generated `outputs/demo3/` result is for the painted-out top-left fastener case:

| Overall status | Count |
|---|---:|
| PRESENT | 15 |
| ABSENT | 1 |
| NOT_VISIBLE | 16 |

**Detected missing part:** `hex nut style 1 gradeab_iso-7_BRep_1.017`

| Metric | Value |
|---|---:|
| NCC | 0.305 |
| Edge contrast | 1.846 |
| Peer-normalized flatness (`rel_std`) | 0.451 |
| Stencil value | 25 |
| Mask pixels | 31,493 |

The peer-flatness value is below the default `0.55` threshold, so this part is demoted from PRESENT to ABSENT. It is highlighted in red in `outputs/demo3/real_present_absent.jpg` and `outputs/demo3/absent_only.jpg`; the complete 32-part result is available in `outputs/demo3/results.csv` and `outputs/demo3/results.json`.

## Known limitations / future work
* Alignment: default assumes CAD and photo are roughly aligned. `--align` handles modest shift/scale/rotation
  (affine); for strong perspective change use a plate-corner / fastener homography (`cv2.findHomography`).
  On the supplied samples `--align` correctly declines (no improvement) and falls back to the original image.
* The peer-flatness threshold (0.55) is tuned on few images; a learned patch classifier
  (small CNN / DINOv2 features on mask crops, trained on present vs removed parts) is the robust upgrade.
* Parts under 400 px are `NOT_VISIBLE`; a second camera view would resolve them.
* Occluded-but-present parts can be flagged absent; multi-view fusion helps.
* Thresholds were tuned on 5 images only - validate on more data before trusting.

## Tests
`python tests/test_samples.py` checks all 5 bundled cases against visual ground truth.

## Layout
```
check_parts.py      CLI (flags: --align --present-thr --contrast-thr --rel-std-thr --min-pixels)
tests/              regression test on bundled samples
partcheck/core.py   loading, edge maps, scoring, decision
partcheck/viz.py    highlight rendering
data/               sample1/ (4 real variants + CAD + mask + json), sample2/
outputs/            pre-generated results
```
