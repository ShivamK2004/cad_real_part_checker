#!/usr/bin/env python3
"""Check which CAD parts are present / absent in a real photograph.

Example
-------
python check_parts.py --real data/sample1/BG_00_TestImage.png \
                      --cad  data/sample1/FG_00.png \
                      --mask data/sample1/Mask_00_00.bmp \
                      --json data/sample1/0000.json  --out outputs/demo
"""
import argparse, csv, sys
from pathlib import Path
import cv2
from partcheck import (Config, check_parts, load_bgr, load_label_mask, load_part_list,
                       results_to_json, render, align_real_to_cad, PRESENT, ABSENT, NOT_VISIBLE)
from partcheck.viz import downscale_for_save


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, help="real photo of the physical part")
    ap.add_argument("--cad", required=True, help="CAD render image")
    ap.add_argument("--mask", required=True, help="label mask (pixel value = part id)")
    ap.add_argument("--json", required=True, help="json: part name -> StencilValue")
    ap.add_argument("--out", default="outputs/result", help="output folder")
    ap.add_argument("--present-thr", type=float, default=Config.present_thr, help="min NCC shape match")
    ap.add_argument("--contrast-thr", type=float, default=Config.contrast_thr, help="min texture contrast vs bare plate")
    ap.add_argument("--rel-std-thr", type=float, default=Config.rel_std_thr, help="min intensity spread vs peer parts")
    ap.add_argument("--align", action="store_true", help="ECC-affine align the real photo to the CAD view first")
    ap.add_argument("--min-pixels", type=int, default=Config.min_pixels, help="parts smaller than this are NOT_VISIBLE")
    a = ap.parse_args(argv)

    cfg = Config(present_thr=a.present_thr, contrast_thr=a.contrast_thr, min_pixels=a.min_pixels, rel_std_thr=a.rel_std_thr)
    real, cad = load_bgr(a.real), load_bgr(a.cad)
    lm = load_label_mask(a.mask)
    if a.align:
        real, Hm, ok = align_real_to_cad(real, cad)
        print('alignment:', 'ok' if ok else 'FAILED (using unaligned image)')
    parts = load_part_list(a.json, Path(a.mask).name)
    res = check_parts(real, cad, lm, parts, cfg)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    results_to_json(res, out / "results.json")
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["part", "stencil_value", "pixels", "status", "ncc", "contrast", "rel_std"])
        for r in res:
            w.writerow([r.name, r.stencil_value, r.pixels, r.status, f"{r.score:.3f}", f"{r.contrast:.3f}", f"{r.rel_std:.3f}"])
    for k, img in render(real, cad, lm, res).items():
        cv2.imwrite(str(out / f"{k}.jpg"), downscale_for_save(img), [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"\n{'PART':45s} {'STATUS':12s} NCC   CONTRAST")
    for r in res:
        print(f"{r.name[:44]:45s} {r.status:12s} {r.score:5.2f} {r.contrast:6.2f} {r.rel_std:5.2f}")
    c = lambda s: sum(r.status == s for r in res)
    print(f"\nPRESENT {c(PRESENT)} | ABSENT {c(ABSENT)} | NOT_VISIBLE {c(NOT_VISIBLE)}   -> {out}/")
    return res


if __name__ == "__main__":
    main()
