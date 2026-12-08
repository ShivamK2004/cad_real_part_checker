"""Regression test: python tests/test_samples.py   (or: pytest -q)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from partcheck import *

D = Path(__file__).resolve().parents[1] / "data"
EXPECTED = {   # image -> set of parts that must be ABSENT (visual ground truth)
    ("sample1", "BG_00"): set(),
    ("sample1", "BG_00_TestImage"): {"large_washer_1", "hex nut style 1 gradeab_iso-7_BRep_1.021"},
    ("sample1", "BG_00_TestImage2"): set(),
    ("sample1", "BG_00_TestImage3"): {"hex nut style 1 gradeab_iso-7_BRep_1.017"},
    ("sample2", "BG_00"): {"Bolts_M8_1", "Bolts_M8_2"},
}

def run(case, img):
    d = D / case
    parts = load_part_list(d / "0000.json", "Mask_00_00.bmp")
    res = check_parts(load_bgr(d / f"{img}.png"), load_bgr(d / "FG_00.png"),
                      load_label_mask(d / "Mask_00_00.bmp"), parts)
    return {r.name for r in res if r.status == ABSENT}

def test_samples():
    for (case, img), exp in EXPECTED.items():
        got = run(case, img)
        assert got == exp, f"{case}/{img}: expected {exp}, got {got}"

if __name__ == "__main__":
    test_samples(); print("all sample checks passed")
