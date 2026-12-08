"""Visualisation: highlight present / absent parts on the real and CAD images."""
from __future__ import annotations
import cv2
import numpy as np
from .core import PRESENT, ABSENT, NOT_VISIBLE

GREEN, RED, GREY = (60, 200, 60), (40, 40, 235), (170, 170, 170)   # BGR


def _short(name, n=22):
    return name if len(name) <= n else name[: n - 1] + "…"


def _tint(img, mask, color, alpha=0.45):
    m = mask.astype(bool)
    img[m] = (img[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def _outline(img, mask, color, thick):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, color, thick)


def _label(img, text, org, color, scale, thick):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# Structural parts (huge area) are drawn only as a thin outline, not tinted,
# so they do not hide the fasteners on top of them.
def render(real_bgr, cad_bgr, label_mask, results, big_frac=0.05, max_w=1600):
    H, W = label_mask.shape[:2]
    real = cv2.resize(real_bgr, (W, H), interpolation=cv2.INTER_AREA) if real_bgr.shape[:2] != (H, W) else real_bgr
    cad = cv2.resize(cad_bgr, (W, H), interpolation=cv2.INTER_AREA) if cad_bgr.shape[:2] != (H, W) else cad_bgr
    sc = max(H, W) / 1600.0
    th = max(2, int(3 * sc)); fs = 0.7 * sc

    real_v, cad_v = real.copy(), cad.copy()
    missing_overlay = real.copy()
    for r in results:
        if r.status == NOT_VISIBLE:
            continue
        m = label_mask == r.stencil_value
        big = m.sum() > big_frac * H * W
        col = GREEN if r.status == PRESENT else RED
        # Real image: parts located where the CAD says they are, shifted by the match offset.
        M = np.float32([[1, 0, r.shift[0]], [0, 1, r.shift[1]]])
        ms = cv2.warpAffine(m.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
        if r.status == PRESENT:
            if not big:
                _tint(real_v, ms, col, 0.35)
            _outline(real_v, ms, col, th)
            if not big:
                _tint(cad_v, m, col, 0.35)
            _outline(cad_v, m, col, th)
        else:  # ABSENT -> highlight expected location in real, and the part in CAD
            _tint(real_v, m, RED, 0.45)
            _outline(real_v, m, RED, th + 1)
            _tint(cad_v, m, RED, 0.45)
            _outline(cad_v, m, RED, th + 1)
            if r.bbox:
                x0, y0, x1, y1 = r.bbox
                p = int(20 * sc)
                cv2.rectangle(real_v, (x0 - p, y0 - p), (x1 + p, y1 + p), RED, th + 2)
                _label(real_v, "MISSING: " + _short(r.name), (max(x0 - p, 5), max(y0 - p - 8, 25)), (255, 255, 255), fs, th)

    # absent-only panel: real image, everything present dimmed, absent parts highlighted
    dim = (real * 0.45).astype(np.uint8)
    for r in results:
        if r.status == ABSENT:
            m = label_mask == r.stencil_value
            dim[m] = real[m]
            _tint(dim, m, RED, 0.35)
            _outline(dim, m, RED, th + 1)

    def banner(img, text, color):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (W, int(60 * sc)), (25, 25, 25), -1)
        _label(out, text, (int(15 * sc), int(42 * sc)), color, 1.0 * sc, th)
        return out

    n_p = sum(r.status == PRESENT for r in results)
    n_a = sum(r.status == ABSENT for r in results)
    n_n = sum(r.status == NOT_VISIBLE for r in results)
    panels = {
        "real_present_absent": banner(real_v, f"REAL image   green = present ({n_p})   red = absent ({n_a})", (255, 255, 255)),
        "cad_present_absent": banner(cad_v, f"CAD image   green = present in real   red = absent in real", (255, 255, 255)),
        "absent_only": banner(dim, f"ABSENT parts only ({n_a})", (80, 80, 255)),
    }
    sheet = np.hstack([cv2.resize(panels["real_present_absent"], (W // 2, H // 2)),
                       cv2.resize(panels["cad_present_absent"], (W // 2, H // 2))])
    panels["side_by_side"] = sheet
    return panels


def downscale_for_save(img, max_w=2000):
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    f = max_w / w
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
