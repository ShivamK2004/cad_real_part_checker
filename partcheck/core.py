"""Core logic: decide, for every part in the CAD part-list, whether it is
present in the real photograph.

Idea
----
The CAD render (FG) and the real photo (BG) show the same object from roughly
the same viewpoint, but with a huge appearance gap (colour, texture, light).
Raw pixel/colour comparison is useless, so we compare *structure*:

  1. Convert both images to blurred edge-magnitude maps (domain-robust).
  2. For every part, cut the CAD edge map under that part's mask (+ margin) and
     slide it over the real edge map within a small window (absorbs small pose
     / alignment errors).  The best normalised cross-correlation (NCC) is the
     part's *match score*.
  3. Two cues are combined:
       * contrast  - mean edge energy of the real image under the (shifted)
                     part, divided by the energy of the bare steel plate.  A
                     fastener is far "busier" than a smooth plate (>=1.8x);
                     a missing one collapses to ~0.1-0.8x.
       * match     - the NCC above, i.e. does the *shape* agree?
     PRESENT needs both cues to pass, otherwise ABSENT.
  4. Parts with (almost) no pixels in the mask cannot be judged from this
     viewpoint -> NOT_VISIBLE (reported honestly instead of guessed).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

PRESENT, ABSENT, NOT_VISIBLE = "PRESENT", "ABSENT", "NOT_VISIBLE"


@dataclass
class PartResult:
    name: str
    stencil_value: int
    pixels: int            # area of the part in the (full-res) CAD mask
    score: float           # best NCC (-1..1); nan if not evaluated
    contrast: float        # edge energy under part / bare-plate energy
    shift: tuple           # (dx, dy) in full-res pixels that gave the best score
    status: str
    bbox: tuple            # x0, y0, x1, y1 in full-res pixels (or None)
    rel_std: float = float('nan')  # intensity spread under part / median of peer parts


@dataclass
class Config:
    work_scale: float = 0.25      # images are processed at this scale
    min_pixels: int = 400         # full-res px; below -> NOT_VISIBLE
    search_px: int = 60           # +- shift search (full-res px)
    margin_px: int = 24           # context around the part (full-res px)
    present_thr: float = 0.20     # NCC      >= thr -> shape agrees
    contrast_thr: float = 1.70    # contrast >= thr -> region is textured, not bare plate
    rel_std_thr: float = 0.55     # intensity-spread vs. peer fasteners (catches painted-over parts)
    min_peers: int = 5            # similar-size peers needed before the peer cue is used
    structural_frac: float = 0.05 # parts covering > 5% of the image skip the contrast cue
    blur_sigma: float = 2.0       # edge-map smoothing (work-scale px)


# --------------------------------------------------------------------------- IO
def load_part_list(json_path: str | Path, mask_name: str | None = None):
    data = json.loads(Path(json_path).read_text(encoding="utf-8-sig"))
    if mask_name and mask_name in data:
        return data[mask_name]
    return next(iter(data.values()))          # first (only) key


def load_label_mask(mask_path: str | Path) -> np.ndarray:
    """Mask pixel value = part id.  Stored in the red channel (R==ID, G=B=0);
    for a true grayscale file all channels are equal -> same result."""
    m = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(mask_path)
    if m.ndim == 3:
        m = m[..., 2] if m[..., 2].max() > 0 else m[..., 0]
    return m


def load_bgr(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 3 and im.shape[2] == 4:
        a = im[..., 3:4].astype(np.float32) / 255
        im = (im[..., :3] * a).astype(np.uint8)    # composite on black
    return im


# ------------------------------------------------------------------ edge maps
def edge_map(bgr: np.ndarray, sigma: float) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    mag = np.log1p(mag)                      # tame huge CAD/real contrast gap
    return cv2.GaussianBlur(mag, (0, 0), sigma)


# --------------------------------------------------------------------- scoring
def score_part(E_real, E_cad, pmask, cfg: Config):
    """Return (best_ncc, (dx,dy)); shift is reported in full-res pixels."""
    s = cfg.work_scale
    mar = max(2, int(cfg.margin_px * s))
    srch = max(2, int(cfg.search_px * s))
    ys, xs = np.where(pmask)
    h, w = pmask.shape
    x0, x1 = max(xs.min() - mar, 0), min(xs.max() + mar + 1, w)
    y0, y1 = max(ys.min() - mar, 0), min(ys.max() + mar + 1, h)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mar + 1, 2 * mar + 1))
    region = cv2.dilate(pmask.astype(np.uint8), k)[y0:y1, x0:x1].astype(np.float32)
    tpl = E_cad[y0:y1, x0:x1] * region
    # centre-weight: emphasise the part itself over its context ring
    tpl = tpl - (tpl.sum() / max(region.sum(), 1)) * region
    X0, X1 = max(x0 - srch, 0), min(x1 + srch, w)
    Y0, Y1 = max(y0 - srch, 0), min(y1 + srch, h)
    win = E_real[Y0:Y1, X0:X1]
    if tpl.std() < 1e-6 or win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
        return float("nan"), (0, 0)
    res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED, mask=region)
    res = np.nan_to_num(res, nan=-1, posinf=-1, neginf=-1)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return float(mx), (int((X0 + loc[0] - x0) / cfg.work_scale), int((Y0 + loc[1] - y0) / cfg.work_scale))


def _largest_component(mask_u8):
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask_u8)
    if n < 2:
        return mask_u8.astype(bool)
    return lbl == 1 + int(np.argmax(st[1:, 4]))


def _intensity_std(gray, pm, dx, dy):
    py, px = np.where(pm)
    py = np.clip(py + int(round(dy)), 0, gray.shape[0] - 1)
    px = np.clip(px + int(round(dx)), 0, gray.shape[1] - 1)
    return float(gray[py, px].std())


def _plate_reference(lab_s, E_cad):
    """Pixels of the bare front plate: 'box' pixels away from every other part,
    inside the bounding box of all small parts (the fasteners).  The 'box' is
    the label with the largest area."""
    ids, cnt = np.unique(lab_s[lab_s > 0], return_counts=True)
    box_id = ids[np.argmax(cnt)]
    small = (lab_s > 0) & (lab_s != box_id)
    near = cv2.dilate(small.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    plate = (lab_s == box_id) & ~near
    ys, xs = np.where(small)
    if len(ys):
        roi = np.zeros_like(plate)
        roi[ys.min():ys.max(), xs.min():xs.max()] = True
        plate &= roi
    return plate


def align_real_to_cad(real_bgr, cad_bgr, scale=0.25, iters=200):
    """Optional pose compensation: warp the real photo onto the CAD view with an
    affine transform found by ECC maximisation on edge maps (kept only if the
    edge correlation actually improves).  Returns (warped, H, ok).
    Needs a rough initial overlap (same object, similar view)."""
    H_, W_ = cad_bgr.shape[:2]
    if real_bgr.shape[:2] != (H_, W_):
        real_bgr = cv2.resize(real_bgr, (W_, H_), interpolation=cv2.INTER_AREA)
    sm = lambda im: cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    Er, Ec = edge_map(sm(real_bgr), 3.0), edge_map(sm(cad_bgr), 3.0)
    Er = cv2.normalize(Er, None, 0, 1, cv2.NORM_MINMAX); Ec = cv2.normalize(Ec, None, 0, 1, cv2.NORM_MINMAX)
    def ncc(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    before = ncc(Ec, Er)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
        _, warp = cv2.findTransformECC(Ec, Er, warp, cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:
        return real_bgr, np.eye(3), False
    warped = cv2.warpAffine(Er, warp, Ec.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    if ncc(Ec, warped) <= before + 0.01:          # no real improvement -> keep original
        return real_bgr, np.eye(3), False
    A = np.vstack([warp, [0, 0, 1]]).astype(np.float64)
    S = np.diag([scale, scale, 1.0]); Hfull = np.linalg.inv(S) @ A @ S
    out = cv2.warpPerspective(real_bgr, Hfull, (W_, H_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return out, Hfull, True


def check_parts(real_bgr, cad_bgr, label_mask, parts, cfg: Config | None = None):
    cfg = cfg or Config()
    s = cfg.work_scale
    H, W = label_mask.shape[:2]
    if real_bgr.shape[:2] != (H, W):
        real_bgr = cv2.resize(real_bgr, (W, H), interpolation=cv2.INTER_AREA)
    if cad_bgr.shape[:2] != (H, W):
        cad_bgr = cv2.resize(cad_bgr, (W, H), interpolation=cv2.INTER_AREA)
    sm = lambda im, f: cv2.resize(im, None, fx=s, fy=s, interpolation=f)
    E_real = edge_map(sm(real_bgr, cv2.INTER_AREA), cfg.blur_sigma)
    E_cad = edge_map(sm(cad_bgr, cv2.INTER_AREA), cfg.blur_sigma)
    lab_s = sm(label_mask, cv2.INTER_NEAREST)
    plate = _plate_reference(lab_s, E_cad)
    base = float(np.median(E_real[plate])) if plate.any() else float(np.median(E_real))
    hs, ws = lab_s.shape
    gray_s = cv2.cvtColor(sm(real_bgr, cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)

    out = []
    for p in parts:
        v = int(p["StencilValue"])
        full = label_mask == v
        npx = int(full.sum())
        if npx < cfg.min_pixels:
            out.append(PartResult(p["Name"], v, npx, float("nan"), float("nan"), (0, 0), NOT_VISIBLE, None))
            continue
        # bbox of the main visible blob (a part can have tiny disconnected slivers)
        ys, xs = np.where(_largest_component(full.astype(np.uint8)))
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        pm = _largest_component((lab_s == v).astype(np.uint8))   # main visible blob
        if pm.sum() < 4:
            out.append(PartResult(p["Name"], v, npx, float("nan"), float("nan"), (0, 0), NOT_VISIBLE, bbox))
            continue
        sc, (dx_s, dy_s) = score_part(E_real, E_cad, pm, cfg)
        # contrast cue, measured where the shape matched best
        py, px = np.where(pm)
        py2 = np.clip(py + int(round(dy_s * s)), 0, hs - 1)
        px2 = np.clip(px + int(round(dx_s * s)), 0, ws - 1)
        con = float(E_real[py2, px2].mean() / base) if base > 0 else float("nan")
        # Large structural parts (the box itself) *define* the plate baseline, so the
        # contrast cue is meaningless for them -> judge by shape match only.
        structural = npx > cfg.structural_frac * H * W
        ok = (not np.isnan(sc)) and sc >= cfg.present_thr and (structural or con >= cfg.contrast_thr)
        std = _intensity_std(gray_s, pm, dx_s * s, dy_s * s)
        r = PartResult(p["Name"], v, npx, sc, con, (int(dx_s), int(dy_s)),
                       PRESENT if ok else ABSENT, bbox)
        r._std, r._structural = std, structural
        out.append(r)
    # Third cue: a part that passed but is much 'flatter' than similar-sized peer
    # parts (e.g. a bolt head painted over, washer still visible) -> ABSENT.
    # Needs >=min_peers similar peers, otherwise the cue is skipped (no reference).
    cand = [r for r in out if r.status == PRESENT and not r._structural]
    for r in cand:
        peers = [q._std for q in cand if q is not r and 0.5 <= q.pixels / r.pixels <= 2.0]
        if len(peers) < cfg.min_peers:
            continue
        ref = float(np.median(peers))
        r.rel_std = r._std / ref if ref > 0 else float("nan")
    for r in cand:
        if r.rel_std == r.rel_std and r.rel_std < cfg.rel_std_thr:
            r.status = ABSENT
    return out


def results_to_json(results, path):
    Path(path).write_text(json.dumps([asdict(r) for r in results], indent=2, default=str))
