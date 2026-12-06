"""Find one interdigitated electrode array (a "comb") in a picture that is
already square to the printer (X to the right, Y up) at a known scale.

The array is two solid bars with fingers running between them, and a narrow
gap where the fingers pause for a bridge. Seen from above that is: many
evenly spaced dark lines, all the same direction, with a thin pale column part
way along them. A general "group of lines" detector stops at that pale column
and reports half an array; this one measures the whole thing:

1. copper is dark and not blue (the blue mounts are dark too);
2. the picture is turned through a few degrees until the fingers' rows are
   sharpest: that is the array's turn;
3. the array's extent is the band of rows and columns that hold copper, with
   gaps narrower than a few mm (between fingers, at the bridge) bridged over,
   taking the band nearest where the array is expected.

All sizes come out in mm because the picture's scale is known.
"""
from __future__ import annotations

from typing import Any

import numpy as np

LAST_REASON = ""          # why the last find_comb returned None, for the operator


def _no(why: str) -> None:
    global LAST_REASON
    LAST_REASON = why
    return None


def copper_dark(rgb: np.ndarray) -> np.ndarray:  # noqa: D401
    """0..255: how copper-like each pixel is, whatever the lighting. Two cues,
    the stronger wins: colour strength (gold / brown copper is strongly
    coloured, the cream mount and glass are not) and darkness RELATIVE to the
    local surroundings (grey-looking copper lines on pale glass). Blue and
    cool grey metal are never copper."""
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = 255.0 * (mx - mn) / np.maximum(mx, 1.0)
    sat[r < b + 10.0] = 0.0
    sat[(r - g) < 4.0] = 0.0
    import cv2

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    k = max(3, int(round(min(gray.shape) / 30)) | 1)          # surroundings: about one finger gap
    bg = cv2.GaussianBlur(cv2.dilate(gray, np.ones((k, k), np.uint8)), (0, 0), k / 2)
    dark = np.clip((bg - gray) / np.maximum(bg, 1.0) * 400.0, 0, 255)
    dark[(r < b + 5.0) | (r < g + 2.0)] = 0.0  # neutral / cool / greenish: clamp metal, shadows; copper is a little red-warm
    d = np.maximum(sat, dark)
    d[b > r + 15.0] = 0.0                      # blue tape / mounts are never copper
    return np.clip(d, 0, 255).astype(np.uint8)


def _runs(on: np.ndarray, bridge: int) -> list[tuple[int, int]]:
    """Runs of True in a 1-D mask, with gaps of at most `bridge` cells joined."""
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    out, s, e = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - e - 1 <= bridge:
            e = i
        else:
            out.append((int(s), int(e)))
            s = e = i
    out.append((int(s), int(e)))
    return out


def _pick(runs: list[tuple[int, int]], centre: float, min_len: int) -> tuple[int, int] | None:
    """The run that holds the expected centre, else the longest near it."""
    runs = [r for r in runs if r[1] - r[0] + 1 >= min_len]
    if not runs:
        return None
    inside = [r for r in runs if r[0] <= centre <= r[1]]
    if inside:
        return max(inside, key=lambda r: r[1] - r[0])
    return min(runs, key=lambda r: min(abs(r[0] - centre), abs(r[1] - centre)) - 0.25 * (r[1] - r[0]))


def find_comb(rgb: np.ndarray, ppm: float, bounds_mm: tuple[float, float, float, float],
              expect_centre_mm: Any | None = None, max_tilt_deg: float = 4.0,
              gap_mm: float = 2.5, min_size_mm: float = 4.0,
              expect_size_mm: Any | None = None, size_range: tuple[float, float] = (0.55, 1.6),
              min_fingers: int = 5) -> dict[str, Any] | None:
    """The array in `rgb` (square to the printer, X right, Y up, ppm pixels
    per mm, covering bounds_mm = (x0, y0, x1, y1)).

    Returns {"corners_mm": [BL, BR, TR, TL], "angle_deg", "size_mm": [w, h],
    "fingers", "score"} or None. angle is + from +X toward +Y."""
    import cv2

    global LAST_REASON
    LAST_REASON = ""
    x0, y0, x1, y1 = (float(v) for v in bounds_mm)
    H, W = rgb.shape[:2]
    dark = copper_dark(rgb)
    thr, _ = cv2.threshold(dark, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(thr), 100.0)               # copper is strongly coloured; the cream mount and glass are not
    strong = (dark > thr).astype(np.uint8)
    # glare makes parts of the copper paler: weaker copper colour counts too where it
    # joins on to clear copper (hysteresis); weak specks on their own do not
    weak = (cv2.GaussianBlur(dark, (0, 0), max(1.0, ppm * 0.15)) > 0.65 * thr).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[(strong > 0) & (weak > 0)])] = True
    keep[0] = False
    add = keep[lab] & (dark > 0.65 * thr)                              # sharp edges, no blur halo
    if expect_centre_mm is not None and expect_size_mm is not None:
        # only inside where the glass should be (+0.5 mm): the clamp beside it is faintly copper-coloured too
        hx = (float(expect_size_mm[0]) / 2 + 0.5) * ppm
        hy = (float(expect_size_mm[1]) / 2 + 0.5) * ppm
        ex, ey = (float(expect_centre_mm[0]) - x0) * ppm, (y1 - float(expect_centre_mm[1])) * ppm
        inside = np.zeros_like(add)
        inside[max(0, int(ey - hy)):int(ey + hy) + 1, max(0, int(ex - hx)):int(ex + hx) + 1] = True
        add &= inside
    else:
        add[:] = False
    mask = np.maximum(strong, add.astype(np.uint8))
    if mask.mean() < 0.01:
        return _no("no copper-coloured area here")
    if expect_centre_mm is not None:
        cu = (float(expect_centre_mm[0]) - x0) * ppm
        cv_ = (y1 - float(expect_centre_mm[1])) * ppm
    else:
        cu, cv_ = W / 2.0, H / 2.0
    centre = (W / 2.0, H / 2.0)

    # 1. the turn: the angle at which the rows of the copper are sharpest (fingers lie along X)
    best_a, best_s = 0.0, -1.0
    for a in np.arange(-max_tilt_deg, max_tilt_deg + 1e-9, 0.25):
        M = cv2.getRotationMatrix2D(centre, float(a), 1.0)
        r = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
        prof = r.mean(1)
        s = float(np.std(np.diff(prof)))       # sharp finger edges: big row-to-row changes
        if s > best_s:
            best_a, best_s = float(a), s
    M = cv2.getRotationMatrix2D(centre, best_a, 1.0)
    rot = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    pc = M @ np.array([cu, cv_, 1.0])          # the expected centre in the turned picture

    # 2. the extent: rows and columns holding copper, gaps under gap_mm bridged
    bridge = max(1, int(round(gap_mm * ppm)))
    min_len = max(2, int(round(min_size_mm * ppm)))
    cols = (0, W - 1)
    rows = (0, H - 1)
    for _ in range(3):
        fr = rot[:, cols[0]:cols[1] + 1].mean(1)
        rr = _pick(_runs(fr > max(0.12, 0.25 * float(fr.max())), bridge), pc[1], min_len)
        if rr is None:
            return _no("no band of copper rows")
        fc = rot[rr[0]:rr[1] + 1, :].mean(0)
        cc = _pick(_runs(fc > max(0.10, 0.20 * float(fc.max())), bridge), pc[0], min_len)
        if cc is None:
            return _no("no band of copper columns")
        if (rr, cc) == (rows, cols):
            break
        rows, cols = rr, cc
    (r0, r1), (c0, c1) = rows, cols
    # the two bars at the ends of the fingers run a little past the outer fingers: include them
    k = max(2, int(round(0.6 * ppm)))
    for a_, b_ in ((c0, c0 + k), (c1 + 1 - k, c1 + 1)):
        edge = rot[:, a_:b_].mean(1) > 0.5
        for s_, e_ in _runs(edge, max(1, int(round(0.3 * ppm)))):
            if s_ <= r1 and e_ >= r0 and (e_ - s_) <= 1.5 * (r1 - r0 + 1):
                r0, r1 = min(r0, s_), max(r1, e_)

    # it must look like a comb: several evenly spaced finger rows, copper over a
    # fair part of the box (not a solid shadow, not a few specks), the size of an array
    band = rot[r0:r1 + 1, c0:c1 + 1].mean(1)
    on = band > 0.5 * float(band.max())
    starts = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    if on[0]:
        starts = np.r_[0, starts]
    fingers = int(len(starts))
    if fingers < min_fingers:
        return _no(f"only {fingers} finger rows (needs {min_fingers})")
    gaps = np.diff(starts).astype(float)
    if len(gaps) >= 2 and float(gaps.std() / max(1e-6, gaps.mean())) > 0.35:
        return _no("the rows are unevenly spaced, not fingers")
    fill = float(rot[r0:r1 + 1, c0:c1 + 1].mean())
    if not 0.12 <= fill <= 0.85:
        return _no(f"copper covers {fill * 100:.0f} % of the box (an array is 12-85 %)")
    sw, sh = (c1 + 1 - c0) / ppm, (r1 + 1 - r0) / ppm
    if expect_size_mm is not None:
        ex, ey = (float(v) for v in expect_size_mm)
        if not (size_range[0] <= sw / ex <= size_range[1] and size_range[0] <= sh / ey <= size_range[1]):
            return _no(f"found {sw:.1f} x {sh:.1f} mm, too far from the expected size")

    # 3. back to mm: corners of the band in the turned picture, unturned
    Mi = cv2.invertAffineTransform(M)
    box = np.array([[c0, r1 + 1], [c1 + 1, r1 + 1], [c1 + 1, r0], [c0, r0]], float)   # BL, BR, TR, TL (image y down)
    px = (Mi @ np.c_[box, np.ones(4)].T).T
    mm = np.c_[x0 + px[:, 0] / ppm, y1 - px[:, 1] / ppm]
    return {"corners_mm": mm.round(4).tolist(),
            "angle_deg": round(-best_a, 4),     # image y runs down, so a turn on the picture is the mirror one in mm
            "size_mm": [round(sw, 3), round(sh, 3)],
            "fingers": fingers, "fill": round(fill, 3), "score": round(best_s, 5)}


def find_red_mark(rgb: np.ndarray, ppm: float, bounds_mm: tuple[float, float, float, float],
                  expect_mm: Any, radius_mm: float = 6.0,
                  area_mm2: tuple[float, float] = (0.05, 12.0)) -> list[float] | None:
    """The red pen mark at the glass corner: the centre (printer mm) of the red
    blob nearest `expect_mm` within radius_mm, or None. Red means clearly
    redder than green and blue (copper is brown, the mounts white or blue)."""
    import cv2

    x0, y0, x1, y1 = (float(v) for v in bounds_mm)
    f = rgb.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    m = ((r - g > 35) & (r - b > 30) & (r > 90) & (g - b < 30)).astype(np.uint8)   # red pen: green ~ blue; copper/gold has green well above blue
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    best, best_d = None, None
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA] / (ppm * ppm)
        if not area_mm2[0] <= a <= area_mm2[1]:
            continue
        cx, cy = cent[i]
        p = [x0 + cx / ppm, y1 - cy / ppm]
        d = float(np.hypot(p[0] - float(expect_mm[0]), p[1] - float(expect_mm[1])))
        if d <= radius_mm and (best_d is None or d < best_d):
            best, best_d = p, d
    return None if best is None else [round(best[0], 4), round(best[1], 4)]


def line_pattern(rgb: np.ndarray, ppm: float, max_tilt_deg: float = 6.0) -> tuple[float, float]:
    """How strongly a picture of the glass shows the comb's evenly spaced lines,
    whatever their colour or the glare: (score 0..1, line spacing mm). Arrays
    score about 0.45-0.6 at about 2.4 mm spacing; empty mounts about 0.1."""
    import cv2

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(2.0, (4, 4)).apply(g).astype(np.float32)
    H, W = g.shape
    m = int(round(3 * ppm))
    best = (0.0, 0.0)
    if H <= 2 * m + 8 or W <= 2 * m + 8:
        return best
    for a in np.arange(-max_tilt_deg, max_tilt_deg + 1e-9, 0.5):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), float(a), 1.0)
        r = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        core = r[m:-m, m:-m]
        cw = core.shape[1]
        # the whole width, and three overlapping strips: glare washing out one side
        # must not hide the lines on the other
        parts = [core] + [core[:, int(a_ * cw):int((a_ + 0.45) * cw)] for a_ in (0.0, 0.275, 0.55)]
        for part in parts:
            if part.shape[1] < 4:
                continue
            prof = part.mean(1)
            n = max(3, int(6 * ppm))
            prof = prof - np.convolve(prof, np.ones(n) / n, mode="same")
            prof = prof[m:-m]
            if len(prof) < 16:
                continue
            F = np.abs(np.fft.rfft(prof * np.hanning(len(prof)))) ** 2
            f = np.fft.rfftfreq(len(prof), 1.0 / ppm)
            band = (f > 1 / 3.6) & (f < 1 / 1.8)
            tot = (f > 1 / 12) & (f < 2.0)
            if not band.any():
                continue
            i = int(np.argmax(np.where(band, F, 0)))
            sc = float(F[i] / max(F[tot].sum(), 1e-9))
            if sc > best[0]:
                best = (sc, float(1 / f[i]))
    return best



def find_by_pattern(rgb: np.ndarray, ppm: float, bounds_mm: tuple[float, float, float, float],
                    max_tilt_deg: float = 6.0) -> dict | None:
    """The array traced from its evenly spaced lines alone (any colour, glare):
    the lines' angle, and where they start and stop across and along. Returns
    like find_comb: corners_mm (BL, BR, TR, TL), angle_deg, size_mm, fingers,
    pitch_mm, score; None (LAST_REASON says why) when there is no clear pattern."""
    import cv2

    global LAST_REASON
    x0, y0, x1, y1 = bounds_mm
    # blue: gold and dark copper both read dark there against grey glass (in plain
    # grey, gold lines can look as bright as the glass)
    g = np.ascontiguousarray(rgb[..., 2])
    g = cv2.createCLAHE(2.0, (4, 4)).apply(g).astype(np.float32)
    H, W = g.shape
    m = int(round(2 * ppm))
    if H <= 2 * m + 16 or W <= 2 * m + 16:
        LAST_REASON = "too small to look for lines"
        return None

    def spectrum(img: np.ndarray) -> tuple[float, float, float]:
        prof = img.mean(1)
        n = max(3, int(6 * ppm))
        prof = prof - np.convolve(prof, np.ones(n) / n, mode="same")
        prof = prof[m:-m]
        F = np.abs(np.fft.rfft(prof * np.hanning(len(prof)))) ** 2
        f = np.fft.rfftfreq(len(prof), 1.0 / ppm)
        band = (f > 1 / 3.2) & (f < 1 / 2.0)
        tot = (f > 1 / 12) & (f < 2.0)
        if not band.any():
            return 0.0, 0.0, 0.0
        i = int(np.argmax(np.where(band, F, 0)))
        return float(F[i] / max(F[tot].sum(), 1e-9)), float(1 / f[i]), float(F[i])

    def rotated(a: float) -> np.ndarray:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), float(a), 1.0)
        return cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # the angle that makes the lines sharpest: coarse, then fine around the best
    best = (-1.0, 0.0, 0.0, 0.0)
    for a in np.arange(-max_tilt_deg, max_tilt_deg + 1e-9, 1.0):
        r = rotated(a)[m:-m, m:-m]
        cw = r.shape[1]
        for part in (r, r[:, :int(0.5 * cw)], r[:, int(0.5 * cw):]):
            sc, pitch, pw = spectrum(part)
            if pw * sc > best[0]:
                best = (pw * sc, a, sc, pitch)
    a0 = best[1]
    _, _, score, pitch = best

    def sharp(a: float) -> float:
        # lines lined up with the rows make the row-average profile swing hardest
        prof = rotated(a)[m:-m, m:-m].mean(1)
        n = max(3, int(round(pitch * ppm)))
        return float(np.var(prof - np.convolve(prof, np.ones(n) / n, mode="same")))
    cand = np.arange(a0 - 1.5, a0 + 1.5 + 1e-9, 0.1)
    ang = float(cand[int(np.argmax([sharp(a) for a in cand]))])
    if score < 0.25 or not 2.0 <= pitch <= 3.2:
        LAST_REASON = f"no clear line pattern (score {score:.2f}, spacing {pitch:.1f} mm)"
        return None
    r = rotated(ang)
    # how strongly each spot carries lines at that spacing (a Gabor filter across the lines)
    sig = 1.2 * pitch * ppm
    half = int(3 * sig)
    yy = np.arange(-half, half + 1, dtype=np.float32)
    env = np.exp(-yy ** 2 / (2 * sig ** 2))
    kc = (env * np.cos(2 * np.pi * yy / (pitch * ppm))).reshape(-1, 1)
    ks = (env * np.sin(2 * np.pi * yy / (pitch * ppm))).reshape(-1, 1)
    kc -= kc.mean()
    e = np.hypot(cv2.filter2D(r, -1, kc), cv2.filter2D(r, -1, ks))
    e = cv2.GaussianBlur(e, (0, 0), max(1.0, 0.5 * ppm))
    # glare: washed-out white says nothing either way, so it does not count against the lines
    white = (rgb.min(axis=2) > 225).astype(np.uint8)
    Mr = cv2.getRotationMatrix2D((W / 2, H / 2), float(ang), 1.0)
    white = cv2.dilate(cv2.warpAffine(white, Mr, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE),
                       np.ones((int(ppm), int(ppm)), np.uint8)) > 0
    e = e.astype(np.float64)
    e[white] = np.nan

    def run(profile: np.ndarray) -> tuple[int, int] | None:
        p = profile.copy()
        if np.isnan(p).all():
            return None
        # stretches hidden by glare take the strength of what is around them
        idx = np.arange(len(p))
        ok = ~np.isnan(p)
        p = np.interp(idx, idx[ok], p[ok])
        thr = 0.45 * float(p.max())
        on = p > thr
        best_r, start = None, None
        for i, v in enumerate(np.append(on, False)):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if best_r is None or i - start > best_r[1] - best_r[0]:
                    best_r = (start, i - 1)
                start = None
        return best_r

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        colp = np.nanmean(e[m:-m, :], axis=0)
    cx = run(colp)
    if cx is None:
        LAST_REASON = "line pattern has no clear ends"
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cy = run(np.nanmean(e[:, cx[0]:cx[1] + 1], axis=1))
    if cy is None:
        LAST_REASON = "line pattern has no clear top and bottom"
        return None
    # the Gabor envelope spreads half a line past the last line each way: pull it back in
    pad = 0.5 * pitch * ppm
    ya, yb = cy[0] + pad, cy[1] - pad
    xa, xb = float(cx[0]), float(cx[1])
    if yb - ya < 2 * pitch * ppm or xb - xa < 5 * ppm:
        LAST_REASON = "line pattern too small to be an array"
        return None
    # corners in the rotated crop -> the crop -> mm (BL, BR, TR, TL; image y grows downward)
    Mi = cv2.invertAffineTransform(cv2.getRotationMatrix2D((W / 2, H / 2), float(ang), 1.0))
    pts = np.array([[xa, yb], [xb, yb], [xb, ya], [xa, ya]], np.float64)
    back = (Mi[:, :2] @ pts.T).T + Mi[:, 2]
    mm = np.c_[x0 + back[:, 0] / ppm, y1 - back[:, 1] / ppm]
    size = (float((xb - xa) / ppm), float((yb - ya) / ppm))
    LAST_REASON = ""
    return {"corners_mm": mm.round(3).tolist(), "angle_deg": round(-float(ang), 2), "size_mm": [round(size[0], 2), round(size[1], 2)],
            "fingers": int(round(size[1] / pitch)) + 1, "pitch_mm": round(pitch, 2), "score": round(score, 2),
            "method": "line pattern"}
