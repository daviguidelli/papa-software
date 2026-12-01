"""Electrode-array registration: theoretical vs actual position of one array,
and the scrub pattern moved onto the actual array.

Coordinate systems
------------------
* image: pixels of the straightened (lens-corrected) full-resolution photo,
  x to the right, y DOWN. Converted to machine mm elsewhere (server: the
  camera calibration); nothing here works in pixels.
* machine (global): printer X / Y in mm, as Klipper moves them.
* local (one array): mm from that array's reference origin. The origin is
  the array's corner with the lowest machine X and lowest machine Y (the
  operator's "bottom-left"); local +u runs along machine +X, local +v along
  machine +Y for an unturned array (theoretical orientation 0 deg).

The scrub pattern (papa.ops.scrub) has its own frame: (0, 0) is its sketch's
top-left corner and its local x / y map to machine axes through
`machine.axes` (here +X / -Y). An array of w x h placed with its reference
origin O therefore has the pattern start S at the pattern's local (0, h).

Correction
----------
With the theoretical origin Ot, the actual origin Oa and the turn theta
(actual diagonal angle minus theoretical diagonal angle), every point P of
the original pattern goes to

    P' = Oa + R(theta) (P - Ot)        R = [[cos, -sin], [sin, cos]]

(the spec's formula). Rotation is about the array's own origin, never the
image or tray centre; nothing is scaled. Applied to the pattern it is the
same pattern with start S' = Oa + R(theta)(S - Ot) and rotation_deg = theta,
which is how the existing scrub code turns and places a pattern, so the
moves, rows, hops, Z and speeds are unchanged.

Every function is pure: the original pattern is never edited; a corrected
one is always rebuilt from it.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from papa.ops.geometry import axis_matrix, to_machine


def rot(theta_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def array_extent(w: float, h: float, axes: dict[str, str]) -> np.ndarray:
    """The array's size along machine X and Y (unturned): the pattern's w and
    h mapped through the machine axes."""
    (ax, ay), (bx, by) = axis_matrix(axes)
    return np.array([abs(w * ax + h * bx), abs(w * ay + h * by)])


REF_DEFAULT = (-1, -1)      # which corner the origin is: (-1, -1) lowest X and Y, (1, 1) highest X and Y, ...


def signed_extent(w: float, h: float, axes: dict[str, str], ref: tuple = REF_DEFAULT) -> np.ndarray:
    """From the reference corner to the opposite one, unturned, in machine mm:
    the array runs toward +X from a low-X corner and toward -X from a high-X one."""
    ex, ey = array_extent(w, h, axes)
    return np.array([-(ref[0] or -1) * ex, -(ref[1] or -1) * ey])


def theoretical_outline(origin: Any, w: float, h: float, axes: dict[str, str],
                        ref: tuple = REF_DEFAULT) -> np.ndarray:
    """Corners of the unturned array in machine mm: the reference corner
    (origin), then along X, then the opposite corner, then along Y."""
    o = np.asarray(origin, float)
    ex, ey = signed_extent(w, h, axes, ref)
    return np.array([o, o + [ex, 0], o + [ex, ey], o + [0, ey]])


def pattern_start(origin: Any, w: float, h: float, axes: dict[str, str],
                  ref: tuple = REF_DEFAULT) -> np.ndarray:
    """Where the scrub pattern's own (0, 0) is when the array's reference origin
    is at `origin`, unturned: the outline corner the pattern's local +x and
    local +y run away from."""
    (ax, ay), (bx, by) = axis_matrix(axes)
    o = np.asarray(origin, float)
    ex, ey = array_extent(w, h, axes)
    sx, sy = signed_extent(w, h, axes, ref)
    lo = np.array([o[0] + min(0.0, sx), o[1] + min(0.0, sy)])     # the rectangle's low X, low Y corner
    dx, dy = w * ax + h * bx, w * ay + h * by          # pattern's (w, h) corner relative to its (0, 0)
    return np.array([lo[0] if dx >= 0 else lo[0] + ex, lo[1] if dy >= 0 else lo[1] + ey])


def transform(points: Any, ot: Any, oa: Any, theta_deg: float) -> np.ndarray:
    """P' = Oa + R(theta)(P - Ot) for one point or an (n, 2) array."""
    p = np.asarray(points, float)
    one = p.ndim == 1
    p = p.reshape(-1, 2)
    out = np.asarray(oa, float) + (p - np.asarray(ot, float)) @ rot(theta_deg).T
    return out[0] if one else out


def norm_deg(a: float) -> float:
    """Angle in (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def measure(ot: Any, w: float, h: float, axes: dict[str, str], bl: Any, tr: Any,
            corners4: Any | None = None, ref: tuple = REF_DEFAULT) -> dict[str, Any]:
    """Translation, turn and size of the actual array.

    dx, dy: actual origin minus theoretical origin (machine mm, machine signs).
    theta: atan2 of the actual diagonal (BL -> TR) minus atan2 of the
    theoretical diagonal (for an unturned array atan2(h_y, w_x)); + is from
    +X toward +Y, like the scrub pattern's rotation_deg.
    size: actual diagonal / theoretical diagonal (1.0 = the right size).
    With all four corners known, the edges' mean direction is reported as a
    check on theta (edge_theta)."""
    ot, bl, tr = (np.asarray(v, float) for v in (ot, bl, tr))
    d0 = signed_extent(w, h, axes, ref)                  # reference -> opposite corner, unturned
    d = tr - bl
    theta = norm_deg(math.degrees(math.atan2(d[1], d[0]) - math.atan2(d0[1], d0[0])))
    out = {"dx": float(bl[0] - ot[0]), "dy": float(bl[1] - ot[1]), "theta_deg": theta,
           "size": float(np.linalg.norm(d) / max(1e-9, np.linalg.norm(d0))),
           "origin_theoretical": ot.tolist(), "origin_actual": bl.tolist(), "opposite_actual": tr.tolist()}
    if corners4 is not None:
        c = np.asarray(corners4, float)
        # edges BL->BR and TL->TR run along +X when unturned; BL->TL and BR->TR along +Y
        angs = []
        for i, j, base in ((0, 1, 0.0), (3, 2, 0.0), (0, 3, 90.0), (1, 2, 90.0)):
            e = c[j] - c[i]
            angs.append(norm_deg(math.degrees(math.atan2(e[1], e[0])) - base))
        out["edge_theta_deg"] = float(np.mean(angs))
        out["edge_spread_deg"] = float(np.ptp(angs))
    return out


def check(m: dict[str, Any], limits: dict[str, float]) -> list[str]:
    """Problems with a measurement against the operator's limits:
    shift_mm (distance of the actual origin from the theoretical one),
    turn_deg, size_frac (allowed |size - 1|)."""
    out = []
    shift = math.hypot(m["dx"], m["dy"])
    if limits.get("shift_mm") is not None and shift > float(limits["shift_mm"]):
        out.append(f"shifted {shift:.2f} mm (limit {float(limits['shift_mm']):g} mm)")
    if limits.get("turn_deg") is not None and abs(m["theta_deg"]) > float(limits["turn_deg"]):
        out.append(f"turned {m['theta_deg']:+.2f} deg (limit {float(limits['turn_deg']):g} deg)")
    if limits.get("size_frac") is not None and abs(m["size"] - 1) > float(limits["size_frac"]):
        out.append(f"diagonal {m['size'] * 100:.0f} % of the array's (limit +/-{float(limits['size_frac']) * 100:g} %)")
    if "edge_theta_deg" in m and abs(norm_deg(m["edge_theta_deg"] - m["theta_deg"])) > 2.0:
        out.append(f"the edges say {m['edge_theta_deg']:+.2f} deg but the diagonal {m['theta_deg']:+.2f} deg: "
                   "the corners are not a clean rectangle")
    return out


def corrected_settings(settings: dict[str, Any], ot: Any, oa: Any, theta_deg: float,
                       axes: dict[str, str], z: float | None = None, ref: tuple = REF_DEFAULT) -> dict[str, Any]:
    """A copy of the scrub settings placed on the actual array: start and
    rotation only (built from the ORIGINAL pattern each time, never from a
    corrected one). With theta 0 and Oa = Ot it is the theoretical placement."""
    from papa.ops import scrub as scrubmod

    st = scrubmod.merged(settings)
    w, h = float(st["area"]["w"]), float(st["area"]["h"])
    s_t = pattern_start(ot, w, h, axes, ref)
    s_a = transform(s_t, ot, oa, theta_deg)
    out = dict(settings)
    start = dict(st.get("start") or {})
    start.update({"x": round(float(s_a[0]), 4), "y": round(float(s_a[1]), 4)})
    if z is not None:
        start["z"] = float(z)
    out["start"] = start
    out["rotation_deg"] = round(float(theta_deg), 5)
    return out


def path_points(settings: dict[str, Any], axes: dict[str, str]) -> list[dict[str, Any]]:
    """The pattern's segments in machine mm (scrub/drag/hop), as the scrub
    code would move: for previews and checks."""
    from papa.ops import scrub as scrubmod

    st = scrubmod.merged(settings)
    p = scrubmod.plan(st)
    s = st["start"] or {"x": 0.0, "y": 0.0}
    sx, sy, r = float(s["x"]), float(s["y"]), float(st.get("rotation_deg") or 0.0)
    out = []
    for g in p["segments"]:
        a = to_machine(axes, sx, sy, g["x0"], g["y0"], r)
        b = to_machine(axes, sx, sy, g["x1"], g["y1"], r)
        out.append({"kind": g["kind"], "a": [round(a[0], 4), round(a[1], 4)], "b": [round(b[0], 4), round(b[1], 4)]})
    return out


def footprint_problems(settings: dict[str, Any], machine: Any) -> list[str]:
    """The swab's footprint (not just its centreline) must stay inside the
    machine's travel: every scrub/drag segment end widened by the swab radius."""
    from papa.ops import scrub as scrubmod

    st = scrubmod.merged(settings)
    r = float(st["swab_mm"]) / 2.0
    z = float((st.get("start") or {}).get("z") or machine.limits["z"][0])
    for g in path_points(settings, machine.axes):
        if g["kind"] == "hop":
            continue
        for x, y in (g["a"], g["b"]):
            for ox, oy in ((r, 0), (-r, 0), (0, r), (0, -r)):
                if not machine.in_limits(x + ox, y + oy, z):
                    return [f"the swab would run outside the machine at X {x + ox:.2f} Y {y + oy:.2f}"]
    return []
