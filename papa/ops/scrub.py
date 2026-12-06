"""Scrub motion: turns a bridge sketch into a serpentine raster for the swab.

Geometry lives in the substrate frame (mm, origin top-left of the pattern area,
x right, y down). The path starts at the top-left and, with an odd number of
rows, ends at the bottom-right. Each bridge is a keep-out rectangle grown by the
swab radius plus a margin, so its corners come out rounded. Rows are cut where
they cross a grown keep-out; the swab lifts and hops across each gap.

Placement onto the machine is one function (`to_machine`). A substrate that sits
turned is handled there and nowhere else: `rotation_deg` turns the whole plan
about the start point (the pattern's local origin). The alignment step sets
start.x, start.y and rotation_deg from the camera for each substrate.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from papa.ops.geometry import to_machine

DEFAULTS: dict[str, Any] = {
    "swab_mm": 1.0,           # contact width of the swab
    "margin_mm": 0.1,         # extra clearance around every bridge
    "pitch_frac": 0.7,        # row spacing as a fraction of the swab width
    "scrub_mm_s": 2.0,        # speed while in contact
    "travel_mm_s": 20.0,      # XY speed while lifted
    "z_mm_s": 2.0,            # Z speed, down and up
    "lift_mm": 3.0,           # travel Z = contact Z + this
    "start": None,            # {"x","y","z","ref"} captured by jogging
    "rotation_deg": 0.0,      # pattern turned about the start, + from +X toward +Y
    "rows_from": "bottom",
    "path": "rows",           # "rows": raster the whole area; "squares": only square rings around each bridge
    "rings": 1,               # squares: rings per bridge, each one row spacing further out
    "detail": True,           # after the rows: one horizontal line through the middle of each gap between stacked bridges    # first row: "bottom" (bottom-left corner of the sketch, rows go up) or "top"
    "area": {"w": 25.0, "h": 25.0},
    "bridges": [],            # [{"id","cx","cy","l","w"}] l along x, w along y
}

ROWS_FROM = ("bottom", "top")

RANGES = {
    "rings": (1, 10),
    "swab_mm": (0.1, 10.0), "margin_mm": (0.0, 5.0), "pitch_frac": (0.2, 1.0),
    "scrub_mm_s": (0.1, 30.0), "travel_mm_s": (1.0, 150.0), "z_mm_s": (0.1, 10.0),
    "lift_mm": (0.5, 50.0),
}


class ScrubError(RuntimeError):
    pass


class Aborted(ScrubError):
    pass


def merged(raw: dict | None) -> dict[str, Any]:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (raw or {}).items() if k in DEFAULTS})
    return out


def clean_bridges(items: Any) -> list[dict]:
    out = []
    for i, b in enumerate(items or []):
        try:
            cx, cy, l, w = (float(b[k]) for k in ("cx", "cy", "l", "w"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ScrubError(f"bridge {i + 1} is missing cx, cy, l or w") from exc
        if l <= 0 or w <= 0:
            raise ScrubError(f"bridge {i + 1} needs a positive length and width")
        out.append({"id": b.get("id", i + 1), "cx": cx, "cy": cy, "l": l, "w": w})
    return out


def _dist_to_rect(px: float, py: float, b: dict) -> float:
    dx = max(abs(px - b["cx"]) - b["l"] / 2, 0.0)
    dy = max(abs(py - b["cy"]) - b["w"] / 2, 0.0)
    return math.hypot(dx, dy)


def _blocked(y: float, bridges: list[dict], r: float) -> list[tuple[float, float]]:
    spans = []
    for b in bridges:
        y0, y1 = b["cy"] - b["w"] / 2, b["cy"] + b["w"] / 2
        dy = max(y0 - y, y - y1, 0.0)
        if dy >= r:
            continue
        half = math.sqrt(r * r - dy * dy)
        spans.append((b["cx"] - b["l"] / 2 - half, b["cx"] + b["l"] / 2 + half))
    spans.sort()
    merged_spans: list[list[float]] = []
    for a, c in spans:
        if merged_spans and a <= merged_spans[-1][1]:
            merged_spans[-1][1] = max(merged_spans[-1][1], c)
        else:
            merged_spans.append([a, c])
    return [(a, c) for a, c in merged_spans]


def _free(y: float, w: float, bridges: list[dict], r: float) -> list[tuple[float, float]]:
    out, cur = [], 0.0
    for a, c in _blocked(y, bridges, r):
        if a > cur:
            out.append((cur, min(a, w)))
        cur = max(cur, c)
        if cur >= w:
            break
    if cur < w:
        out.append((cur, w))
    return [(a, c) for a, c in out if c - a > 1e-6 and a < w and c > 0]


def _transposed(bridges: list[dict]) -> list[dict]:
    return [{**b, "cx": b["cy"], "cy": b["cx"], "l": b["w"], "w": b["l"]} for b in bridges]


def _detail_ys(bridges: list[dict], r: float, h: float) -> list[float]:
    """The middle of each gap between a bridge and the NEXT bridge below it
    (they overlap in x); only gaps a line of this swab fits through."""
    ys = []
    for a in bridges:
        below = [b for b in bridges if b is not a and b["cy"] > a["cy"]
                 and min(a["cx"] + a["l"] / 2, b["cx"] + b["l"] / 2) > max(a["cx"] - a["l"] / 2, b["cx"] - b["l"] / 2)]
        if not below:
            continue
        b = min(below, key=lambda q: q["cy"])
        lo, hi = a["cy"] + a["w"] / 2, b["cy"] - b["w"] / 2
        if hi - lo >= 2 * r - 1e-6:
            ys.append((lo + hi) / 2)
    return sorted(y for y in ys if 0.0 <= y <= h)


def _detail_strokes(bridges: list[dict], r: float, w: float, h: float) -> list[tuple[float, float, float, float]]:
    """One short horizontal line through the middle of each gap between two
    bridges stacked one above the other, clipped to what is clear. No vertical
    lines and nothing hugging a bridge's side."""
    out = []
    for y in _detail_ys(bridges, r, h):          # short rows near the bridges only
        near = [b for b in bridges if abs(y - b["cy"]) <= b["w"] / 2 + 2 * r + 1e-6]
        if not near:
            continue
        lo = min(b["cx"] - b["l"] / 2 for b in near) - 2 * r
        hi = max(b["cx"] + b["l"] / 2 for b in near) + 2 * r
        for a, c in _free(y, w, bridges, r):
            a, c = max(a, lo, 0.0), min(c, hi, w)
            if c - a > 0.05:
                out.append((a, y, c, y))
    return out


def _too_narrow(bridges: list[dict], sw: float, margin: float) -> list[dict]:
    """Gaps between two neighbouring bridges that are narrower than the line (+ both
    margins): no path of this swab can clear them."""
    out = []
    need = sw + 2 * margin
    for i, a in enumerate(bridges):
        for b in bridges[i + 1:]:
            ox = min(a["cx"] + a["l"] / 2, b["cx"] + b["l"] / 2) - max(a["cx"] - a["l"] / 2, b["cx"] - b["l"] / 2)
            oy = min(a["cy"] + a["w"] / 2, b["cy"] + b["w"] / 2) - max(a["cy"] - a["w"] / 2, b["cy"] - b["w"] / 2)
            if ox > 0:
                g = abs(b["cy"] - a["cy"]) - (a["w"] + b["w"]) / 2
            elif oy > 0:
                g = abs(b["cx"] - a["cx"]) - (a["l"] + b["l"]) / 2
            else:
                continue
            if 0 < g < need - 1e-6:
                out.append({"a": a["id"], "b": b["id"], "gap_mm": round(g, 3), "needs_mm": round(need, 3)})
    return out


def _clip_segment(x0: float, y0: float, x1: float, y1: float, bridges: list[dict], r: float,
                  step: float = 0.02) -> list[tuple[float, float, float, float]]:
    """The parts of a straight line that stay at least r from every bridge."""
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step))
    out, run = [], None
    for i in range(n + 1):
        t = i / n
        px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        ok = all(_dist_to_rect(px, py, b) >= r - 1e-6 for b in bridges)
        if ok and run is None:
            run = (px, py)
        if (not ok or i == n) and run is not None:
            ex, ey = (px, py) if ok else (x0 + (x1 - x0) * (i - 1) / n, y0 + (y1 - y0) * (i - 1) / n)
            if math.hypot(ex - run[0], ey - run[1]) > 0.05:
                out.append((run[0], run[1], ex, ey))
            run = None
    return out


def _square_strokes(bridges: list[dict], r: float, pitch: float, rings: int,
                    w: float, h: float) -> list[list[tuple[float, float, float, float]]]:
    """For each bridge, square rings around it (centre line r, r + pitch, ... from
    its edges), cut where they would come within r of any bridge. One list of
    connected strokes per ring."""
    out = []
    for b in bridges:
        for i in range(max(1, int(rings))):
            d = r + i * pitch
            x0, x1 = b["cx"] - b["l"] / 2 - d, b["cx"] + b["l"] / 2 + d
            y0, y1 = b["cy"] - b["w"] / 2 - d, b["cy"] + b["w"] / 2 + d
            corners = [(x0, y1), (x1, y1), (x1, y0), (x0, y0), (x0, y1)]      # starts bottom-left
            ring = []
            for (ax, ay), (cx, cy) in zip(corners, corners[1:]):
                ax, cx = min(max(ax, 0.0), w), min(max(cx, 0.0), w)
                ay, cy = min(max(ay, 0.0), h), min(max(cy, 0.0), h)
                ring += _clip_segment(ax, ay, cx, cy, bridges, r)
            if ring:
                out.append(ring)
    return out


def _line_clear(x0: float, y0: float, x1: float, y1: float, bridges: list[dict], r: float) -> bool:
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.05))
    for i in range(n + 1):
        t = i / n
        px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        if any(_dist_to_rect(px, py, b) < r - 1e-6 for b in bridges):
            return False
    return True


def plan(settings: dict[str, Any]) -> dict[str, Any]:
    st = merged(settings)
    w, h = float(st["area"]["w"]), float(st["area"]["h"])
    sw, margin = float(st["swab_mm"]), float(st["margin_mm"])
    bridges = clean_bridges(st["bridges"])
    r = sw / 2 + margin
    pitch = sw * float(st["pitch_frac"])
    rows = int(math.ceil(h / pitch)) + 1
    if rows % 2 == 0:
        rows += 1
    ys = [h * i / (rows - 1) for i in range(rows)] if rows > 1 else [0.0]
    detail = bool(st.get("detail", True)) and bool(bridges)
    if str(st.get("rows_from") or "bottom") == "bottom":     # the sketch's y runs down: bottom row is y = h
        ys = ys[::-1]

    segs: list[dict] = []
    cur: tuple[float, float] | None = None
    squares = str(st.get("path") or "rows") == "squares" and bool(bridges)
    if squares:
        ys = []
        rings = _square_strokes(bridges, r, pitch, int(st.get("rings") or 1), w, h)
        rings.sort(key=lambda rg: (-rg[0][1], rg[0][0]))          # bottom first, then left to right
        for rg in rings:
            for x0, y0, x1, y1 in rg:
                if cur is None or math.hypot(x0 - cur[0], y0 - cur[1]) > 1e-3:
                    if cur is not None:
                        segs.append({"kind": "hop", "x0": cur[0], "y0": cur[1], "x1": x0, "y1": y0})
                segs.append({"kind": "scrub", "x0": x0, "y0": y0, "x1": x1, "y1": y1})
                cur = (x1, y1)
        detail = False
    for i, y in enumerate(ys):
        free = _free(y, w, bridges, r)
        if i % 2:
            free = [(c, a) for a, c in reversed(free)]
        for a, c in free:
            if cur is not None:
                contact = (abs(cur[0] - a) < 1e-6 and _line_clear(cur[0], cur[1], a, y, bridges, r)
                           and abs(cur[1] - y) <= pitch * 1.5 + 1e-6)
                if not (abs(cur[0] - a) < 1e-6 and abs(cur[1] - y) < 1e-9):
                    segs.append({"kind": "drag" if contact else "hop",
                                 "x0": cur[0], "y0": cur[1], "x1": a, "y1": y})
            segs.append({"kind": "scrub", "x0": a, "y0": y, "x1": c, "y1": y})
            cur = (c, y)

    if detail:                                   # then short lines along the bridges' sides, nearest first
        todo = _detail_strokes(bridges, r, w, h)
        while todo:
            px, py = cur if cur else (0.0, 0.0)
            def d(t):
                return min(math.hypot(t[0] - px, t[1] - py), math.hypot(t[2] - px, t[3] - py))
            t = min(todo, key=d)
            todo.remove(t)
            if math.hypot(t[2] - px, t[3] - py) < math.hypot(t[0] - px, t[1] - py):
                t = (t[2], t[3], t[0], t[1])
            if cur is not None and math.hypot(t[0] - px, t[1] - py) > 1e-6:
                segs.append({"kind": "hop", "x0": px, "y0": py, "x1": t[0], "y1": t[1]})
            segs.append({"kind": "scrub", "x0": t[0], "y0": t[1], "x1": t[2], "y1": t[3]})
            cur = (t[2], t[3])

    for s in segs:
        for k in ("x0", "y0", "x1", "y1"):
            s[k] = round(s[k], 4)
    scrub_len = sum(math.hypot(s["x1"] - s["x0"], s["y1"] - s["y0"])
                    for s in segs if s["kind"] != "hop")
    hops = sum(1 for s in segs if s["kind"] == "hop")
    time_s = scrub_len / float(st["scrub_mm_s"])

    gx = np.arange(0.125, w, 0.25)
    gy = np.arange(0.125, h, 0.25)
    X, Y = np.meshgrid(gx, gy)
    covered = np.zeros_like(X, dtype=bool)
    for s in segs:
        if s["kind"] == "hop":
            continue
        ax, ay, bx, by = s["x0"], s["y0"], s["x1"], s["y1"]
        dx, dy = bx - ax, by - ay
        ln = dx * dx + dy * dy
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / ln, 0.0, 1.0) if ln > 0 else 0.0
        covered |= np.hypot(X - (ax + t * dx), Y - (ay + t * dy)) <= sw / 2
    inside = np.zeros_like(covered)
    for b in bridges:
        inside |= (np.abs(X - b["cx"]) <= b["l"] / 2) & (np.abs(Y - b["cy"]) <= b["w"] / 2)
    want = ~inside
    missed = want & ~covered
    mask = [
        "".join("x" if missed[j, i] else "." for i in range(0, missed.shape[1], 2))
        for j in range(0, missed.shape[0], 2)
    ]
    return {
        "area": {"w": w, "h": h}, "bridges": bridges, "radius_mm": r, "pitch_mm": pitch, "rows": len(ys),
        "path": "squares" if squares else "rows",
        "too_narrow": _too_narrow(bridges, sw, margin),
        "segments": segs, "hops": hops, "scrub_mm": round(scrub_len, 2),
        "est_s": round(time_s, 1),
        "uncovered_pct": round(100.0 * float(missed.sum()) / max(1, int(want.sum())), 2),
        "uncovered_mask": mask,
        "start": [segs[0]["x0"], segs[0]["y0"]] if segs else [0.0, 0.0],
        "end": [segs[-1]["x1"], segs[-1]["y1"]] if segs else [0.0, 0.0],
    }


def to_gcode(settings: dict[str, Any], axes: dict[str, str], header: str = "",
             safe_z: float | None = None) -> str:
    """The same moves ScrubRunner.execute makes, as a G-code file (mm,
    absolute): rise, travel to the start, lower to contact, scrub, hop over
    bridges, rise at the end. Needs start x, y, z."""
    st = merged(settings)
    p = plan(st)
    s = st.get("start") or {}
    if s.get("z") is None or s.get("x") is None:
        raise ScrubError("No start: the contact Z (and X, Y from the camera) are needed.")
    sx, sy, cz = float(s["x"]), float(s["y"]), float(s["z"])
    tz = cz + float(st["lift_mm"])
    fz, ft, fc = (60 * float(st[k]) for k in ("z_mm_s", "travel_mm_s", "scrub_mm_s"))
    rot = float(st.get("rotation_deg") or 0.0)

    def xy(lx: float, ly: float) -> str:
        mx, my = to_machine(axes, sx, sy, lx, ly, rot)
        return f"X{mx:.3f} Y{my:.3f}"

    out = [ln for ln in header.splitlines()] + [
        f"; scrub: {p['rows']} rows, {p['hops']} hops, swab {float(st['swab_mm']):g} mm, contact Z {cz:g}",
        "G21", "G90"]
    sz = max(tz, float(safe_z)) if safe_z is not None else tz
    out += [f"G0 Z{sz:.3f} F{fz:.0f}  ; up to the travel height first", f"G0 {xy(*p['start'])} F{ft:.0f}"]
    if sz > tz + 1e-6:
        out.append(f"G1 Z{tz:.3f} F{fz:.0f}")
    out.append(f"G1 Z{cz:.3f} F{fz:.0f}  ; onto the glass: last, right above the start")
    for seg in p["segments"]:
        if seg["kind"] == "hop":
            out += [f"G1 Z{tz:.3f} F{fz:.0f}", f"G0 {xy(seg['x1'], seg['y1'])} F{ft:.0f}", f"G1 Z{cz:.3f} F{fz:.0f}"]
        else:
            out.append(f"G1 {xy(seg['x1'], seg['y1'])} F{fc:.0f}")
    out.append(f"G1 Z{tz:.3f} F{fz:.0f}")
    return "\n".join(out) + "\n"


def problems(settings: dict[str, Any], machine: Any, ref: str | None, floor: float | None) -> list[str]:
    st = merged(settings)
    out: list[str] = []
    s = st["start"]
    if not s:
        return ["Jog to the top-left of the pattern area, then press Set start here."]
    if ref is not None and s.get("ref") != ref:
        out.append("The Z reference changed after you set the start. Set it again.")
    z = float(s["z"])
    if floor is None:
        out.append("Set the Z floor first (at or below the contact Z).")
    elif z < floor - 1e-6:
        out.append("The contact Z is below the Z floor.")
    if z + float(st["lift_mm"]) > machine.limits["z"][1]:
        out.append("Travel Z would go above the Z limit; lower the lift.")
    w, h = float(st["area"]["w"]), float(st["area"]["h"])
    for lx, ly in ((0, 0), (w, 0), (w, h), (0, h)):
        mx, my = to_machine(machine.axes, float(s["x"]), float(s["y"]), lx, ly,
                            float(st["rotation_deg"]))
        if not machine.in_limits(mx, my, z):
            out.append("The pattern area runs outside the machine limits from this start.")
            break
    try:
        clean_bridges(st["bridges"])
    except ScrubError as exc:
        out.append(str(exc))
    return out


def describe(settings: dict[str, Any], machine: Any, ref: str | None, floor: float | None) -> dict[str, Any]:
    st = merged(settings)
    bad = problems(st, machine, ref, floor)
    try:
        p = plan(st)
        summary = {k: p[k] for k in ("rows", "hops", "scrub_mm", "est_s", "uncovered_pct", "end")}
    except ScrubError as exc:
        summary = None
        bad.append(str(exc))
    return {"settings": {k: v for k, v in st.items() if k != "bridges"},
            "bridges": len(clean_bridges(st["bridges"])) if summary else 0,
            "plan": summary, "problems": bad, "ready": not bad}


@dataclass
class ScrubStatus:
    running: bool = False
    finished: bool = False
    error: str = ""
    row: int = 0
    rows: int = 0
    done: int = 0
    total: int = 0

    def as_dict(self) -> dict:
        return {"running": self.running, "finished": self.finished, "error": self.error,
                "row": self.row, "rows": self.rows, "done": self.done, "total": self.total}


class ScrubRunner:
    """Runs the plan on a thread. Stop takes effect between segments; E-STOP is
    still the only thing that halts a move already under way."""

    def __init__(self, printer: Callable[[], Any], machine: Any) -> None:
        self._printer = printer
        self.machine = machine
        self.status = ScrubStatus()
        self._abort = threading.Event()
        self.thread: threading.Thread | None = None

    def _check(self) -> None:
        if self._abort.is_set():
            raise Aborted("stopped between moves")

    def start(self, settings: dict[str, Any], ref: str | None, floor: float | None,
              safe_z: float | None = None) -> threading.Thread:
        st = merged(settings)
        bad = problems(st, self.machine, ref, floor)
        if bad:
            raise ScrubError(" ".join(bad))
        p = plan(st)
        self._abort.clear()
        self.status = ScrubStatus(running=True, rows=p["rows"], total=len(p["segments"]))
        self.thread = threading.Thread(target=self._run, args=(st, p, safe_z), daemon=True)
        self.thread.start()
        return self.thread

    def stop(self) -> None:
        self._abort.set()

    def execute(self, st: dict[str, Any], p: dict[str, Any], check: Callable[[], None],
                on_move: Callable[[int, int, int], None] | None = None,
                safe_z: float | None = None) -> None:
        """Run the plan on the calling thread. Z only ever rises before the XY
        travel to the start (to safe_z if given, else to the travel height, never
        lower than it already is); lowering to the glass is the very last move
        before scrubbing, right above the start."""
        pr = self._printer
        sx, sy, cz = float(st["start"]["x"]), float(st["start"]["y"]), float(st["start"]["z"])
        tz = cz + float(st["lift_mm"])
        zs, ts, cs = float(st["z_mm_s"]), float(st["travel_mm_s"]), float(st["scrub_mm_s"])
        axes = self.machine.axes
        rot = float(st.get("rotation_deg") or 0.0)
        self._lifted = False
        self._tz, self._zs = tz, zs

        def xy(lx: float, ly: float, speed: float) -> None:
            mx, my = to_machine(axes, sx, sy, lx, ly, rot)
            pr().move(x=mx, y=my, speed_mm_s=speed)

        def z_to(z: float, lifted: bool) -> None:
            pr().move(z=z, speed_mm_s=zs)
            self._lifted = lifted

        pos = pr().position()
        if not all(a in pos.homed for a in "xyz"):
            raise ScrubError("Home X and Y and set Z first.")
        check()
        travel = max(float(pos.z), tz, float(safe_z) if safe_z is not None else tz)
        if travel > float(pos.z) + 1e-6:
            z_to(travel, True)                     # rise only: never down before the XY travel
            check()
        self._lifted = True
        xy(float(p["start"][0]), float(p["start"][1]), ts)    # over the first row's start, still high
        check()
        if travel > tz + 1e-6:
            z_to(tz, True)                         # down to just above the glass, right over the start
            check()
        z_to(cz, False)                            # and onto it: the last move before scrubbing
        cur_row_y, row = float(p["start"][1]), 1
        for i, seg in enumerate(p["segments"]):
            check()
            if seg["kind"] == "hop":
                z_to(tz, True)
                xy(seg["x1"], seg["y1"], ts)
                check()
                z_to(cz, False)
            else:
                xy(seg["x1"], seg["y1"], cs)
            if seg["kind"] == "scrub" and abs(seg["y1"] - cur_row_y) > 1e-6 and i:
                row += 1
                cur_row_y = seg["y1"]
            if on_move:
                on_move(row, i + 1, len(p["segments"]))
        z_to(tz, True)

    def _run(self, st: dict[str, Any], p: dict[str, Any], safe_z: float | None = None) -> None:
        s = self.status

        def mv(row: int, done: int, total: int) -> None:
            s.row, s.done = row, done

        try:
            self.execute(st, p, self._check, mv, safe_z=safe_z)
            s.finished = True
        except Aborted as exc:
            s.error = str(exc)
            self.lift_after_stop()
        except Exception as exc:                          # noqa: BLE001
            s.error = str(exc) or type(exc).__name__
        finally:
            s.running = False

    def lift_after_stop(self) -> None:
        if getattr(self, "_lifted", True):
            return
        try:
            self._printer().move(z=self._tz, speed_mm_s=self._zs)
        except Exception:                                  # noqa: BLE001
            pass

