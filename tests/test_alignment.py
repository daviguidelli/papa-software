"""Camera-based per-substrate alignment: geometry, fit, detection and the scrub path.

No server here (that is in test_validate), so these run without FastAPI.
"""
import math

import numpy as np
import pytest

from papa.ops import alignment as al
from papa.ops import scrub as sc
from papa.ops.geometry import to_local, to_machine
from papa.sim.arrays import SimArray, render
from papa.sim.mocks import MockMoonraker
from papa.vision import correction as corr

@pytest.fixture(autouse=True)
def _rows_from_top(monkeypatch):
    """These tests pin the top-left-first raster; the bottom-left one has its own test."""
    from papa.ops import scrub as _sc
    monkeypatch.setitem(_sc.DEFAULTS, "rows_from", "top")
    monkeypatch.setitem(_sc.DEFAULTS, "detail", False)

AXES = {"local_x": "+X", "local_y": "-Y"}


def sim_axes(rot_deg=1.2, mm_per_px=0.11):
    """A consistent camera -> printer mapping (plate px -> mm), Y mirrored."""
    th, s = math.radians(rot_deg), mm_per_px
    ref = np.array([[300, 200], [2000, 220], [1980, 1150], [320, 1130]], float)
    A = np.array([[s * math.cos(th), s * math.sin(th)], [s * math.sin(th), -s * math.cos(th)]])
    return corr.PrinterAxes(ref, ref @ A.T + [20, 240])


# ---- geometry ----

@pytest.mark.parametrize("axes", [
    {"local_x": "+X", "local_y": "-Y"}, {"local_x": "+X", "local_y": "+Y"},
    {"local_x": "+Y", "local_y": "+X"}, {"local_x": "-Y", "local_y": "-X"},
])
def test_to_machine_and_back(axes):
    for rot in (0.0, 2.5, -7.0):
        mx, my = to_machine(axes, 100, 50, 3.0, 4.0, rot)
        lx, ly = to_local(axes, 100, 50, mx, my, rot)
        assert (lx, ly) == pytest.approx((3.0, 4.0))


def test_documented_axis_meaning():
    assert to_machine({"local_x": "+Y", "local_y": "+X"}, 0, 0, 1, 0) == (0, 1)
    assert to_machine({"local_x": "+X", "local_y": "-Y"}, 10, 10, 2, 3) == (12, 7)


def test_rotation_turns_from_plus_x_toward_plus_y():
    x, y = to_machine(AXES, 0, 0, 10, 0, 90)
    assert (x, y) == pytest.approx((0, 10))


# ---- fit ----

def corners_for(origin, w, h, rot):
    return np.array([to_machine(AXES, origin[0], origin[1], x, y, rot)
                     for x, y in ((0, 0), (w, 0), (w, h), (0, h))])


@pytest.mark.parametrize("rot", [0.0, 1.3, -4.0, 30.0])
def test_fit_recovers_rotation_and_origin_any_corner_order(rot):
    c = corners_for((120.0, 80.0), 12, 10, rot)[[2, 0, 3, 1]]     # shuffled
    p = al.place("S1", AXES, c, {"area": {"w": 12, "h": 10}}, {"max_rotation_deg": 45})
    assert p.rotation_deg == pytest.approx(rot, abs=1e-9)
    assert p.origin_mm == pytest.approx([120.0, 80.0], abs=1e-9)
    assert p.measured_mm == pytest.approx([12, 10])
    assert p.fit_rms_mm == pytest.approx(0, abs=1e-9)
    assert p.warnings == []


def test_size_difference_is_shared_around_the_array():
    c = corners_for((50.0, 50.0), 12.4, 10.0, 0.0)     # 0.4 mm wider than sketched
    p = al.place("S1", AXES, c, {"area": {"w": 12, "h": 10}}, {})
    assert p.origin_mm == pytest.approx([50.2, 50.0])
    assert p.size_error_mm == pytest.approx([0.4, 0.0])
    assert any("Measured 12.40 x 10.00" in w for w in p.warnings)


def test_turned_ninety_and_too_much_rotation_warn():
    c = corners_for((50.0, 50.0), 10, 12, 0.0)
    p = al.place("S1", AXES, c, {"area": {"w": 12, "h": 10}}, {})
    assert any("90 deg" in w for w in p.warnings)
    p = al.place("S1", AXES, corners_for((50, 50), 12, 10, 15), {"area": {"w": 12, "h": 10}}, {})
    assert any("more than the 10 deg" in w for w in p.warnings)


def test_numbering_reads_rows_top_to_bottom_in_the_local_frame():
    # local +y is machine -Y, so the top row has the larger machine Y
    centers = [np.array(v) for v in ((60, 150), (100, 200), (60, 200), (100, 150))]
    order = al.number(AXES, centers, row_mm=5)
    assert [tuple(centers[i]) for i in order] == [(60, 200), (100, 200), (60, 150), (100, 150)]


# ---- printer axes ----

def test_printer_axes_fit_and_report():
    pa = sim_axes()
    rep = pa.report()
    assert rep["mirrored"] is True
    assert max(rep["errors_mm"]) < 1e-9
    assert rep["mm_per_square"] == pytest.approx(0.11 * 135)
    pts = np.array([[500.0, 600.0], [1700, 300]])
    assert pa.mm_to_plate(pa.plate_to_mm(pts)) == pytest.approx(pts)


def test_printer_axes_flags_a_bad_point():
    pa = sim_axes()
    ref = np.array([[300, 200], [2000, 220], [1980, 1150], [320, 1130], [1100, 700]], float)
    mm = pa.plate_to_mm(ref)
    mm[4] += [1.5, 0]
    rep = corr.PrinterAxes(ref, mm).report()
    assert any("off the fit" in w for w in rep["warnings"])


def test_from_detection_uses_the_lens_model():
    pa = sim_axes()
    c = corr.get_correction((1920, 1080))
    plate = np.array([[400.0, 300.0], [1900, 320], [1880, 1100]])
    det = {"camera_to_machine": {"points_px": c.from_plate(plate).tolist(),
                                 "points_mm": pa.plate_to_mm(plate).tolist()}}
    pa2 = corr.PrinterAxes.from_detection(det)
    assert max(pa2.errors_mm) < 1e-6
    with pytest.raises(corr.AxesError):
        corr.PrinterAxes.from_detection({"camera_to_machine": {"points_px": [[1, 2]], "points_mm": [[1, 2]]}})


# ---- detection on a rendered frame ----

TRUTH = [SimArray((60, 200), 12, 10, 0.0), SimArray((95, 201), 12, 10, 1.5),
         SimArray((130, 199), 12, 10, -2.0), SimArray((60, 170), 12, 10, 3.0),
         SimArray((95, 170), 12, 10, -0.7)]


@pytest.fixture(scope="module")
def frame():
    pa = sim_axes()
    return pa, render(TRUTH, AXES, pa)


def test_scan_finds_every_array_with_pose(frame):
    pa, rgb = frame
    res = al.scan(rgb, AXES, pa, {"size_tolerance_mm": 0.3}, {"area": {"w": 12, "h": 10}, "bridges": []})
    assert [p.id for p in res.placements] == ["S1", "S2", "S3", "S4", "S5"]
    for p, t in zip(res.placements, TRUTH):
        assert p.origin_mm == pytest.approx(list(t.origin_mm), abs=0.1)
        assert p.rotation_deg == pytest.approx(t.rot_deg, abs=0.4)
        assert p.measured_mm == pytest.approx([12, 10], abs=0.3)
        assert p.warnings == []


def test_scan_uses_own_pattern_or_the_scrub_tab(frame):
    pa, rgb = frame
    own = {"name": "wide", "area": {"w": 12, "h": 10}, "bridges": [{"cx": 6, "cy": 5, "l": 2, "w": 1}]}
    res = al.scan(rgb, AXES, pa, {"patterns": {"S2": own}}, {"area": {"w": 12, "h": 10}, "bridges": []})
    d = res.as_dict()
    assert [s["pattern_source"] for s in d["substrates"]] == ["scrub tab", "own", "scrub tab", "scrub tab", "scrub tab"]
    assert len(d["substrates"][0]["corners_px"]) == 4


def test_scan_without_arrays_says_so():
    pa = sim_axes()
    res = al.scan(render([], AXES, pa), AXES, pa, {}, {"area": {"w": 12, "h": 10}})
    assert res.placements == [] and "No electrode arrays" in res.warnings[0]


# ---- the placed toolpath ----

def test_scrub_runs_the_plan_rotated_about_the_array_corner():
    class M:
        axes = AXES
        limits = {"x": [0, 350], "y": [0, 350], "z": [0, 340]}

        def in_limits(self, x, y, z):
            return 0 <= x <= 350 and 0 <= y <= 350 and 0 <= z <= 340

    origin, rot = (120.0, 80.0), 3.0
    p = al.place("S1", AXES, corners_for(origin, 6, 4, rot), {"area": {"w": 6, "h": 4}}, {})
    base = sc.merged({"start": {"x": 0, "y": 0, "z": 40, "ref": None}, "swab_mm": 1.0})
    st = al.scrub_settings(base, {"area": {"w": 6, "h": 4}, "bridges": []}, p)
    assert st["start"]["z"] == 40 and st["rotation_deg"] == pytest.approx(rot)
    assert not sc.problems(st, M(), None, 39.0)

    mock = MockMoonraker()
    mock.speed_factor = 0
    mock.homed = "xyz"
    runner = sc.ScrubRunner(lambda: mock, M())
    plan = sc.plan(st)
    runner.execute(st, plan, lambda: None)
    xy = [(mock.x, mock.y)]
    moves = [line for line in mock.log if line.startswith(("G0", "G1")) and " X" in line]
    assert moves, "no XY moves were sent"
    # every scrub end point lands where the rotated local point should be
    want = [to_machine(AXES, origin[0], origin[1], s["x1"], s["y1"], rot) for s in plan["segments"]]
    got = []
    for line in moves:
        toks = dict((t[0], float(t[1:])) for t in line.split()[1:] if t[0] in "XY")
        got.append((toks["X"], toks["Y"]))
    for w in want:
        assert min(math.dist(w, g) for g in got) < 2e-3
    assert xy


def test_detects_the_real_array_in_lab_lighting():
    """The corrected view of the PAPA plate from the real camera, with one
    array on its holder (dimmer than the simulation: the holder reads about
    140 grey), yellow caution labels and a blue part that must not count."""
    import cv2
    from pathlib import Path

    from papa.vision import electrodes as el

    img = cv2.imread(str(Path(__file__).parent / "data" / "real_plate_corrected.jpg"))
    found = el.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    assert len(found) == 1
    c = found[0].corners
    sides = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    assert 60 < min(sides) and max(sides) < 90          # about 80 x 65 px in this picture
    assert 440 < c[:, 0].mean() < 560 and 410 < c[:, 1].mean() < 520


def test_detects_the_real_array_when_its_lines_look_dark():
    """Same camera, other light: the electrode lines read near black rather
    than copper, so colour alone finds nothing. Holes, slots and label text
    on the same picture must not count."""
    import cv2
    from pathlib import Path

    from papa.vision import electrodes as el

    img = cv2.imread(str(Path(__file__).parent / "data" / "real_plate_dark_lines.jpg"))
    found = el.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    assert len(found) == 1
    c = found[0].corners
    assert 300 < c[:, 0].mean() < 390 and 200 < c[:, 1].mean() < 270
    sides = [np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]
    assert 50 < min(sides) and max(sides) < 85


def test_full_resolution_search_is_fast_and_as_exact():
    """A full-resolution scan is searched on a smaller copy and measured in a
    window around each array: much faster, same outline."""
    import time
    from pathlib import Path

    import cv2

    from papa.vision import electrodes as el

    small = cv2.imread(str(Path(__file__).parent / "data" / "real_plate_dark_lines.jpg"))
    big = cv2.cvtColor(cv2.resize(small, (small.shape[1] * 3, small.shape[0] * 3), interpolation=cv2.INTER_CUBIC),
                       cv2.COLOR_BGR2RGB)
    t = time.monotonic()
    fast = el.detect(big)
    took = time.monotonic() - t
    slow = el.detect(big, coarse_width=10**6)
    assert len(fast) == len(slow) == 1
    assert np.abs(fast[0].corners - slow[0].corners).max() < 1.5      # px, on a ~210 px wide array
    assert took < 3.0


def test_array_in_a_white_holder_with_vertical_lines_is_found():
    """Scan #28: one substrate in a white holder, lines running up and down. The
    rough blob takes in some holder, so the lines are counted on the exact
    outline; the striped vent grille at the picture's edge is not an array."""
    import cv2

    from papa.vision import electrodes as el

    bgr = cv2.imread("tests/data/real_holder_scan.png")
    found = el.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    assert len(found) == 1
    c = found[0].corners
    assert c[:, 0].min() == pytest.approx(1031, abs=10) and c[:, 0].max() == pytest.approx(1088, abs=6)
    assert c[:, 1].min() == pytest.approx(1119, abs=6) and c[:, 1].max() == pytest.approx(1192, abs=6)


def test_array_with_a_clamp_across_it_is_found_and_trimmed():
    """Scan #34: camera turned 180°, the substrate held by metal clamps. The
    blob of copper + dark lines merges array, holder and clamp; the copper-only
    candidates find the array, and the clip's ridges beside it are trimmed off."""
    import cv2

    from papa.vision import electrodes as el

    bgr = cv2.imread("tests/data/real_clamped_scan.png")
    f = 2000 / bgr.shape[1]
    small = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    found = el.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    assert len(found) == 1
    c = found[0].corners / f
    assert c[:, 0].min() == pytest.approx(566, abs=6) and c[:, 0].max() == pytest.approx(616, abs=6)
    assert c[:, 1].min() == pytest.approx(841, abs=6) and c[:, 1].max() == pytest.approx(902, abs=6)


def test_scan35_finds_the_array_not_the_blue_clamp():
    """Scan #35 (screenshot): the old detector outlined a sliver on the blue
    clamp's ridges; the array is in the white holder below it."""
    import cv2

    from papa.vision import electrodes as el

    pic = cv2.imread("tests/data/real_scan35_screenshot.png")[365:972, 139:932]
    f = 2000 / pic.shape[1]
    found = el.detect(cv2.cvtColor(cv2.resize(pic, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
    assert len(found) == 1
    c = found[0].corners / f + [139, 365]
    assert c[:, 0].min() == pytest.approx(458, abs=5) and c[:, 0].max() == pytest.approx(495, abs=5)
    assert c[:, 1].min() == pytest.approx(622, abs=5) and c[:, 1].max() == pytest.approx(652, abs=5)


@pytest.mark.parametrize("width", [2000, 3000, 4500])
def test_scan38_small_array_with_clamp_parallel_to_its_lines(width):
    """Scan #38 (screenshot): a small array whose clamp below has ridges
    parallel to the electrode lines, and a copper bit beyond the clamp. Checked
    at several resolutions, including full-size scans (coarse + exact pass)."""
    import cv2

    from papa.vision import electrodes as el

    pic = cv2.imread("tests/data/real_scan38_screenshot.png")[304:912, 459:1251]
    f = width / pic.shape[1]
    found = el.detect(cv2.cvtColor(cv2.resize(pic, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
    assert len(found) == 1
    c = found[0].corners / f + [459, 304]
    assert c[:, 0].min() == pytest.approx(778, abs=4) and c[:, 0].max() == pytest.approx(815, abs=4)
    assert c[:, 1].min() == pytest.approx(561, abs=4) and c[:, 1].max() == pytest.approx(594, abs=4)


@pytest.mark.parametrize("look", ["dark", "warm", "blue"])
def test_array_found_under_other_lighting(look):
    """A dimmer or differently white-balanced scan than the tuning ones still
    finds the array (scan #38, upscaled to a camera-sized picture)."""
    import cv2

    from papa.vision import electrodes

    img = cv2.imread("tests/data/real_scan38_screenshot.png")[304:912, 459:1251].astype(np.float32)
    f = 3000 / img.shape[1]
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    if look == "dark":
        img *= 0.55
    elif look == "warm":
        img[..., 0] *= 0.85; img[..., 2] *= 1.12
    else:
        img[..., 0] *= 1.18; img[..., 2] *= 0.85
    rgb = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    found = electrodes.detect(rgb)
    assert len(found) == 1
    cx, cy = found[0].center
    assert abs(cx / f + 459 - 796) < 20 and abs(cy / f + 304 - 577) < 20


@pytest.mark.parametrize("width", [1874, 4056])
def test_scan48_array_on_white_holder_below_blue_clamp(width):
    """Scan #48 (screenshot of the straightened view): one array on a white
    holder, a blue holder above it; also at full camera width."""
    import cv2

    from papa.vision import electrodes as el

    pic = cv2.imread("tests/data/real_scan48_screenshot.png")
    f = width / pic.shape[1]
    found = el.detect(cv2.cvtColor(cv2.resize(pic, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
    assert len(found) == 1
    c = found[0].corners / f
    assert 740 < c[:, 0].min() < 760 and 855 < c[:, 0].max() < 875
    assert 530 < c[:, 1].min() < 550 and 630 < c[:, 1].max() < 645


@pytest.mark.parametrize("width", [2000, 5327])
def test_caution_stickers_are_not_arrays(width):
    """Scan #64 (screenshot): yellow-and-black CAUTION labels beside the plate
    must not be taken for an array; the copper array must be found."""
    import cv2
    import numpy as np

    from papa.vision import electrodes as el

    pic = cv2.imread("tests/data/real_scan64_stickers.png")
    f = width / pic.shape[1]
    rgb = cv2.cvtColor(cv2.resize(pic, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    found = el.detect(rgb)
    assert len(found) == 1
    c = found[0].corners / f
    assert 312 < c[:, 0].min() < 324 and 350 < c[:, 0].max() < 362
    for box in ((38, 190, 112, 232), (612, 178, 696, 232)):            # the two labels
        x0, y0, x1, y1 = [v * f for v in box]
        label = el.Array(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), (0, 0), 0)
        assert not el.is_electrode_array(rgb, label, el.ElectrodeParams())


def test_an_array_found_twice_whole_and_half_counts_once():
    import numpy as np

    from papa.ops.alignment import _drop_overlaps
    whole = np.array([[0, 0], [100, 0], [100, 80], [0, 80]], float)
    half = np.array([[50, 0], [100, 0], [100, 80], [50, 80]], float)      # its right-hand fingers
    other = np.array([[200, 0], [300, 0], [300, 80], [200, 80]], float)   # a different array
    kept = _drop_overlaps([half, whole, other])
    assert len(kept) == 2 and any(np.allclose(k, whole) for k in kept) and any(np.allclose(k, other) for k in kept)


def test_an_array_split_at_its_bridge_gap_is_joined_but_neighbours_stay_apart():
    import numpy as np

    from papa.ops.alignment import join_split

    def R(x0, y0, x1, y1):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    j = join_split([R(0, 0, 120, 200), R(130, 0, 250, 200)])              # the two halves either side of a bridge
    assert len(j) == 1 and np.ptp(j[0][:, 0]) == 250 and np.ptp(j[0][:, 1]) == 200
    assert len(join_split([R(0, 0, 250, 200), R(130, 0, 250, 200)])) == 1  # whole and a half
    assert len(join_split([R(0, 0, 250, 200), R(560, 0, 810, 200)])) == 2  # arrays in neighbouring slots
    assert len(join_split([R(0, 0, 250, 200), R(60, -70, 190, -10)])) == 2  # a clamp just above
    assert len(join_split([R(0, 0, 250, 200), R(255, 20, 300, 180)])) == 2  # a shorter part just beside


@pytest.mark.parametrize("start_z,safe", [(140.0, None), (140.0, 90.0), (41.0, 90.0), (41.0, None)])
def test_scrub_only_lowers_once_it_is_over_the_start(start_z, safe):
    """Z only rises before the travel to the start; going down onto the glass is
    the last thing, right above the start (it must not travel low across the plate)."""
    class M:
        axes = AXES
        limits = {"x": [0, 350], "y": [0, 350], "z": [0, 340]}

        def in_limits(self, x, y, z):
            return True
    st = sc.merged({"start": {"x": 120, "y": 80, "z": 40, "ref": None}, "swab_mm": 1.0, "area": {"w": 6, "h": 4}})
    mock = MockMoonraker()
    mock.speed_factor = 0
    mock.homed = "xyz"
    mock.x, mock.y, mock.z = 10.0, 10.0, start_z
    sc.ScrubRunner(lambda: mock, M()).execute(st, sc.plan(st), lambda: None, safe_z=safe)
    trace, z, x, y = [], start_z, 10.0, 10.0
    for line in mock.log:
        if not line.startswith(("G0", "G1")):
            continue
        t = dict((p[0], float(p[1:])) for p in line.split()[1:] if p[0] in "XYZ")
        x, y, z = t.get("X", x), t.get("Y", y), t.get("Z", z)
        trace.append((x, y, z))
    first_down = next(i for i, (a, b) in enumerate(zip(trace, trace[1:])) if b[2] < a[2] - 1e-9) + 1
    first_xy = next(i for i, p in enumerate(trace) if (p[0], p[1]) != (10.0, 10.0))
    assert first_xy < first_down                                     # X and Y travel happens before any lowering
    assert trace[first_down][:2] == pytest.approx((120.0, 80.0))     # lowering happens over the start
    assert max(p[2] for p in trace[:first_down]) >= max(start_z, safe or 0, 43.0) - 1e-9
