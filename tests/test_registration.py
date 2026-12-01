"""Registration maths (papa.ops.registration): the cases of the spec's section 14."""
import math

import numpy as np
import pytest

from papa.ops import registration as reg
from papa.ops import scrub as scrubmod

AXES = {"local_x": "+X", "local_y": "-Y"}           # the machine's (config/machine.yaml)
W, H = 10.0, 8.0
OT = np.array([205.952, 141.412])                    # slot 6's theoretical origin
SETTINGS = {"area": {"w": W, "h": H}, "swab_mm": 1.0, "pitch_frac": 0.7,
            "bridges": [{"id": "B1", "cx": 3.0, "cy": 2.0, "l": 2.0, "w": 1.0}],
            "start": {"x": 0.0, "y": 0.0, "z": 12.0}}


def corners_of(oa, theta):
    """The actual array's corners [BL, BR, TR, TL] for origin oa and turn theta."""
    return reg.transform(reg.theoretical_outline(OT, W, H, AXES), OT, oa, theta)


def test_outline_and_pattern_start_for_lowest_x_lowest_y_origin():
    o = reg.theoretical_outline(OT, W, H, AXES)
    assert np.allclose(o, [[205.952, 141.412], [215.952, 141.412], [215.952, 149.412], [205.952, 149.412]])
    # the pattern's own (0, 0) is its top-left: local +x -> +X, local +y -> -Y, so (lowest X, highest Y)
    assert reg.pattern_start(OT, W, H, AXES).tolist() == pytest.approx([205.952, 149.412])


@pytest.mark.parametrize("dx,dy,theta", [
    (0, 0, 0),                     # perfectly aligned
    (0.6, 0, 0), (-0.6, 0, 0),     # +/- X
    (0, 0.4, 0), (0, -0.4, 0),     # +/- Y
    (0, 0, -2.5),                  # clockwise
    (0, 0, 3.0),                   # counter-clockwise
    (0.35, -0.2, 1.7),             # combined
])
def test_measure_recovers_translation_and_turn(dx, dy, theta):
    oa = OT + [dx, dy]
    c = corners_of(oa, theta)
    m = reg.measure(OT, W, H, AXES, c[0], c[2], c)
    assert m["dx"] == pytest.approx(dx, abs=1e-9) and m["dy"] == pytest.approx(dy, abs=1e-9)
    assert m["theta_deg"] == pytest.approx(theta, abs=1e-9)
    assert m["size"] == pytest.approx(1.0) and m["edge_theta_deg"] == pytest.approx(theta, abs=1e-9)
    assert reg.check(m, {"shift_mm": 5, "turn_deg": 20, "size_frac": 0.3}) == []


@pytest.mark.parametrize("dx,dy,theta", [(0, 0, 0), (0.6, -0.4, 0), (0, 0, 2.0), (0.35, -0.2, -1.7)])
def test_corrected_pattern_is_the_original_moved_rigidly(dx, dy, theta):
    """Every corrected point = Oa + R(theta)(P - Ot); distances, order and
    kinds of moves are preserved; the theoretical origin maps exactly to the
    actual one."""
    oa = OT + [dx, dy]
    base = reg.corrected_settings(SETTINGS, OT, OT, 0.0, AXES)
    corr = reg.corrected_settings(SETTINGS, OT, oa, theta, AXES)
    p0, p1 = reg.path_points(base, AXES), reg.path_points(corr, AXES)
    assert [g["kind"] for g in p0] == [g["kind"] for g in p1]
    for g0, g1 in zip(p0, p1):
        for k in ("a", "b"):
            assert g1[k] == pytest.approx(reg.transform(g0[k], OT, oa, theta).tolist(), abs=2e-4)
        assert math.dist(g0["a"], g0["b"]) == pytest.approx(math.dist(g1["a"], g1["b"]), abs=2e-4)
    assert reg.transform(OT, OT, oa, theta).tolist() == pytest.approx(oa.tolist())
    assert corr["rotation_deg"] == pytest.approx(theta) and corr["area"] == SETTINGS["area"]
    assert corr["start"]["z"] == SETTINGS["start"]["z"]                     # Z untouched


def test_unaligned_pattern_covers_the_actual_array_corners():
    """The corrected pattern's area corners land on the actual array's corners."""
    oa, theta = OT + [0.3, -0.25], 2.2
    corr = reg.corrected_settings(SETTINGS, OT, oa, theta, AXES)
    s = corr["start"]
    from papa.ops.geometry import to_machine
    area = [to_machine(AXES, s["x"], s["y"], lx, ly, corr["rotation_deg"]) for lx, ly in ((0, H), (W, H), (W, 0), (0, 0))]
    assert np.allclose(area, corners_of(oa, theta), atol=1e-4)


def test_independent_corrections_per_array():
    a = reg.corrected_settings(SETTINGS, OT, OT + [0.5, 0], 1.0, AXES)
    ot2 = OT + [51.0, 0]
    b = reg.corrected_settings(SETTINGS, ot2, ot2 + [-0.2, 0.3], -2.0, AXES)
    assert a["rotation_deg"] == pytest.approx(1.0) and b["rotation_deg"] == pytest.approx(-2.0)
    assert b["start"]["x"] == pytest.approx(reg.transform(reg.pattern_start(ot2, W, H, AXES), ot2, ot2 + [-0.2, 0.3], -2.0)[0])


def test_repeated_adjustments_do_not_accumulate():
    """Correcting 100 times from the original gives the same as once."""
    oa, theta = OT + [0.3, 0.1], 1.25
    once = reg.corrected_settings(SETTINGS, OT, oa, theta, AXES)
    st = SETTINGS
    for i in range(100):
        st_i = reg.corrected_settings(SETTINGS, OT, OT + [0.001 * i, 0], 0.01 * i, AXES)   # edits in between
        assert st_i is not SETTINGS
    again = reg.corrected_settings(st, OT, oa, theta, AXES)
    assert again["start"] == once["start"] and again["rotation_deg"] == once["rotation_deg"]
    assert SETTINGS["start"] == {"x": 0.0, "y": 0.0, "z": 12.0}                             # original untouched


def test_wrong_corners_are_flagged():
    lim = {"shift_mm": 5, "turn_deg": 20, "size_frac": 0.3}
    # far away
    c = corners_of(OT + [6, 0], 0)
    assert any("shifted" in p for p in reg.check(reg.measure(OT, W, H, AXES, c[0], c[2]), lim))
    # turned too much
    c = corners_of(OT, 25)
    assert any("turned" in p for p in reg.check(reg.measure(OT, W, H, AXES, c[0], c[2]), lim))
    # wrong corner clicked (BR instead of TR): 78 % size passes the 30 % allowance, the -38.7 deg turn does not
    c = corners_of(OT, 0)
    probs = reg.check(reg.measure(OT, W, H, AXES, c[0], c[1]), lim)
    assert any("turned" in p for p in probs)
    # far too small (clicked inside the array)
    probs = reg.check(reg.measure(OT, W, H, AXES, c[0], c[0] + [4, 3.2]), lim)
    assert any("diagonal" in p for p in probs)
    # not a rectangle: one corner off
    c = corners_of(OT, 0)
    c[1] = c[1] + [0, 1.5]
    assert any("not a clean rectangle" in p for p in reg.check(reg.measure(OT, W, H, AXES, c[0], c[2], c), lim))


class _M:
    axes = AXES
    limits = {"x": (0, 320), "y": (0, 320), "z": (0, 250)}

    def in_limits(self, x, y, z):
        return 0 <= x <= 320 and 0 <= y <= 320 and 0 <= z <= 250


def test_out_of_bounds_pattern_including_the_swab_footprint():
    ok = reg.corrected_settings(SETTINGS, OT, OT, 0.0, AXES)
    assert reg.footprint_problems(ok, _M()) == []
    edge = np.array([310.0, 141.0])                       # array reaches X 320: the swab's radius goes past
    bad = reg.corrected_settings(SETTINGS, edge, edge, 0.0, AXES)
    assert reg.footprint_problems(bad, _M())



def test_reference_corner_on_the_high_side():
    from papa.ops import registration as r
    axes = {"local_x": "+X", "local_y": "-Y"}
    out = r.theoretical_outline([100, 100], 10, 8, axes, (1, 1))
    assert np.allclose(out, [[100, 100], [90, 100], [90, 92], [100, 92]])
    # the pattern's (0, 0) (its sketch top-left: lowest X, highest Y) is the same physical corner either way
    assert np.allclose(r.pattern_start([100, 100], 10, 8, axes, (1, 1)), [90, 100])
    assert np.allclose(r.pattern_start([90, 92], 10, 8, axes, (-1, -1)), [90, 100])
    m = r.measure([100, 100], 10, 8, axes, [100, 100], [90, 92], ref=(1, 1))
    assert abs(m["theta_deg"]) < 1e-9 and abs(m["size"] - 1) < 1e-9
