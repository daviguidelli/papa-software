"""The comb finder measures a whole interdigitated array, across the gap where
its fingers pause for a bridge, and ignores blue mounts, grey metal and holes."""
import math

import cv2
import numpy as np
import pytest

from papa.ops.combfind import find_comb

PPM = 20.0
X0, Y0, X1, Y1 = 0.0, 0.0, 60.0, 60.0


def picture(cx=31.0, cy=28.0, w=22.0, h=17.0, turn_deg=1.5, fingers=9):
    img = np.full((int((Y1 - Y0) * PPM), int((X1 - X0) * PPM), 3), 235, np.uint8)
    t = math.radians(turn_deg)

    def P(x, y):
        return int(round((x - X0) * PPM)), int(round((Y1 - y) * PPM))

    def at(lx, ly):
        return cx + lx * math.cos(t) - ly * math.sin(t), cy + lx * math.sin(t) + ly * math.cos(t)

    def rect(a, b, c, d, col):
        cv2.fillPoly(img, [np.array([P(*at(x, y)) for x, y in ((a, b), (c, b), (c, d), (a, d))], np.int32)], col)
    cu = (120, 85, 60)                                     # copper, RGB
    rect(-w / 2, -h / 2, -w / 2 + 1, h / 2, cu)
    rect(w / 2 - 1, -h / 2, w / 2, h / 2, cu)
    pitch = h / fingers
    for i in range(fingers):
        ly = -h / 2 + pitch * (i + 0.5)
        rect(-w / 2, ly - 0.35, w / 2 - 1.6, ly + 0.35, cu) if i % 2 == 0 else rect(-w / 2 + 1.6, ly - 0.35, w / 2, ly + 0.35, cu)
    rect(-0.5, -h / 2 + 0.6, 0.5, h / 2 - 0.6, (235, 235, 235))     # the bridge gap
    cv2.rectangle(img, P(50, 55), P(60, 20), (60, 60, 200), -1)       # a blue mount
    cv2.rectangle(img, P(43.5, 40), P(48, 18), (125, 127, 118), -1)   # a grey metal clip beside it
    for hx, hy in ((8, 8), (10, 50), (52, 10)):
        cv2.circle(img, P(hx, hy), 20, (20, 20, 20), -1)              # holes
    corners = np.array([at(-w / 2, -h / 2), at(w / 2, -h / 2), at(w / 2, h / 2), at(-w / 2, h / 2)])
    return img, corners


@pytest.mark.parametrize("turn", [-2.5, 0.0, 1.5, 3.0])
def test_whole_array_found_across_the_bridge_gap(turn):
    img, corners = picture(turn_deg=turn)
    r = find_comb(img, PPM, (X0, Y0, X1, Y1), expect_centre_mm=(29, 27))
    assert r is not None
    assert r["size_mm"] == pytest.approx([22.0, 17.0], abs=0.2)
    assert r["angle_deg"] == pytest.approx(turn, abs=0.3)
    assert np.abs(np.array(r["corners_mm"]) - corners).max() < 0.3
    assert r["fingers"] >= 8


def test_nothing_on_bare_glass():
    img = np.full((600, 600, 3), 235, np.uint8)
    assert find_comb(img, PPM, (0, 0, 30, 30)) is None


def test_a_long_thin_dark_strip_or_a_few_lines_is_not_an_array():
    img = np.full((1200, 1200, 3), 235, np.uint8)
    cv2.rectangle(img, (100, 800), (700, 905), (120, 85, 60), -1)       # a 30 x 5 mm warm strip (a mount edge)
    assert find_comb(img, PPM, (X0, Y0, X1, Y1), expect_size_mm=(22, 17)) is None
    img2, _ = picture(fingers=3)                                        # too few fingers
    assert find_comb(img2, PPM, (X0, Y0, X1, Y1)) is None


def test_far_from_the_expected_size_is_refused():
    img, _ = picture()
    assert find_comb(img, PPM, (X0, Y0, X1, Y1), expect_size_mm=(22, 17)) is not None
    assert find_comb(img, PPM, (X0, Y0, X1, Y1), expect_size_mm=(50, 40)) is None


def test_red_mark_at_the_glass_corner():
    from papa.ops.combfind import find_red_mark
    img = np.full((1200, 1200, 3), 235, np.uint8)

    def P(x, y):
        return int(round((x - X0) * PPM)), int(round((Y1 - y) * PPM))
    cv2.circle(img, P(40.3, 42.7), 9, (200, 60, 70), -1)          # the pen mark
    cv2.circle(img, P(10.0, 10.0), 12, (210, 50, 50), -1)         # red tape on another mount, far away
    cv2.circle(img, P(41.5, 40.0), 9, (120, 85, 60), -1)          # copper-brown, not red
    p = find_red_mark(img, PPM, (X0, Y0, X1, Y1), expect_mm=(41, 42), radius_mm=6)
    assert p == pytest.approx([40.3, 42.7], abs=0.08)
    assert find_red_mark(img, PPM, (X0, Y0, X1, Y1), expect_mm=(25, 25), radius_mm=6) is None
