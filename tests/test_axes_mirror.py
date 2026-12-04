import numpy as np

from papa.vision.correction import PrinterAxes


def test_taught_handedness_decides_the_mirror_for_points_on_a_line():
    """Three points nearly on a diagonal: the mirror image fits them too, so the
    taught directions decide which one is used."""
    px = np.array([[100.0, 100.0], [600.0, 610.0], [1100.0, 1100.0]])
    true = lambda p: np.c_[-0.1 * p[:, 0] + 400.0, 0.1 * p[:, 1] + 20.0]   # +X left, +Y down: mirrored
    mm = true(px)
    a = PrinterAxes(px, mm, mirrored=True)
    assert a.mirrored and np.allclose(a.plate_to_mm([[900.0, 200.0]]), true(np.array([[900.0, 200.0]])), atol=0.05)
    b = PrinterAxes(px, mm, mirrored=False)
    assert not b.mirrored
