"""Z home on the load cell, the relative heights, park, and routine 2."""
import time

import pytest

from tests.test_align_api import aligned  # noqa: F401  (fixture)
from tests.test_validate import api, saved  # noqa: F401  (fixture)


def moves(client):
    return [ln for ln in client.server.hub.printer._inner.log if ln.upper().startswith(("G0 ", "G1 "))]


def kin(client):
    return [ln for ln in client.server.hub.printer._inner.log if ln.startswith("SET_KINEMATIC")]


@pytest.fixture(autouse=True)
def _theoretical_placement():
    """These tests exercise the routines on the theoretical slot origins:
    confirmed camera alignment (tests/test_reg_api.py) is not required here."""
    import apps.server as srv
    m = srv._master()
    m["reg_require"] = False
    srv._save_master(m)
    yield
    m = srv._master()
    m.pop("reg_require", None)
    srv._save_master(m)


@pytest.fixture
def homed_cell(aligned):
    c = aligned
    mock = c.server.hub.printer._inner
    mock.speed_factor = 0
    c.post("/api/machine/home", json={"axes": "XY", "z_unknown_ok": True})
    c.post("/api/machine/set_z", json={"z": 100.0, "up_mm": 100.0})
    c.post("/api/guard/floor", json={"z": 20.0})
    c.post("/api/machine/move", json={"x": 30, "y": 40, "z": 60, "speed_mm_s": 100})
    c.post("/api/loadcell/position", json={"capture_xy": True, "capture_z": True})
    c.server.hub.loadcell.contact_z = 58.0
    c.post("/api/machine/move", json={"x": 40, "y": 60, "z": 40, "speed_mm_s": 100})
    c.post("/api/auto/teach", json={"target": "pickup"})
    c.post("/api/machine/move", json={"x": 300, "y": 50, "z": 45, "speed_mm_s": 100})
    c.post("/api/auto/teach", json={"target": "bin"})
    c.post("/api/machine/move", json={"z": 90, "speed_mm_s": 100})
    c.post("/api/auto/teach", json={"target": "safe_z"})
    c.post("/api/auto/settings", json={"grip_wait_s": 0.0, "release_wait_s": 0.0, "pickup_step_y": 5.0})
    c.post("/api/machine/move", json={"x": 100, "y": 200, "z": 42, "speed_mm_s": 100})
    c.post("/api/scrub/start-here")
    c.post("/api/scrub/settings", json={"swab_mm": 2.0, "scrub_mm_s": 30.0, "travel_mm_s": 150.0, "z_mm_s": 10.0})
    c.post("/api/zhome/heights", json={"slide_mm": -2.0, "pickup_mm": 3.0, "bin_mm": 5.0, "safe_mm": 30.0})
    return c


def test_zhome_needs_the_setup_first(api):
    assert api.post("/api/zhome/run").status_code == 400
    j = api.get("/api/zhome").json()
    assert "Home Z on the load cell first." in j["problems"]


def test_zhome_declares_the_contact_and_derives_every_height(homed_cell):
    c = homed_cell
    r = c.post("/api/zhome/run")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["contact_z_before"] == pytest.approx(58.0 - 1.1 / 0.00980665 / 600, abs=0.02)
    assert j["floor"] == pytest.approx(47.5)             # slide at 48, 0.5 below it
    cal = saved(c)
    assert cal["autonomous"]["pickup"]["z"] == 53.0 and cal["autonomous"]["bin"]["z"] == 55.0
    assert cal["autonomous"]["safe_z"] == 80.0
    assert (cal["autonomous"]["pickup"]["x"], cal["autonomous"]["pickup"]["y"]) == (40.0, 60.0)
    assert cal["scrub"]["start"]["z"] == 48.0
    assert c.get("/api/machine/position").json()["z"] == pytest.approx(150.0), "Z home ends at the travel height"
    assert c.get("/api/zhome").json()["problems"] == []
    assert c.get("/api/auto").json()["ready"] == {"grip": True, "dispose": True}


def test_changing_a_height_after_zhome_moves_the_taught_z_and_floor(homed_cell):
    c = homed_cell
    c.post("/api/zhome/run")
    c.post("/api/zhome/heights", json={"slide_mm": -1.5})
    assert saved(c)["scrub"]["start"]["z"] == 48.5
    assert c.get("/api/guard").json()["floor"] == pytest.approx(48.0)


def test_park_only_goes_up(homed_cell):
    c = homed_cell
    c.post("/api/zhome/run")
    c.post("/api/machine/move", json={"z": 60, "speed_mm_s": 100})
    assert c.post("/api/park").status_code == 200
    assert c.get("/api/machine/position").json()["z"] == pytest.approx(80.0)
    c.post("/api/machine/move", json={"z": 95, "speed_mm_s": 100})
    c.post("/api/park")
    assert c.get("/api/machine/position").json()["z"] == pytest.approx(95.0)


def wait2(c, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        s = c.get("/api/routine2/status").json()
        if not s["running"]:
            return s
        time.sleep(0.03)
    raise AssertionError("routine 2 did not finish")


def test_routine2_checks_scribes_swaps_and_z_is_left_alone(homed_cell):
    c = homed_cell
    c.post("/api/zhome/run")
    c.post("/api/align/scan", json={"save": False})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 25, "h": 25}, "bridges": []})
    c.server.hub.loadcell.contact_z = 50.187 + 0.3      # a swab 0.3 mm longer than the one Z was homed with
    before = len(kin(c))
    assert c.get("/api/routine2").json()["ready"]
    r = c.post("/api/routine2/run", json={"slides": ["S1", "S2"], "force": True})
    assert r.status_code == 200, r.text
    s = wait2(c)
    assert s["finished"] and not s["error"], s
    names = [x["name"] for x in s["steps"]]
    assert [n for n in names if n.startswith("Scrub")] == ["Scrub slide A", "Scrub slide B"]
    chk = "Check Z on the load cell (Z unchanged)"
    assert names.index(chk) < names.index("Scrub slide A") < names.index("[position 1] Close the jaws")
    assert names.index("[position 1] Close the jaws") < names.index(chk, names.index("Scrub slide A")) < names.index("Scrub slide B")
    assert names.count(chk) == 2
    assert sum(n.startswith("[position") and n.endswith("Close the jaws") for n in names) == 2
    assert names[-1] == "Park at safe Z"
    assert s["last_check"]["drift_mm"] == pytest.approx(0.3, abs=0.02)
    assert len(kin(c)) == before, "the check must not redeclare Z"
    assert c.get("/api/machine/position").json()["z"] >= 80.0 - 1e-6, "parked at or above safe Z"
    ys = {ln.split("Y")[1].split()[0] for ln in moves(c) if " X" in ln and " Y" in ln}
    assert "60.0000" in ys and "65.0000" in ys, "position 1 is the pickup, position 2 is one pickup step further"
    assert any("Z48.0000" in ln for ln in moves(c)), "scribing happens at the slide height"


def test_routine2_refuses_without_zhome(aligned):
    r = aligned.post("/api/routine2/run", json={"force": True})
    assert r.status_code == 400


def test_routine2_from_hand_captured_slot_corners_and_pickup2(homed_cell):
    c = homed_cell
    c.post("/api/zhome/run")
    c.server.hub.loadcell.contact_z = 50.187            # the mock cell, in the frame Z home declared
    c.post("/api/machine/move", json={"x": 150, "y": 100, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    c.post("/api/machine/move", json={"x": 200, "y": 100, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 2})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 25, "h": 25}, "bridges": []})
    c.post("/api/machine/move", json={"x": 40, "y": 77, "speed_mm_s": 100})
    j = c.post("/api/auto/pickup2").json()
    assert j["settings"]["pickup_step"] == {"x": 0.0, "y": 17.0}
    r = c.post("/api/routine2/run", json={"slides": ["1", "2"]})
    assert r.status_code == 200, r.text
    s = wait2(c)
    assert s["finished"] and not s["error"], s
    xs = {ln.split("X")[1].split()[0] for ln in moves(c) if " X" in ln}
    assert "150.0000" in xs and "200.0000" in xs
    assert any("Z48.0000" in ln for ln in moves(c))


def test_routine2_slot_needs_a_captured_corner(homed_cell):
    c = homed_cell
    c.post("/api/zhome/run")
    r = c.post("/api/routine2/run", json={"slides": ["8", "9"]})
    assert r.status_code == 400 and "top-left corner" in r.json()["error"]


def test_loadcell_calibrate_and_tare_save_themselves(api):
    import yaml
    r = api.post("/api/loadcell/tare")
    assert r.status_code == 200 and r.json()["saved"]
    assert "tare_counts" in saved(api)["load_cell"]
    api.server.hub.loadcell.pressed_g = 100.0 if hasattr(api.server.hub.loadcell, "pressed_g") else None
    r = api.post("/api/loadcell/calibrate", json={"grams": 100})
    if r.status_code == 200:
        assert r.json()["saved"]
        assert saved(api)["load_cell"]["scale_counts_per_g"] == pytest.approx(r.json()["scale_counts_per_g"])
    assert api.post("/api/loadcell/calibrate", json={"grams": 0}).status_code == 400


def test_setup_positions_show_up(homed_cell):
    c = homed_cell
    pos = c.get("/api/zhome").json()["positions"]
    assert pos["swab1"] == {"x": 40.0, "y": 60.0} and pos["bin"]["x"] == 300.0
    assert pos["swab2"] == {"x": 40.0, "y": 65.0}
    assert pos["cell"] == {"x": 30.0, "y": 40.0}
    assert c.get("/api/zhome").json()["loadcell"]["scaled"] in (True, False)


def test_zhome_after_restart_starts_a_fixed_height_above_the_contact(homed_cell):
    c = homed_cell
    c.post("/api/zhome/run")
    c.post("/api/machine/move", json={"z": 90, "speed_mm_s": 100})
    c.server.hub.loadcell.contact_z = 50.187
    r = c.post("/api/zhome/run")
    assert r.status_code == 200, r.text
    assert abs(r.json()["contact_z_before"] - (50.0 - 0.0)) < 0.5, "the second Z home finds the same contact"


def test_routine2_on_the_3x3_mount_slide1_is_slot2_empty_slots_skipped(homed_cell):
    """Slide 1's corner is grid slot 2; each other slot's corner is that corner
    moved by the mount spacing (1.995 in per column in +X, 2.011 in per row in
    -Y). Only the slots given as filled run, in slot order, each with a Z
    check, a scrub at the slide height, dispose and the next swab."""
    c = homed_cell
    c.post("/api/zhome/run")
    c.server.hub.loadcell.contact_z = 50.187
    c.post("/api/machine/move", json={"x": 150, "y": 200, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 10}, "bridges": []})
    c.post("/api/machine/move", json={"x": 40, "y": 77, "speed_mm_s": 100})
    c.post("/api/auto/pickup2")
    col, row = 1.995 * 25.4, 2.011 * 25.4
    info = c.get("/api/routine3x3").json()
    s1, s2, s5 = (next(x for x in info["cells"] if x["slot"] == k) for k in (1, 2, 5))
    assert s2["corner"] == pytest.approx([150, 200])
    assert s1["corner"] == pytest.approx([150 - col, 200], abs=1e-3)
    assert s5["corner"] == pytest.approx([150, 200 - row], abs=1e-3)
    r = c.post("/api/routine3x3/run", json={"slots": [2, 3]})       # the scan found slots 2 and 3 filled
    assert r.status_code == 200, r.text
    assert r.json()["runs"] == [2, 3] and 1 in r.json()["skips"]
    s = wait2(c)
    assert s["finished"] and not s["error"], s
    names = [x["name"] for x in s["steps"]]
    assert [n for n in names if n.startswith("Scrub")] == ["Scrub slot 2", "Scrub slot 3"]
    assert sum(n.endswith("Check Z on the load cell (Z unchanged)") for n in names) == 2
    assert names[-1] == "Park at safe Z"
    xs = {ln.split("X")[1].split()[0] for ln in moves(c) if " X" in ln}
    assert "150.0000" in xs and f"{150 + col:.4f}" in xs           # slot 2 and one column over
    assert any("Z48.0000" in ln for ln in moves(c))


def test_routine3x3_needs_a_scan_or_slots(homed_cell):
    c = homed_cell
    c.post("/api/zhome/run")
    c.post("/api/machine/move", json={"x": 150, "y": 200, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    c.server.hub.align_scan = None
    j = c.get("/api/routine3x3").json()
    assert not j["ready"] and any("Scan the substrates" in p for p in j["problems"])
    assert c.post("/api/routine3x3/run", json={}).status_code == 400


def test_grid_check_visits_each_slot_corner_high_and_never_lowers(homed_cell):
    """The X/Y dry run: rises to the slide height + 30 mm (or safe Z), visits
    each slot's corner (Slide 1 = slot 2, mount spacing), never moves below
    that height, never grips or scrubs."""
    import time as _t
    c = homed_cell
    c.post("/api/zhome/run")
    c.post("/api/machine/move", json={"x": 150, "y": 200, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    c.server.hub.align_scan = None
    before = len(moves(c))
    r = c.post("/api/routine3x3/check", json={"slots": "all", "height_mm": 30, "dwell_s": 0, "outline": True})
    assert r.status_code == 200, r.text
    z = r.json()["z"]
    assert z >= 48.0 + 30 - 1e-6                         # slide height 48 + 30
    for _ in range(400):
        s = c.get("/api/routine3x3/check").json()
        if not s["running"]:
            break
        _t.sleep(0.02)
    assert s["error"] is None and s["done"] == list(range(1, 10)), s
    new = moves(c)[before:]
    zs = [float(ln.split("Z")[1].split()[0]) for ln in new if " Z" in ln]
    assert all(v >= z - 1e-6 for v in zs), "never below the check height"
    assert c.get("/api/machine/position").json()["z"] >= z - 1e-6
    col, row = 1.995 * 25.4, 2.011 * 25.4
    xs = {ln.split("X")[1].split()[0] for ln in new if " X" in ln}
    ys = {ln.split("Y")[1].split()[0] for ln in new if " Y" in ln}
    assert f"{round(150 - col, 3):.4f}" in xs and f"{round(150 + col, 3):.4f}" in xs    # slots 1 and 3
    assert f"{round(200 - 2 * row, 3):.4f}" in ys                                       # bottom row
    r = c.post("/api/routine3x3/check", json={"slots": "filled"})
    assert r.status_code == 400                                                   # no scan: nothing known filled


def test_grid_rows_can_be_flipped_to_plus_y(homed_cell):
    c = homed_cell
    c.post("/api/machine/move", json={"x": 182, "y": 91, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    s7 = lambda j: next(x for x in j["cells"] if x["slot"] == 7)["corner"]
    assert s7(c.get("/api/routine3x3").json())[1] == pytest.approx(91 - 2 * 2.011 * 25.4, abs=1e-3)
    j = c.post("/api/routine3x3/flip", json={"axis": "row"}).json()
    assert s7(j)[1] == pytest.approx(91 + 2 * 2.011 * 25.4, abs=1e-3)
    assert j["spacing"]["source"] == "entered"
    j = c.post("/api/routine3x3/flip", json={"axis": "col"}).json()
    assert s7(j)[0] == pytest.approx(182 + 2.011 * 0 + 1.995 * 25.4, abs=1e-3)   # slot 7 is column 1: now +X of slot 2
    c.post("/api/master", json={"clear": "spacing"})


def test_grid_check_without_known_z_asks_then_moves_xy_only(api):
    c = api
    c.post("/api/machine/home", json={"axes": "XY", "z_unknown_ok": True})
    c.post("/api/machine/move", json={"x": 182, "y": 91, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    r = c.post("/api/routine3x3/check", json={"slots": [3], "dwell_s": 0})
    assert r.status_code == 409 and "Z is not known" in r.json()["error"]
    r = c.post("/api/routine3x3/check", json={"slots": [3], "dwell_s": 0, "z_unknown_ok": True})
    assert r.status_code == 200, r.text
    c.server.hub.thread.join(timeout=10)
    s = c.get("/api/routine3x3/check").json()
    assert s["error"] is None and s["done"] == [3] and s["z"] is None
    p = c.get("/api/machine/position").json()
    assert p["x"] == pytest.approx(182 + 1.995 * 25.4, abs=1e-3)


def test_grid_anchor_slot_can_be_changed(homed_cell):
    c = homed_cell
    c.post("/api/machine/move", json={"x": 182, "y": 91, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    j = c.post("/api/routine3x3/anchor", json={"slot": 1}).json()
    assert j["anchor_slot"] == 1
    cell = lambda k: next(x for x in j["cells"] if x["slot"] == k)["corner"]
    assert cell(1) == pytest.approx([182, 91])
    assert cell(2) == pytest.approx([182 + 1.995 * 25.4, 91], abs=1e-3)
    assert c.get("/api/routine3x3").json()["anchor_slot"] == 1          # saved
    assert c.post("/api/routine3x3/anchor", json={"slot": 12}).status_code == 400
    c.post("/api/routine3x3/anchor", json={"slot": 2})


def test_grid_shift_by_whole_mounts(homed_cell):
    c = homed_cell
    c.post("/api/machine/move", json={"x": 182, "y": 91, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    cell = lambda j, k: next(x for x in j["cells"] if x["slot"] == k)["corner"]
    j0 = c.get("/api/routine3x3").json()
    j = c.post("/api/routine3x3/shift", json={"cols": 1}).json()
    assert j["shift"] == [1, 0]
    assert cell(j, 1) == pytest.approx(cell(j0, 2), abs=1e-3)        # slot 1 now where slot 2 was
    j = c.post("/api/routine3x3/shift", json={"rows": -1}).json()
    assert cell(j, 4) == pytest.approx(cell(j0, 2), abs=1e-3)        # and one row toward slot 1
    j = c.post("/api/routine3x3/shift", json={"reset": True}).json()
    assert j["shift"] == [0, 0] and cell(j, 2) == pytest.approx(cell(j0, 2))


def test_grid_correct_here_moves_every_slot_by_the_same_offset(homed_cell):
    c = homed_cell
    c.post("/api/routine3x3/correct", json={"reset": True})
    c.post("/api/routine3x3/shift", json={"reset": True})
    c.post("/api/machine/move", json={"x": 182, "y": 91, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    cell = lambda j, k: next(x for x in j["cells"] if x["slot"] == k)["corner"]
    j0 = c.get("/api/routine3x3").json()
    s5 = cell(j0, 5)
    c.post("/api/machine/move", json={"x": s5[0] - 2.4, "y": s5[1] + 1.3, "speed_mm_s": 100})   # the true corner
    j = c.post("/api/routine3x3/correct", json={"slot": 5}).json()
    assert j["nudge"] == pytest.approx([-2.4, 1.3], abs=1e-3)
    for k in (1, 5, 9):
        assert cell(j, k) == pytest.approx([cell(j0, k)[0] - 2.4, cell(j0, k)[1] + 1.3], abs=1e-3)
    # a second correction adds to the first
    s6 = cell(j, 6)
    c.post("/api/machine/move", json={"x": s6[0] + 0.5, "y": s6[1], "speed_mm_s": 100})
    j = c.post("/api/routine3x3/correct", json={"slot": 6}).json()
    assert j["nudge"] == pytest.approx([-1.9, 1.3], abs=1e-3)
    c.post("/api/machine/move", json={"x": s6[0] - 30, "y": s6[1], "speed_mm_s": 100})
    assert c.post("/api/routine3x3/correct", json={"slot": 6}).status_code == 400   # a whole mount off: use shift
    j = c.post("/api/routine3x3/correct", json={"reset": True}).json()
    assert j["nudge"] == [0.0, 0.0]


def test_slot_corner_set_by_hand_overrides_the_grid(homed_cell):
    c = homed_cell
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/machine/move", json={"x": 182, "y": 91, "speed_mm_s": 100})
    c.post("/api/slide/corner", json={"id": 1})
    cell = lambda j, k: next(x for x in j["cells"] if x["slot"] == k)
    c.post("/api/machine/move", json={"x": 130.4, "y": 92.1, "speed_mm_s": 100})
    j = c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 1, "here": True}).json()
    assert cell(j, 1)["corner"] == pytest.approx([130.4, 92.1]) and cell(j, 1)["own"]
    j = c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 3, "x": 233.5, "y": 90.2}).json()
    assert cell(j, 3)["corner"] == pytest.approx([233.5, 90.2])
    assert not cell(j, 2)["own"]                                         # others stay calculated
    assert c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 4, "x": -50, "y": 0}).status_code == 400
    j = c.post("/api/routine3x3/slot-corner", json={"slot": 1, "clear": True}).json()
    assert not cell(j, 1)["own"]
    # the tour goes to the hand-set corner
    j = c.post("/api/routine3x3/check", json={"slots": [3], "dwell_s": 0}).json()
    c.server.hub.thread.join(timeout=10)
    p = c.get("/api/machine/position").json()
    assert (p["x"], p["y"]) == pytest.approx((233.5, 90.2))
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_grid_fitted_from_three_diagonal_slots(homed_cell):
    """Slots 3, 5 and 7 set by hand (the user's readings): they stay exactly as
    set, the other six come from the fitted grid (column -X, row +Y)."""
    c = homed_cell
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    for k, (x, y) in {3: (205.673, 90.079), 5: (257.673, 142.079), 7: (308.0, 192.079)}.items():
        assert c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": k, "x": x, "y": y}).status_code == 200
    j = c.get("/api/routine3x3").json()
    cell = lambda k: next(x for x in j["cells"] if x["slot"] == k)
    assert cell(3)["corner"] == pytest.approx([205.673, 90.079]) and cell(3)["own"]
    assert cell(1)["corner"] == pytest.approx([308.279, 90.412], abs=0.01)
    assert cell(9)["corner"] == pytest.approx([205.952, 192.412], abs=0.01)
    assert cell(4)["corner"] == pytest.approx([308.279, 141.412], abs=0.01)
    assert j["spacing"]["col"] == pytest.approx([-51.163, 0], abs=0.01)
    assert j["spacing"]["row"] == pytest.approx([0, 51.0], abs=0.01)
    assert "fitted" in j["spacing"]["source"]
    assert not any("off a straight" in p for p in j["problems"])
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


@pytest.mark.parametrize("ref,xs,ys", [("low-x low-y", (205.673, 215.673), (90.079, 98.079))])
def test_routine3x3_scrubs_the_area_on_the_chosen_corner_side(homed_cell, ref, xs, ys):
    """A slot's point is a corner of the array; the scrub stays inside the
    10 x 8 mm rectangle on that corner's side, at the slide height."""
    c = homed_cell
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/zhome/run")
    c.server.hub.loadcell.contact_z = 50.187
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    c.post("/api/machine/move", json={"x": 40, "y": 77, "speed_mm_s": 100})
    c.post("/api/auto/pickup2")
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 3, "x": 205.673, "y": 90.079})
    assert c.post("/api/routine3x3/corner-ref", json={"corner": ref}).json()["corner_ref"] == ref
    before = len(moves(c))
    r = c.post("/api/routine3x3/run", json={"slots": [3]})
    assert r.status_code == 200, r.text
    s = wait2(c)
    assert s["finished"] and not s["error"], s
    low = [ln for ln in moves(c)[before:] if "Z48.0000" in ln or (" X" in ln and " Y" in ln)]
    scrub = []
    down = False
    for ln in moves(c)[before:]:
        if " Z" in ln:
            down = abs(float(ln.split(" Z")[1].split()[0]) - 48.0) < 0.6
        if down and " X" in ln and " Y" in ln:
            scrub.append((float(ln.split(" X")[1].split()[0]), float(ln.split(" Y")[1].split()[0])))
    assert scrub, low[:5]
    assert all(xs[0] - 0.01 <= x <= xs[1] + 0.01 and ys[0] - 0.01 <= y <= ys[1] + 0.01 for x, y in scrub), scrub[:4]
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/corner-ref", json={"corner": "low-x low-y"})


def test_scrub_one_slot_from_its_corner_with_the_scrub_tab_pattern(homed_cell):
    """Scrub one slot with the swab in the jaws: the Scrub tab's pattern from
    that slot's point (lowest X, lowest Y corner), at the slide height."""
    c = homed_cell
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/corner-ref", json={"corner": "low-x low-y"})
    c.post("/api/zhome/run")
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 6, "x": 205.952, "y": 141.412})
    before = len(moves(c))
    r = c.post("/api/routine3x3/scrub", json={"slot": 6})
    assert r.status_code == 200, r.text
    assert r.json()["start"]["x"] == pytest.approx(205.952) and r.json()["start"]["y"] == pytest.approx(149.412)
    c.server.hub.thread.join(timeout=60)
    s = c.get("/api/scrub/status").json()
    assert not s["running"] and not s.get("error"), s
    pts, down = [], False
    for ln in moves(c)[before:]:
        if " Z" in ln:
            down = abs(float(ln.split(" Z")[1].split()[0]) - 48.0) < 0.6
        if down and " X" in ln and " Y" in ln:
            pts.append((float(ln.split(" X")[1].split()[0]), float(ln.split(" Y")[1].split()[0])))
    assert pts and all(205.94 <= x <= 215.96 and 141.40 <= y <= 149.42 for x, y in pts)
    assert c.post("/api/routine3x3/scrub", json={"slot": 0}).status_code == 400
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_loadcell_reading_failure_is_a_readable_message(api):
    lc = api.server.hub.loadcell

    def dead():
        raise TimeoutError("HX711 not ready: check DAT/CLK wiring and power")
    old = lc.read_counts
    lc.read_counts = dead
    try:
        r = api.get("/api/loadcell")
        assert r.status_code == 409 and "HX711 not ready" in r.json()["error"] and "pin 29" in r.json()["error"]
    finally:
        lc.read_counts = old


def test_heights_as_printer_z_win_over_offsets(api):
    from apps import server as srv
    r = api.post("/api/heights", json={"glass": 38.25, "pickup": 104, "bin": 102, "safe": 150})
    assert r.status_code == 200, r.text
    st = srv._zhome_settings()
    from papa.ops import zhome as zh
    assert zh.absolute(st, "slide_mm") == 38.25 and zh.absolute(st, "pickup_mm") == 104 and zh.absolute(st, "safe_mm") == 150
    assert zh.floor_z(st) == pytest.approx(38.25 - st["floor_margin_mm"])
    assert srv._travel_z() == 150
    assert api.post("/api/heights", json={"safe": 50}).status_code == 400            # below the others


def test_simple_run_calibrates_on_the_cell_then_grips_swab_n_and_scrubs_slot_k(homed_cell, monkeypatch):
    c = homed_cell
    srv = c.server
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 1, "x": 205.673, "y": 90.079})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    # not over the cell: refused
    c.post("/api/machine/move", json={"x": 100, "y": 100, "z": 60, "speed_mm_s": 100})
    assert c.post("/api/run/lc-calibrate").status_code == 400
    assert c.post("/api/run/lc-over").status_code == 200
    p = c.get("/api/machine/position").json()
    assert (p["x"], p["y"], p["z"]) == (30.0, 40.0, 60.0)              # XY only
    # the camera found slot 1's array 0.3 mm off, unturned
    real = srv._reg_slot

    def fake(k, *a, **kw):
        r = real(k, *a, **kw)
        if k == 1:
            o = [205.973, 90.079]
            r = {**r, "status": "to confirm", "problems": [],
                 "measure": {"dx": 0.3, "dy": 0.0, "theta_deg": 0.0, "origin_actual": o, "size": 1.0}}
        return r
    monkeypatch.setattr(srv, "_reg_slot", fake)
    r = c.post("/api/run/one", json={"slot": 1, "swab": 1, "position": "camera"})
    assert r.status_code == 200, r.text
    s = wait2(c)
    assert s["finished"] and not s["error"], s
    names = [st["name"] for st in s["steps"]]
    assert names[0].startswith("Calibrate Z on the load cell") and any("swab 1" in n for n in names)
    assert any(n.startswith("Scrub substrate 1") for n in names)
    # turned too far: a warning, refused unless used anyway
    def turned(k, *a, **kw):
        r = fake(k, *a, **kw)
        if k == 1:
            r["measure"] = {**r["measure"], "theta_deg": 4.0}
        return r
    monkeypatch.setattr(srv, "_reg_slot", turned)
    assert any("turned" in w for w in next(x for x in srv._run_find_summary() if x["slot"] == 1)["warnings"])
    c.post("/api/run/lc-over")
    r = c.post("/api/run/one", json={"slot": 1, "swab": 2, "position": "camera"})
    assert r.status_code == 409 and "turned" in r.text
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_simple_run_defaults_to_the_saved_slot_point(homed_cell):
    c = homed_cell
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 1, "x": 205.673, "y": 90.079})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    c.post("/api/machine/move", json={"x": 100, "y": 100, "z": 60, "speed_mm_s": 100})
    assert c.post("/api/run/lc-over").status_code == 200
    r = c.post("/api/run/one", json={"slot": 1, "swab": 1})          # no camera find needed
    assert r.status_code == 200, r.text
    s = wait2(c)
    assert s["finished"] and not s["error"], s
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_run_uses_routine2_check_scribe_dispose_grip_and_never_changes_z(homed_cell):
    c = homed_cell
    srv = c.server
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 1, "x": 205.673, "y": 90.079})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 2, "x": 150.0, "y": 90.0})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    r = c.post("/api/run/routine", json={"slots": [1, 2], "swabs": [7], "jaws": True})
    assert r.status_code == 400 and "Home Z on the load cell" in r.text and "Swab 7 has no saved X Y" in r.text
    assert "Choose 1 swab" in c.post("/api/run/routine", json={"slots": [1, 2], "jaws": True}).text
    assert c.post("/api/cal/swab", json={"n": 7, "x": 60.0, "y": 300.0, "z": 12.0}).status_code == 200
    c.post("/api/heights", json={"pickup": 41.0})              # the Heights panel's value: never used by Run
    assert c.post("/api/zhome/run").status_code == 200
    srv.hub.loadcell.contact_z = 50.12
    pv = c.get("/api/run/preview?slots=1,2&swabs=7&jaws=1").json()
    assert pv["ready"], pv["problems"]
    assert pv["heights"]["pickup"]["z"] == 53.0 and pv["heights"]["pickup"]["panel_z"] == 41.0
    assert pv["heights"]["safe"]["z"] == 150.0
    assert pv["slides"][0]["in_jaws"] and pv["slides"][1]["swab"] == 7 and pv["slides"][1]["swab_xy"] == [60.0, 300.0]
    k0 = len(kin(c))
    log0 = len(srv.hub.printer._inner.log)
    r = c.post("/api/run/routine", json={"slots": [1, 2], "swabs": [7], "jaws": True})
    assert r.status_code == 200, r.text
    end = time.time() + 30
    while time.time() < end:
        s = c.get("/api/run/routine").json()
        if not s["busy"]:
            break
        time.sleep(0.03)
    st = s["status"]
    assert st["finished"] and not st["error"], st
    names = [x["name"] for x in st["steps"]]
    assert names[0] == "[slide 1] Check Z on the load cell (Z unchanged)"
    grips = [n for n in names if n.startswith("[swab")]
    assert grips and all(n.startswith("[swab 7]") for n in grips), "only the chosen swab, once, between the slides"
    assert names.index(grips[-1]) < names.index("[slide 2] Check Z on the load cell (Z unchanged)")
    assert names[-2:] == ["Park at safe Z", "Home X and Y (at the travel height)"]
    assert len(kin(c)) <= k0 + 1, "the run never redefines Z (only the home puts Z's own value back)"
    log = srv.hub.printer._inner.log[log0:]
    zs = {round(float(t[1:]), 3) for ln in log if ln.startswith(("G0", "G1")) for t in ln.split() if t.startswith("Z")}
    assert 53.0 in zs and 12.0 not in zs and 41.0 not in zs, "one fixed grip Z from the Routine 2 offset"
    assert max(zs) == 150.0, "travel at 150"
    assert len(s["zlog"]) == 2
    # one slide: no rack swab at all
    pv = c.get("/api/run/preview?slots=1&jaws=1").json()
    assert pv["ready"], pv["problems"]
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_run_takes_slide_1s_swab_from_the_rack_and_zeroes_the_cell_before_every_pickup(homed_cell):
    c = homed_cell
    srv = c.server
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 1, "x": 205.673, "y": 90.079})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 2, "x": 150.0, "y": 90.0})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    for n, x in ((3, 40.0), (4, 60.0)):
        assert c.post("/api/cal/swab", json={"n": n, "x": x, "y": 300.0, "z": 12.0}).status_code == 200
    assert c.post("/api/zhome/run").status_code == 200
    srv.hub.loadcell.contact_z = 50.12
    pv = c.get("/api/run/preview?slots=1,2&swabs=3").json()
    assert not pv["ready"] and any("one for each slide" in m for m in pv["problems"]), "default: slide 1 needs a rack swab"
    pv = c.get("/api/run/preview?slots=1,2&swabs=3,4").json()
    assert pv["ready"], pv["problems"]
    assert [r["swab"] for r in pv["slides"]] == [3, 4] and not pv["slides"][0]["in_jaws"]
    tares = []
    real = srv.hub.loadcell.tare
    srv.hub.loadcell.tare = lambda *a, **k: (tares.append(srv.hub.printer.position().z), real(*a, **k))[1]
    try:
        r = c.post("/api/run/routine", json={"slots": [1, 2], "swabs": [3, 4]})
        assert r.status_code == 200, r.text
        end = time.time() + 30
        while time.time() < end and c.get("/api/run/routine").json()["busy"]:
            time.sleep(0.03)
    finally:
        srv.hub.loadcell.tare = real
    st = c.get("/api/run/routine").json()["status"]
    assert st["finished"] and not st["error"], st
    names = [x["name"] for x in st["steps"]]
    assert names[0].startswith("[empty the jaws]")
    zero = [i for i, n in enumerate(names) if n == "Zero the load cell (nothing on it)"]
    g3 = names.index("[swab 3] Open the jaws")
    g4 = names.index("[swab 4] Open the jaws")
    assert len(zero) == 2 and zero[0] < g3 < names.index("[slide 1] Check Z on the load cell (Z unchanged)")
    assert names.index("Scrub slide 1") < zero[1] < g4
    assert any(z >= 150.0 - 1e-6 for z in tares), "zeroed with the head up at the travel height"
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_slide_nudge_moves_every_slide_start(homed_cell):
    c = homed_cell
    srv = c.server
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 1, "x": 205.673, "y": 90.079})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    a = srv._slot_scrub(1)["start"]
    assert c.post("/api/run/slide-nudge", json={"dx": -2, "dy": -1}).status_code == 200
    b = srv._slot_scrub(1)["start"]
    assert (round(b["x"] - a["x"], 3), round(b["y"] - a["y"], 3)) == (-2.0, -1.0)
    assert c.post("/api/run/slide-nudge", json={"dx": 20}).status_code == 400
    c.post("/api/run/slide-nudge", json={"dx": 0, "dy": 0})
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_run_toolpath_shows_the_slide_path_and_where_it_lands(homed_cell):
    c = homed_cell
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 1, "x": 205.673, "y": 90.079})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8},
                                      "bridges": [{"cx": 5, "cy": 4, "l": 1, "w": 1}]})
    r = c.get("/api/run/toolpath?slot=1")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["plan"]["segments"] and j["plan"]["area"] == {"w": 10.0, "h": 8.0}
    assert j["plan"]["start"] == [0.0, 8.0], "bottom-left first"
    assert "x" in j["machine_start"] and j["swab_mm"] > 0
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_each_slide_can_have_its_own_glass_height(homed_cell):
    c = homed_cell
    srv = c.server
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 1, "x": 205.673, "y": 90.079})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 2, "x": 150.0, "y": 90.0})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    assert c.post("/api/run/slot-glass", json={"slot": 2, "capture": True}).status_code == 400   # Z not homed on the cell yet
    assert c.post("/api/zhome/run").status_code == 200
    assert c.post("/api/run/slot-above", json={"slot": 2}).status_code == 200
    assert c.get("/api/machine/position").json()["z"] >= 150.0 - 1e-6
    c.post("/api/machine/move", json={"z": 47.6, "speed_mm_s": 10})      # 0.4 mm below the shared glass (48)
    j = c.post("/api/run/slot-glass", json={"slot": 2, "capture": True}).json()
    assert j["slots"][1]["offset_mm"] == pytest.approx(47.6 - 50.0) and j["slots"][0]["offset_mm"] is None
    srv.hub.loadcell.contact_z = 50.0
    pv = c.get("/api/run/preview?slots=1,2&swabs=").json()
    z = {r["slot"]: (r["glass_z"], r["glass_own"]) for r in pv["slides"]}
    assert z[1] == (48.0, False) and z[2] == (pytest.approx(47.6), True)
    c.post("/api/machine/move", json={"z": 56, "speed_mm_s": 10})
    assert c.post("/api/run/slot-glass", json={"slot": 3, "capture": True}).status_code == 400, "far off: not the glass"
    c.post("/api/run/slot-glass", json={"slot": 2, "clear": True})
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_slide_glass_z_can_be_typed_in(homed_cell):
    c = homed_cell
    assert c.post("/api/zhome/run").status_code == 200
    j = c.post("/api/run/slot-glass", json={"slot": 4, "z": 47.85}).json()
    q = [x for x in j["slots"] if x["slot"] == 4][0]
    assert q["z"] == pytest.approx(47.85)
    assert c.post("/api/run/slot-glass", json={"slot": 4, "z": 10}).status_code == 400, "below the floor"
    c.post("/api/run/slot-glass", json={"slot": 4, "clear": True})


def test_go_above_a_slide_needs_no_photo_or_array(homed_cell):
    c = homed_cell
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": 8, "x": 150.0, "y": 200.0})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    c.post("/api/reg/settings", json={"require_confirmed": True})
    assert c.post("/api/zhome/run").status_code == 200
    r = c.post("/api/run/slot-above", json={"slot": 8})
    assert r.status_code == 200, r.text
    assert c.get("/api/machine/position").json()["z"] >= 150.0 - 1e-6
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_changing_one_slot_never_moves_the_others(homed_cell):
    c = homed_cell
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    c.post("/api/routine3x3/slot-corner", json={"slot": 1, "x": 200.0, "y": 90.0})
    before = {x["slot"]: x["corner"] for x in c.server._grid_plan({"slots": list(range(1, 10))})["cells"]}
    c.post("/api/routine3x3/slot-corner", json={"slot": 5, "x": 120.0, "y": 150.0})
    after = {x["slot"]: x["corner"] for x in c.server._grid_plan({"slots": list(range(1, 10))})["cells"]}
    assert after[5] == [120.0, 150.0]
    assert all(after[k] == before[k] for k in range(1, 10) if k != 5 and before[k] is not None)
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})


def test_each_slide_has_its_own_correction_on_top_of_the_shared_one(homed_cell):
    c = homed_cell
    srv = c.server
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
    for k, (x, y) in {1: (295.0, 63.4), 3: (193.0, 64.2), 7: (295.0, 165.2)}.items():
        c.post("/api/routine3x3/slot-corner", json={"keep_others_calculated": True, "slot": k, "x": x, "y": y})
    c.post("/api/scrub/sketch", json={"substrate": {"w": 10, "h": 8}, "bridges": []})
    a3, a1 = srv._slot_scrub(3)["start"], srv._slot_scrub(1)["start"]
    c.post("/api/run/slide-nudge", json={"dx": 0.2, "dy": 0})
    j = c.post("/api/run/slot-nudge", json={"slot": 3, "dx": 0, "dy": -0.5}).json()
    assert [q["nudge"] for q in j["slots"] if q["slot"] == 3] == [[0.0, -0.5]]
    b3, b1 = srv._slot_scrub(3)["start"], srv._slot_scrub(1)["start"]
    assert (round(b3["x"] - a3["x"], 3), round(b3["y"] - a3["y"], 3)) == (0.2, -0.5)
    assert (round(b1["x"] - a1["x"], 3), round(b1["y"] - a1["y"], 3)) == (0.2, 0.0), "other slides: shared only"
    assert c.get("/api/run/toolpath?slot=3").json()["slot_nudge"] == [0.0, -0.5]
    assert c.post("/api/run/slot-nudge", json={"slot": 3, "dx": 9}).status_code == 400
    c.post("/api/run/slot-nudge", json={"slot": 3, "dx": 0, "dy": 0})
    assert c.get("/api/run/slot-nudge").json()["slots"][2]["nudge"] == [0.0, 0.0]
    c.post("/api/run/slide-nudge", json={"dx": 0, "dy": 0})
    c.post("/api/routine3x3/slot-corner", json={"clear_all": True})
