"""Array alignment through the API: corners on the photo -> translation and
turn -> corrected scrub pattern; confirmation gates running and G-code."""
import math

import numpy as np
import pytest

from tests.test_align_api import aligned  # noqa: F401  (fixture)
from tests.test_validate import api, saved  # noqa: F401  (fixtures)

W, H = 10.0, 8.0
NORMS = {1: (150.0, 120.0), 3: (250.0, 120.0), 7: (150.0, 220.0), 9: (250.0, 220.0)}


@pytest.fixture
def reg(aligned):
    a, srv = aligned, aligned.server
    m = srv._master()
    for key in ("slot_corners", "slot_clicks", "slot_auto", "slot_confirm", "cam_fit", "reg_limits", "reg_require",
                "corner_ref"):
        m.pop(key, None)
    m["corner_ref"] = "low-x low-y"            # these tests place arrays from their lowest-X, lowest-Y corner
    srv._save_master(m)
    a.post("/api/scrub/sketch", json={"substrate": {"w": W, "h": H},
                                      "bridges": [{"id": "B1", "cx": 3, "cy": 2, "l": 2, "w": 1}]})
    mock = srv.hub.printer._inner
    mock.homed, mock.z = "xyz", 40.0
    a.post("/api/guard/floor", json={"z": 39.0})
    a.post("/api/scrub/start-here", json={})
    for k, (x, y) in NORMS.items():
        assert a.post("/api/routine3x3/slot-corner", json={"slot": k, "x": x, "y": y}).status_code == 200
    a.post("/api/align/scan", json={"save": False})
    yield a
    m = srv._master()
    for key in ("slot_corners", "slot_clicks", "slot_auto", "slot_confirm", "reg_limits", "reg_require"):
        m.pop(key, None)
    srv._save_master(m)


def px(a, mm):
    return a.server._mm_to_view([mm], a.server.hub.align_scan)[0].tolist()


def set_array(a, k, d=(0.0, 0.0), theta=0.0):
    """Click the corners of slot k's array placed d mm off and turned theta."""
    ot = np.array(NORMS[k])
    oa = ot + d
    t = math.radians(theta)
    tr = oa + [W * math.cos(t) - H * math.sin(t), W * math.sin(t) + H * math.cos(t)]
    for which, p in (("bl", oa), ("tr", tr)):
        x, y = px(a, p)
        r = a.post("/api/reg/corner", json={"slot": k, "which": which, "x": x, "y": y})
        assert r.status_code == 200, r.text
    return r.json()["slot"]


def slot(a, k):
    return next(s for s in a.get("/api/reg").json()["slots"] if s["slot"] == k)


def test_theoretical_overlay_and_empty_slots(reg):
    s = slot(reg, 1)
    assert s["theoretical"]["origin"] == pytest.approx([150, 120])
    assert s["theoretical"]["outline"][2] == pytest.approx([160, 128])          # +X +Y corner
    assert s["status"] == "empty" and s["theoretical"]["origin_px"] is not None


def test_corners_give_translation_turn_and_a_corrected_pattern(reg):
    s = set_array(reg, 9, (0.4, -0.25), 1.5)
    m = s["measure"]
    assert m["dx"] == pytest.approx(0.4, abs=0.02) and m["dy"] == pytest.approx(-0.25, abs=0.02)
    assert m["theta_deg"] == pytest.approx(1.5, abs=0.1) and s["status"] == "to confirm" and s["source"] == "manual"
    assert s["preview"]["original"] and len(s["preview"]["original"]) == len(s["preview"]["corrected"])
    srv = reg.server
    with pytest.raises(Exception):                         # not confirmed: refused
        srv._slot_scrub(9)
    r = reg.post("/api/reg/confirm", json={"slot": 9})
    assert r.status_code == 200 and 9 in r.json()["confirmed_now"]
    st = srv._slot_scrub(9)
    exp = srv.regmod.corrected_settings(srv._scrub_settings(), NORMS[9], m["origin_actual"], m["theta_deg"],
                                        srv.hub.machine.axes)
    assert (st["start"]["x"], st["start"]["y"]) == pytest.approx((exp["start"]["x"], exp["start"]["y"]))
    assert st["rotation_deg"] == pytest.approx(m["theta_deg"])
    # moving a corner withdraws the confirmation
    set_array(reg, 9, (0.5, -0.25), 1.5)
    assert slot(reg, 9)["status"] == "to confirm"
    with pytest.raises(Exception):
        srv._slot_scrub(9)


def test_outside_the_limits_needs_push_anyway(reg):
    s = set_array(reg, 3, (6.0, 0.0), 0.0)                 # 6 mm off: limit 5 mm
    assert s["status"] == "flagged" and any("shifted" in p for p in s["problems"])
    r = reg.post("/api/reg/confirm", json={"slot": 3})
    assert r.status_code == 409
    r = reg.post("/api/reg/confirm", json={"all": True})
    assert 3 in r.json()["skipped"]
    r = reg.post("/api/reg/confirm", json={"slot": 3, "force": True})
    assert r.status_code == 200 and slot(reg, 3)["status"] == "pushed"
    assert reg.server._slot_scrub(3)["start"]["x"] == pytest.approx(256.0, abs=0.05)
    # the limits are the operator's: widen them and it is within
    reg.post("/api/reg/settings", json={"limits": {"shift_mm": 7}})
    assert slot(reg, 3)["ok"]


def test_each_array_independent_and_gcode_only_for_confirmed(reg):
    set_array(reg, 1, (0.3, 0.0), -1.0)
    set_array(reg, 7, (-0.2, 0.4), 2.0)
    reg.post("/api/reg/confirm", json={"slot": 1})
    s1, s7 = reg.server._slot_scrub(1), None
    assert s1["rotation_deg"] == pytest.approx(-1.0, abs=0.1)
    g = reg.get("/api/reg/gcode", params={"slots": "1", "z": 41})
    assert g.status_code == 200 and "slot 1" in g.text and "G1 Z41.000" in g.text
    assert reg.get("/api/reg/gcode", params={"slots": "1,7"}).status_code == 409     # 7 not confirmed
    reg.post("/api/reg/confirm", json={"slot": 7})
    g = reg.get("/api/reg/gcode")                                                     # every confirmed slot
    assert "slot 1" in g.text and "slot 7" in g.text
    s7 = reg.server._slot_scrub(7)
    assert s7["rotation_deg"] == pytest.approx(2.0, abs=0.1) and s7["start"] != s1["start"]


def test_reset_new_photo_and_require_switch(reg):
    set_array(reg, 9, (0.2, 0.2), 0.5)
    reg.post("/api/reg/reset", json={"slot": 9})
    assert slot(reg, 9)["status"] in ("empty", "to confirm", "flagged")     # back to the detected corners (if any)
    set_array(reg, 9, (0.2, 0.2), 0.5)
    reg.post("/api/reg/confirm", json={"slot": 9})
    reg.post("/api/align/scan", json={"save": False})                       # a new photo: start afresh
    assert slot(reg, 9)["status"] != "confirmed"
    with pytest.raises(Exception):
        reg.server._slot_scrub(9)
    reg.post("/api/reg/settings", json={"require": False})                  # theoretical placement
    st = reg.server._slot_scrub(9)
    assert st["rotation_deg"] == 0 and st["start"]["x"] == pytest.approx(250.0)


def test_detection_never_gives_one_array_to_two_slots(reg):
    j = reg.post("/api/reg/detect", json={}).json()
    centres = []
    for s in j["slots"]:
        if s.get("actual_outline"):
            c = np.mean(s["actual_outline"], axis=0)
            assert all(np.linalg.norm(c - u) > 2 for u in centres)
            centres.append(c)


def test_photo_is_for_display_only(reg):
    p = reg.get("/api/reg/photo").json()
    assert 0 < p["scale"] <= 1 and p["full"][0] >= 100
    # corners are always sent and stored in full-resolution px, whatever the display scale
    s = set_array(reg, 1, (0.0, 0.0), 0.0)
    assert s["measure"]["dx"] == pytest.approx(0, abs=0.02)


def test_sliders_set_the_array_in_mm_and_undo_steps_back(reg):
    r = reg.post("/api/reg/adjust", json={"slot": 5, "dx": 0.5, "dy": -0.3, "theta": 1.2})
    assert r.status_code == 200, r.text
    m = r.json()["slot"]["measure"]
    assert m["dx"] == pytest.approx(0.5, abs=1e-3) and m["dy"] == pytest.approx(-0.3, abs=1e-3)
    assert m["theta_deg"] == pytest.approx(1.2, abs=1e-3)
    s = slot(reg, 5)
    assert s["source"] == "manual" and s["frame"]["corrected"] and s["paths_mm"]["corrected"]
    reg.post("/api/reg/adjust", json={"slot": 5, "dx": 1.0, "dy": 0, "theta": 0, "undo_point": True})
    reg.post("/api/reg/adjust", json={"slot": 5, "dx": 1.5, "dy": 0, "theta": 0, "undo_point": False})  # same drag
    assert slot(reg, 5)["measure"]["dx"] == pytest.approx(1.5, abs=1e-3)
    j = reg.post("/api/reg/undo").json()
    assert j["undone"] == "adjust slot 5"
    assert slot(reg, 5)["measure"]["dx"] == pytest.approx(0.5, abs=1e-3)     # back before the whole drag
    reg.post("/api/reg/confirm", json={"slot": 5})
    assert slot(reg, 5)["confirmed"]
    reg.post("/api/reg/undo")
    assert not slot(reg, 5)["confirmed"]
    reg.post("/api/reg/undo")
    assert slot(reg, 5)["status"] == "empty"


def test_bridges_edit_and_undo(reg):
    before = slot(reg, 1)["bridges"]
    reg.post("/api/reg/bridges", json={"bridges": before + [{"id": "B2", "cx": 6, "cy": 4, "l": 0.5, "w": 0.5}]})
    assert len(slot(reg, 1)["bridges"]) == len(before) + 1
    assert reg.post("/api/reg/undo").json()["undone"] == "edit bridges"
    assert slot(reg, 1)["bridges"] == before


def test_photo_crop_around_a_slot(reg):
    j = reg.get("/api/reg/crop?slot=9").json()
    x0, y0, x1, y1 = j["bounds"]
    assert x0 < NORMS[9][0] < x1 and y0 < NORMS[9][1] < y1 and j["image"].startswith("data:image/jpeg")


def test_run_tab_setup_pairing_array_and_scrub_batch(reg):
    s = reg.get("/api/run/setup").json()
    assert s["camera"]["ok"] and s["slots"]["set"] == 9 and s["array"]["w"] == W
    # pairing a mark on the photo adds a camera point and drops any older fit
    m = reg.server._master(); m["cam_fit"] = {"A": [[1, 0, 0], [0, 1, 0]]}; reg.server._save_master(m)
    n0 = s["camera"]["points"]
    r = reg.post("/api/run/camera/pair", json={"x": 500, "y": 400})
    assert r.status_code == 200, r.text
    assert r.json()["camera"]["points"] == n0 + 1
    assert "cam_fit" not in reg.server._master()
    reg.post("/api/run/camera/delete", json={"index": n0})
    j = reg.post("/api/run/array", json={"w": 12.5, "h": 9}).json()
    assert j["array"]["w"] == 12.5 and j["array"]["h"] == 9
    reg.post("/api/reg/undo")
    assert reg.get("/api/run/setup").json()["array"]["w"] == W
    # scrub-only batch refuses unconfirmed slots, runs confirmed ones
    r = reg.post("/api/run/scrub", json={"slots": [9]})
    assert r.status_code == 409 and "Slot 9" in r.json()["error"]
    set_array(reg, 9, (0.2, 0.1), 0.5)
    reg.post("/api/reg/confirm", json={"slot": 9})
    r = reg.post("/api/run/scrub", json={"slots": [9]})
    assert r.status_code == 200, r.text
    import time
    for _ in range(100):
        st = reg.get("/api/run/status").json()
        if not st["batch"]["running"]:
            break
        time.sleep(0.1)
    assert st["batch"]["done"] and st["batch"]["done"][0]["slot"] == 9


def test_photo_under_the_diagram_without_camera_points_uses_the_slot_grid(reg):
    srv = reg.server
    reg.post("/api/align/slots", json={"rows": 3, "cols": 3, "points": [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]})
    reg.post("/api/align/camera/delete", json={"all": True})
    m = srv._master(); m.pop("cam_fit", None); srv._save_master(m)
    j = reg.get("/api/reg/crop?slot=5").json()
    assert j["approx"] is True and j["image"].startswith("data:image/jpeg")
    reg.post("/api/align/slots", json={"clear": True})


def test_a_slot_with_its_own_sketch_uses_it(reg):
    srv = reg.server
    sk = {"substrate": {"w": 6.0, "h": 5.0}, "bridges": [{"id": "B1", "cx": 3, "cy": 2.5, "l": 0.4, "w": 0.4}]}
    r = reg.post("/api/align/pattern", json={"targets": ["S5"], "sketch": sk})
    assert r.status_code == 200, r.text
    s5, s1 = slot(reg, 5), slot(reg, 1)
    assert s5["pattern"]["own"] and s1["pattern"]["own"] is False
    assert s5["pattern"]["w"] == W and s5["pattern"]["h"] == H                # the size is always the Scrub tab's
    b = s5["bridges"][0]
    assert b["cx"] == pytest.approx(3 * W / 6.0) and b["l"] == pytest.approx(0.4 * W / 6.0, abs=1e-3)   # scaled to it
    reg.post("/api/reg/bridges", json={"slot": 5, "bridges": []})
    assert slot(reg, 5)["bridges"] == [] and slot(reg, 1)["bridges"]          # shared ones untouched
    reg.post("/api/reg/undo")
    assert len(slot(reg, 5)["bridges"]) == 1
    reg.post("/api/reg/shared", json={"slot": 5})
    assert slot(reg, 5)["pattern"]["own"] is False


def test_pair_a_clicked_corner_with_a_saved_slot_corner(reg):
    srv = reg.server
    n0 = reg.get("/api/run/setup").json()["camera"]["points"]
    x, y = px(reg, NORMS[9])
    r = reg.post("/api/run/camera/pair", json={"x": x, "y": y, "slot": 9})
    assert r.status_code == 200, r.text
    c = r.json()["camera"]
    assert c["points"] == n0 + 1 and c["list"][-1]["mm"] == pytest.approx(list(NORMS[9]))
    assert c["list"][-1]["view_px"] == pytest.approx([x, y], abs=0.5)
    assert reg.post("/api/run/camera/pair", json={"x": x, "y": y, "slot": 42}).status_code == 400


def test_a_paired_slot_corner_is_exactly_that_slots_origin_on_the_photo(reg):
    srv = reg.server
    x, y = px(reg, NORMS[9])
    x, y = x + 4.0, y - 3.0                    # clicked a little off what the other points predict
    assert reg.post("/api/run/camera/pair", json={"x": x, "y": y, "slot": 9}).status_code == 200
    mm = srv._view_to_mm([[x, y]], srv.hub.align_scan)[0]
    assert mm == pytest.approx(list(NORMS[9]), abs=1e-3)               # exactly the saved corner
    back = srv._mm_to_view([NORMS[9]], srv.hub.align_scan)[0]
    assert back == pytest.approx([x, y], abs=0.3)
    s = reg.get("/api/run/setup").json()["camera"]
    assert s["photo_right"] in ("+X", "-X", "+Y", "-Y")


def test_tip_on_the_photo_and_move_above_a_clicked_point(reg):
    srv = reg.server
    x, y = px(reg, NORMS[7])
    r = reg.post("/api/run/goto", json={"x": x, "y": y})
    assert r.status_code == 200, r.text
    p = srv.hub.printer.position()
    assert [p.x, p.y] == pytest.approx(list(NORMS[7]), abs=0.05) and p.z >= 39.0
    t = reg.get("/api/run/tip").json()
    assert t["px"] == pytest.approx([x, y], abs=1.0)



def test_slot_points_on_the_highest_x_highest_y_corner(reg):
    """Points saved on the copper corner that is bottom-left in a 180-degree camera
    photo: the array runs toward -X and -Y from them."""
    assert reg.post("/api/routine3x3/corner-ref", json={"corner": "high-x high-y"}).status_code == 200
    s = slot(reg, 9)
    o = np.array(NORMS[9])
    out = np.array(s["theoretical"]["outline"])
    assert np.allclose(out[0], o) and np.allclose(out[2], o - [W, H])            # toward -X and -Y
    # an array 0.4 mm off and turned 1.5 deg, found from this corner
    t = math.radians(1.5)
    oa = o + [0.4, -0.3]
    far = oa - [W * math.cos(t) - H * math.sin(t), W * math.sin(t) + H * math.cos(t)]
    for which, p in (("bl", oa), ("tr", far)):
        x, y = px(reg, p)
        assert reg.post("/api/reg/corner", json={"slot": 9, "which": which, "x": x, "y": y}).status_code == 200
    m = slot(reg, 9)["measure"]
    assert m["dx"] == pytest.approx(0.4, abs=0.02) and m["dy"] == pytest.approx(-0.3, abs=0.02)
    assert m["theta_deg"] == pytest.approx(1.5, abs=0.05) and m["size"] == pytest.approx(1.0, abs=0.01)
    assert reg.get("/api/run/setup").json()["ref"] == "high-x high-y"


def test_bridges_move_onto_the_copper_found(reg, monkeypatch):
    """The glass is the area to wipe; the bridges follow the middle of the copper
    the camera found on it (here 0.5 mm along the pattern's x, 0.3 along its y)."""
    monkeypatch.setenv("PAPA_BRIDGES_FOLLOW_COPPER", "1")
    srv = reg.server
    sc = srv.hub.align_scan
    ot = np.array(NORMS[9])
    S0 = np.array([ot[0], ot[1] + H])                     # pattern (0, 0): lowest X, highest Y of the glass
    c = S0 + [W / 2 + 0.5, -(H / 2 + 0.3)]                # the bridge sits in the middle: copper centre a bit off
    cu = np.array([c + [-2, -1.5], c + [2, -1.5], c + [2, 1.5], c + [-2, 1.5]])
    rec = {"scan": sc.get("scan_id"), "time": sc.get("time"), "bl": px(reg, ot),
           "tr": px(reg, ot + [W, H]), "corners4": [px(reg, p) for p in cu], "confidence": 1.0}
    srv._reg_save("slot_auto", 9, rec)
    s = slot(reg, 9)
    assert s["bridge_shift_mm"] == pytest.approx([0.5, 0.3], abs=0.02)
    assert s["bridges"][0]["cx"] == pytest.approx(W / 2 + 0.5, abs=0.02)
    assert s["bridges"][0]["cy"] == pytest.approx(H / 2 + 0.3, abs=0.02)
    assert s["bridges_original"][0]["cx"] == W / 2


def test_bridges_sit_in_the_middle_of_the_array_and_keep_a_nudge(reg):
    """However the bridges were drawn, the group sits centred on the array; a move
    with the arrows is kept as a nudge from the middle, and Centre clears it."""
    srv = reg.server
    srv._patch_calibration({"scrub": {"bridges": [{"id": 1, "cx": 1.0, "cy": 1.0, "l": 1, "w": 1},
                                                  {"id": 2, "cx": 1.0, "cy": 3.0, "l": 1, "w": 1}]}})
    br = srv._slot_settings(9)["bridges"]
    assert srv._bridges_mid(br) == pytest.approx((W / 2, H / 2))
    moved = [{**b, "cx": b["cx"] + 0.5} for b in br]
    assert reg.post("/api/reg/bridges", json={"slot": 9, "bridges": moved}).status_code == 200
    assert srv._bridges_mid(srv._slot_settings(9)["bridges"]) == pytest.approx((W / 2 + 0.5, H / 2))
    assert reg.post("/api/reg/bridges", json={"slot": 9, "bridges": moved, "centre": True}).status_code == 200
    assert srv._bridges_mid(srv._slot_settings(9)["bridges"]) == pytest.approx((W / 2, H / 2))
    assert reg.post("/api/reg/undo").status_code == 200
    assert srv._bridges_mid(srv._slot_settings(9)["bridges"]) == pytest.approx((W / 2 + 0.5, H / 2))


def test_go_above_a_slots_saved_point_lifts_first(reg):
    srv = reg.server
    pr = srv.hub.printer
    pr.move(z=45.0)
    r = reg.post("/api/run/goto-slot", json={"slot": 7})
    assert r.status_code == 200, r.text
    p = pr.position()
    assert [p.x, p.y] == pytest.approx(list(NORMS[7]), abs=0.01) and p.z >= 45.0


def test_camera_points_at_any_height_are_brought_to_glass_level(reg):
    """Marks on mount tops, the plate, the glass... paired at their own heights:
    the camera height is worked out from them and the glass is placed exactly."""
    srv = reg.server
    gz = srv._glass_z()
    if gz is None:
        reg.post("/api/zhome/heights", json={"slide_mm": -10.0})
        gz = srv._glass_z()
    assert gz is not None
    sc = srv.hub.align_scan
    vw = srv._view_image(sc)
    c = srv._view_to_mm([[vw.shape[1] / 2, vw.shape[0] / 2]], sc)[0]          # under the camera
    H = 400.0
    marks = [((150, 120), 4.0), ((250, 120), 12.0), ((150, 220), 4.0), ((250, 220), 0.0), ((200, 170), 9.0), ((170, 200), 12.0)]
    shots = []
    for p, h in marks:
        p = np.array(p, float)
        seen = c + (p - c) * H / (H - h)                                        # where the camera sees it
        shots.append((p, h, px(reg, seen)))
    check = [px(reg, q) for q in ((180, 140), (230, 205))]                      # glass-level points
    reg.post("/api/align/camera/delete", json={"all": True})
    for p, h, (x, y) in shots:
        srv.hub.printer.move(x=float(p[0]), y=float(p[1]), z=gz + h)
        r = reg.post("/api/run/camera/pair", json={"x": x, "y": y})
        assert r.status_code == 200, r.text
    cam = reg.get("/api/run/setup").json()["camera"]
    assert cam["camera_height_mm"] == pytest.approx(H, rel=0.05)
    got = srv._view_to_mm(check, srv.hub.align_scan)
    assert got == pytest.approx(np.array([(180, 140), (230, 205)], float), abs=0.1)


def test_marks_on_mount_tops_with_one_mount_height(reg):
    """Fixed dots on the mount tops (one height for all) plus one mark at glass level."""
    srv = reg.server
    if srv._glass_z() is None:
        reg.post("/api/zhome/heights", json={"slide_mm": -10.0})
    sc = srv.hub.align_scan
    vw = srv._view_image(sc)
    c = srv._view_to_mm([[vw.shape[1] / 2, vw.shape[0] / 2]], sc)[0]
    H, M = 350.0, 7.5
    marks = [((150, 120), "mount"), ((250, 120), "mount"), ((150, 220), "mount"), ((250, 220), "mount"), ((205, 175), "glass")]
    shots = []
    for p, lv in marks:
        p = np.array(p, float)
        h = M if lv == "mount" else 0.0
        shots.append((p, lv, px(reg, c + (p - c) * H / (H - h))))
    check = [px(reg, q) for q in ((180, 140), (230, 205))]
    reg.post("/api/align/camera/delete", json={"all": True})
    assert reg.post("/api/run/camera/heights", json={"mount_mm": M}).status_code == 200
    gz = srv._glass_z()
    for p, lv, (x, y) in shots:
        srv.hub.printer.move(x=float(p[0]), y=float(p[1]), z=gz + 20.0)        # the tip Z does not matter here
        assert reg.post("/api/run/camera/pair", json={"x": x, "y": y, "level": lv}).status_code == 200
    cam = reg.get("/api/run/setup").json()["camera"]
    assert cam["heights"]["mount_mm"] == M and cam["camera_height_mm"] == pytest.approx(H, rel=0.15)
    assert [p["level"] for p in cam["list"]] == ["mount"] * 4 + ["glass"]
    got = srv._view_to_mm(check, srv.hub.align_scan)
    assert got == pytest.approx(np.array([(180, 140), (230, 205)], float), abs=0.1)
    # a typed camera height is used as given
    reg.post("/api/run/camera/heights", json={"camera_mm": 500})
    assert reg.get("/api/run/setup").json()["camera"]["camera_height_mm"] == 500


def test_calibrate_tab_swabs_bin_xy_only(reg):
    srv = reg.server
    pr = srv.hub.printer
    reg.post("/api/zhome/heights", json={"pickup_mm": 5.0, "bin_mm": 20.0})
    pr.move(x=40.0, y=60.0, z=pr.position().z)
    j = reg.post("/api/cal/swab", json={"n": 1, "here": True}).json()
    assert j["swabs"][0]["xy"] == [40.0, 60.0] and j["swabs"][0]["own"]
    a = srv._auto_settings()
    assert a["pickup"]["x"] == 40.0 and a["pickup"]["z"] == srv.zhomemod.absolute(srv._zhome_settings(), "pickup_mm")
    j = reg.post("/api/cal/swab", json={"n": 7, "x": 52.5, "y": 61.25}).json()
    assert j["swabs"][6]["xy"] == [52.5, 61.25]
    from papa.ops import autonomous as automod
    assert automod.swab_xy(srv._auto_settings(), 6) == (52.5, 61.25)          # what the routine grips
    j = reg.post("/api/cal/bin", json={"x": 300, "y": 40}).json()
    assert j["bin"]["xy"] == [300.0, 40.0] and j["bin"]["z"] == srv.zhomemod.absolute(srv._zhome_settings(), "bin_mm")
    z0 = pr.position().z
    assert reg.post("/api/cal/goto", json={"kind": "swab", "n": 7}).status_code == 200
    p = pr.position()
    assert (p.x, p.y) == pytest.approx((52.5, 61.25)) and p.z >= z0
    assert reg.post("/api/cal/goto", json={"kind": "bin"}).status_code == 200
    assert reg.post("/api/cal/swab", json={"n": 25, "x": 1, "y": 1}).status_code == 400


def test_teach_directions_and_check_against_the_tip(reg):
    """Three clicks on the head (start, after +X 20, after +Y 20) give which way
    +X and +Y run in the photo; Check compares a clicked mark with the tip."""
    srv = reg.server
    pr = srv.hub.printer
    pr.move(x=200.0, y=170.0)
    r = reg.post("/api/cal/dirs/step", json={"dx": 20, "dy": 0, "z_unknown_ok": True})
    assert r.status_code == 200, r.text
    assert [pr.position().x, pr.position().y] == pytest.approx([220.0, 170.0])
    assert reg.post("/api/cal/dirs/step", json={"dx": 100}).status_code == 400
    p0 = px(reg, (200.0, 170.0))
    p1 = px(reg, (220.0, 170.0))
    p2 = px(reg, (220.0, 190.0))
    r = reg.post("/api/cal/dirs", json={"p0": p0, "px": p1, "py": p2, "mm": 20})
    assert r.status_code == 200, r.text
    d = r.json()["camera"]["dirs"]
    f = r.json()["camera"]["dirs_fit"]
    for k in ("x", "y"):
        assert np.dot(d[k], f[k]) / (np.linalg.norm(d[k]) * np.linalg.norm(f[k])) > 0.99
    bad = reg.post("/api/cal/dirs", json={"p0": p0, "px": p1, "py": [p1[0] + (p1[0] - p0[0]), p1[1] + (p1[1] - p0[1])]})
    assert bad.status_code == 400
    pr.move(x=150.0, y=120.0)
    j = reg.post("/api/cal/check", json=dict(zip("xy", px(reg, (150.3, 120.0))))).json()
    assert j["err_mm"] == pytest.approx(0.3, abs=0.05) and j["dx"] == pytest.approx(0.3, abs=0.05)
    assert reg.post("/api/cal/dirs", json={"clear": True}).json()["camera"]["dirs"] is None


def test_a_swab_keeps_its_own_grip_height(reg):
    r = reg.post("/api/cal/swab", json={"n": 3, "x": 25, "y": 120, "z": 104})
    assert r.status_code == 200, r.text
    w = r.json()["swabs"][2]
    assert w["xy"] == [25, 120] and w["z"] == 104
    w = reg.post("/api/cal/swab", json={"n": 3, "x": 26, "y": 120}).json()["swabs"][2]
    assert w["z"] == 104                                   # XY-only edits keep the height
    from papa.ops import autonomous as automod
    assert automod.swab_z(reg.server._auto_settings(), 2) == 104
    j = reg.post("/api/cal/swab", json={"n": 1, "x": 21, "y": 120, "z": 104}).json()
    assert reg.server._auto_settings()["pickup"]["z"] == 104


def test_guided_camera_from_slot_corner_closeups(reg):
    """Close-ups of every slot corner, then pairing the marked corners with the
    saved slot points replaces the camera points."""
    r = reg.get("/api/cal/corners")
    assert r.status_code == 200, r.text
    cs = r.json()["slots"]
    assert len(cs) >= 4 and all(c["image"].startswith("data:image") for c in cs)
    c = cs[0]
    assert c["bounds"][0] < c["point"][0] < c["bounds"][2] and c["bounds"][1] < c["point"][1] < c["bounds"][3]
    marks = [{"slot": q["slot"], "mm": q["point"]} for q in cs[:4]]
    j = reg.post("/api/cal/pair-slots", json={"marks": marks})
    assert j.status_code == 200, j.text
    cam = j.json()["camera"]
    assert cam["points"] == 4 and cam["worst_mm"] is not None and cam["worst_mm"] < 0.5
    assert reg.post("/api/cal/pair-slots", json={"marks": marks[:1]}).status_code == 400


def test_teach_slots_with_the_camera(reg):
    """Click the mark on a close-up, go there (lift, XY, lower last), save: the slot
    point is the tip, and after two slots the camera points are those pairs."""
    srv = reg.server
    pr = srv.hub.printer
    pr.move(z=60.0)
    cs = {c["slot"]: c for c in reg.get("/api/cal/corners?wide=1").json()["slots"]}
    ks = sorted(cs)[:2]
    for k in ks:
        tgt = [cs[k]["point"][0] + 0.4, cs[k]["point"][1] - 0.3]
        r = reg.post("/api/cal/teach/go", json={"slot": k, "mm": tgt})
        assert r.status_code == 200, r.text
        p = pr.position()
        assert [p.x, p.y] == pytest.approx(tgt, abs=0.01)
        pr.move(x=tgt[0] - 0.2, y=tgt[1])                    # jogged onto the real mark
        j = reg.post("/api/cal/teach/save", json={"slot": k})
        assert j.status_code == 200, j.text
        assert j.json()["teach"]["pairs"][str(k)]["est_err_mm"] == pytest.approx(0.2, abs=0.01)
    cam = j.json()["camera"]
    assert cam["points"] == 2
    pts = [q["xy"] for q in j.json()["slots"]["points"] if q["slot"] in ks]
    assert len(pts) == 2
    taught = {k: srv._grid_plan()["cells"][k - 1]["corner"] for k in ks}
    other = next(k for k in range(1, 10) if k not in ks)
    reg.post("/api/routine3x3/slot-corner", json={"slot": ks[0], "x": 100.0, "y": 100.0})   # overwritten by hand
    r = reg.post("/api/cal/teach/restore-slots")
    assert r.status_code == 200 and r.json()["restored"] == ks
    cells = {c["slot"]: c for c in srv._grid_plan()["cells"]}
    for k in ks:
        assert cells[k]["corner"] == pytest.approx(taught[k], abs=0.001)
    assert not cells[other]["own"], "untaught slots follow the fit again"
    assert reg.post("/api/cal/teach/reset").status_code == 200
    assert reg.get("/api/cal/teach").json()["teach"]["pairs"] == {}
