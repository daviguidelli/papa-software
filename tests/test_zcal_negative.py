import pytest
from papa.ops import zcal
class P:
    def __init__(s): s.z=60.0
    def position(s):
        class X: pass
        x=X(); x.z=s.z; return x
    def move(s, z=None, **k):
        if z is not None: s.z=z
    def move_relative(s, dz=0, **k): s.z+=dz
class LC:
    def __init__(s,p,seq): s.p=p; s.seq=seq
    def tare(s): pass
    def newtons(s, samples=5):
        d=55.0-s.p.z
        if d<=0: return 0.0
        return 0.5 if d<0.6 else -0.4      # touches, then the reading flips negative
def test_negative_mid_press_lifts():
    p=P()
    with pytest.raises(zcal.OverForce, match="dropped"):
        zcal.calibrate_z(p, LC(p,None), cell_x=0, cell_y=0, z_safe=60, step_mm=0.5, target_force_n=1.1,
                         abort_force_n=3.0, max_travel_mm=8, approach_speed_mm_s=5)
    assert p.z==60


class Stiff(LC):
    def newtons(s, samples=5):
        return max(0.0, 55.0 - s.p.z) * 5.0     # 0.5 mm into the swab = 2.5 N


def test_check_comes_down_in_small_steps_near_the_known_contact():
    kw = dict(cell_x=0, cell_y=0, z_safe=59.75, step_mm=0.5, target_force_n=1.1, abort_force_n=3.0,
              max_travel_mm=8, approach_speed_mm_s=5)
    p = P()
    r = zcal.calibrate_z(p, Stiff(p, None), fine_below_z=56.5, **kw)
    assert r.force_n < 1.7, "no big step onto the swab"


class OneGlitch(Stiff):
    def __init__(s, p, seq):
        super().__init__(p, seq); s.done = False
    def newtons(s, samples=5):
        f = super().newtons()
        if f > 0.8 and not s.done:
            s.done = True
            return -f                    # one flipped reading mid-press
        return f


def test_one_flipped_reading_mid_press_is_read_again_not_believed():
    kw = dict(cell_x=0, cell_y=0, z_safe=59.75, step_mm=0.5, target_force_n=1.1, abort_force_n=3.0,
              max_travel_mm=8, approach_speed_mm_s=5)
    p = P()
    r = zcal.calibrate_z(p, OneGlitch(p, None), fine_below_z=56.5, **kw)
    assert 1.1 <= r.force_n < 1.7


def test_check_retries_once_when_the_reading_drops():
    from papa.ops import zhome
    calls = []
    real = zhome.probe
    def fake(*a, **k):
        calls.append(k.get("tare"))
        if len(calls) == 1:
            raise zcal.ReadingDropped("dropped")
        return zcal.ZCalResult(contact_z=50.1, force_n=1.15, steps=9)
    zhome.probe = fake
    try:
        p = P()
        out = zhome.check(p, None, {"z_safe_set": False}, {}, {}, {"ref_z": 50.0, "probe_start_mm": 4}, 150.0,
                          tare=False)
    finally:
        zhome.probe = real
    assert calls == [False, True] and out["retried"] and out["drift_mm"] == 0.1
