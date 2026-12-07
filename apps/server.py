"""One FastAPI app, three tabs: Operation, Calibration, Jog and test.

They share this backend, so no logic is duplicated, and only one of them can
own the hardware at a time: while a job runs, the calibration and jog
endpoints refuse, which is what stops someone jogging the gantry mid-scribe.
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from papa import config as cfgmod
from papa.hw.moonraker import MoonrakerError
from papa.hw import make_camera, make_gripper, make_loadcell, make_printer
from papa.ops.geometry import square, to_machine
from papa.ops import autonomous as automod
from papa.ops import scrub as scrubmod
from papa.ops import routine as routinemod
from papa.ops import zhome as zhomemod
from papa.ops import zcal as zcalmod
from papa.ops import alignment as alignmod
from papa.ops import reference as refmod
from papa.ops import registration as regmod
from papa.vision import correction as corrmod
from papa.vision.electrodes import ElectrodeParams
from papa.ops.guard import Guard, GuardedPrinter, ZFloorError
from papa.ops.jobs import STATE_DIR, Job
from papa.ops.machine import Orchestrator, Status
from papa.ops.swabs import Rack
from papa.ops.zcal import GripFailed, OverForce, calibrate_z
from papa.hw.camera import CameraStuck, LockedCamera
from papa.hw.loadcell import LoadCellSampler
from papa.hw.gripper import MAX_US, MIN_US, GripperNotCalibrated
from papa.ops.hold import HoldJog
from papa.vision.live import encode_jpeg
from papa.vision.substrates import REFERENCE_WIDTH, SubstrateParams, annotate, detect as detect_substrates
from papa.toolpath import blocks as blockmod
from papa.toolpath import dxf_loader, fit, spacing as spacingmod

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="PAPA")


class Device:
    """One lazily constructed device.

    Lazy on purpose: a laptop has no HX711, and building every driver at
    startup would mean a missing load cell stops you jogging the gantry. Each
    device is built on first use and a failure is remembered, so the endpoints
    that need it return 503 with the reason while everything else keeps working.
    A failure is retried at most every RETRY_S, so a device that was busy or
    unplugged comes back once it is free, without restarting the server.
    """

    RETRY_S = 5.0
    HINTS = {
        "camera": " The camera is probably in use by another program on the Pi (a camera script, "
                  "rpicam-hello/rpicam-still, or a second copy of this server). Close it; the page "
                  "retries by itself. If it stays, check the ribbon cable and run rpicam-hello --list-cameras.",
    }

    def __init__(self, name: str, factory: Callable[[], Any]) -> None:
        self.name = name
        self._factory = factory
        self._obj: Any = None
        self.error: str | None = None
        self._failed_at = 0.0

    @property
    def built(self) -> bool:
        return self._obj is not None

    def get(self) -> Any:
        if self._obj is None and (self.error is None or time.monotonic() - self._failed_at >= self.RETRY_S):
            try:
                self._obj = self._factory()
                self.error = None
            except Exception as exc:                     # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                self._failed_at = time.monotonic()
        if self.error is not None and self._obj is None:
            raise HTTPException(503, f"{self.name} is unavailable ({self.error}).{self.HINTS.get(self.name, '')}")
        return self._obj

    def describe(self) -> dict:
        stuck = getattr(self._obj, "stuck", None) if self._obj is not None else None
        return {
            "real": cfgmod.is_real(self.name),
            "built": self.built,
            "error": self.error or stuck,
            "stuck": bool(stuck),
        }


class Hub:
    """Owns the hardware handles and the one running job."""

    def __init__(self) -> None:
        self.machine = cfgmod.load_machine()
        self.cal = cfgmod.load_calibration()
        self.guard = Guard()
        self.last_probe: dict[str, float] | None = None
        self.devices = {
            "printer": Device(
                "printer", lambda: GuardedPrinter(make_printer(self.machine), self.guard)
            ),
            "loadcell": Device(
                "loadcell",
                lambda: make_loadcell(self.machine, self.cal, self.printer),
            ),
            "gripper": Device("gripper", lambda: make_gripper(self.machine, self.cal)),
            "camera": Device("camera", lambda: LockedCamera(make_camera(self.machine))),
        }
        self.orch: Orchestrator | None = None
        self.thread: threading.Thread | None = None
        self.status = Status()
        self.strokes: list[Any] = []
        self.dxf_name = ""
        self.lock = threading.Lock()
        self._sampler: LoadCellSampler | None = None
        self.hold = HoldJog(lambda: self.printer, self.machine, lambda: self.guard)
        self.servo_window = [1300, 1700]
        self.auto = automod.AutoRunner(lambda: self.printer, lambda: self.gripper, self.machine)
        self.scrub = scrubmod.ScrubRunner(lambda: self.printer, self.machine)
        self.routine = routinemod.RoutineRunner(self.auto, self.scrub, self.machine)
        self.routine2 = routinemod.Routine2Runner(self.auto, self.scrub, self.machine)
        self.align_scan: dict[str, Any] | None = None   # last alignment scan, see /api/align

    @property
    def printer(self) -> Any:
        return self.devices["printer"].get()

    @property
    def loadcell(self) -> Any:
        return self.devices["loadcell"].get()

    @property
    def gripper(self) -> Any:
        return self.devices["gripper"].get()

    @property
    def camera(self) -> Any:
        return self.devices["camera"].get()

    @property
    def sampler(self) -> LoadCellSampler:
        if self._sampler is None or self._sampler.cell is not self.loadcell:
            self._sampler = LoadCellSampler(self.loadcell)
        return self._sampler

    def stop_sampler(self) -> None:
        if self._sampler is not None:
            self._sampler.stop()

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def require_idle(self) -> None:
        if self.busy:
            raise HTTPException(409, "a job is running; the hardware is busy")
        if self.hold.active:
            raise HTTPException(409, "release the held jog button first")

    def reload_calibration(self) -> None:
        self.cal = cfgmod.load_calibration()

    IDLE_TIMEOUT_S = 14400

    def _keepalive(self) -> None:
        """Klipper turns the motors off after its idle timeout, which also makes it
        forget Z. Raise the timeout and note the Z while it is known."""
        while True:
            try:
                p = self.printer.position()
                if "z" in p.homed:
                    self.guard.remember_z(p.z)
                    self.printer.script(f"SET_IDLE_TIMEOUT TIMEOUT={self.IDLE_TIMEOUT_S}", wait=False)
            except Exception:                              # noqa: BLE001
                pass
            time.sleep(45)


hub = Hub()


@app.on_event("startup")
def _start_keepalive() -> None:
    threading.Thread(target=hub._keepalive, daemon=True, name="keepalive").start()
    threading.Thread(target=_restore_scan, daemon=True, name="restore-scan").start()


# ---------- pages ----------

@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


# ---------- live camera ----------

_streams = 0
MAX_STREAMS = 3
BOUNDARY = "frame"


def _camera_host() -> str:
    """Base URL of a Pi to take footage from, when this server has no camera of
    its own (a laptop driving a real printer). Empty means use the local one."""
    return os.environ.get("PAPA_CAMERA_URL", "").rstrip("/")


def _grab_jpeg(width: int, corrected: bool = False) -> bytes:
    rgb = hub.camera.frame()
    label = "REAL" if cfgmod.is_real("camera") else "MOCK"
    if corrected and corrmod.supported(rgb.shape[1::-1]):
        rgb = corrmod.get_correction(rgb.shape[1::-1]).correct_image(rgb)
        label += " CORRECTED"
    return encode_jpeg(rgb, width, label)


async def _probe_host(base: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=8) as c:
            r = await c.get(base + "/api/camera/snapshot", params={"width": 160})
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"camera host {base} is unreachable ({type(exc).__name__})") from exc
    if r.status_code != 200:
        raise HTTPException(502, f"camera host answered {r.status_code}: {r.text[:200]}")


@app.get("/api/camera/snapshot")
async def camera_snapshot(width: int = 1280, corrected: int = 0) -> Response:
    width = min(max(width, 160), 4056)
    base = _camera_host()
    if base:
        try:
            async with httpx.AsyncClient(timeout=15) as c:
                r = await c.get(base + "/api/camera/snapshot", params={"width": width, "corrected": corrected})
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"camera host {base} is unreachable ({type(exc).__name__})") from exc
        if r.status_code != 200:
            raise HTTPException(502, f"camera host answered {r.status_code}")
        jpeg = r.content
    else:
        jpeg = await asyncio.to_thread(_grab_jpeg, width, bool(corrected))
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/camera/stream")
async def camera_stream(request: Request, width: int = 960, fps: float = 8.0,
                        frames: int = 0, corrected: int = 0) -> StreamingResponse:
    """MJPEG for an <img>. `frames` caps the stream (0 is endless); tests use it."""
    global _streams
    width = min(max(width, 160), 1920)
    fps = min(max(fps, 1.0), 15.0)
    base = _camera_host()
    if _streams >= MAX_STREAMS:
        raise HTTPException(429, "too many live views open; close another tab")
    if base:
        await _probe_host(base)
    else:
        hub.camera          # builds it now, so a missing camera is a clean 503 with the reason

    async def local() -> Any:
        global _streams
        _streams += 1
        sent, period = 0, 1.0 / fps
        try:
            while not await request.is_disconnected():
                t0 = time.monotonic()
                try:
                    jpeg = await asyncio.to_thread(_grab_jpeg, width, bool(corrected))
                except Exception:                                  # noqa: BLE001
                    break
                yield (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                       f"Content-Length: {len(jpeg)}\r\n\r\n").encode() + jpeg + b"\r\n"
                sent += 1
                if frames and sent >= frames:
                    break
                await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))
        finally:
            _streams -= 1

    async def remote() -> Any:
        global _streams
        _streams += 1
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=None)) as c:
                async with c.stream("GET", base + "/api/camera/stream",
                                    params={"width": width, "fps": fps, "frames": frames,
                                            "corrected": corrected}) as r:
                    async for chunk in r.aiter_raw():
                        yield chunk
        except httpx.HTTPError:
            return
        finally:
            _streams -= 1

    return StreamingResponse(
        remote() if base else local(),
        media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
        headers={"Cache-Control": "no-store"},
    )


# ---------- capture and correct (cameraUpdates/capturedCorrection, in the GUI) ----------

def _captures_dir() -> Path:
    d = STATE_DIR / "captures"
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.post("/api/camera/capture")
async def camera_capture(payload: dict | None = None) -> JSONResponse:
    """Take a photo, save the original and the corrected (straight-down) view,
    and optionally measure the 5 x 5 checkerboard. Full resolution by default."""
    import base64

    import cv2

    body = payload or {}
    remote = _camera_host()
    if remote:
        try:
            async with httpx.AsyncClient(timeout=60.0) as c:
                r = await c.post(f"{remote}/api/camera/capture", json=body)
            return JSONResponse(r.json(), status_code=r.status_code)
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"camera host {remote} unreachable: {exc}"}, status_code=502)

    full = bool(body.get("full", True))

    def work() -> dict:
        rgb = hub.camera.still(corrmod.SENSOR_SIZE if full else None)
        size = rgb.shape[1::-1]
        if not corrmod.supported(size):
            raise HTTPException(400, f"no lens calibration for {size[0]} x {size[1]} photos")
        corrected = corrmod.get_correction(size).correct_image(rgb)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        d = _captures_dir()
        orig_name, corr_name = f"{stamp}_original.jpg", f"{stamp}_corrected.jpg"
        cv2.imwrite(str(d / orig_name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        bgr = cv2.cvtColor(corrected, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(d / corr_name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out_w = min(1600, bgr.shape[1])
        small = cv2.resize(bgr, (out_w, round(bgr.shape[0] * out_w / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        res = {"photo_size": list(size), "corrected_size": list(corrected.shape[1::-1]),
               "original": orig_name, "corrected": corr_name, "saved_to": str(d),
               "image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}
        if body.get("check"):
            res["check"] = corrmod.check_checkerboard(rgb)
        return res

    try:
        return JSONResponse(await asyncio.to_thread(work))
    except HTTPException:
        raise
    except Exception as exc:                                     # noqa: BLE001
        return JSONResponse({"error": f"camera unavailable: {exc}"}, status_code=503)


@app.get("/api/camera/captures/{name}")
def camera_capture_file(name: str) -> FileResponse:
    p = _captures_dir() / name
    if "/" in name or "\\" in name or not name.endswith(".jpg") or not p.is_file():
        raise HTTPException(404, "no such capture")
    return FileResponse(p, media_type="image/jpeg", filename=name)


# ---------- software update from GitHub, from the page ----------

REPO_DIR = Path(__file__).resolve().parent.parent


def _git(*args: str, timeout: float = 60, raw: bool = False) -> str:
    import subprocess

    r = subprocess.run(["git", "-C", str(REPO_DIR), *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise HTTPException(500, (r.stderr or r.stdout).strip() or f"git {args[0]} failed")
    return r.stdout.rstrip("\n") if raw else r.stdout.strip()


def _software_info(fetch: bool = False) -> dict:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    info: dict[str, Any] = {
        "branch": branch,
        "commit": _git("log", "-1", "--format=%h"),
        "subject": _git("log", "-1", "--format=%s"),
        "date": _git("log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M"),
        "local_changes": [line[3:] for line in
                          _git("status", "--porcelain", "--untracked-files=no", raw=True).splitlines() if line],
        "service": bool(os.environ.get("INVOCATION_ID")),     # set by systemd
    }
    if fetch:
        _git("fetch", "--quiet", "origin", branch, timeout=120)
        new = _git("log", "--format=%h %s", f"HEAD..origin/{branch}")
        info["new"] = new.splitlines() if new else []
    return info


@app.get("/api/software")
def software_info() -> dict:
    return _software_info()


@app.post("/api/software/check")
def software_check() -> dict:
    """Ask GitHub what is new on this branch (nothing is changed)."""
    return _software_info(fetch=True)


@app.post("/api/software/restart")
def software_restart() -> dict:
    """Restart the GUI server (clears a stuck camera or any device that hung)."""
    hub.require_idle()
    if not _restart_soon():
        raise HTTPException(400, "This server is not running as the papa service, so it cannot restart itself.")
    return {"restarting": True, "message": "Restarting, the page reconnects by itself."}


@app.post("/api/software/update")
def software_update() -> dict:
    """Pull the new code from GitHub, install any new Python packages, and
    restart. Only moves forward along the branch: edits made on the Pi are
    never overwritten (the update stops and says which files)."""
    import subprocess
    import sys

    hub.require_idle()
    info = _software_info(fetch=True)
    if info["local_changes"]:
        raise HTTPException(409, "Files were edited on the Pi, so the update stopped to keep them: "
                                 + ", ".join(info["local_changes"]))
    if not info["new"]:
        return {**info, "updated": False, "message": "Already up to date."}
    before = _git("rev-parse", "HEAD")
    _git("merge", "--ff-only", f"origin/{info['branch']}")
    changed = _git("diff", "--name-only", before, "HEAD").splitlines()
    log = []
    for req in ("requirements.txt", "requirements-pi.txt"):
        if req in changed and (REPO_DIR / req).exists():
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_DIR / req)],
                               capture_output=True, text=True, timeout=900)
            log.append(f"{req}: " + ("installed" if r.returncode == 0 else (r.stderr or r.stdout)[-400:]))
    after = _software_info()
    restart = after["service"]
    if restart:
        # exit with an error code a moment after answering: systemd (Restart=on-failure)
        # starts the server again on the new code within a few seconds
        threading.Timer(1.5, lambda: os._exit(3)).start()
    return {**after, "updated": True, "applied": info["new"], "packages": log, "restarting": restart,
            "message": "Updated. Restarting, the page reconnects by itself." if restart else
                       "Updated. Restart the server to run the new code."}


# ---------- validation page ----------

def _next_scan_dir() -> tuple[Path, int]:
    root = STATE_DIR / "scans"
    root.mkdir(parents=True, exist_ok=True)
    ids = [int(p.name.split("_")[-1]) for p in root.glob("scan_*") if p.name.split("_")[-1].isdigit()]
    n = max(ids, default=0) + 1
    d = root / f"scan_{n:04d}"
    d.mkdir()
    return d, n


@app.post("/api/camera/detect")
async def camera_detect(payload: dict | None = None) -> JSONResponse:
    """Find the red corner tape on the current frame, pair it into substrates and
    number them. Same method as the team's substrateRecognition script."""
    import base64

    import cv2

    body = payload or {}
    remote = _camera_host()
    if remote:
        try:
            async with httpx.AsyncClient(timeout=30.0) as c:
                r = await c.post(f"{remote}/api/camera/detect", json=body)
            return JSONResponse(r.json(), status_code=r.status_code)
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"camera host {remote} unreachable: {exc}"}, status_code=502)

    def work() -> dict:
        rgb = hub.camera.frame()
        w = rgb.shape[1]
        k = REFERENCE_WIDTH / w

        def px(name: str) -> float | None:
            v = body.get(name)
            return None if v in (None, "") else float(v) * k      # frame pixels -> reference pixels

        base = SubstrateParams()
        params = SubstrateParams(
            min_red_area=float(body.get("min_red_area") or base.min_red_area),
            expected_dx=px("expected_dx_px"), expected_dy=px("expected_dy_px"),
        )
        res = detect_substrates(rgb, params)
        annotated = annotate(res.pop("_bgr"), res.pop("_markers"), res["substrates"])
        out_w = min(1280, w)
        small = cv2.resize(annotated, (out_w, round(annotated.shape[0] * out_w / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        res["image"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
        res["shown_scale"] = out_w / w
        res["warnings"] = []
        if res["unmatched_markers"]:
            res["warnings"].append(
                f"{len(res['unmatched_markers'])} red marker(s) were not paired. Enter the real marker spacing "
                "(pixels) to stop neighbors being paired by mistake.")
        if res["marker_count"] == 0:
            res["warnings"].append("No red markers found. Check lighting, focus and that the tape is in view.")
        if body.get("save", True):
            import json

            d, n = _next_scan_dir()
            cv2.imwrite(str(d / "original.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(d / "detected.jpg"), annotated)
            (d / "substrates.json").write_text(json.dumps({"scan_id": n, **{k2: v2 for k2, v2 in res.items() if k2 not in ("image",)}}, indent=2))
            res["scan_id"], res["saved_to"] = n, str(d)
        return res

    try:
        return JSONResponse(await asyncio.to_thread(work))
    except Exception as exc:                                     # noqa: BLE001
        return JSONResponse({"error": f"camera unavailable: {exc}"}, status_code=503)


@app.get("/validate")
def validate_page() -> FileResponse:
    # never a stale copy: after a git pull + restart the browser shows the new GUI
    return FileResponse(STATIC / "validate.html", headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/api/devices")
def devices() -> dict:
    """What this process is actually talking to, and whether it answers.

    The page shows this, so there is never any doubt about whether a reading
    came from hardware or from a mock.
    """
    reachable, url, detail = False, "", None
    try:
        reachable = hub.printer.ping()          # builds it, so describe() comes after
        url = getattr(hub.printer, "base_url", "")
    except HTTPException as exc:
        detail = str(exc.detail)
    out = {name: d.describe() for name, d in hub.devices.items()}
    out["printer"].update(reachable=reachable, url=url)
    out["camera"]["remote"] = os.environ.get("PAPA_CAMERA_URL", "").rstrip("/") or None
    if detail:
        out["printer"]["detail"] = detail
    return {"sim": cfgmod.sim_mode(), "devices": out,
            "moonraker_url": hub.machine.moonraker_url,
            "zcal": hub.machine.zcal, "speeds": hub.machine.speeds,
            "limits": hub.machine.limits}


# ---------- operation ----------

@app.post("/api/pattern")
async def upload_pattern(file: UploadFile) -> dict:
    hub.require_idle()
    tmp = STATE_DIR / "upload.dxf"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(await file.read())
    try:
        strokes = dxf_loader.load(tmp)
    except dxf_loader.UnsupportedEntity as exc:
        raise HTTPException(400, str(exc)) from exc
    w, h = hub.cal.pattern_area
    result = fit.fit(strokes, w, h)
    hub.strokes = result.strokes
    hub.dxf_name = file.filename or "pattern.dxf"
    return {
        "name": hub.dxf_name,
        "strokes": len(result.strokes),
        "scale": result.scale,
        "source_size_mm": result.source_size,
        "fitted_size_mm": result.fitted_size,
        "area_mm": [w, h],
        "svg": fit.to_svg(result.strokes, w, h),
        "spacing": spacingmod.report(result.strokes, hub.cal.kerf_mm),
    }


@app.get("/api/scan")
def scan() -> dict:
    """One still frame, filtered for blue: which slots hold a film and which
    rack positions hold a swab."""
    hub.require_idle()
    from papa.vision import presence

    frame = hub.camera.frame()
    det = hub.cal.detection
    try:
        cmap = presence.CameraMap.from_cfg(det)
    except ValueError as exc:
        raise HTTPException(400, f"camera is not mapped to machine coordinates: {exc}") from exc

    film = presence.HsvBand.from_cfg(det.get("film_hsv", {}))
    stem = presence.HsvBand.from_cfg(det.get("stem_hsv", det.get("film_hsv", {})))
    w, h = hub.cal.pattern_area

    slots = []
    for slot in hub.cal.slots:
        d = presence.slide_present(
            frame, cmap, (slot.x, slot.y), w, h, film,
            min_fraction=float(det.get("slide_min_blue_fraction", 0.35)),
            misaligned_fraction=float(det.get("slide_misaligned_fraction", 0.12)),
        )
        slots.append({"id": slot.id, "present": d.present, "fraction": round(d.fraction, 3),
                      "misaligned": d.misaligned, "calibrated": slot.calibrated})

    swabs = []
    for s in hub.cal.swabs:
        d = presence.swab_present(
            frame, cmap, (s.x, s.y), float(det.get("swab_roi_mm", 4.0)), stem,
            min_fraction=float(det.get("swab_min_blue_fraction", 0.30)),
        )
        swabs.append({"id": s.id, "label": s.label, "present": d.present,
                      "fraction": round(d.fraction, 3), "calibrated": s.calibrated})
    return {"slots": slots, "swabs": swabs}


@app.post("/api/job")
def start_job(payload: dict) -> dict:
    hub.require_idle()
    if not hub.strokes:
        raise HTTPException(400, "upload a DXF first")
    slot_ids = [int(i) for i in payload.get("slot_ids", [])]
    if not slot_ids:
        raise HTTPException(400, "select at least one slide")
    per = int(payload.get("swabs_per_slide", hub.cal.swabs_per_slide))
    present = [s["label"] for s in scan()["swabs"] if s["present"]] if payload.get("rescan") \
        else [s.label for s in hub.cal.swabs]

    bl = blockmod.make_blocks(hub.strokes, hub.machine.toolpath.get("block_target_mm", 3.0))
    job = Job(
        dxf_name=hub.dxf_name, slot_ids=slot_ids, swabs_per_slide=per,
        pattern_size_mm=hub.cal.pattern_area[0], total_blocks=len(bl),
    )
    orch = Orchestrator(
        machine=hub.machine, cal=hub.cal, printer=hub.printer, loadcell=hub.loadcell,
        gripper=hub.gripper, rack=Rack.from_detection(hub.cal, present),
        blocks=bl, job=job, on_status=lambda s: setattr(hub, "status", s),
    )
    problems = orch.preflight()
    if problems:
        raise HTTPException(400, {"preflight": problems})

    hub.orch = orch
    hub.thread = threading.Thread(target=orch.run, daemon=True)
    hub.thread.start()
    return {"started": True, "blocks": len(bl), "slides": len(slot_ids)}


@app.get("/api/status")
def status() -> dict:
    s = hub.status
    job = hub.orch.job if hub.orch else Job.load()
    return {
        "busy": hub.busy, "sim": cfgmod.sim_mode(),
        "status": s.__dict__,
        "job": None if job is None else {
            "dxf": job.dxf_name, "state": job.state, "message": job.message,
            "fraction": round(job.fraction, 4),
            "slides": [sp.__dict__ for sp in job.slides],
        },
    }


@app.post("/api/control/{action}")
def control(action: str) -> dict:
    if hub.orch is None:
        raise HTTPException(400, "no job")
    match action:
        case "pause":
            hub.orch.pause()
        case "resume":
            hub.orch.resume()
        case "soft_stop":
            hub.orch.soft_stop()
        case "hard_stop":
            hub.orch.hard_stop()
        case _:
            raise HTTPException(404, f"unknown action {action}")
    return {"ok": True, "action": action}


# ---------- jog and test (refused while a job runs) ----------

@app.get("/api/machine/position")
def position() -> dict:
    p = hub.printer.position()
    if "z" in p.homed:
        hub.guard.remember_z(p.z)
    return {"x": p.x, "y": p.y, "z": p.z, "homed": p.homed, "is_homed": p.is_homed}


HOME_LIFT_Z = 150.0      # Z rises to this (never lowers) before X and Y home


@app.post("/api/machine/home")
def home(payload: dict | None = None) -> dict:
    """Home axes. Before X or Y home, Z always rises to HOME_LIFT_Z first (or
    stays put if already higher), so the toolhead cannot drag across the mounts."""
    hub.require_idle()
    axes = str((payload or {}).get("axes", "")).upper().replace(" ", "")
    if (not axes or "Z" in axes) and not hub.guard.allow_z_home:
        raise HTTPException(
            403,
            "Z homing is locked. Home X and Y here; home Z only after the Z "
            "switch and homing config are verified, then start the server with "
            "PAPA_ALLOW_Z_HOME=1.",
        )
    if not axes or "X" in axes or "Y" in axes:
        p = hub.printer.position()
        if "z" in p.homed:
            target = min(max(float(p.z), HOME_LIFT_Z), float(hub.machine.limits["z"][1]))
            if target > float(p.z) + 1e-6:
                hub.printer.move(z=target, speed_mm_s=min(float(hub.machine.speeds.get("z_lift", 10.0)), 10.0))
        elif "Z" not in axes and axes and not (payload or {}).get("z_unknown_ok"):
            raise HTTPException(
                409,
                f"Z is not known, so it can't rise to {HOME_LIFT_Z:.0f} mm first. Raise the toolhead by hand "
                "(or set Z in the Z reference panel), then confirm to home X and Y.")
    if axes and "Z" not in axes and ("X" in axes or "Y" in axes):     # X/Y only: Z must not go down
        _home_xy_keep_z(" ".join(axes))
    else:
        hub.printer.home(" ".join(axes))
    return position()


def _home_xy_keep_z(axes: str = "X Y") -> None:
    """Home X and/or Y with Z where it is (already lifted), then put Z's value back."""
    p0 = hub.printer.position()
    z_before = float(p0.z) if "z" in p0.homed else None
    _home_watched(axes)
    if z_before is not None:
        # the printer's homing routine relabels Z as 0 (set_position_z) without moving it:
        # put back the Z it really is at, so every saved height still means the same place
        p1 = hub.printer.position()
        if abs(float(p1.z) - z_before) > 0.01 or "z" not in p1.homed:
            inner = getattr(hub.printer, "_inner", hub.printer)
            inner.script(f"SET_KINEMATIC_POSITION Z={z_before:.4f}")
            _wait_z(z_before)


HOME_Z_DROP_MM = 2.0     # E-stop if Z goes down more than this while X and Y home


def _home_watched(axes: str) -> None:
    """Home with Z watched the whole time: the printer's own homing routine runs
    inside the printer, so if it lowers Z more than HOME_Z_DROP_MM below where
    Z was when homing started, the printer is emergency-stopped at once."""
    live = getattr(hub.printer, "live_z", None)
    if live is None:
        hub.printer.home(axes)
        return
    z0 = float(live())
    err: list = []

    def go() -> None:
        try:
            hub.printer.home(axes)
        except Exception as exc:  # noqa: BLE001
            err.append(exc)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t0, low, prev, tp = time.time(), z0, z0, time.time()
    while t.is_alive():
        try:
            z = float(live())
        except Exception:  # noqa: BLE001  (a missed reading is not a reason to stop)
            z = low
        now = time.time()
        # a jump no motor can make (the routine relabelling Z, e.g. set_position_z: 0) is not a
        # move: watch from the new number instead of stopping
        if abs(z - prev) > max(5.0, 60.0 * (now - tp)):
            z0 = z
        prev, tp = z, now
        low = min(low, z)
        if z < z0 - HOME_Z_DROP_MM or time.time() - t0 > 180:
            try:
                hub.printer.emergency_stop()
            finally:
                why = (f"Z went down from {z0:.1f} to {z:.1f} mm while X and Y were homing"
                       if z < z0 - HOME_Z_DROP_MM else "homing took over 3 minutes")
                raise HTTPException(409, f"EMERGENCY STOP: {why}. The printer needs a firmware restart; "
                                         "the printer's own homing routine moves Z, check its settings.")
        time.sleep(0.05)
    try:
        z = float(live())
    except Exception:  # noqa: BLE001
        z = z0
    if abs(z - prev) > 5.0:                  # relabelled at the very end: not a move
        z0 = z
    if z < z0 - HOME_Z_DROP_MM:
        hub.printer.emergency_stop()
        raise HTTPException(409, f"EMERGENCY STOP: Z ended at {z:.1f} mm after homing, down from {z0:.1f}. "
                                 "The printer needs a firmware restart; its own homing routine moves Z, check its settings.")
    if err:
        raise err[0]


@app.post("/api/machine/jog")
def jog(payload: dict) -> dict:
    """Relative jog, clamped against limits_mm before anything is sent.

    Clamping here matters because the GUI repeats while a button is held.
    """
    hub.require_idle()
    p = hub.printer.position()
    speed = float(payload.get("speed_mm_s", hub.machine.speeds["travel"]))
    tx = hub.machine.clamp("x", p.x + float(payload.get("dx", 0.0)))
    ty = hub.machine.clamp("y", p.y + float(payload.get("dy", 0.0)))
    dz = float(payload.get("dz", 0.0))
    tz = hub.machine.clamp("z", p.z + dz) if dz else None
    hub.printer.move(x=tx, y=ty, z=tz, speed_mm_s=speed)
    return position()


@app.post("/api/machine/move")
def move(payload: dict) -> dict:
    hub.require_idle()
    x, y, z = (payload.get("x"), payload.get("y"), payload.get("z"))
    if not hub.machine.in_limits(
        float(x if x is not None else 0), float(y if y is not None else 0),
        float(z if z is not None else 0),
    ):
        raise HTTPException(400, "target is outside limits_mm")
    hub.printer.move(x=x, y=y, z=z, speed_mm_s=float(payload.get("speed_mm_s", 50.0)))
    return position()


@app.post("/api/machine/hold")
def hold_jog(payload: dict) -> dict:
    """Heartbeat of a held jog button: keeps one axis moving while they keep coming."""
    if hub.busy:
        raise HTTPException(409, "a job is running; the hardware is busy")
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy") and not payload.get("dz"):
        raise HTTPException(400, "home X and Y first")
    try:
        hub.hold.beat(payload.get("dx", 0), payload.get("dy", 0), payload.get("dz", 0),
                      payload.get("speed_mm_s", 0))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"moving": hub.hold.active, "why": hub.hold.stopped_because}


@app.post("/api/machine/hold/stop")
def hold_stop() -> dict:
    hub.hold.stop()
    why = hub.hold.stopped_because
    hub.hold.reset()
    p = hub.printer.position()
    return {"moving": hub.hold.active, "why": why,
            "x": p.x, "y": p.y, "z": p.z, "homed": p.homed, "is_homed": p.is_homed}


@app.get("/api/machine/hold")
def hold_state() -> dict:
    return {"moving": hub.hold.active, "why": hub.hold.stopped_because}


@app.post("/api/machine/estop")
def estop() -> dict:
    hub.hold.stop("emergency stop")
    hub.auto.stop()
    hub.scrub.stop()
    hub.routine.stop()
    hub.routine2.stop()
    hub.printer.emergency_stop()
    return {"ok": True}


@app.post("/api/machine/restart")
def restart() -> dict:
    hub.printer.firmware_restart()
    return {"ok": True}


def _patch_calibration(updates: dict) -> None:
    """Merge into calibration.yaml and reload.

    With no real calibration.yaml yet, start from the example file, never from
    the simulation file: invented slot and swab positions must not become the
    machine's calibration just because a validation value was saved.
    """
    import copy

    real = cfgmod.CONFIG_DIR / "calibration.yaml"
    base = hub.cal.raw if real.exists() else cfgmod._load(cfgmod.CONFIG_DIR / "calibration.example.yaml")
    raw = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(raw.get(k), dict):
            raw[k].update(v)
        else:
            raw[k] = v
    cfgmod.save_calibration(raw)
    hub.reload_calibration()
    # new camera points were taken on the current photo: it is the tracking reference now
    if (isinstance(updates.get("detection"), dict) and "camera_to_machine" in updates["detection"]
            and getattr(hub, "align_scan", None) is not None):
        try:
            _cam_save_ref(hub.align_scan["rgb"])
        except Exception:  # noqa: BLE001
            pass


@app.get("/api/guard")
def guard_state() -> dict:
    return {"floor": hub.guard.floor, "ceiling": hub.guard.ceiling,
            "allow_z_home": hub.guard.allow_z_home, "last_z": hub.guard.last_z}


@app.post("/api/machine/set_z")
def set_z(payload: dict) -> dict:
    """Tell Klipper where Z is without moving, so Z can be jogged with no Z home.

    The number is a reference you choose, not a measured height, unless you
    measured it. Because every Z limit is relative to it, declaring a new one
    clears the floor and sets a ceiling `up_mm` above it.
    """
    hub.require_idle()
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first; Z is declared on top of a known X and Y")
    z = float(payload.get("z", 100.0))
    up = float(payload.get("up_mm", 50.0))
    lo, hi = hub.machine.limits["z"]
    if not lo <= z <= hi:
        raise HTTPException(400, f"Z must be {lo} to {hi}")
    if not 0 <= up <= hi - z:
        raise HTTPException(400, f"the room above must be 0 to {hi - z:g} mm")
    hub.printer.script(f"SET_KINEMATIC_POSITION X={p.x:.4f} Y={p.y:.4f} Z={z:.4f}", wait=False)
    hub.guard.reset_reference(z + up)
    return {**position(), **guard_state()}


@app.post("/api/machine/restore_z")
def restore_z() -> dict:
    """Re-declare the last known Z after Klipper forgot it. Keeps the floor and
    the taught positions, because the reference itself is unchanged.

    Only right if the head has not moved since: if the motors were off and the
    gantry sagged, jog Z to a known height and use Set Z instead.
    """
    hub.require_idle()
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first")
    if "z" in p.homed:
        raise HTTPException(400, "Z is already set; nothing to restore")
    z = hub.guard.last_z
    if z is None:
        raise HTTPException(400, "No saved Z yet. Use Set Z here once.")
    hub.printer.script(f"SET_KINEMATIC_POSITION X={p.x:.4f} Y={p.y:.4f} Z={z:.4f}", wait=False)
    return {**position(), **guard_state()}


@app.post("/api/guard/floor")
def guard_floor(payload: dict) -> dict:
    z = payload.get("z")
    if z is None:
        hub.guard.clear()
    else:
        z = float(z)
        lo, hi = hub.machine.limits["z"]
        if not lo <= z <= hi:
            raise HTTPException(400, f"the floor must be within the Z limits {lo} to {hi}")
        hub.guard.set_floor(z)
    return guard_state()


def _grip_info() -> dict:
    g = hub.gripper
    cal = hub.cal.gripper
    return {
        "state": getattr(g, "state", "unknown"),
        "pulse_us": getattr(g, "pulse_us", None),
        "locked": {"open_us": cal["open_us"], "closed_us": cal["closed_us"]},
        "open_set": bool(cal.get("open_set")), "closed_set": bool(cal.get("closed_set")),
        "calibrated": bool(getattr(g, "calibrated", True)),
        "backend": getattr(g, "backend", "mock"), "backend_note": getattr(g, "backend_note", ""),
        "window": list(hub.servo_window),
        "min_us": MIN_US, "max_us": MAX_US,
    }


@app.get("/api/gripper")
def gripper_info() -> dict:
    return _grip_info()


@app.post("/api/gripper/window")
def gripper_window(payload: dict) -> dict:
    """The only range manual pulses may use. Starts narrow around centre."""
    hub.require_idle()
    lo, hi = int(payload.get("lo", 0)), int(payload.get("hi", 0))
    if not MIN_US <= lo < hi <= MAX_US:
        raise HTTPException(400, f"window must sit inside {MIN_US} to {MAX_US} us")
    hub.servo_window = [lo, hi]
    return _grip_info()


@app.post("/api/gripper/pulse")
def gripper_pulse(payload: dict) -> dict:
    hub.require_idle()
    us = int(payload.get("us", 0))
    lo, hi = hub.servo_window
    if not lo <= us <= hi:
        raise HTTPException(400, f"{us} us is outside the servo window {lo} to {hi} us; widen the window first")
    slew = payload.get("slew_us_s")
    slew = float(slew) if slew else None
    if slew is not None and not 1 <= slew <= 2000:
        raise HTTPException(400, "slew must be 1 to 2000 us per second")
    hub.gripper.pulse(us, slew_us_s=slew)
    return _grip_info()


@app.post("/api/gripper/lock")
def gripper_lock(payload: dict) -> dict:
    """Store the pulse width for open or closed and use it from now on."""
    hub.require_idle()
    key = {"open": "open_us", "closed": "closed_us"}.get(str(payload.get("which")))
    if key is None:
        raise HTTPException(400, "which must be open or closed")
    us = int(payload.get("us", 0))
    if not MIN_US <= us <= MAX_US:
        raise HTTPException(400, f"pulse width must be {MIN_US} to {MAX_US} us")
    g = dict(hub.cal.gripper)
    g[key] = us
    g[key.replace("_us", "_set")] = True
    if g["open_us"] == g["closed_us"]:
        raise HTTPException(400, "open and closed cannot be the same pulse width")
    _patch_calibration({"gripper": g})
    setattr(hub.gripper, key, us)
    if g.get("open_set") and g.get("closed_set") and hasattr(hub.gripper, "calibrated"):
        hub.gripper.calibrated = True
    out = _grip_info()
    if abs(g["open_us"] - g["closed_us"]) < 100:
        out["warning"] = "open and closed are less than 100 us apart; check both"
    return out


@app.post("/api/gripper/release")
def gripper_release() -> dict:
    hub.require_idle()
    hub.gripper.release()
    return _grip_info()


@app.post("/api/gripper/{action}")
def gripper(action: str, payload: dict | None = None) -> dict:
    hub.require_idle()
    slew = (payload or {}).get("slew_us_s")
    slew = float(slew) if slew else None
    if slew is not None and not 1 <= slew <= 2000:
        raise HTTPException(400, "slew must be 1 to 2000 us per second")
    try:
        if action == "open":
            hub.gripper.open(slew_us_s=slew)
        elif action == "close":
            hub.gripper.close(slew_us_s=slew)
        else:
            raise HTTPException(404, action)
    except GripperNotCalibrated as exc:
        raise HTTPException(409, str(exc)) from exc
    return _grip_info()


@app.get("/api/loadcell")
def loadcell() -> dict:
    """One filtered reading. grams is null until the scale has been calibrated."""
    try:
        lc = hub.loadcell
        scaled = bool(getattr(lc, "scaled", True))
        counts = lc.read_counts()
        off = getattr(lc, "offset", 0)
        sc = getattr(lc, "scale", 1.0) or 1.0
        return {"counts": counts, "offset": off, "scale": sc, "scaled": scaled,
                "grams": round(lc.grams(), 3) if scaled else None,
                "newtons": round(lc.newtons(), 3) if scaled else None}
    except HTTPException:
        raise
    except Exception as exc:                                   # noqa: BLE001
        msg = str(exc) or type(exc).__name__
        hint = (" The HX711 never said a reading was ready: check its power (VCC to 3.3 V, GND) and the "
                "DAT (GPIO 5, pin 29) and CLK (GPIO 6, pin 31) wires." if "not ready" in msg else "")
        raise HTTPException(409, f"The load cell did not answer: {type(exc).__name__}: {msg}.{hint}") from exc


@app.get("/api/loadcell/live")
def loadcell_live(since: int = 0, limit: int = 2000) -> dict:
    """New raw samples since a sequence number. Calling it keeps the background
    sampler running; the sampler stops by itself when nobody asks."""
    lc = hub.loadcell
    sm = hub.sampler
    sm.touch()
    seq, items = sm.since(int(since), max(1, min(int(limit), 4000)))
    return {
        "seq": seq,
        "samples": [[round(t, 4), c] for t, c in items],
        "offset": getattr(lc, "offset", 0),
        "scale": getattr(lc, "scale", 1.0) or 1.0,
        "scaled": bool(getattr(lc, "scaled", True)),
        "error": sm.error,
        "real": cfgmod.is_real("loadcell"),
    }


def _tare_empty_cell() -> int:
    """Zero the cell with nothing on it and save it, exactly like the Tare button."""
    hub.stop_sampler()
    getattr(hub.loadcell, "wake", lambda: None)()
    getattr(hub.loadcell, "settle", lambda: True)()
    counts = hub.loadcell.tare()
    _patch_calibration({"load_cell": {"tare_counts": int(counts)}})
    return counts


@app.post("/api/loadcell/tare")
def tare() -> dict:
    hub.require_idle()
    return {"tare_counts": _tare_empty_cell(), "saved": True}


@app.post("/api/loadcell/scale")
def scale(payload: dict) -> dict:
    hub.require_idle()
    hub.stop_sampler()
    getattr(hub.loadcell, "wake", lambda: None)()
    g = float(payload.get("grams", 0))
    return {"scale_counts_per_g": hub.loadcell.calibrate_with_known_weight(g)}


@app.post("/api/loadcell/calibrate")
def loadcell_calibrate(payload: dict) -> dict:
    """Scale from a known mass pressing on the cell, saved at once together with
    the tare it was measured against. Nothing else to press, and it survives
    a restart."""
    hub.require_idle()
    hub.stop_sampler()
    g = float(payload.get("grams", 0))
    if not g > 0:
        raise HTTPException(400, "Enter the known mass in grams")
    lc = hub.loadcell
    getattr(lc, "wake", lambda: None)()
    sc = lc.calibrate_with_known_weight(g)
    if abs(sc) < 1e-6:
        raise HTTPException(400, "No change in the reading: is the mass on the cell, and was the cell tared empty first?")
    _patch_calibration({"load_cell": {"tare_counts": int(getattr(lc, "offset", 0)), "scale_counts_per_g": float(sc)}})
    steady = bool(getattr(lc, "steady", True))
    expect = round(g * 0.00980665, 3)
    out = {"scale_counts_per_g": sc, "tare_counts": int(getattr(lc, "offset", 0)), "saved": True,
           "newtons_now": round(lc.newtons(), 3), "expected_n": expect, "steady": steady}
    if not steady:
        out["warning"] = ("The reading was still moving, so this scale is rough. Check nothing else is "
                          "touching the cell, use a heavier mass (200 to 500 g) and calibrate again.")
    return out


@app.post("/api/loadcell/position")
def loadcell_position(payload: dict) -> dict:
    """Store where the load cell is. XY from the live position or typed; the Z is
    only the approximate height to start the stepped descent from."""
    hub.require_idle()
    p = hub.printer.position()
    lc: dict = {}
    if payload.get("capture_xy"):
        if not all(a in p.homed for a in "xy"):
            raise HTTPException(400, "home X and Y first")
        lc.update(x=round(p.x, 3), y=round(p.y, 3), xy_set=True)
    if payload.get("capture_z"):
        lc.update(z_safe=round(p.z, 3), z_safe_set=True)
    if "z_safe" in payload:
        lc.update(z_safe=float(payload["z_safe"]), z_safe_set=True)
    lo, hi = hub.machine.limits["z"]
    if "z_safe" in lc and not lo <= lc["z_safe"] <= hi:
        raise HTTPException(400, "probe start Z is outside the Z limits")
    if not lc:
        raise HTTPException(400, "nothing to save")
    _patch_calibration({"load_cell": lc})
    return {"load_cell": hub.cal.raw["load_cell"]}


@app.post("/api/loadcell/save_scale")
def loadcell_save_scale(payload: dict) -> dict:
    hub.require_idle()
    _patch_calibration({"load_cell": {
        "tare_counts": int(payload["tare_counts"]),
        "scale_counts_per_g": float(payload["scale_counts_per_g"]),
    }})
    return {"load_cell": hub.cal.raw["load_cell"]}


@app.post("/api/loadcell/probe")
def loadcell_probe(payload: dict | None = None) -> dict:
    """Run the same stepped Z calibration a job runs, once, on its own.

    The body may override, for this probe only: start_z (where the descent
    begins), speed_mm_s (the stepped descent speed) and step_mm.
    """
    hub.require_idle()
    hub.stop_sampler()
    body = payload or {}
    lc, z, sp = hub.cal.load_cell, hub.machine.zcal, hub.machine.speeds
    if hub.guard.floor is None:
        raise HTTPException(400, "Set the Z floor first")
    if not (lc.get("xy_set") and lc.get("z_safe_set")) and body.get("start_z") is None:
        raise HTTPException(400, "Capture the load cell XY and probe start Z first")
    if not lc.get("xy_set"):
        raise HTTPException(400, "Capture the load cell XY first")
    start_z = float(body["start_z"]) if body.get("start_z") is not None else float(lc["z_safe"])
    speed = float(body.get("speed_mm_s") or sp["z_approach"])
    step = float(body.get("step_mm") or z["step_mm"])
    zlo, zhi = hub.machine.limits["z"]
    if not zlo <= start_z <= zhi:
        raise HTTPException(400, f"start Z must be {zlo} to {zhi} mm")
    if not 0.05 <= speed <= 10:
        raise HTTPException(400, "descent speed must be 0.05 to 10 mm/s")
    if not 0.01 <= step <= 1:
        raise HTTPException(400, "step must be 0.01 to 1 mm")
    if start_z < hub.guard.floor:
        raise HTTPException(400, "probe start Z is below the Z floor")
    if hub.guard.ceiling is not None and start_z > hub.guard.ceiling:
        raise HTTPException(400, "probe start Z is above the Z ceiling")
    if not hub.printer.position().is_homed:
        raise HTTPException(400, "home the machine first")
    try:
        r = calibrate_z(
            hub.printer, hub.loadcell,
            cell_x=lc["x"], cell_y=lc["y"], z_safe=start_z,
            target_force_n=z["target_force_n"], abort_force_n=z["abort_force_n"],
            step_mm=step, max_travel_mm=z["max_travel_mm"],
            approach_speed_mm_s=speed, travel_speed_mm_s=sp["travel"],
            settle_readings=int(z.get("settle_readings", 3)),
            backoff_mm=z.get("backoff_mm", 0.5),
            z_speed_mm_s=min(float(sp.get("z_lift", 10.0)), 10.0),
        )
    except (GripFailed, OverForce) as exc:
        raise HTTPException(409, str(exc)) from exc
    hub.last_probe = {"contact_z": r.contact_z, "force_n": r.force_n, "steps": r.steps}
    return hub.last_probe


# ---------- calibration ----------

@app.get("/api/calibration")
def get_calibration() -> dict:
    return hub.cal.raw


@app.post("/api/calibration")
def put_calibration(payload: dict) -> dict:
    """Stage and write calibration.yaml, then reload it in place."""
    hub.require_idle()
    merged = dict(hub.cal.raw)
    merged.update(payload)
    path = cfgmod.save_calibration(merged)
    hub.reload_calibration()
    return {"written": str(path)}


@app.post("/api/calibration/capture")
def capture(payload: dict) -> dict:
    """Store the live machine position for the target being taught, so nothing
    is typed by hand."""
    hub.require_idle()
    p = hub.printer.position()
    return {"target": payload.get("target"), "id": payload.get("id"),
            "x": p.x, "y": p.y, "z": p.z}


@app.post("/api/calibration/surface_offset")
def surface_offset(payload: dict) -> dict:
    """scribe Z = load cell contact Z + this offset. Usually negative: the cell
    sits above the glass."""
    hub.require_idle()
    off = float(payload["offset_mm"])
    if abs(off) > 100:
        raise HTTPException(400, "offset over 100 mm is almost certainly a mistake")
    _patch_calibration({"slide_surface_offset_mm": round(off, 4)})
    return {"slide_surface_offset_mm": hub.cal.surface_offset_mm}


def _slide_info(slot_id: int) -> dict:
    cal = hub.cal
    rows, cols = cal.slot_grid
    sub = cal.substrate
    slot = next((s for s in cal.slots if s.id == slot_id), None)
    out: dict = {
        "grid": [rows, cols], "substrate": sub, "fits": cal.pattern_fits(),
        "axes": hub.machine.axes,
        "slots": [{"id": s.id, "x": s.x, "y": s.y, "calibrated": s.calibrated} for s in cal.slots],
        "slot": None,
    }
    if slot is not None:
        def pts(w: float, h: float) -> list[list[float]]:
            return [list(to_machine(hub.machine.axes, slot.x, slot.y, lx, ly))
                    for lx, ly in square(w, h)]
        out["slot"] = {"id": slot.id, "x": slot.x, "y": slot.y, "calibrated": slot.calibrated,
                       "outline": pts(sub["width_mm"], sub["length_mm"]),
                       "pattern": pts(sub["pattern_size_mm"], sub["pattern_size_mm"])}
    return out


@app.get("/api/slide")
def slide_info(slot: int = 1) -> dict:
    return _slide_info(slot)


@app.post("/api/slide/size")
def slide_size(payload: dict) -> dict:
    hub.require_idle()
    w, l, p = (float(payload[k]) for k in ("width_mm", "length_mm", "pattern_size_mm"))
    if min(w, l, p) <= 0:
        raise HTTPException(400, "dimensions must be positive")
    if p > min(w, l):
        raise HTTPException(400, "the pattern square must fit inside the slide")
    _patch_calibration({"substrate": {"width_mm": w, "length_mm": l, "pattern_size_mm": p}})
    return _slide_info(int(payload.get("slot", 1)))


@app.post("/api/slide/corner")
def slide_corner(payload: dict) -> dict:
    """Store the live X/Y as the slide's top-left corner for this slot."""
    hub.require_idle()
    sid = int(payload["id"])
    rows, cols = hub.cal.slot_grid
    if not 1 <= sid <= rows * cols:
        raise HTTPException(400, f"slot must be 1 to {rows * cols}")
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "home X and Y first")
    slots = [dict(id=s.id, x=s.x, y=s.y, calibrated=s.calibrated)
             for s in hub.cal.slots if s.id != sid]
    slots.append(dict(id=sid, x=round(p.x, 3), y=round(p.y, 3), calibrated=True))
    slots.sort(key=lambda s: s["id"])
    _patch_calibration({"slide_slots": {"slots": slots}})
    return _slide_info(sid)


@app.post("/api/slide/trace")
def slide_trace(payload: dict) -> dict:
    """Walk the corners of the pattern square or the slide outline, XY only, at
    whatever Z the toolhead is at. Proves the corner, size and axis mapping."""
    hub.require_idle()
    info = _slide_info(int(payload["id"]))
    slot = info["slot"]
    if slot is None or not slot["calibrated"]:
        raise HTTPException(400, "capture this slot's top-left corner first")
    which = payload.get("which", "pattern")
    if which not in ("pattern", "outline"):
        raise HTTPException(400, "which must be pattern or outline")
    speed = min(max(float(payload.get("speed_mm_s", 20.0)), 1.0), hub.machine.speeds["travel"])
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "home X and Y first")
    pts = slot[which]
    for x, y in pts + [pts[0]]:
        if not hub.machine.in_limits(x, y, p.z):
            raise HTTPException(400, f"corner X{x:.1f} Y{y:.1f} is outside the machine limits")
    for x, y in pts + [pts[0]]:
        hub.printer.move(x=x, y=y, speed_mm_s=speed)
    return position()


# ---------- autonomous: one-button grip and dispose ----------

def _auto_settings() -> dict:
    return automod.merged(hub.cal.raw.get("autonomous"))


def _auto_info() -> dict:
    return {**automod.describe(_auto_settings(), hub.machine, hub.guard.ref), "status": hub.auto.status.as_dict()}


@app.get("/api/auto")
def auto_info() -> dict:
    return _auto_info()


@app.get("/api/auto/status")
def auto_status() -> dict:
    return hub.auto.status.as_dict()


@app.post("/api/auto/teach")
def auto_teach(payload: dict) -> dict:
    """Save where the tool is now as the pickup, the bin, or the safe Z."""
    hub.require_idle()
    target = payload.get("target")
    if target not in automod.TARGETS:
        raise HTTPException(400, f"target must be one of {', '.join(automod.TARGETS)}")
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first; a taught position means nothing without them")
    value: Any = round(p.z, 3) if target == "safe_z" else {
        "x": round(p.x, 3), "y": round(p.y, 3), "z": round(p.z, 3)}
    refs = dict(_auto_settings().get("refs") or {})
    refs[target] = hub.guard.ref
    _patch_calibration({"autonomous": {target: value, "refs": refs}})
    return _auto_info()


@app.post("/api/auto/pickup2")
def auto_pickup2() -> dict:
    """Save where the tool is now as swab position 2. Position 1 is the taught
    pickup; the step between them is what routine 2 uses for the second grip."""
    hub.require_idle()
    a = _auto_settings()
    if not a.get("pickup"):
        raise HTTPException(400, "Save the pickup (swab position 1) first")
    p = hub.printer.position()
    if not all(ax in p.homed for ax in "xy"):
        raise HTTPException(400, "Home X and Y first")
    step = {"x": round(p.x - float(a["pickup"]["x"]), 3), "y": round(p.y - float(a["pickup"]["y"]), 3)}
    _patch_calibration({"autonomous": {"pickup_step": step}})
    return _auto_info()


@app.post("/api/auto/clear")
def auto_clear(payload: dict) -> dict:
    hub.require_idle()
    target = payload.get("target")
    if target not in automod.TARGETS:
        raise HTTPException(400, f"target must be one of {', '.join(automod.TARGETS)}")
    _patch_calibration({"autonomous": {target: None}})
    return _auto_info()


_AUTO_RANGES = {
    "pickup_step_x": (-50.0, 50.0), "pickup_step_y": (-50.0, 50.0),
    "lift_mm": (0.0, 200.0), "grip_shift_mm": (-10.0, 10.0), "grip_close_s": (0.2, 10.0), "grip_wait_s": (0.0, 10.0), "release_wait_s": (0.0, 10.0),
    "xy_speed_mm_s": (1.0, 150.0), "z_speed_mm_s": (0.5, 20.0), "skip_rise_xy_mm": (0.0, 50.0),
}


@app.post("/api/auto/settings")
def auto_settings(payload: dict) -> dict:
    hub.require_idle()
    updates: dict[str, float] = {}
    for key, (lo, hi) in _AUTO_RANGES.items():
        if key in payload:
            v = float(payload[key])
            if not lo <= v <= hi:
                raise HTTPException(400, f"{key} must be {lo:g} to {hi:g}")
            updates[key] = v
    step = {k[-1]: updates.pop(k) for k in ("pickup_step_x", "pickup_step_y") if k in updates}
    if step:
        cur = dict(_auto_settings().get("pickup_step") or {"x": 0.0, "y": 0.0})
        cur.update(step)
        updates["pickup_step"] = cur
    if updates:
        _patch_calibration({"autonomous": updates})
    return _auto_info()


def _auto_start(action: str) -> dict:
    hub.require_idle()
    try:
        hub.thread = hub.auto.start(action, _auto_settings(), hub.guard.ref)
    except automod.AutoError as exc:
        raise HTTPException(400, str(exc)) from exc
    return hub.auto.status.as_dict()


@app.post("/api/auto/grip")
def auto_grip() -> dict:
    return _auto_start("grip")


@app.post("/api/auto/dispose")
def auto_dispose() -> dict:
    return _auto_start("dispose")


@app.post("/api/auto/stop")
def auto_stop() -> dict:
    hub.auto.stop()
    return hub.auto.status.as_dict()


def _scrub_settings() -> dict:
    return scrubmod.merged(hub.cal.raw.get("scrub"))


def _scrub_info() -> dict:
    st = _scrub_settings()
    info = scrubmod.describe(st, hub.machine, hub.guard.ref, hub.guard.floor)
    info["start"] = st["start"]
    info["status"] = hub.scrub.status.as_dict()
    return info


@app.get("/api/scrub")
def scrub_info() -> dict:
    return _scrub_info()


@app.get("/api/scrub/status")
def scrub_status() -> dict:
    return hub.scrub.status.as_dict()


@app.get("/api/scrub/plan")
def scrub_plan() -> dict:
    try:
        return scrubmod.plan(_scrub_settings())
    except scrubmod.ScrubError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/scrub/settings")
def scrub_settings(payload: dict) -> dict:
    hub.require_idle()
    updates: dict[str, float] = {}
    for key, (lo, hi) in scrubmod.RANGES.items():
        if key in payload:
            v = float(payload[key])
            if not lo <= v <= hi:
                raise HTTPException(400, f"{key} must be {lo:g} to {hi:g}")
            updates[key] = v
    if "path" in payload:
        if payload["path"] not in ("rows", "squares"):
            raise HTTPException(400, "path must be rows or squares")
        updates["path"] = payload["path"]
    if "rings" in updates:
        updates["rings"] = int(updates["rings"])
    if updates:
        _patch_calibration({"scrub": updates})
    return _scrub_info()


@app.post("/api/scrub/sketch")
def scrub_sketch(payload: dict) -> dict:
    hub.require_idle()
    sub = payload.get("substrate") or {}
    try:
        w, h = float(sub.get("w", 25.0)), float(sub.get("h", 25.0))
        bridges = scrubmod.clean_bridges(payload.get("bridges"))
    except (scrubmod.ScrubError, TypeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if not (1.0 <= w <= 100.0 and 1.0 <= h <= 100.0):
        raise HTTPException(400, "the pattern area must be 1 to 100 mm on each side")
    _patch_calibration({"scrub": {"area": {"w": w, "h": h}, "bridges": bridges}})
    return _scrub_info()


@app.post("/api/scrub/start-here")
def scrub_start_here() -> dict:
    hub.require_idle()
    p = hub.printer.position()
    if not all(a in p.homed for a in "xyz"):
        raise HTTPException(400, "Home X and Y and set Z first.")
    start = {"x": round(p.x, 3), "y": round(p.y, 3), "z": round(p.z, 3), "ref": hub.guard.ref}
    _patch_calibration({"scrub": {"start": start}})
    return _scrub_info()


@app.post("/api/scrub/clear-start")
def scrub_clear_start() -> dict:
    hub.require_idle()
    _patch_calibration({"scrub": {"start": None}})
    return _scrub_info()


@app.post("/api/scrub/run")
def scrub_run() -> dict:
    hub.require_idle()
    try:
        hub.thread = hub.scrub.start(_scrub_settings(), hub.guard.ref, hub.guard.floor, _travel_z())
    except scrubmod.ScrubError as exc:
        raise HTTPException(400, str(exc)) from exc
    return hub.scrub.status.as_dict()


@app.post("/api/scrub/stop")
def scrub_stop() -> dict:
    hub.scrub.stop()
    return hub.scrub.status.as_dict()


def _routine_info() -> dict:
    info = routinemod.describe(_auto_settings(), _scrub_settings(), hub.machine, hub.guard.ref, hub.guard.floor)
    info["status"] = hub.routine.status.as_dict()
    return info


@app.get("/api/routine1")
def routine_info() -> dict:
    return _routine_info()


@app.get("/api/routine1/status")
def routine_status() -> dict:
    return hub.routine.status.as_dict()


@app.post("/api/routine1/run")
def routine_run() -> dict:
    hub.require_idle()
    try:
        hub.thread = hub.routine.start(_auto_settings(), _scrub_settings(), hub.guard.ref, hub.guard.floor)
    except (routinemod.RoutineError, scrubmod.ScrubError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return hub.routine.status.as_dict()


@app.post("/api/routine1/stop")
def routine_stop() -> dict:
    hub.routine.stop()
    return hub.routine.status.as_dict()


# ---------- alignment: one scan, one placed toolpath per substrate ----------

def _align_settings() -> dict:
    return alignmod.merged(hub.cal.raw.get("alignment"))


_AXES_CACHE: dict = {}


def _glass_z() -> float | None:
    """The tip's Z where it meets the glass (the slide height), the level every
    camera point is corrected to."""
    try:
        z = zhomemod.absolute(_zhome_settings(), "slide_mm")
        return float(z) if z is not None else None
    except Exception:                                        # noqa: BLE001
        return None


def _glass_fit(pts: dict) -> dict:
    """Camera points at any height, brought down to glass level.

    A mark h mm above the glass is seen where a glass-level point further from
    the spot right under the camera (the nadir c) would be: p' = c + (p - c) *
    H / (H - h), H the camera's height above the glass. Each point's h comes
    from the tip's Z when it was paired; H and c are worked out from the
    points themselves (the H that fits them best), so nothing has to be
    measured. Marks all at one height (or no Z) are used as they are."""
    import numpy as np

    px, mm = pts["points_px"], np.asarray(pts["points_mm"], float).reshape(-1, 2)
    zs = list(pts.get("points_z") or [])
    lv = list(pts.get("points_level") or [])
    gz = _glass_z()
    hs_ = _camera_heights()
    size = tuple(pts["photo_size"])
    out = {"mm": mm, "heights": [None] * len(mm), "camera_height_mm": None, "note": ""}
    if len(px) < 2:
        return out
    h = []
    for i in range(len(mm)):
        L = lv[i] if i < len(lv) else None
        if L == "mount":
            if hs_.get("mount_mm") is None:
                out["note"] = "set the mount top height (Setup > Camera points) to use marks on the mounts"
                return out
            h.append(float(hs_["mount_mm"]))
        elif L == "glass":
            h.append(0.0)
        elif i < len(zs) and zs[i] is not None and gz is not None:
            h.append(float(zs[i]) - gz)                        # from the tip's Z when it was paired
        else:
            h.append(0.0)                                      # older points: taken as glass level
    h = np.asarray(h, float)
    out["heights"] = [round(float(v), 2) for v in h]
    if float(np.abs(h).max()) < 0.2:
        return out                                             # all at glass level: nothing to correct
    if hs_.get("camera_mm"):
        H = float(hs_["camera_mm"])
        c = mm.mean(0)
        corr = corrmod.get_correction(size)
        plate, centre = corr.to_plate(px), corr.to_plate([[size[0] / 2.0, size[1] / 2.0]])
        adj = mm
        for _ in range(4):
            adj = c + (mm - c) * (H / (H - h))[:, None]
            try:
                c = corrmod.PrinterAxes(plate, adj, _axes_mirror()).plate_to_mm(centre)[0]
            except corrmod.AxesError:
                break
        out["mm"], out["camera_height_mm"] = adj, round(H, 1)
        return out
    if float(np.ptp(h)) < 1.0:
        out["note"] = ("all marks are at one height, so the camera height can't be worked out: pair one mark "
                       "at glass height (e.g. your substrate's red mark), or type the camera height")
        return out
    corr = corrmod.get_correction(size)
    plate = corr.to_plate(px)
    centre = corr.to_plate([[size[0] / 2.0, size[1] / 2.0]])

    def fit(H: float) -> tuple[float, Any]:
        c = mm.mean(0)
        adj = mm
        ax = None
        for _ in range(4):
            adj = c + (mm - c) * (H / (H - h))[:, None]
            try:
                ax = corrmod.PrinterAxes(plate, adj, _axes_mirror())
            except corrmod.AxesError:
                return 1e9, adj
            c = ax.plate_to_mm(centre)[0]
        res = ax.plate_to_mm(plate) - adj
        return float(np.sqrt((res ** 2).sum(1).mean())), adj
    grid = np.geomspace(max(60.0, float(h.max()) + 20.0), 3000.0, 80)
    errs = [fit(H)[0] for H in grid]
    i = int(np.argmin(errs))
    lo_, hi_ = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    for _ in range(30):                                        # golden-section refine
        a_ = hi_ - (hi_ - lo_) * 0.618
        b_ = lo_ + (hi_ - lo_) * 0.618
        if fit(a_)[0] < fit(b_)[0]:
            hi_ = b_
        else:
            lo_ = a_
    H = (lo_ + hi_) / 2.0
    out["mm"] = fit(H)[1]
    out["camera_height_mm"] = round(float(H), 1)
    return out


def _camera_heights() -> dict:
    """mount_mm: how far the mount tops (where fixed marks are) sit above the
    glass top; camera_mm: the camera lens above the glass (optional: worked out
    from the points when there are marks at two heights)."""
    h = dict(hub.cal.raw.get("camera_heights") or {})
    return {"mount_mm": h.get("mount_mm"), "camera_mm": h.get("camera_mm")}


def _axes_mirror(size: tuple | list | None = None) -> bool | None:
    """Whether the photo is a mirror image of the printer (X, Y), from the taught
    directions; None when they were never taught (the fit then picks)."""
    import numpy as np

    d = _camera_dirs()
    if not d:
        return None
    try:
        c = corrmod.get_correction(tuple(size or _camera_points()["photo_size"]))
        W, H = c.output_size
        p0 = np.array([W / 2, H / 2])
        q = c.corrected_to_plate(np.array([p0, p0 + np.array(d["x"]) * 20, p0 + np.array(d["y"]) * 20]))
        vx, vy = q[1] - q[0], q[2] - q[0]
    except Exception:  # noqa: BLE001  (no lens model for this size: use the photo px as they are)
        vx, vy = np.array(d["x"]), np.array(d["y"])
    det = float(vx[0] * vy[1] - vx[1] * vy[0])
    return None if abs(det) < 1e-9 else det < 0


def _camera_axes() -> tuple[corrmod.PrinterAxes | None, str]:
    key = repr((hub.cal.detection.get("camera_to_machine"), _glass_z(), _camera_heights(), _camera_dirs()))
    if key in _AXES_CACHE:
        return _AXES_CACHE[key]["axes"]
    pts = _camera_points()
    g = _glass_fit(pts)
    try:
        size = tuple(pts["photo_size"])
        if not corrmod.supported(size):
            raise corrmod.AxesError(f"camera points were taken on a {size[0]} x {size[1]} frame, "
                                    "which has no lens calibration")
        plate = corrmod.get_correction(size).to_plate(pts["points_px"]) if pts["points_px"] else []
        out = (corrmod.PrinterAxes(plate, g["mm"], _axes_mirror(size)), "")
    except corrmod.AxesError as exc:
        out = (None, str(exc))
    _AXES_CACHE.clear()
    _AXES_CACHE[key] = {"axes": out, "glass": g}
    return out


def _camera_glass() -> dict:
    """The glass-level points and the worked-out camera height (see _glass_fit)."""
    _camera_axes()
    return next(iter(_AXES_CACHE.values()))["glass"]


def _camera_points() -> dict:
    m = dict(hub.cal.detection.get("camera_to_machine") or {})
    return {"points_px": list(m.get("points_px") or []), "points_mm": list(m.get("points_mm") or []),
            "points_z": list(m.get("points_z") or []), "points_level": list(m.get("points_level") or []),
            "photo_size": list(m.get("photo_size") or corrmod.GUI_PHOTO_SIZE)}


def _scrub_tab_pattern() -> dict:
    st = _scrub_settings()
    return {"name": "Scrub tab sketch", "area": dict(st["area"]), "bridges": list(st["bridges"])}


def _substrate(sid: str) -> tuple[alignmod.Placement, dict]:
    if not hub.align_scan:
        raise HTTPException(400, "Scan the substrates first.")
    if hub.align_scan.get("result") is None:
        raise HTTPException(400, "Teach the camera points first, then scan again.")
    for p in hub.align_scan["result"].placements:
        if p.id == sid:
            return p, _pattern_of(sid)
    raise HTTPException(404, f"no substrate {sid} in the last scan")


def _align_wording(problem: str) -> str:
    if problem.startswith("Jog to the top-left"):
        return ("Set the contact Z first: on the Scrub tab, jog the swab down to contact height and press "
                "Set start here. Only its Z is used; X and Y come from the camera.")
    if problem.startswith("The pattern area runs outside"):
        return "This substrate's toolpath runs outside the machine limits."
    return problem


def _substrate_scrub(sid: str, force: bool = False) -> dict:
    p, pattern = _substrate(sid)
    if p.warnings and not force:
        raise HTTPException(400, f"{sid}: " + " ".join(p.warnings))
    return alignmod.scrub_settings(_scrub_settings(), pattern, p)


def _align_info() -> dict:
    import numpy as np

    st = _align_settings()
    axes, axes_err = _camera_axes()
    pts = _camera_points()
    info: dict[str, Any] = {
        "axes": hub.machine.axes,
        "settings": {k: st[k] for k in ("size_tolerance_mm", "max_rotation_deg")},
        "patterns": {k: {"name": v.get("name", ""), "area": v["area"], "bridges": len(v.get("bridges") or [])}
                     for k, v in st["patterns"].items()},
        "scrub_tab": {"area": _scrub_settings()["area"], "bridges": len(_scrub_settings()["bridges"])},
        "camera": {"points": [{"px": px, "mm": mm,
                               "px_view": (corrmod.get_correction(pts["photo_size"]).to_corrected([px])[0].round(2).tolist()
                                           if corrmod.supported(pts["photo_size"]) else None)}
                              for px, mm in zip(pts["points_px"], pts["points_mm"])],
                   "photo_size": pts["photo_size"],
                   "fit": axes.report() if axes else None, "error": axes_err},
        "scan": None,
        "scrub_start": _scrub_settings()["start"],
        "scrub_status": hub.scrub.status.as_dict(),
        "routine_status": hub.routine.status.as_dict(),
    }
    if hub.align_scan and hub.align_scan.get("result") is None and _camera_axes()[0] is not None:
        _render_scan(hub.align_scan)          # camera points were taught after this scan: place it now
    if hub.align_scan and hub.align_scan.get("result") is None:
        sc = hub.align_scan
        subs = []
        for sid, v in zip(_ids(sc), sc["views"]):
            pat = st["patterns"].get(sid)
            subs.append({"id": sid, "size_px": [round(float(np.linalg.norm(v[1] - v[0])), 1),
                                                round(float(np.linalg.norm(v[3] - v[0])), 1)],
                         "crop": sc["crops"].get(sid), "manual": sid in sc.get("manual", set()),
                         "slot": _sub_slot(sc, sid),
                         "pattern_name": (pat or {}).get("name") or ("own pattern" if pat else "not sketched yet"),
                         "problems": ["Teach the camera points to place this substrate's toolpath on the printer."]})
        info["scan"] = {"pixel_only": True, "substrates": subs, "timing": sc.get("timing"), "warnings": [] if subs else
                        ["No electrode arrays found. Check the lighting and focus on the Camera tab, or add the substrate by hand: Sketch → + Add a substrate, then click its 4 corners."],
                        "time": sc["time"], "scan_id": sc.get("scan_id"), "image": sc["image"],
                        "shown_scale": sc["shown_scale"], "stale": False}
    elif hub.align_scan:
        sc = hub.align_scan
        d = sc["result"].as_dict()
        for sub in d["substrates"]:
            sid = sub["id"]
            try:
                stt = _substrate_scrub(sid, force=True)
                bad = [_align_wording(b) for b in scrubmod.problems(stt, hub.machine, hub.guard.ref, hub.guard.floor)]
                plan = scrubmod.plan(stt)
                sub["plan"] = {k: plan[k] for k in ("rows", "hops", "scrub_mm", "est_s", "uncovered_pct")}
            except (scrubmod.ScrubError, HTTPException) as exc:
                bad = [str(getattr(exc, "detail", exc))]
            sub["problems"] = list(sub["warnings"]) + bad
            sub["crop"] = sc.get("crops", {}).get(sid)
            sub["manual"] = sid in sc.get("manual", set())
            sub["slot"] = _sub_slot(sc, sid)
            vm = _vs_master(sc, sid)
            sub["vs_master"] = None if vm is None else {k: vm[k] for k in
                                                        ("slot", "master_slot", "rotation_deg", "shift_mm", "step_mm", "spacing")}
            sub["bridges_from"] = _bridges_from(sid)
            mi = (sc.get("mount_info") or [None] * len(d["substrates"]))[_ids(sc).index(sid)]
            sub["mount"] = None if mi is None else {"source": mi["source"], **mi["match"].as_dict(),
                                                    "gcode_ready": _ref_ready()[0]}
            sub["gcode_from"] = ("reference G-code" if _ref_gcode() is not None and _ref_sketch() is None
                                 and _ref_ready()[0] and mi is not None
                                 else "plan")
            sub["glass_placed"] = sub.get("pattern_source") in ("reference", "glass")
            pat = st["patterns"].get(sid)
            sub["pattern_name"] = (((pat or {}).get("name") or "own pattern") + (" (on the glass)" if sub["glass_placed"] else "")
                                   ) if pat else ("Reference sketch (on the glass)" if sub["glass_placed"] else "Scrub tab sketch")
        info["scan"] = {**d, "time": sc["time"], "scan_id": sc.get("scan_id"), "image": sc["image"],
                        "timing": sc.get("timing"),
                        "shown_scale": sc["shown_scale"], "stale": sc.get("stale", False)}
    info["slot_map"] = _slot_map(hub.align_scan)
    return info


def _draw_alignment(img: Any, result: alignmod.ScanResult, box: tuple[float, float, float, float],
                    ppm: float, only: str | None = None, overview: bool = True,
                    slots: dict | None = None) -> Any:
    """Draw on a BGR printer view (see alignmod.printer_view: right = +X, up = +Y):
    each array as measured (green, red if it does not match its pattern), its
    placed toolpath (white scrub, gold hops), its bridges (red), and in the
    overview the labels, a 10 mm printer grid and the +X / +Y arrows."""
    import cv2
    import numpy as np

    from papa.ops.geometry import to_machine

    x0, x1, y0, y1 = box
    H, W = img.shape[:2]
    t = max(1, round(W / 1500)) if overview else 1
    st_patterns = _align_settings()["patterns"]

    def at(mm: Any) -> Any:
        m = np.asarray(mm, dtype=np.float64).reshape(-1, 2)
        return np.c_[(m[:, 0] - x0) * ppm, (y1 - m[:, 1]) * ppm]

    def view(mm: Any) -> Any:
        return np.round(at(mm) * 8).astype(np.int32)                       # 3 bits subpixel

    def local(pts: list[tuple[float, float]], p: alignmod.Placement) -> Any:
        return [to_machine(hub.machine.axes, p.origin_mm[0], p.origin_mm[1], x, y, p.rotation_deg)
                for x, y in pts]

    if overview:                                    # printer grid: thin every 10 mm, labelled every 50
        for gx in np.arange(np.ceil(x0 / 10) * 10, x1, 10):
            u = int(round((gx - x0) * ppm))
            major = abs(gx % 50) < 1e-6
            cv2.line(img, (u, 0), (u, H), (90, 90, 90) if major else (55, 55, 55), 1)
            if major:
                cv2.putText(img, f"X{gx:g}", (u + 3, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (150, 150, 150), t)
        for gy in np.arange(np.ceil(y0 / 10) * 10, y1, 10):
            v = int(round((y1 - gy) * ppm))
            major = abs(gy % 50) < 1e-6
            cv2.line(img, (0, v), (W, v), (90, 90, 90) if major else (55, 55, 55), 1)
            if major:
                cv2.putText(img, f"Y{gy:g}", (3, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (150, 150, 150), t)

    for p in result.placements:
        if only is not None and p.id != only:
            continue
        pattern = _pattern_of(p.id, result)
        try:
            plan = scrubmod.plan(alignmod.scrub_settings(_scrub_settings(), pattern, p))
            for sg in plan["segments"]:
                colour = (60, 190, 255) if sg["kind"] == "hop" else (255, 255, 255)
                cv2.polylines(img, [view(local([(sg["x0"], sg["y0"]), (sg["x1"], sg["y1"])], p))],
                              False, colour, 1, cv2.LINE_AA, shift=3)
            for b in plan["bridges"]:
                bx0, bx1 = b["cx"] - b["l"] / 2, b["cx"] + b["l"] / 2
                by0, by1 = b["cy"] - b["w"] / 2, b["cy"] + b["w"] / 2
                ring = local([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], p)
                cv2.polylines(img, [view(ring)], True, (60, 60, 255), t, cv2.LINE_AA, shift=3)
        except scrubmod.ScrubError:
            pass
        colour = (80, 220, 80) if not p.warnings else (60, 60, 255)
        cv2.polylines(img, [view(p.corners_mm)], True, colour, t, cv2.LINE_AA, shift=3)
        o = at(p.corners_mm[0])[0]
        cv2.circle(img, (int(o[0]), int(o[1])), 3 * t, colour, -1, cv2.LINE_AA)     # pattern origin
        if overview:
            q = at(p.corners_mm)
            sl = (slots or {}).get(p.id)
            cv2.putText(img, f"{p.id}{f' slot {sl}' if sl else ''}  {p.rotation_deg:+.2f} deg",
                        (int(q[:, 0].min()), int(q[:, 1].min()) - 8 * t),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55 * t, colour, t, cv2.LINE_AA)
    if overview:                                    # +X right and +Y up, exactly
        L = int(0.1 * W)
        ox, oy = int(0.04 * W), int(H - 0.06 * W)
        cv2.arrowedLine(img, (ox, oy), (ox + L, oy), (0, 0, 255), t + 1, tipLength=0.12)
        cv2.arrowedLine(img, (ox, oy), (ox, oy - L), (0, 200, 0), t + 1, tipLength=0.12)
        cv2.putText(img, "+X", (ox + L + 5 * t, oy + 5 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (0, 0, 255), t, cv2.LINE_AA)
        cv2.putText(img, "+Y", (ox - 8 * t, oy - L - 8 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (0, 200, 0), t, cv2.LINE_AA)
    return img


def _draw_mounts(img: Any, sc: dict | None, axes_fit: corrmod.PrinterAxes, box: tuple, ppm: float,
                 only: str | None = None) -> None:
    """Each substrate's glass outline (cyan, red ring on the dot corner) and the
    reference G-code moved onto it (orange), on a printer view."""
    import cv2
    import numpy as np

    if not sc or not sc.get("mount_info"):
        return
    x0, x1, y0, y1 = box
    c = corrmod.get_correction(sc["rgb"].shape[1::-1])
    gcode = _ref_gcode()

    def at(mm: Any) -> Any:
        m = np.asarray(mm, dtype=np.float64).reshape(-1, 2)
        return np.c_[(m[:, 0] - x0) * ppm, (y1 - m[:, 1]) * ppm]

    for i, info in enumerate(sc["mount_info"]):
        sid = _sid_at(sc, i)
        if info is None or (only and sid != only):
            continue
        mm = axes_fit.plate_to_mm(c.corrected_to_plate(np.asarray(info["corners_view"])))
        t = 1 if only else max(1, img.shape[1] // 1500)
        if gcode:
            try:
                _, segs = refmod.transform_gcode(gcode, info["match"].R, info["match"].t)
                for sg in segs:
                    if sg["cut"]:
                        p = np.round(at([[sg["x0"], sg["y0"]], [sg["x1"], sg["y1"]]]) * 8).astype(np.int32)
                        cv2.line(img, tuple(p[0]), tuple(p[1]), (30, 140, 255), 1, cv2.LINE_AA, shift=3)
            except refmod.ReferenceError:
                pass
        cv2.polylines(img, [np.round(at(mm) * 8).astype(np.int32)], True, (255, 220, 60), t, cv2.LINE_AA, shift=3)
        if info.get("red_view") is not None:
            r = at(axes_fit.plate_to_mm(c.corrected_to_plate(np.asarray([info["red_view"]]))))[0]
            cv2.circle(img, (int(r[0]), int(r[1])), 8 * t, (0, 0, 255), t + 1, cv2.LINE_AA)


def _scan_views(rgb: Any, result: alignmod.ScanResult, axes_fit: corrmod.PrinterAxes,
                sc: dict | None = None, closeup_px: int = 360) -> tuple[Any, dict[str, Any]]:
    """The overview and one close-up per substrate, both square to the printer."""
    import cv2
    import numpy as np

    box = alignmod.field_mm(result.photo_size, axes_fit)
    ppm = min(2400 / (box[1] - box[0]), 2400 / (box[3] - box[2]),
              1 / (corrmod.get_correction(result.photo_size)._step * axes_fit.mm_per_plate_px))
    over = cv2.cvtColor(alignmod.printer_view(rgb, axes_fit, box, ppm), cv2.COLOR_RGB2BGR)
    if sc is not None:
        sc["draw_map"] = ("printer", box, ppm)
    slots = {sid: k for sid, k in zip(_ids(sc), sc.get("slots") or []) if sid != f"S{k}"} if sc else {}
    over = _draw_alignment(over, result, box, ppm, slots=slots)
    _draw_mounts(over, sc, axes_fit, box, ppm)
    crops = {}
    for p in result.placements:
        c = np.asarray(p.corners_mm)
        (cx0, cy0), (cx1, cy1) = c.min(0), c.max(0)
        m = 0.3 * max(cx1 - cx0, cy1 - cy0)
        b = (cx0 - m, cx1 + m, cy0 - m, cy1 + m)
        k = closeup_px / (b[1] - b[0])
        img = cv2.cvtColor(alignmod.printer_view(rgb, axes_fit, b, k), cv2.COLOR_RGB2BGR)
        crops[p.id] = _draw_alignment(img, result, b, k, only=p.id, overview=False)
        _draw_mounts(crops[p.id], sc, axes_fit, b, k, only=p.id)
    return over, crops


def _code_rev() -> str:
    """The commit this server process started from (not what is on disk now)."""
    global _BOOT_REV
    if _BOOT_REV is None:
        try:
            _BOOT_REV = _git("rev-parse", "--short", "HEAD", timeout=5).strip() or "?"
        except Exception:                                        # noqa: BLE001
            _BOOT_REV = "?"
    return _BOOT_REV


_BOOT_REV: str | None = None


def _scan_photo(rgb: Any, save: bool, t_photo: float) -> dict:
    """Find the arrays in one photo and draw the result. With camera points
    each substrate is placed on the printer; without them the arrays are
    still found and numbered S1, S2, ... so they can be sketched."""
    params = ElectrodeParams.from_cfg(hub.cal.detection.get("electrodes"))
    sc: dict[str, Any] = {"rgb": rgb, "manual": set(), "time": time.strftime("%H:%M:%S")}
    t = time.monotonic()
    if not corrmod.supported(rgb.shape[1::-1]):
        raise HTTPException(400, f"no lens calibration for {rgb.shape[1]} x {rgb.shape[0]} photos")
    view = _view_image(sc)
    t_corr = time.monotonic() - t
    t = time.monotonic()
    sc["views"] = alignmod.find(rgb, params, corrected=view)
    if not sc["views"] and params != ElectrodeParams():
        # detector settings saved on this machine found nothing: try the built-in ones
        sc["views"] = alignmod.find(rgb, ElectrodeParams(), corrected=view)
    sc["views"] = _by_slot(sc["views"])          # S1, S2, ... follow the slot numbers
    t_find = time.monotonic() - t
    t = time.monotonic()
    _render_scan(sc)
    t_draw = time.monotonic() - t
    t = time.monotonic()
    if save:
        _save_scan(sc)
    sc["timing"] = {"photo": round(t_photo, 1), "straighten": round(t_corr, 1), "find": round(t_find, 1),
                    "draw": round(t_draw, 1), "save": round(time.monotonic() - t, 1), "code": _code_rev(),
                    "size": f"{view.shape[1]}x{view.shape[0]}"}
    return sc


def _jpeg(bgr: Any, q: int = 85) -> str:
    import base64

    import cv2

    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


GLASS_MM = 25.0          # the glass substrate is 25 x 25 mm (the electrode array on it is smaller)


def _glass_mm() -> float:
    return float(((_ref_cfg() or {}).get("placement") or {}).get("size") or GLASS_MM)


def _on_glass(own: dict | None) -> bool:
    """An own pattern belongs on the glass if it was drawn on the glass, or
    if its area is the glass's size (a sketch of the whole glass square)."""
    if not own:
        return True
    if own.get("frame") == "glass":
        return True
    a, g = own.get("area") or {}, _glass_mm()
    return abs(float(a.get("w", 0)) - g) < 0.5 and abs(float(a.get("h", 0)) - g) < 0.5


def _glass_placements(sc: dict, result: alignmod.ScanResult) -> None:
    """Every substrate whose glass corners are known (set by hand, or
    estimated from its array through the reference) is sketched and run on
    its glass: the sketch covers the whole 25 x 25 mm glass with (0, 0) at
    its top-left corner, and the array is wherever it is on that glass.
    Placed by the glass-vs-reference match when there is a reference, else
    by the glass corners themselves."""
    import numpy as np

    from papa.ops.geometry import axis_matrix

    sk, r = _ref_sketch(), _ref_cfg()
    st = _align_settings()
    bx, by = axis_matrix(hub.machine.axes)
    axes_fit, _ = _camera_axes()
    G = _glass_mm()
    mounts = sc.get("mounts") or []
    corr_ = corrmod.get_correction(sc["rgb"].shape[1::-1])
    for i, p in enumerate(result.placements):
        mi = (sc.get("mount_info") or [None] * len(result.placements))[i]
        mv = mounts[i] if i < len(mounts) else None
        own = st["patterns"].get(p.id)
        if p.id not in sc.get("mount_manual", set()) or _master().get("array_mm"):
            continue                            # mounts are identical: the array, not the glass, places the path
        if (mi is None and mv is None) or not _on_glass(own):
            continue                            # no glass known, or an own sketch drawn on the array
        area = (own or sk or {"area": {"w": G, "h": G}})["area"]
        w, h = float(area["w"]), float(area["h"])
        if mi is not None and r.get("placement"):
            mt = mi["match"]
            g = refmod.glass_placement(r["placement"], mt, bx, by)
            c, origin, rot, rms = np.asarray(g["corners"]), g["origin"], g["rotation_deg"], mt.rms_mm
            warns = list(mt.warnings) + g["warnings"]
            lim = float(st["max_rotation_deg"])
            if abs(mt.rotation_deg) > lim and not mt.red_found:
                warns.append(f"Glass turned {mt.rotation_deg:+.1f} deg from the reference, more than {lim:g} deg.")
        elif axes_fit is not None:
            glass_mm = axes_fit.plate_to_mm(corr_.corrected_to_plate(np.asarray(mv, np.float64)))
            q = alignmod.place(p.id, hub.machine.axes, glass_mm, {"area": {"w": G, "h": G}}, st)
            c, origin, rot, rms = np.asarray(q.corners_mm), q.origin_mm, q.rotation_deg, 0.0
            warns = [w_.replace("pattern is", "the glass is") for w_ in q.warnings]
        else:
            continue
        mw = float((np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2)
        mh = float((np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2)
        result.placements[i] = alignmod.Placement(
            p.id, c.tolist(), c.mean(0).tolist(), origin, rot, [mw, mh], [w, h], [mw - w, mh - h], rms, warns)
        result.pattern_source[p.id] = "glass" if (own or sk is None) else "reference"


def _pattern_of(sid: str, result: alignmod.ScanResult | None = None) -> dict:
    """The pattern a placed substrate runs: its own, else the reference sketch
    (when placed on its glass), else the Scrub tab's."""
    own = _align_settings()["patterns"].get(sid)
    if own:
        return own
    res = result or (hub.align_scan or {}).get("result")
    if res is not None and res.pattern_source.get(sid) == "reference" and _ref_sketch() is not None:
        sk = _ref_sketch()
        return {"name": sk.get("name") or "reference sketch", "area": sk["area"], "bridges": sk["bridges"]}
    if res is not None and res.pattern_source.get(sid) == "glass":
        return {"name": "glass (no bridges sketched yet)", "area": {"w": _glass_mm(), "h": _glass_mm()},
                "bridges": [], "frame": "glass"}
    return _default_pattern()


# ---------- slots: fixed numbers for the holder positions on the plate ----------

def _slot_txt(sc: dict, sid: str) -> str:
    k = _sub_slot(sc, sid) if sc.get("views") is not None else None
    return f", slot {k}" if k else ""


def _slots_file() -> Path:
    return STATE_DIR / "slots.json"


def _slots() -> dict | None:
    """The holder grid: {rows, cols, corners} with corners the grid's outer
    corners (top-left, top-right, bottom-right, bottom-left) in the
    straightened camera view. The camera is fixed, so it is set once."""
    import json

    try:
        sl = json.loads(_slots_file().read_text())
    except (OSError, ValueError):
        return None
    if not sl.get("corners") or len(sl["corners"]) != 4:
        return None
    sl["corners"] = _untwist(sl["corners"])
    return sl


def _crosses(a: Any, b: Any, c: Any, d: Any) -> bool:
    """Segments ab and cd cross."""
    def side(p: Any, q: Any, r: Any) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def _untwist(corners: Any) -> list:
    """Four grid corners as a simple quadrilateral in the clicked order's sense:
    if the last two were given the other way round (top-left, top-right,
    bottom-left, bottom-right, i.e. in reading order) they are swapped back."""
    c = [list(map(float, p)) for p in corners]
    if _crosses(c[1], c[2], c[3], c[0]):      # e.g. TL, TR, BL, BR (reading order): last two reversed
        c[2], c[3] = c[3], c[2]
    elif _crosses(c[0], c[1], c[2], c[3]):    # e.g. TL, BR, TR, BL: middle two reversed
        c[1], c[2] = c[2], c[1]
    return c


def _screen_order(pts: Any) -> Any:
    """Clicked corners in any order -> top-left, top-right, bottom-right,
    bottom-left as seen on the picture (image y grows downward)."""
    import numpy as np

    p = np.asarray(pts, np.float64)
    m = p.mean(0)
    ang = np.arctan2(p[:, 1] - m[1], p[:, 0] - m[0])       # clockwise on screen
    p = p[np.argsort(ang)]
    k = int(np.argmin(p[:, 0] + p[:, 1]))                   # top-left: smallest x + y
    return np.roll(p, -k, axis=0)


def _slot_of_views(views: list, sl: dict | None = None) -> list[int | None]:
    """Slot number (1 = top-left, reading left to right, then down) of each
    array's centre, or None outside the grid."""
    import cv2
    import numpy as np

    sl = sl if sl is not None else _slots()
    if not sl:
        return [None] * len(views)
    rows, cols = int(sl["rows"]), int(sl["cols"])
    H = cv2.getPerspectiveTransform(np.float32(sl["corners"]),
                                    np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]))
    out: list[int | None] = []
    for v in views:
        u, w = cv2.perspectiveTransform(np.float64([[np.asarray(v, np.float64).mean(0)]]), H)[0, 0]
        if -0.25 <= u <= cols + 0.25 and -0.25 <= w <= rows + 0.25:
            c, r = min(cols - 1, max(0, int(u))), min(rows - 1, max(0, int(w)))
            out.append(r * cols + c + 1)
        else:
            out.append(None)
    return out


def _by_slot(views: list) -> list:
    slots = _slot_of_views(views)
    if not any(s is not None for s in slots):
        return views
    order = sorted(range(len(views)), key=lambda i: (slots[i] is None, slots[i] or 0, i))
    return [views[i] for i in order]


def _ids(sc: dict) -> list[str]:
    """Each array's name. With a slot grid, a substrate is named after its
    slot (one substrate in slot 6 is S6); one outside the grid gets the next
    number after the grid's last slot. Without a grid: S1, S2, ... in order."""
    views = sc.get("views") or []
    sl = sc.get("slots")
    if sl is None or len(sl) != len(views):
        sl = _slot_of_views(views)
    if not any(k is not None for k in sl):
        return [f"S{i + 1}" for i in range(len(views))]
    g = _slots() or {"rows": 0, "cols": 0}
    nxt = max(int(g["rows"]) * int(g["cols"]), max(k for k in sl if k is not None))
    out, used = [], set()
    for k in sl:
        if k is None or k in used:
            nxt += 1
            k = nxt
        used.add(k)
        out.append(f"S{k}")
    return out


def _sid_at(sc: dict, i: int) -> str:
    return _ids(sc)[i]


def _sub_slot(sc: dict, sid: str) -> int | None:
    ids = _ids(sc)
    if sid not in ids:
        return None
    sl = sc.get("slots")
    i = ids.index(sid)
    return sl[i] if sl and 0 <= i < len(sl) else None


def _slot_cell_view(sc: dict, i: int) -> Any:
    """The 4 corners (view px) of the slot the i-th array sits in, or None."""
    import cv2
    import numpy as np

    sl, slots = _slots(), sc.get("slots") or []
    if not sl or i >= len(slots) or slots[i] is None:
        return None
    rows, cols = int(sl["rows"]), int(sl["cols"])
    r, c = divmod(slots[i] - 1, cols)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]), np.float32(sl["corners"]))
    return cv2.perspectiveTransform(np.float64([[[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]]]), H)[0]


def _view_to_drawn(sc: dict, pts: Any) -> Any:
    """Straightened-view pixels -> pixels of the drawn scan picture."""
    import numpy as np

    pts = np.asarray(pts, np.float64)
    dm = sc.get("draw_map")
    if not dm or dm[0] == "view":
        return pts
    _, box, ppm = dm
    axes_fit, _ = _camera_axes()
    c = corrmod.get_correction(sc["rgb"].shape[1::-1])
    mm = axes_fit.plate_to_mm(c.corrected_to_plate(pts))
    return np.c_[(mm[:, 0] - box[0]) * ppm - 0.5, (box[3] - mm[:, 1]) * ppm - 0.5]


def _drawn_to_view(sc: dict, pts: Any) -> Any:
    import numpy as np

    pts = np.asarray(pts, np.float64)
    dm = sc.get("draw_map")
    if not dm or dm[0] == "view":
        return pts
    _, box, ppm = dm
    axes_fit, _ = _camera_axes()
    c = corrmod.get_correction(sc["rgb"].shape[1::-1])
    mm = np.c_[box[0] + (pts[:, 0] + 0.5) / ppm, box[3] - (pts[:, 1] + 0.5) / ppm]
    return (axes_fit.mm_to_plate(mm) - c._origin) / c._step


def _draw_slots(sc: dict, drawn: Any) -> None:
    """The holder grid and its slot numbers on the scan picture."""
    import cv2
    import numpy as np

    sl = _slots()
    if not sl:
        return
    rows, cols = int(sl["rows"]), int(sl["cols"])
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]),
                                    np.float32(sl["corners"]))

    def grid(uv: Any) -> Any:
        return _view_to_drawn(sc, cv2.perspectiveTransform(np.float64([uv]), H)[0])

    t = max(1, drawn.shape[1] // 1200)
    colour = (230, 200, 60)                      # BGR: light blue-cyan
    for r in range(rows + 1):
        p = grid([[0, r], [cols, r]])
        cv2.line(drawn, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), colour, t, cv2.LINE_AA)
    for c in range(cols + 1):
        p = grid([[c, 0], [c, rows]])
        cv2.line(drawn, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), colour, t, cv2.LINE_AA)
    cell = float(np.linalg.norm(grid([[0, 0], [1, 0]])[1] - grid([[0, 0], [1, 0]])[0]))
    fs = max(0.6, cell / 110)
    for r in range(rows):
        for c in range(cols):
            p = grid([[c + 0.12, r + 0.3]])[0]
            txt = str(r * cols + c + 1)
            cv2.putText(drawn, txt, tuple(np.round(p).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0),
                        4 * t, cv2.LINE_AA)
            cv2.putText(drawn, txt, tuple(np.round(p).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, fs, colour,
                        2 * t, cv2.LINE_AA)


# ---------- master path: one calibrated automation, moved to every slot ----------

def _master_file() -> Path:
    return STATE_DIR / "master.json"


_MASTER_CACHE: dict = {}


def _master() -> dict:
    """The saved state (a fresh copy each call). Read from disk only when the
    file has changed: many calls per request on the Pi's SD card made every
    slider move and bridge nudge slow."""
    import json

    f = _master_file()
    try:
        st = f.stat()
        key = (str(f), st.st_mtime_ns, st.st_size)
        if _MASTER_CACHE.get("key") != key:
            _MASTER_CACHE.update(key=key, text=f.read_text())
        m = json.loads(_MASTER_CACHE["text"])
    except (OSError, ValueError):
        return {}
    if "reg_undo" in m:                     # older saves kept the undo history in here: move it out once
        stack = m.pop("reg_undo") or []
        _undo_save((_undo_load() + list(stack))[-REG_UNDO_MAX:])
        _save_master(m)
    return m


def _undo_file() -> Any:
    return _master_file().with_name("reg_undo.json")


def _undo_load() -> list:
    import json

    try:
        return list(json.loads(_undo_file().read_text()) or [])
    except (OSError, ValueError):
        return []


def _undo_save(stack: list) -> None:
    import json

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _undo_file().with_suffix(".tmp")
    tmp.write_text(json.dumps(stack))
    tmp.replace(_undo_file())


def _save_master(m: dict) -> None:
    import json

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _master_file().with_suffix(".tmp")
    tmp.write_text(json.dumps(m))
    tmp.replace(_master_file())


def _master_pattern() -> dict | None:
    sk = _master().get("sketch")
    if not sk or not sk.get("bridges"):
        return None
    return {"name": sk.get("name") or "master bridges", "area": dict(sk["area"]),
            "bridges": [dict(b) for b in sk["bridges"]], "master": True}


def _default_pattern() -> dict:
    """What a substrate runs unless its bridges were changed for it: the
    master bridges, else the Scrub tab sketch."""
    return _master_pattern() or _scrub_tab_pattern()


def _spacing(sc: dict | None) -> tuple[Any, Any, str]:
    """Distance from one mount to the next: (one column, one row) in printer mm,
    and where it comes from. Measured values entered for the master win;
    until then the camera's view of the slot grid."""
    sp = _master().get("spacing") or {}
    if sp.get("col") is not None or sp.get("row") is not None:
        return sp.get("col"), sp.get("row"), "entered"
    sm = _slot_map(sc) if sc else None
    if sm and ("col_step_mm" in sm):
        return sm.get("col_step_mm"), sm.get("row_step_mm"), "camera grid"
    return None, None, "none"


def _vs_master(sc: dict, sid: str) -> dict | None:
    """Where this substrate's array is compared with where the master array
    would be in this slot (the master's array moved by the mount spacing):
    its turn and X/Y shift, and the transform new = R (master + step) + t."""
    import numpy as np

    m = _master()
    if not m.get("array_mm") or m.get("slot") is None or sc is None or sc.get("result") is None:
        return None
    k = _sub_slot(sc, sid)
    sl = _slots()
    axes_fit, _ = _camera_axes()
    if k is None or not sl or axes_fit is None:
        return None
    col, row, src = _spacing(sc)
    cols = int(sl["cols"])
    r0, c0 = divmod(int(m["slot"]) - 1, cols)
    r1, c1 = divmod(k - 1, cols)
    if (c1 != c0 and col is None) or (r1 != r0 and row is None):
        return None
    step = (c1 - c0) * np.asarray(col or [0, 0], float) + (r1 - r0) * np.asarray(row or [0, 0], float)
    expected = np.asarray(m["array_mm"], float) + step
    c = corrmod.get_correction(sc["rgb"].shape[1::-1])
    view = np.asarray(sc["views"][_sid_index(sc, sid)], float)
    measured = alignmod.local_order(hub.machine.axes, axes_fit.plate_to_mm(c.corrected_to_plate(view)))
    side = float(np.linalg.norm(expected[1] - expected[0]))
    mt = refmod.match(expected, 0, measured, None, side, 1e9)
    shift = measured.mean(0) - expected.mean(0)
    return {"slot": k, "master_slot": int(m["slot"]), "step_mm": step.round(3).tolist(), "spacing": src,
            "rotation_deg": round(mt.rotation_deg, 3), "shift_mm": shift.round(3).tolist(),
            "expected_mm": expected.round(3).tolist(), "measured_mm": measured.round(3).tolist(),
            "R": mt.R, "t": mt.t + mt.R @ step}


def _bridges_from(sid: str) -> str:
    if _align_settings()["patterns"].get(sid):
        return "own"
    return "master" if _master_pattern() else "scrub tab"


@app.get("/api/master")
def master_get() -> dict:
    m = _master()
    col, row, src = _spacing(hub.align_scan)
    return {"slot": m.get("slot"), "sid": m.get("sid"), "time": m.get("time"),
            "array_mm": m.get("array_mm"), "sketch": m.get("sketch"),
            "gcode_name": m.get("gcode_name"), "gcode_lines": len((m.get("gcode") or "").splitlines()),
            "spacing": {"col": col, "row": row, "source": src},
            "ready": bool(m.get("array_mm") and (m.get("gcode") or m.get("sketch")))}


@app.post("/api/master")
def master_set(payload: dict) -> dict:
    """Set up the master path. One of:
    from: "S3"   the master automation was done on this substrate: record its
                 slot and array corners (from the last scan) and, if it has
                 its own bridges, those as the master bridges;
    sketch: {...} master bridges (bridge-sketcher file, mm from the array's top-left);
    gcode: "...", name   the calibrated G-code of the master automation;
    spacing: {col: [x, y], row: [x, y]}   measured distance between mounts (mm),
             or null to use the camera's slot grid;
    clear: "all" | "gcode" | "sketch" | "spacing"."""
    import numpy as np

    m = _master()
    if payload.get("clear"):
        what = payload["clear"]
        if what == "all":
            m = {}
        elif what in ("gcode", "sketch", "spacing"):
            m.pop(what, None)
            if what == "gcode":
                m.pop("gcode_name", None)
    elif payload.get("from"):
        sid = str(payload["from"])
        sc = _scan_or_400()
        i = _sid_index(sc, sid)
        axes_fit, _ = _camera_axes()
        if axes_fit is None:
            raise HTTPException(400, "Teach the camera points first: the master's array is recorded in printer mm.")
        k = _sub_slot(sc, sid)
        if k is None:
            raise HTTPException(400, f"{sid} is not in a slot: set the slot grid first.")
        c = corrmod.get_correction(sc["rgb"].shape[1::-1])
        arr = alignmod.local_order(hub.machine.axes,
                                   axes_fit.plate_to_mm(c.corrected_to_plate(np.asarray(sc["views"][i], float))))
        m.update({"slot": k, "sid": sid, "array_mm": arr.round(4).tolist(),
                  "time": time.strftime("%Y-%m-%d %H:%M")})
        own = _align_settings()["patterns"].get(sid)
        if own:
            m["sketch"] = {"name": own.get("name") or f"{sid} bridges", "area": dict(own["area"]),
                           "bridges": [dict(b) for b in own["bridges"]]}
    elif payload.get("sketch") is not None:
        try:
            sk = refmod.clean_sketch(payload["sketch"])
        except refmod.ReferenceError as exc:
            raise HTTPException(400, str(exc)) from exc
        m["sketch"] = {"name": str(payload.get("name") or sk.get("name") or "master bridges"),
                       "area": sk["area"], "bridges": sk["bridges"]}
    elif payload.get("gcode") is not None:
        text = str(payload["gcode"])
        try:
            refmod.transform_gcode(text)            # refuses files that cannot be moved safely
        except refmod.ReferenceError as exc:
            raise HTTPException(400, str(exc)) from exc
        m["gcode"], m["gcode_name"] = text, str(payload.get("name") or "master.gcode")
    elif "spacing" in payload:
        sp = payload["spacing"]
        if sp is None:
            m.pop("spacing", None)
        else:
            try:
                m["spacing"] = {k: (None if sp.get(k) in (None, "") else [float(sp[k][0]), float(sp[k][1])])
                                for k in ("col", "row")}
            except (TypeError, ValueError, IndexError, AttributeError) as exc:
                raise HTTPException(400, "spacing: col and row as [x, y] in mm") from exc
    else:
        raise HTTPException(400, "send from, sketch, gcode, spacing or clear")
    _save_master(m)
    if hub.align_scan:
        _render_scan(hub.align_scan)
    return {"master": master_get(), **_align_info()}


def _slot_map(sc: dict | None) -> dict | None:
    """The holder grid for the GUI's slot map: every slot with the substrate
    found in it (if any) and, with camera points, its centre on the printer
    and the X/Y step from one slot to the next."""
    import cv2
    import numpy as np

    sl = _slots()
    if not sl:
        return None
    rows, cols = int(sl["rows"]), int(sl["cols"])
    owner = {}
    if sc and sc.get("views") is not None:
        for i, k in enumerate(sc.get("slots") or []):
            if k is not None and k not in owner:
                owner[k] = _sid_at(sc, i)
    centres = None
    axes_fit, _ = _camera_axes()
    if axes_fit is not None and sc is not None:
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]),
                                        np.float32(sl["corners"]))
        uv = np.float64([[[c + 0.5, r + 0.5] for r in range(rows) for c in range(cols)]])
        view = cv2.perspectiveTransform(uv, H)[0]
        c = corrmod.get_correction(sc["rgb"].shape[1::-1])
        centres = axes_fit.plate_to_mm(c.corrected_to_plate(view))
    cells = []
    for r in range(rows):
        for cc in range(cols):
            k = r * cols + cc + 1
            cells.append({"slot": k, "row": r + 1, "col": cc + 1, "sid": owner.get(k),
                          "centre_mm": None if centres is None else [round(float(v), 3) for v in centres[k - 1]]})
    out = {"rows": rows, "cols": cols, "cells": cells}
    if centres is not None:
        g = centres.reshape(rows, cols, 2)
        out["col_step_mm"] = [round(float(v), 3) for v in (g[:, 1:] - g[:, :-1]).reshape(-1, 2).mean(0)] if cols > 1 else None
        out["row_step_mm"] = [round(float(v), 3) for v in (g[1:] - g[:-1]).reshape(-1, 2).mean(0)] if rows > 1 else None
    return out


@app.get("/api/align/slots/gcode")
def align_slots_gcode(source: str, targets: str, z: float | None = None) -> Response:
    """One substrate's toolpath (the template) repeated on other slots: its
    G-code shifted in X and Y by the distance from its slot to each target
    slot, run one slot after the other. targets: slot numbers, comma separated."""
    import numpy as np

    sc = _scan_or_400()
    sm = _slot_map(sc)
    if not sm:
        raise HTTPException(400, "Set the slot grid first (Slots → Set slot grid).")
    if "col_step_mm" not in sm:
        raise HTTPException(400, "Teach the camera points first: the slot shifts are in printer mm.")
    src_slot = _sub_slot(sc, source)
    if src_slot is None:
        raise HTTPException(400, f"{source} is not inside the slot grid.")
    try:
        want = [int(v) for v in targets.split(",") if v.strip()]
    except ValueError as exc:
        raise HTTPException(400, "targets: slot numbers like 1,2,5") from exc
    n = sm["rows"] * sm["cols"]
    if not want or any(not 1 <= k <= n for k in want):
        raise HTTPException(400, f"Slots must be 1 to {n}.")
    base = align_substrate_gcode(source, z).body.decode()
    centre = {c["slot"]: np.asarray(c["centre_mm"]) for c in sm["cells"]}
    parts = [f"; PAPA: template {source} (slot {src_slot}) repeated on slots {', '.join(map(str, want))}",
             f"; one column = X{sm['col_step_mm'][0]:+.3f} Y{sm['col_step_mm'][1]:+.3f} mm" if sm.get("col_step_mm") else "",
             f"; one row = X{sm['row_step_mm'][0]:+.3f} Y{sm['row_step_mm'][1]:+.3f} mm" if sm.get("row_step_mm") else ""]
    for k in want:
        d = centre[k] - centre[src_slot]
        head = f"\n; ===== slot {k}: template shifted X{d[0]:+.3f} Y{d[1]:+.3f} mm ====="
        try:
            text, _ = refmod.transform_gcode(base, None, d, header=head)
        except refmod.ReferenceError as exc:
            raise HTTPException(400, str(exc)) from exc
        parts.append(text)
    name = f"slots_{'-'.join(map(str, want))}_from_{source}.gcode"
    return Response("\n".join(p for p in parts if p) + "\n", media_type="text/plain",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/align/slots")
def align_slots_get() -> dict:
    return {"slots": _slots(), "drawn": _slots_drawn_frac()}


def _slots_drawn_frac() -> list | None:
    """The grid's 4 outer corners as fractions of the drawn scan picture
    (top-left, top-right, bottom-right, bottom-left), for dragging them."""
    sl, sc = _slots(), hub.align_scan
    if not sl or not sc or sc.get("drawn") is None:
        return None
    dh, dw = sc["drawn"].shape[:2]
    p = _view_to_drawn(sc, sl["corners"])
    return [[round(float(x) / dw, 5), round(float(y) / dh, 5)] for x, y in p]


@app.post("/api/align/slots")
def align_slots_set(payload: dict) -> dict:
    """Set the holder grid once: rows, cols and its 4 outer corners clicked
    on the scan picture (as fractions of the shown picture, top-left,
    top-right, bottom-right, bottom-left), or {clear: true}."""
    import json

    import numpy as np

    if payload.get("clear"):
        _slots_file().unlink(missing_ok=True)
    else:
        rows, cols = int(payload.get("rows") or 0), int(payload.get("cols") or 0)
        if not (1 <= rows <= 20 and 1 <= cols <= 20):
            raise HTTPException(400, "Rows and columns must be 1 to 20.")
        old = _slots()
        if payload.get("points"):
            sc = _scan_or_400()
            pts = np.asarray(payload["points"], np.float64)
            if pts.shape != (4, 2):
                raise HTTPException(400, "Click the 4 outer corners of the holder grid.")
            dh, dw = sc["drawn"].shape[:2]
            corners = _drawn_to_view(sc, _screen_order(pts * [dw, dh])).round(2).tolist()
        elif old:
            corners = old["corners"]
        else:
            raise HTTPException(400, "Click the 4 outer corners of the holder grid on the scan first.")
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        _slots_file().write_text(json.dumps({"rows": rows, "cols": cols, "corners": corners}))
    if hub.align_scan:
        _render_scan(hub.align_scan)
    return {"slots": _slots(), "drawn": _slots_drawn_frac(), **_align_info()}


def _render_scan(sc: dict) -> None:
    """(Re)place and (re)draw a scan from its photo and its arrays' corners,
    after a scan, a corner edit or an added substrate."""
    import cv2
    import numpy as np

    rgb, views = sc["rgb"], sc["views"]
    axes_fit, _ = _camera_axes()
    sc["stale"] = False
    sc["slots"] = _slot_of_views(views)
    _mounts(sc)
    if axes_fit is not None:
        result = alignmod.place_views(views, rgb.shape[1::-1], hub.machine.axes, axes_fit,
                                      _align_settings(), _default_pattern(), ids=_ids(sc))
        _glass_placements(sc, result)
        drawn, closeups = _scan_views(rgb, result, axes_fit, sc)    # square to the printer's X and Y
        sc["result"], sc["drawn"] = result, drawn
        sc["crops"] = {sid: _jpeg(img, 88) for sid, img in closeups.items()}
    else:
        drawn = cv2.cvtColor(_view_image(sc), cv2.COLOR_RGB2BGR)
        base = drawn.copy()
        t = max(1, drawn.shape[1] // 1200)
        crops = {}
        for n, (sid, v) in enumerate(zip(_ids(sc), views), 1):
            colour = (255, 170, 60) if sid in sc["manual"] else (80, 220, 80)
            (x0, y0), (x1, y1) = v.min(0), v.max(0)
            m = 0.3 * max(x1 - x0, y1 - y0)
            X0, Y0 = int(max(0, x0 - m)), int(max(0, y0 - m))
            X1, Y1 = int(min(base.shape[1], x1 + m)), int(min(base.shape[0], y1 + m))
            k = 360 / max(1, X1 - X0)
            crop = cv2.resize(base[Y0:Y1, X0:X1], (360, max(1, round((Y1 - Y0) * k))), interpolation=cv2.INTER_CUBIC)
            cv2.polylines(crop, [np.round((v - [X0, Y0]) * k * 8).astype(np.int32)], True, colour, 1,
                          cv2.LINE_AA, shift=3)
            crops[sid] = _jpeg(crop, 88)
            cv2.polylines(drawn, [np.round(v * 8).astype(np.int32)], True, colour, t, cv2.LINE_AA, shift=3)
            cv2.circle(drawn, tuple(np.round(v[0]).astype(int)), 3 * t, colour, -1, cv2.LINE_AA)
            slot = (sc.get("slots") or [None] * n)[n - 1]
            cv2.putText(drawn, sid if slot is None or sid == f"S{slot}" else f"{sid} slot {slot}", (int(x0), int(y0) - 8 * t),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8 * t, colour,
                        2 * t, cv2.LINE_AA)
        sc["result"], sc["drawn"], sc["crops"] = None, drawn, crops
        sc["draw_map"] = ("view",)
    _draw_slots(sc, sc["drawn"])
    w = sc["drawn"].shape[1]
    out_w = min(1600, w)
    small = cv2.resize(sc["drawn"], (out_w, round(sc["drawn"].shape[0] * out_w / w)), interpolation=cv2.INTER_AREA)
    sc["image"], sc["shown_scale"] = _jpeg(small), out_w / w
    try:
        _persist_scan(sc)
    except Exception as exc:                                     # noqa: BLE001
        print(f"could not keep the scan for a restart: {exc}", flush=True)


def _last_scan_dir() -> Path:
    return STATE_DIR / "scans" / "last"


def _persist_scan(sc: dict) -> None:
    """Keep the live scan (photo, arrays, hand-set corners) on disk, so a
    server restart or a software update does not lose it."""
    import json

    import cv2
    import numpy as np

    d = _last_scan_dir()
    d.mkdir(parents=True, exist_ok=True)
    if sc.get("_kept_photo") is not id(sc["rgb"]):
        tmp = d / "photo.tmp.jpg"
        cv2.imwrite(str(tmp), cv2.cvtColor(sc["rgb"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 97])
        tmp.replace(d / "photo.jpg")
        sc["_kept_photo"] = id(sc["rgb"])
    state = {"views": [np.asarray(v).tolist() for v in sc["views"]], "manual": sorted(sc.get("manual", set())),
             "mounts": [None if m is None else np.asarray(m).tolist() for m in sc.get("mounts", [])],
             "mount_manual": sorted(sc.get("mount_manual", set())), "time": sc.get("time"),
             "scan_id": sc.get("scan_id"), "timing": sc.get("timing")}
    (d / "state.tmp.json").write_text(json.dumps(state))
    (d / "state.tmp.json").replace(d / "state.json")


def _restore_scan() -> None:
    """Bring back the last scan after a restart (see _persist_scan)."""
    import json

    import cv2
    import numpy as np

    d = _last_scan_dir()
    if hub.align_scan or not (d / "state.json").is_file() or not (d / "photo.jpg").is_file():
        return
    try:
        st = json.loads((d / "state.json").read_text())
        bgr = cv2.imread(str(d / "photo.jpg"))
        if bgr is None:
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sc: dict[str, Any] = {"rgb": rgb, "_kept_photo": id(rgb), "manual": set(st.get("manual") or []),
                              "time": st.get("time") or "", "scan_id": st.get("scan_id"), "timing": st.get("timing"),
                              "views": [np.asarray(v, np.float64) for v in st.get("views") or []],
                              "mounts": [None if m is None else np.asarray(m, np.float64) for m in st.get("mounts") or []],
                              "mount_manual": set(st.get("mount_manual") or [])}
        if sc["views"] and not sc["manual"]:
            # a scan saved before duplicate finds were dropped: drop them now
            joined = alignmod.join_split(sc["views"])
            if len(joined) < len(sc["views"]) and not sc["mount_manual"]:
                sc["views"], sc["mounts"] = joined, [None] * len(joined)
        _render_scan(sc)
        hub.align_scan = sc
        print(f"restored scan #{st.get('scan_id')} from before the restart", flush=True)
    except Exception as exc:                                     # noqa: BLE001
        print(f"could not restore the last scan: {exc}", flush=True)


def _save_scan(sc: dict) -> None:
    import json

    import cv2

    d, n = _next_scan_dir()
    cv2.imwrite(str(d / "original.jpg"), cv2.cvtColor(sc["rgb"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(d / "scan.jpg"), sc["drawn"], [cv2.IMWRITE_JPEG_QUALITY, 85])
    out = {"scan_id": n, "corrected_view_corners": {sid: v.round(2).tolist()
                                                     for sid, v in zip(_ids(sc), sc["views"])}}
    if sc.get("result") is not None:
        out.update(sc["result"].as_dict())
    (d / "alignment.json").write_text(json.dumps(out, indent=2))
    sc["scan_id"] = n


async def _grab_rgb() -> Any:
    """One full-size RGB frame, from this Pi's camera or the camera host."""
    import cv2
    import numpy as np

    base = _camera_host()
    if not base:
        return await asyncio.to_thread(lambda: hub.camera.still(corrmod.SENSOR_SIZE))
    try:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.get(base + "/api/camera/snapshot", params={"width": 4056})
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"camera host {base} is unreachable ({type(exc).__name__})") from exc
    if r.status_code != 200:
        raise HTTPException(502, f"camera host answered {r.status_code}")
    bgr = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------- camera tracking: follow the camera if it has been nudged ----------
# The camera points are photo px of one camera position. Each new photo is lined up
# with a reference photo on the bed plate (fixed holes, edges); if the whole view
# has moved, the camera points move with it, so the mapping keeps holding.

CAM_TRACK_MIN_PX = 3.0       # smaller shifts are noise
CAM_TRACK_MIN_RESP = 0.25    # below this the match is not trusted: nothing is changed


def _cam_ref_file() -> Path:
    return _master_file().with_name("camera_ref.png")


def _cam_small(rgb: Any) -> Any:
    import cv2
    import numpy as np

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.resize(g, (1014, 760), interpolation=cv2.INTER_AREA)


def _cam_save_ref(rgb: Any) -> None:
    import cv2
    import numpy as np

    cv2.imwrite(str(_cam_ref_file()), np.clip(_cam_small(rgb), 0, 255).astype(np.uint8))


def _cam_shift(rgb: Any) -> tuple[float, float, float] | None:
    """(dx, dy, confidence) in full photo px from the reference to this photo,
    measured on the plate (whole frame, windowed), or None without a reference."""
    import cv2
    import numpy as np

    f = _cam_ref_file()
    if not f.exists():
        return None
    ref = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    if ref is None:
        return None
    cur = _cam_small(rgb)
    ref = ref.astype(np.float32)
    if ref.shape != cur.shape:
        return None
    k = rgb.shape[1] / cur.shape[1]
    win = cv2.createHanningWindow(cur.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ref, cur, win)
    # the whole view must have moved the same way (a nudge). If the four quarters
    # disagree, the camera turned or tilted: no shift fixes that, so confidence 0.
    H, W = cur.shape
    qs = []
    for y0, x0 in ((0, 0), (0, W // 2), (H // 2, 0), (H // 2, W // 2)):
        a, c = ref[y0:y0 + H // 2, x0:x0 + W // 2], cur[y0:y0 + H // 2, x0:x0 + W // 2]
        (qx, qy), qr = cv2.phaseCorrelate(a, c, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
        if qr > 0.15:
            qs.append((qx, qy))
    if len(qs) >= 3 and max(np.hypot(qx - dx, qy - dy) for qx, qy in qs) > 3.0:
        resp = 0.0
    return float(dx) * k, float(dy) * k, float(resp)


def _cam_track(rgb: Any) -> dict | None:
    """Move the camera points with the camera when the whole view has shifted."""
    import math

    pts = dict(hub.cal.detection.get("camera_to_machine") or {})
    if not pts.get("points_px"):
        return None
    r = _cam_shift(rgb)
    if r is None:
        _cam_save_ref(rgb)                  # first photo with camera points: it becomes the reference
        return {"reference": "saved"}
    dx, dy, resp = r
    out = {"dx": round(dx, 1), "dy": round(dy, 1), "confidence": round(resp, 2), "applied": False}
    if resp < CAM_TRACK_MIN_RESP and math.hypot(dx, dy) >= 15:
        out["warning"] = ("The camera view has changed (turned, tilted or the plate moved) since the camera "
                          "was taught: re-teach the camera (Calibrate, Guided set-up).")
    hub.cam_track_last = {**out, "time": time.strftime("%H:%M:%S")}
    follow = (resp >= CAM_TRACK_MIN_RESP and CAM_TRACK_MIN_PX <= math.hypot(dx, dy) <= 150
              and not os.environ.get("PAPA_CAMERA_NO_FOLLOW"))
    if not follow and math.hypot(dx, dy) >= 15:
        out["warning"] = (f"The camera view has changed (about {math.hypot(dx, dy):.0f} px, not a plain shift) since "
                          "the camera was taught: positions may be off. Re-teach the camera (Calibrate).")
        hub.cam_track_last = {**out, "time": time.strftime("%H:%M:%S")}
    if follow:
        pts["points_px"] = [[round(p[0] + dx, 2), round(p[1] + dy, 2)] for p in pts["points_px"]]
        _patch_calibration({"detection": {"camera_to_machine": pts}})
        m = _master()
        if m.pop("cam_fit", None) is not None:
            _save_master(m)
        _cam_save_ref(rgb)
        out["applied"] = True
        hub.cam_track_last = {**out, "time": time.strftime("%H:%M:%S")}
    return out


@app.post("/api/run/camera/shift")
def run_camera_shift(payload: dict) -> dict:
    """Move every camera point by {dx, dy} photo px (the camera was nudged by that
    much since they were taken) and make the current photo the tracking reference."""
    sc = _scan_or_400()
    pts = dict(hub.cal.detection.get("camera_to_machine") or {})
    if not pts.get("points_px"):
        raise HTTPException(409, "No camera points to move.")
    dx, dy = float(payload.get("dx", 0)), float(payload.get("dy", 0))
    pts["points_px"] = [[round(p[0] + dx, 2), round(p[1] + dy, 2)] for p in pts["points_px"]]
    _patch_calibration({"detection": {"camera_to_machine": pts}})
    m = _master()
    if m.pop("cam_fit", None) is not None:
        _save_master(m)
    _cam_save_ref(sc["rgb"])
    _render_scan(sc)
    reg_detect({})
    return _run_setup()


@app.get("/api/align")
def align_info() -> dict:
    return _align_info()


@app.post("/api/align/scan")
async def align_scan(payload: dict | None = None) -> dict:
    """Photo of the plate -> every electrode array -> its pattern placed on it."""
    hub.require_idle()
    t0 = time.monotonic()
    rgb = await _grab_rgb()
    t_photo = time.monotonic() - t0

    def work(img: Any) -> dict:
        return _scan_photo(img, (payload or {}).get("save", True), t_photo)

    sc = await asyncio.to_thread(work, rgb)
    if not sc.get("views"):
        # nothing found: the first photo after the camera has been idle is often too
        # dark or off-colour. Take one more and keep it if it finds anything.
        await asyncio.sleep(1.0)
        try:
            rgb2 = await _grab_rgb()
            sc2 = await asyncio.to_thread(work, rgb2)
            if sc2.get("views"):
                sc = sc2
        except HTTPException:
            pass
    try:
        sc["cam_track"] = _cam_track(sc["rgb"])
        if sc["cam_track"] and sc["cam_track"].get("applied"):
            _render_scan(sc)
    except Exception as exc:  # noqa: BLE001  (tracking never blocks a photo)
        print(f"camera tracking skipped: {exc}", flush=True)
    hub.align_scan = sc
    return _align_info()


@app.get("/api/align/substrate/{sid}/sketch")
def align_substrate_sketch(sid: str) -> dict:
    """One substrate from the last scan, cut out, straightened and zoomed for the
    bridge sketcher. Size: its own pattern's if it has one, else the measured
    array (needs camera points), else the last size used (the sketcher asks
    for the real size then)."""
    import base64

    import cv2
    import numpy as np

    sc = hub.align_scan
    if not sc:
        raise HTTPException(400, "Scan the substrates first.")
    ids = _ids(sc)
    if sid not in ids:
        raise HTTPException(404, f"no substrate {sid} in the last scan")
    st = _align_settings()
    own = st["patterns"].get(sid)
    bridges = list((own or {}).get("bridges") or [])
    mp = _master_pattern()
    if not own and mp:
        bridges = [dict(b) for b in mp["bridges"]]          # the master bridges unless changed for this one
    scrub_st = _scrub_settings()
    if not own and not mp:
        bridges = [dict(b) for b in scrub_st.get("bridges") or []]   # the Scrub tab's bridges, as drawn there
    axes_fit, _ = _camera_axes()
    frame = "array"
    i = ids.index(sid)
    view = np.asarray(sc["views"][i], np.float64)
    mounts = sc.get("mounts") or []
    glass_view = None                       # the glass corners in the sketch's order (TL, TR, BR, BL), view px
    if sc.get("result") is not None and axes_fit is not None:
        p = next(x for x in sc["result"].placements if x.id == sid)
        glass = sc["result"].pattern_source.get(sid) in ("reference", "glass")
        c_ = corrmod.get_correction(sc["rgb"].shape[1::-1])
        if glass:
            # the whole glass, turned the way the reference photo shows it; the
            # sketch covers the 25 x 25 mm glass with (0, 0) at its top-left corner
            frame = "glass"
            ref = _ref_sketch() or {}
            area = (own or ref or {"area": {"w": _glass_mm(), "h": _glass_mm()}})["area"]
            w, h = float(area["w"]), float(area["h"])
            origin, rot = p.origin_mm, p.rotation_deg
            if not own:
                bridges = [dict(b) for b in ref.get("bridges") or []]
            # the array in real mm on this glass (the camera points give true mm)
            from papa.ops.geometry import to_local
            arr_mm = axes_fit.plate_to_mm(c_.corrected_to_plate(view))
            local_arr = np.array([to_local(hub.machine.axes, origin[0], origin[1], x, y, rot) for x, y in arr_mm])
        elif own and own.get("drawn_on") != "camera view" and not _on_glass(own):
            w, h = float(own["area"]["w"]), float(own["area"]["h"])     # its own array-size pattern
            origin, rot = p.origin_mm, p.rotation_deg
        else:
            # no glass corners: the array at its measured size (never the 25 x 25 mm glass size)
            w, h = round(p.measured_mm[0], 2), round(p.measured_mm[1], 2)
            fit = alignmod.place(sid, hub.machine.axes, p.corners_mm, {"area": {"w": w, "h": h}}, {})
            origin, rot = fit.origin_mm, fit.rotation_deg
        ppm = min(40.0, 2400.0 / max(w, h))
        img = alignmod.rectify(sc["rgb"], hub.machine.axes, axes_fit, origin, rot, w, h, ppm)
        size_known = True
    elif i < len(mounts) and mounts[i] is not None:
        # no camera points, glass corners set: the glass gives the scale (25 x 25 mm)
        frame = "glass"
        w = h = _glass_mm()
        glass_view = alignmod.view_order(np.asarray(mounts[i], np.float64))
        ppm = min(40.0, 2400.0 / max(w, h))
        img = alignmod.rectify_view(sc["rgb"], glass_view, w, h, ppm)
        size_known = True
    else:
        aspect = float(np.linalg.norm(view[1] - view[0]) / max(1e-6, np.linalg.norm(view[3] - view[0])))
        sa = (hub.cal.raw.get("scrub") or {}).get("area") or {}      # only if measured in the Scrub tab
        if own and not _on_glass(own):
            w, h = float(own["area"]["w"]), float(own["area"]["h"])
        elif sa.get("w") and sa.get("h"):
            # no camera points: the array is the size measured in the Scrub tab
            w, h = float(sa["w"]), float(sa["h"])
        else:
            other = next((v for v in st["patterns"].values() if not _on_glass(v)), None)
            w = float(other["area"]["w"]) if other else 10.0
            h = round(w / aspect, 2)
        ppm = min(40.0, 2400.0 / max(w, h))
        img = alignmod.rectify_view(sc["rgb"], view, w, h, ppm)
        size_known = False
    array_mm, q = None, None
    if glass_view is not None:              # no camera points: the glass is the scale
        Hm = cv2.getPerspectiveTransform(np.float32(glass_view), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        q = cv2.perspectiveTransform(np.float64([view]), Hm)[0]
    elif frame == "glass":
        q = local_arr
    if q is not None:
        # the electrode array outlined where it sits on the glass
        array_mm = q.round(3).tolist()
        img = img.copy()
        t = max(1, img.shape[1] // 600)
        cv2.polylines(img, [np.round(q * ppm * 8).astype(np.int32)], True, (80, 220, 80), t, cv2.LINE_AA, shift=3)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {"id": sid, "w": w, "h": h, "px_per_mm": ppm, "bridges": bridges, "size_known": size_known,
            "array_mm": array_mm, "glass_mm": _glass_mm(),
            "glass_by_hand": sid in sc.get("mount_manual", set()), "array_by_hand": sid in sc.get("manual", set()),
            "bridges_from": _bridges_from(sid), "master_name": (mp or {}).get("name"),
            "frame": frame, "from_reference": frame == "glass" and not own and _ref_sketch() is not None,
            "pattern_name": (own or {}).get("name") or "",
            "scrub": {"area": scrub_st.get("area"), "bridges": scrub_st.get("bridges") or []},
            "image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}


# ---------- corners set by hand ----------

def _view_image(sc: dict) -> Any:
    if "view_rgb" not in sc:
        sc["view_rgb"] = corrmod.get_correction(sc["rgb"].shape[1::-1]).correct_image(sc["rgb"])
    return sc["view_rgb"]


def _scan_or_400() -> dict:
    if not hub.align_scan:
        raise HTTPException(400, "Scan the substrates first.")
    return hub.align_scan


def _sid_index(sc: dict, sid: str) -> int:
    ids = _ids(sc)
    if sid not in ids:
        raise HTTPException(404, f"no substrate {sid} in the last scan")
    return ids.index(sid)


def _check_corners(sc: dict, corners: Any) -> Any:
    import numpy as np

    try:
        c = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "send corners as four [x, y] points") from exc
    h, w = _view_image(sc).shape[:2]
    if not (np.all(c >= -1) and np.all(c[:, 0] <= w + 1) and np.all(c[:, 1] <= h + 1)):
        raise HTTPException(400, "a corner is outside the photo")
    c = alignmod.view_order(c)
    x, y = c[:, 0], c[:, 1]
    a = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))   # shoelace
    if a < 100:
        raise HTTPException(400, "the four corners enclose almost no area")
    return c


@app.get("/api/align/photo")
def align_photo() -> Response:
    """The last scan's straightened photo at full size, as a JPEG download
    (what the array finder looked at)."""
    import cv2

    sc = _scan_or_400()
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(_view_image(sc), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    name = f"scan_{sc.get('scan_id') or 'last'}_full.jpg"
    return Response(buf.tobytes(), media_type="image/jpeg",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/align/view")
def align_view(sid: str = "", margin: float = 1.5, what: str = "array") -> dict:
    """The corrected view of the last scan for picking corners: around one
    substrate (sid, with its current corners) or the whole photo (to add one).
    Coordinates in the reply: view px = picture px / scale + offset."""
    import cv2
    import numpy as np

    sc = _scan_or_400()
    view = _view_image(sc)
    H, W = view.shape[:2]
    corners = None
    context = []                            # outlines shown for reference while picking (array / glass)
    if sid:
        i = _sid_index(sc, sid)
        arr = np.asarray(sc["views"][i], np.float64)
        _mounts(sc)
        mv = sc["mounts"][i] if i < len(sc.get("mounts") or []) else None
        if what == "mount":                 # glass corners: hand-set or estimated, else start outside the array
            if mv is not None:
                v = np.asarray(mv, np.float64)
            else:
                m0 = arr.mean(0)
                v = m0 + (arr - m0) * 1.8
            context.append(arr)
        else:
            v = arr
            if mv is not None and sid in sc.get("mount_manual", set()):
                context.append(np.asarray(mv, np.float64))
        box = np.vstack([v] + context)
        cell = _slot_cell_view(sc, i)       # the whole slot (holder) when the slot grid is set
        if cell is not None:
            box = np.vstack([box, cell])
            pad = 0.08 * float(np.ptp(cell, axis=0).max())
        else:
            pad = margin * float(np.ptp(v, axis=0).max()) / 2
        (x0, y0), (x1, y1) = box.min(0), box.max(0)
        X0, Y0, X1, Y1 = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, x1 + pad)), int(min(H, y1 + pad))
        corners = v
    else:
        X0, Y0, X1, Y1 = 0, 0, W, H
    k = min(1.0, 2400 / max(X1 - X0, Y1 - Y0))
    crop = cv2.resize(view[Y0:Y1, X0:X1], (max(1, round((X1 - X0) * k)), max(1, round((Y1 - Y0) * k))),
                      interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    others = [((np.asarray(o) - [X0, Y0]) * k).round(2).tolist() for i, o in enumerate(sc["views"])
              if not sid or i != _sid_index(sc, sid)]
    return {"image": _jpeg(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), 90), "offset": [X0, Y0], "scale": k,
            "context": [((o - [X0, Y0]) * k).round(2).tolist() for o in context],
            "corners": None if corners is None else ((corners - [X0, Y0]) * k).round(2).tolist(),
            "others": others}


@app.post("/api/align/substrate/{sid}/corners")
def align_set_corners(sid: str, payload: dict) -> dict:
    """Replace a substrate's corners (corrected-view px of the scan photo)."""
    hub.require_idle()
    sc = _scan_or_400()
    i = _sid_index(sc, sid)
    sc["views"][i] = _check_corners(sc, payload.get("corners"))
    sc.setdefault("manual", set()).add(sid)
    if sc.get("mounts") and sid not in sc.get("mount_manual", set()):
        sc["mounts"][i] = None              # estimated glass follows the corrected array
    _render_scan(sc)
    return _align_info()


@app.post("/api/align/substrate/add")
def align_add_substrate(payload: dict) -> dict:
    """A substrate the scan missed, from four corners picked by hand. It is
    numbered after the others."""
    hub.require_idle()
    sc = _scan_or_400()
    sc["views"].append(_check_corners(sc, payload.get("corners")))
    sc["slots"] = _slot_of_views(sc["views"])
    sid = _ids(sc)[-1]
    if sc.get("mounts") is not None:
        sc["mounts"].append(None)
    sc.setdefault("manual", set()).add(sid)
    _render_scan(sc)
    return {**_align_info(), "added": sid}


@app.post("/api/align/substrate/{sid}/remove")
def align_remove_substrate(sid: str) -> dict:
    """Drop a false find from the last scan. Later substrates move up one
    number, and so do their patterns, so each pattern stays on its substrate."""
    hub.require_idle()
    sc = _scan_or_400()
    i = _sid_index(sc, sid)
    old_ids = _ids(sc)
    slot_named = old_ids != [f"S{k + 1}" for k in range(len(old_ids))]
    manual_i = {old_ids.index(m) for m in sc.get("manual", set()) if m in old_ids and m != sid}
    mount_i = {old_ids.index(m) for m in sc.get("mount_manual", set()) if m in old_ids and m != sid}
    del sc["views"][i]
    if sc.get("mounts") is not None and i < len(sc["mounts"]):
        del sc["mounts"][i]
    sc["slots"] = _slot_of_views(sc["views"])
    new_ids = _ids(sc)
    sc["manual"] = {new_ids[j - (j > i)] for j in manual_i}
    sc["mount_manual"] = {new_ids[j - (j > i)] for j in mount_i}
    patterns = dict(_align_settings()["patterns"])
    patterns.pop(sid, None)
    if not slot_named:                      # S1, S2, ... by order: later ones move up one number
        for j in range(i + 1, len(old_ids)):
            if old_ids[j] in patterns:
                patterns[new_ids[j - 1]] = patterns.pop(old_ids[j])
    raw = dict(hub.cal.raw.get("alignment") or {})
    raw["patterns"] = patterns
    _patch_calibration({"alignment": raw})
    _render_scan(sc)
    return _align_info()


# ---------- reference substrate: known glass corners + known G-code toolpath ----------

def _ref_dir() -> Path:
    d = STATE_DIR / "reference"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ref_cfg() -> dict:
    return dict(hub.cal.raw.get("reference") or {})


def _ref_photo() -> Any:
    import cv2

    p = _ref_dir() / "photo.jpg"
    if not p.exists():
        return None
    bgr = cv2.imread(str(p))
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _ref_gcode() -> str | None:
    p = _ref_dir() / "toolpath.gcode"
    return p.read_text() if p.exists() else None


def _ref_sketch() -> dict | None:
    import json

    p = _ref_dir() / "sketch.json"
    return json.loads(p.read_text()) if p.exists() else None


def _ref_ready() -> tuple[bool, list[str]]:
    r = _ref_cfg()
    missing = []
    if _ref_photo() is None:
        missing.append("a photo of the reference substrate")
    if not r.get("photo_corners"):
        missing.append("its 4 glass corners")
    elif r.get("red_corner") is None:
        missing.append("which corner has the red dot")
    if not r.get("placement"):
        missing.append("where that glass was on the printer for the G-code")
    if _ref_gcode() is None and _ref_sketch() is None:
        missing.append("the toolpath (a bridge sketch or a G-code file)")
    return not missing, missing


def _ref_info() -> dict:
    import cv2
    import numpy as np

    r = _ref_cfg()
    photo = _ref_photo()
    ready, missing = _ref_ready()
    info: dict[str, Any] = {"ready": ready, "missing": missing, "photo": None, "photo_size": None,
                            "corners": r.get("photo_corners"), "red_corner": r.get("red_corner"),
                            "placement": r.get("placement"), "gcode": None, "array_found": bool(r.get("array_photo")),
                            "array": r.get("array_photo")}
    sk = _ref_sketch()
    if sk is not None:
        info["sketch"] = {"name": sk.get("name") or "sketch", "w": sk["area"]["w"], "h": sk["area"]["h"],
                          "bridges": len(sk["bridges"]), "warning": None}
        if r.get("placement") and max(abs(sk["area"]["w"] - r["placement"]["size"]),
                                      abs(sk["area"]["h"] - r["placement"]["size"])) > 0.5:
            info["sketch"]["warning"] = (f"The sketch is {sk['area']['w']:g} x {sk['area']['h']:g} mm but the glass "
                                         f"is {r['placement']['size']:g} mm: the sketch should cover the whole glass, "
                                         "with (0, 0) at the photo's top-left glass corner.")
    else:
        info["sketch"] = None
    g = _ref_gcode()
    if g is not None:
        try:
            st = refmod.gcode_stats(g)
            info["gcode"] = {"name": r.get("gcode_name") or "toolpath.gcode", "moves": st.moves,
                             "x": [round(v, 3) for v in st.x], "y": [round(v, 3) for v in st.y], "z_cut": st.z_cut}
        except refmod.ReferenceError as exc:
            info["gcode"] = {"name": r.get("gcode_name"), "error": str(exc)}
    if photo is not None:
        h, w = photo.shape[:2]
        info["photo_size"] = [w, h]
        img = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
        t = max(1, w // 700)
        c = np.asarray(r["photo_corners"]) if r.get("photo_corners") else None
        if c is not None and r.get("placement") and g is not None and info["gcode"] and "error" not in info["gcode"]:
            Hinv = np.linalg.inv(refmod.photo_to_mm(c, r["placement"]))       # mm -> photo
            _, segs = refmod.transform_gcode(g)
            for sg in segs:
                pts = cv2.perspectiveTransform(np.float64([[[sg["x0"], sg["y0"]], [sg["x1"], sg["y1"]]]]), Hinv)[0]
                cv2.line(img, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)),
                         (30, 120, 255) if sg["cut"] else (200, 200, 200), 1, cv2.LINE_AA)
        if c is not None and sk is not None:
            # bridges in photo pixels: sketch (0,0) = top-left glass corner, x right, y down
            cc = refmod.image_order(c)
            ex, ey = (cc[1] - cc[0]) / sk["area"]["w"], (cc[3] - cc[0]) / sk["area"]["h"]
            for b in sk["bridges"]:
                pts = [cc[0] + (b["cx"] + dx * b["l"] / 2) * ex + (b["cy"] + dy * b["w"] / 2) * ey
                       for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                cv2.polylines(img, [np.round(pts).astype(np.int32)], True, (255, 0, 255), t + 1, cv2.LINE_AA)
        if r.get("array_photo"):
            cv2.polylines(img, [np.round(np.asarray(r["array_photo"])).astype(np.int32)], True, (80, 200, 80), t, cv2.LINE_AA)
        if c is not None:
            cv2.polylines(img, [np.round(c).astype(np.int32)], True, (255, 200, 0), t + 1, cv2.LINE_AA)
            for i, (x, y) in enumerate(c):
                cv2.putText(img, ["TL", "TR", "BR", "BL"][i], (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5 * t, (255, 200, 0), t, cv2.LINE_AA)
            if r.get("red_corner") is not None:
                x, y = c[int(r["red_corner"])]
                cv2.circle(img, (int(x), int(y)), 14 * t, (0, 0, 255), 2 * t, cv2.LINE_AA)
        info["photo"] = _jpeg(img, 88)
    return info


@app.get("/api/reference")
def reference_info() -> dict:
    return _ref_info()


@app.post("/api/reference/photo")
def reference_photo(payload: dict) -> dict:
    """The reference substrate's photo, sent as a data URL (any camera)."""
    import base64

    import cv2
    import numpy as np

    hub.require_idle()
    try:
        data = base64.b64decode(str(payload["image"]).split(",", 1)[-1])
    except (KeyError, ValueError) as exc:
        raise HTTPException(400, "send the photo as image: a data URL") from exc
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "that file is not a photo this can read (use JPEG or PNG)")
    scale = min(1.0, 2000 / max(bgr.shape[:2]))           # plenty for clicking corners
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(_ref_dir() / "photo.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 93])
    found = alignmod.elec.detect_loose(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    r = _ref_cfg()
    r.update({"photo_corners": None, "red_corner": None,
              "array_photo": alignmod.view_order(found[0].corners).round(2).tolist() if found else None})
    _patch_calibration({"reference": r})
    return _ref_info()


@app.post("/api/reference/corners")
def reference_corners(payload: dict) -> dict:
    """The reference glass's 4 corners on its photo (any order); the red dot
    is looked for next to them."""
    hub.require_idle()
    photo = _ref_photo()
    if photo is None:
        raise HTTPException(400, "Upload the reference photo first.")
    try:
        c = refmod.image_order(payload["corners"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "send corners as four [x, y] points") from exc
    r = _ref_cfg()
    r["photo_corners"] = c.round(2).tolist()
    r["red_corner"] = refmod.red_corner(photo, c)
    _patch_calibration({"reference": r})
    _refresh_scan()
    return _ref_info()


@app.post("/api/reference/array")
def reference_array(payload: dict) -> dict:
    """The reference electrode array's 4 corners on its photo, set by hand
    (when the automatic outline is off)."""
    hub.require_idle()
    if _ref_photo() is None:
        raise HTTPException(400, "Upload the reference photo first.")
    try:
        c = refmod.image_order(payload["corners"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "send corners as four [x, y] points") from exc
    r = _ref_cfg()
    r["array_photo"] = c.round(2).tolist()
    _patch_calibration({"reference": r})
    _refresh_scan()
    return _ref_info()


@app.post("/api/reference/red")
def reference_red(payload: dict) -> dict:
    hub.require_idle()
    i = int(payload.get("corner", -1))
    if i not in range(4):
        raise HTTPException(400, "corner is 0 (top-left), 1 (top-right), 2 (bottom-right) or 3 (bottom-left)")
    r = _ref_cfg()
    r["red_corner"] = i
    _patch_calibration({"reference": r})
    _refresh_scan()
    return _ref_info()


@app.post("/api/reference/placement")
def reference_placement(payload: dict) -> dict:
    """Where the reference glass was on the printer when the G-code was made:
    a square from (x_min, y_min), size mm a side, square to the printer."""
    hub.require_idle()
    try:
        pl = {k: float(payload[k]) for k in ("x_min", "y_min", "size")}
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "send x_min, y_min and size in mm") from exc
    if not 1 <= pl["size"] <= 100:
        raise HTTPException(400, "size must be 1 to 100 mm")
    r = _ref_cfg()
    r["placement"] = pl
    _patch_calibration({"reference": r})
    _refresh_scan()
    return _ref_info()


@app.post("/api/reference/sketch")
def reference_sketch(payload: dict) -> dict:
    """The reference substrate's bridge sketch (a bridge-sketcher export),
    drawn over its whole glass: (0, 0) is the photo's top-left glass corner."""
    import json

    hub.require_idle()
    if payload.get("clear"):
        (_ref_dir() / "sketch.json").unlink(missing_ok=True)
    else:
        try:
            sk = refmod.clean_sketch(payload.get("sketch") or {})
        except refmod.ReferenceError as exc:
            raise HTTPException(400, str(exc)) from exc
        sk["name"] = str(payload.get("name") or "reference sketch")
        (_ref_dir() / "sketch.json").write_text(json.dumps(sk))
    _refresh_scan()
    return _ref_info()


@app.post("/api/reference/gcode")
def reference_gcode(payload: dict) -> dict:
    """The known toolpath for the reference substrate, as text."""
    hub.require_idle()
    if payload.get("clear"):
        (_ref_dir() / "toolpath.gcode").unlink(missing_ok=True)
        _refresh_scan()
        return _ref_info()
    text = str(payload.get("text") or "")
    try:
        refmod.gcode_stats(text)
    except refmod.ReferenceError as exc:
        raise HTTPException(400, str(exc)) from exc
    (_ref_dir() / "toolpath.gcode").write_text(text)
    r = _ref_cfg()
    r["gcode_name"] = str(payload.get("name") or "toolpath.gcode")
    _patch_calibration({"reference": r})
    _refresh_scan()
    return _ref_info()


def _mounts(sc: dict) -> None:
    """Each substrate's glass corners (estimated from its array through the
    reference, unless set by hand) and its match to the reference."""
    import numpy as np

    n = len(sc["views"])
    sc.setdefault("mounts", [None] * n)
    sc["mounts"] = (sc["mounts"] + [None] * n)[:n]
    sc.setdefault("mount_manual", set())
    sc["mount_info"] = [None] * n
    r = _ref_cfg()
    key = repr((r.get("array_photo"), r.get("photo_corners"), r.get("placement")))
    if sc.get("mount_ref_key") != key:   # reference changed: re-estimate the glass not set by hand
        sc["mounts"] = [m if _sid_at(sc, i) in sc["mount_manual"] else None for i, m in enumerate(sc["mounts"])]
        sc["mount_ref_key"] = key
    axes_fit, _ = _camera_axes()
    if axes_fit is None or not r.get("photo_corners") or not r.get("placement"):
        return
    size = sc["rgb"].shape[1::-1]
    c = corrmod.get_correction(size)

    def view_to_mm(v: Any) -> Any:
        return axes_fit.plate_to_mm(c.corrected_to_plate(np.asarray(v)))

    def mm_to_view(m: Any) -> Any:
        return (axes_fit.mm_to_plate(np.asarray(m)) - c._origin) / c._step

    ref_mm = refmod.reference_mm(r["placement"])
    H = refmod.photo_to_mm(r["photo_corners"], r["placement"])
    ref_array = None
    if r.get("array_photo"):
        import cv2
        ref_array = cv2.perspectiveTransform(np.float64([r["array_photo"]]), H)[0]
    view = _view_image(sc)
    for i, v in enumerate(sc["views"]):
        sid = _sid_at(sc, i)
        if sc["mounts"][i] is None and ref_array is not None:
            # same glass-to-array layout as the reference: move the reference glass with the array
            arr = view_to_mm(v)
            m = refmod.match(ref_array, 0, arr, None, float(np.linalg.norm(ref_array[1] - ref_array[0])), 1e9)
            sc["mounts"][i] = mm_to_view(ref_mm @ m.R.T + m.t)
        mv = sc["mounts"][i]
        if mv is None:
            continue
        mmc = view_to_mm(mv)
        red_i = refmod.red_corner(view, mv)
        try:
            mt = refmod.match(ref_mm, int(r["red_corner"]) if r.get("red_corner") is not None else 0, mmc,
                              None if red_i is None else mmc[red_i], float(r["placement"]["size"]))
        except refmod.ReferenceError:
            continue
        sc["mount_info"][i] = {"corners_view": np.asarray(mv).round(2).tolist(),
                               "source": "set by hand" if sid in sc["mount_manual"] else "estimated from the array",
                               "match": mt, "red_view": None if red_i is None else np.asarray(mv)[red_i].round(1).tolist()}


@app.post("/api/align/substrate/{sid}/mount")
def align_set_mount(sid: str, payload: dict) -> dict:
    """Set a substrate's glass corners by hand (corrected-view px of the scan photo)."""
    hub.require_idle()
    sc = _scan_or_400()
    i = _sid_index(sc, sid)
    _mounts(sc)
    sc["mounts"][i] = _check_corners(sc, payload.get("corners"))
    sc["mount_manual"].add(sid)
    _render_scan(sc)
    return _align_info()


def _ref_sketch_settings(z: float | None) -> tuple[dict, dict]:
    """Scrub settings for the reference sketch exactly where the reference glass
    sat (the known, unmodified toolpath), and the sketch."""
    import numpy as np

    from papa.ops.geometry import axis_matrix

    sk, r = _ref_sketch(), _ref_cfg()
    if sk is None or not r.get("placement") or not r.get("photo_corners"):
        raise HTTPException(400, "Finish the reference first: photo, glass corners, placement and bridge sketch.")
    same = refmod.Match(0.0, [0.0, 0.0], 0.0, float(r["placement"]["size"]), True, np.eye(2), np.zeros(2), [])
    g = refmod.glass_placement(r["placement"], same, *axis_matrix(hub.machine.axes))
    st = scrubmod.merged(_scrub_settings())
    st.update({"area": dict(sk["area"]), "bridges": [dict(b) for b in sk["bridges"]], "rotation_deg": g["rotation_deg"]})
    cz = (st.get("start") or {}).get("z")
    if cz is None:
        if z is None:
            raise HTTPException(400, "No contact Z yet: set it on the Scrub tab (Set start here) or give one.")
        cz = float(z)
    st["start"] = {"x": round(g["origin"][0], 4), "y": round(g["origin"][1], 4), "z": float(cz)}
    return st, sk


def _machine_segs(st: dict) -> list[list[float]]:
    """The contact moves of a scrub plan in printer mm: [[x0, y0, x1, y1], ...]."""
    from papa.ops.geometry import to_machine

    s, rot, out = st["start"], float(st.get("rotation_deg") or 0.0), []
    for seg in scrubmod.plan(st)["segments"]:
        if seg["kind"] == "hop":
            continue
        a = to_machine(hub.machine.axes, s["x"], s["y"], seg["x0"], seg["y0"], rot)
        b = to_machine(hub.machine.axes, s["x"], s["y"], seg["x1"], seg["y1"], rot)
        out.append([round(a[0], 3), round(a[1], 3), round(b[0], 3), round(b[1], 3)])
    return out


@app.get("/api/reference/gcode")
def reference_gcode_download(z: float | None = None) -> Response:
    """The known toolpath: the reference bridge sketch, unmodified, at the
    reference glass's place on the printer. Each substrate's G-code is this one
    turned and shifted onto its glass."""
    st, sk = _ref_sketch_settings(z)
    r = _ref_cfg()["placement"]
    head = "\n".join([
        f"; PAPA: REFERENCE toolpath from {sk.get('name') or 'the reference sketch'} (unmodified)",
        f"; reference glass: left X{r['x_min']:g}, front Y{r['y_min']:g}, {r['size']:g} mm square to the printer",
        f"; bridges: {len(sk['bridges'])}, sketch {sk['area']['w']:g} x {sk['area']['h']:g} mm",
    ])
    try:
        text = scrubmod.to_gcode(st, hub.machine.axes, header=head, safe_z=_travel_z())
    except scrubmod.ScrubError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(text, media_type="text/plain",
                    headers={"Content-Disposition": 'attachment; filename="REFERENCE_scrub.gcode"'})


def _compare(sid: str, z: float | None = 1.0) -> dict:
    """Reference toolpath vs the one moved onto this substrate's glass."""
    from papa.ops.geometry import to_machine

    sc = _scan_or_400()
    i = _sid_index(sc, sid)
    src = sc["result"].pattern_source.get(sid) if sc.get("result") is not None else None
    if src not in ("reference", "glass"):
        raise HTTPException(400, f"{sid} is not placed on its glass (no glass match yet, or its own sketch was drawn on the "
                                 "array): open it in the sketcher and save it again to compare it to the reference.")
    ref_st, sk = _ref_sketch_settings(z)
    p, pattern = _substrate(sid)
    new_st = alignmod.scrub_settings(_scrub_settings(), pattern, p)
    new_st["start"] = {"x": p.origin_mm[0], "y": p.origin_mm[1], "z": ref_st["start"]["z"]}
    mt = sc["mount_info"][i]["match"]
    def at(st_x: float, st_y: float, rot: float, b: dict) -> tuple[float, float]:
        return to_machine(hub.machine.axes, st_x, st_y, b["cx"], b["cy"], rot)

    # pair each of this substrate's bridges with a reference bridge: same id
    # when it is close, else the nearest unpaired one within 3 mm
    ref_b, own_b = list(sk["bridges"]), list(pattern["bridges"])
    pairs, free = {}, set(range(len(ref_b)))
    for j, b in enumerate(own_b):
        d = [(((b["cx"] - r_["cx"]) ** 2 + (b["cy"] - r_["cy"]) ** 2) ** 0.5, k) for k, r_ in enumerate(ref_b) if k in free]
        same = next((k for k in free if ref_b[k]["id"] == b.get("id")), None)
        k = same if same is not None and next(x for x, kk in d if kk == same) <= 3.0 else min(d, default=(9e9, None))[1]
        if k is not None and next(x for x, kk in d if kk == k) <= 3.0:
            pairs[j] = k
            free.discard(k)
    bridges = []
    for j, b in enumerate(own_b):
        n = at(p.origin_mm[0], p.origin_mm[1], p.rotation_deg, b)
        row = {"id": b.get("id") or f"B{j + 1}", "new": [round(n[0], 3), round(n[1], 3)], "size": [b["l"], b["w"]]}
        if j in pairs:
            rb = ref_b[pairs[j]]
            a = at(ref_st["start"]["x"], ref_st["start"]["y"], ref_st["rotation_deg"], rb)
            # where the reference bridge lands on this glass with no edit: the glass move alone
            g = at(p.origin_mm[0], p.origin_mm[1], p.rotation_deg, rb)
            d = (n[0] - a[0], n[1] - a[1])
            e = (b["cx"] - rb["cx"], b["cy"] - rb["cy"])
            row.update({"ref_id": rb["id"], "ref": [round(a[0], 3), round(a[1], 3)],
                        "moved": [round(d[0], 3), round(d[1], 3)], "dist": round((d[0] ** 2 + d[1] ** 2) ** 0.5, 3),
                        "glass_only": [round(g[0], 3), round(g[1], 3)],
                        "edit": [round(e[0], 3), round(e[1], 3)], "edit_mm": round((e[0] ** 2 + e[1] ** 2) ** 0.5, 3),
                        "resized": [round(b["l"] - rb["l"], 3), round(b["w"] - rb["w"], 3)]})
        else:
            row.update({"ref_id": None, "added": True})
        bridges.append(row)
    removed = []
    for k in sorted(free):
        rb = ref_b[k]
        a = at(ref_st["start"]["x"], ref_st["start"]["y"], ref_st["rotation_deg"], rb)
        removed.append({"id": rb["id"], "ref": [round(a[0], 3), round(a[1], 3)]})
    rc = _ref_cfg()
    r = rc["placement"]
    ref_glass = refmod.reference_mm(r)
    on_glass = _array_on_glass(sc, i, rc, ref_glass, mt)
    edited = [b for b in bridges if b.get("edit_mm", 0) > 0.0005 or any(abs(v) > 0.0005 for v in b.get("resized", [0, 0]))]
    return {"id": sid, "source": src, "pattern_name": pattern.get("name") or "",
            "rotation_deg": round(mt.rotation_deg, 4), "shift_mm": [round(v, 4) for v in mt.shift_mm],
            "red_found": mt.red_found, "warnings": list(mt.warnings), "bridges": bridges, "removed": removed,
            "edited": len(edited), "added": sum(1 for b in bridges if b.get("added")),
            "max_edit_mm": max((b.get("edit_mm", 0.0) for b in bridges), default=0.0),
            "max_move_mm": max((b.get("dist", 0.0) for b in bridges), default=0.0),
            "ref_bridges": [[*at(ref_st["start"]["x"], ref_st["start"]["y"], ref_st["rotation_deg"], rb)] for rb in ref_b],
            "ref_glass": [[round(x, 3) for x in c] for c in ref_glass.tolist()],
            "new_glass": [[round(x, 3) for x in c] for c in p.corners_mm],
            "ref_segs": _machine_segs(ref_st), "new_segs": _machine_segs(new_st), "on_glass": on_glass}


def _on_glass_html(c: dict) -> str:
    """Report section: the array's turn and offset on its glass vs the reference."""
    g = c.get("on_glass")
    if not g:
        return ""

    def lr(v: float) -> str:
        return f"{v:.2f} mm right" if v >= 0 else f"{-v:.2f} mm left"

    def ud(v: float) -> str:
        return f"{v:.2f} mm up" if v >= 0 else f"{-v:.2f} mm down"

    o, rf, nf = g["offset_mm"], g["ref_from_glass_centre_mm"], g["new_from_glass_centre_mm"]
    side = (f'<p class="w">⚠ The array is on the other side of the glass ({" and ".join(g["swapped"])} swapped): '
            "the substrate is flipped or turned relative to the reference.</p>") if g["swapped"] else \
        "<p>Same side of the glass as the reference.</p>"
    est = "" if g.get("measured") else ('<p class="w">⚠ Glass corners estimated from the array: this layout equals '
                                        "the reference by definition. Set the glass corners by hand to measure it.</p>")
    return (f'<h2>Array on its glass vs the reference (JOST) substrate</h2><div class="card">'
            f'<div class="k"><div><span>Turned on the glass</span><b>{g["rotation_deg"]:+.2f}°</b></div>'
            f'<div><span>Moved left/right</span><b>{lr(o[0])}</b></div><div><span>Moved up/down</span><b>{ud(o[1])}</b></div></div>'
            f'<p class="sub">Directions as in the reference photo. Reference array centre: {lr(rf[0])}, {ud(rf[1])} of the '
            f'glass centre; this substrate: {lr(nf[0])}, {ud(nf[1])}.</p>{side}{est}</div>\n')


def _array_on_glass(sc: dict, i: int, rc: dict, ref_glass: Any, mt: Any) -> dict | None:
    """The array's turn and offset on its glass vs the reference's (see
    refmod.array_on_glass), or None without a reference array outline. Only
    meaningful when the glass corners were set by hand: a glass estimated from
    the array has the reference layout by construction."""
    import cv2
    import numpy as np

    if not rc.get("array_photo") or not rc.get("photo_corners"):
        return None
    axes_fit, _ = _camera_axes()
    if axes_fit is None:
        return None
    c = corrmod.get_correction(sc["rgb"].shape[1::-1])
    arr_mm = axes_fit.plate_to_mm(c.corrected_to_plate(np.asarray(sc["views"][i], np.float64)))
    H = refmod.photo_to_mm(rc["photo_corners"], rc["placement"])
    ref_arr = cv2.perspectiveTransform(np.float64([rc["array_photo"]]), H)[0]
    out = refmod.array_on_glass(ref_glass, ref_arr, arr_mm, mt)
    out["glass_source"] = sc["mount_info"][i].get("source")
    out["measured"] = _sid_at(sc, i) in sc.get("mount_manual", set())
    out["ref_array"] = ref_arr.round(3).tolist()
    return out


def _cmp_svg(c: dict) -> str:
    """The reference vs modified toolpath picture of a comparison, as SVG."""
    pts = [*c["ref_glass"], *c["new_glass"], *c["ref_bridges"]]
    for sg in c["ref_segs"] + c["new_segs"]:
        pts += [sg[:2], sg[2:]]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs) - 3, max(xs) + 3, min(ys) - 3, max(ys) + 3
    W, H = x1 - x0, y1 - y0
    k = max(W, H) / 400

    def P(x: float, y: float) -> str:
        return f"{x - x0:.3f},{y1 - y:.3f}"

    def poly(c4: list, col: str, dash: bool) -> str:
        d = f' stroke-dasharray="{4 * k:.3f}"' if dash else ""
        return f'<polygon points="{" ".join(P(*q) for q in c4)}" fill="none" stroke="{col}" stroke-width="{2 * k:.3f}"{d}/>'

    def segs(ss: list, col: str, dash: bool) -> str:
        d = f' stroke-dasharray="{3 * k:.3f}" opacity="0.7"' if dash else ' opacity="0.95"'
        return "".join(f'<line x1="{a - x0:.3f}" y1="{y1 - b:.3f}" x2="{e - x0:.3f}" y2="{y1 - f:.3f}" stroke="{col}" '
                       f'stroke-width="{1.2 * k:.3f}"{d}/>' for a, b, e, f in ss)

    def sq(q: list, col: str) -> str:
        return (f'<rect x="{q[0] - x0 - 0.5:.3f}" y="{y1 - q[1] - 0.5:.3f}" width="1" height="1" fill="none" '
                f'stroke="{col}" stroke-width="{1.5 * k:.3f}"/>')

    out = [poly(c["ref_glass"], "#8a8a8a", True), segs(c["ref_segs"], "#9a9a9a", True)]
    out += [sq(q, "#bbbbbb") for q in c["ref_bridges"]]
    out += [f'<path d="M{b["ref"][0] - x0 - 0.8:.3f},{y1 - b["ref"][1] - 0.8:.3f}l1.6,1.6m0,-1.6l-1.6,1.6" stroke="#ff4d4d" '
            f'stroke-width="{1.5 * k:.3f}"/>' for b in c["removed"]]
    out += [poly(c["new_glass"], "#3fd0e0", False), segs(c["new_segs"], "#ff8a2a", False)]
    out += [sq(b["new"], "#4dff88" if b.get("added") else "#ffffff") for b in c["bridges"]]
    return (f'<svg viewBox="0 0 {W:.3f} {H:.3f}" xmlns="http://www.w3.org/2000/svg" '
            f'style="width:100%;background:#0b0b0b;border-radius:6px">{"".join(out)}</svg>')


@app.get("/api/align/substrate/{sid}/report")
def align_substrate_report(sid: str, z: float | None = None) -> Response:
    """A self-contained page for showing the comparison anywhere: the original
    (bridge sketch on the reference glass) next to this calibrated substrate,
    both toolpaths overlaid, the per-bridge table, the calibration quality and
    both G-code files."""
    import base64
    import html as h

    import cv2
    import numpy as np

    sc = _scan_or_400()
    zz = z if z is not None else ((_scrub_settings().get("start") or {}).get("z"))
    if zz is None:
        raise HTTPException(400, "No contact Z yet: set it on the Scrub tab (Set start here) or give one.")
    c = _compare(sid, float(zz))
    ref = _ref_info()
    sk = _ref_sketch() or {}
    p, pattern = _substrate(sid)

    # the new substrate's glass, turned like the reference, with its bridges drawn on
    view = align_substrate_sketch(sid)
    raw = base64.b64decode(view["image"].split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    ppm = float(view["px_per_mm"])
    t = max(1, int(round(img.shape[1] / 300)))
    for b in pattern["bridges"]:
        x0_, y0_ = (b["cx"] - b["l"] / 2) * ppm, (b["cy"] - b["w"] / 2) * ppm
        cv2.rectangle(img, (int(x0_), int(y0_)), (int(x0_ + b["l"] * ppm), int(y0_ + b["w"] * ppm)), (255, 0, 255), t + 1)
    new_img = _jpeg(img, 88)

    ref_gc = reference_gcode_download(float(zz)).body.decode()
    new_gc = align_substrate_gcode(sid, float(zz)).body.decode()
    fit = (_align_info().get("camera") or {}).get("fit") or {}
    errs = fit.get("errors_mm") or []

    def dl(text: str, name: str) -> str:
        u = "data:text/plain;base64," + base64.b64encode(text.encode()).decode()
        return f'<a class="btn" download="{h.escape(name)}" href="{u}">{h.escape(name)} ↓</a>'

    def xy(v: list | None) -> str:
        return "–" if not v else f"{v[0]:.2f}, {v[1]:.2f}"

    rows = []
    for b in c["bridges"]:
        if b.get("added"):
            rows.append(f"<tr><td>{h.escape(b['id'])}</td><td>–</td><td>{xy(b['new'])}</td><td class=g>added</td><td class=g>new</td></tr>")
            continue
        ed = f"{b['edit'][0]:+.2f}, {b['edit'][1]:+.2f}" if b["edit_mm"] > 0.0005 else "–"
        if any(abs(v) > 0.0005 for v in b["resized"]):
            ed += f" · size {b['resized'][0]:+.2f} × {b['resized'][1]:+.2f}"
        rows.append(f"<tr><td>{h.escape(b['id'])}</td><td>{xy(b['ref'])}</td><td>{xy(b['new'])}</td>"
                    f"<td>{b['moved'][0]:+.2f}, {b['moved'][1]:+.2f} ({b['dist']:.2f})</td><td>{ed}</td></tr>")
    rows += [f"<tr><td>{h.escape(b['id'])}</td><td>{xy(b['ref'])}</td><td>–</td><td class=r>removed</td><td class=r>deleted</td></tr>"
             for b in c["removed"]]
    own = c["source"] == "glass"
    mi = (sc.get("mount_info") or [None] * (_sid_index(sc, sid) + 1))[_sid_index(sc, sid)]
    glass_src = (mi or {}).get("source") or "-"
    head_lines = [ln for ln in new_gc.splitlines() if ln.startswith(";")]
    warn = c["warnings"] + p.warnings
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PAPA · reference vs calibrated substrate {h.escape(sid)}</title>
<style>
body{{margin:0;background:#000;color:#e8e8e8;font:15px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:32px 24px 60px}}
h1{{font-size:26px;letter-spacing:.06em;margin:0 0 4px}} h2{{font-size:13px;letter-spacing:.18em;text-transform:uppercase;color:#bbb;margin:34px 0 12px;border-top:1px solid #333;padding-top:18px}}
.sub{{color:#999}} .grid{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:22px}} .grid>*{{min-width:0}} @media(max-width:820px){{.grid{{grid-template-columns:1fr}}}}
.card{{background:#0d0d0d;border:1px solid #2a2a2a;border-radius:8px;padding:16px}} .card img{{width:100%;border-radius:6px;display:block}}
.k{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}} @media(max-width:820px){{.k{{grid-template-columns:repeat(2,1fr)}}}}
.k div{{background:#0d0d0d;border:1px solid #2a2a2a;border-radius:8px;padding:12px}} .k b{{display:block;font-size:22px;color:#fff}} .k span{{color:#999;font-size:12px;letter-spacing:.08em;text-transform:uppercase}}
table{{width:100%;border-collapse:collapse;font:13px/1.4 ui-monospace,Menlo,monospace}} th,td{{padding:7px 8px;border-bottom:1px solid #222;text-align:left}} th{{color:#999;font-weight:500;font-family:inherit}}
.g{{color:#4dff88}} .r{{color:#ff6b6b}} .w{{color:#ffb35c}} pre{{background:#0b0b0b;border:1px solid #222;border-radius:6px;padding:12px;overflow:auto;max-height:360px;font:12px/1.45 ui-monospace,Menlo,monospace}}
.btn{{display:inline-block;border:1px solid #d9b45b;color:#d9b45b;padding:7px 12px;border-radius:4px;text-decoration:none;margin:4px 8px 4px 0;font-size:13px}}
.leg span{{display:inline-block;margin-right:14px;font-size:12.5px;color:#aaa}} .leg i{{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:6px}}
</style></head><body><main>
<h1>Reference vs calibrated substrate {h.escape(sid)}{h.escape(_slot_txt(hub.align_scan or {}, sid).replace(",", " ·"))}</h1>
<div class="sub">PAPA substrate alignment · scan #{h.escape(str(sc.get('scan_id', '-')))} at {h.escape(str(sc['time']))} · toolpath from {h.escape(sk.get('name') or 'the bridge sketch')}</div>

<div class="k" style="margin-top:22px">
<div><span>Glass turned</span><b>{c['rotation_deg']:+.3f}°</b></div>
<div><span>Glass moved</span><b>{c['shift_mm'][0]:+.2f}, {c['shift_mm'][1]:+.2f} mm</b></div>
<div><span>Bridge edits</span><b>{c['edited'] if own else 0} changed · {c['added']} added · {len(c['removed'])} removed</b></div>
<div><span>Red dot</span><b class="{'' if c['red_found'] else 'w'}">{'found' if c['red_found'] else 'not found'}</b></div>
</div>
{"".join(f'<p class="w">⚠ {h.escape(x)}</p>' for x in dict.fromkeys(warn))}

<h2>1 · Original and calibrated substrate</h2>
<div class="grid">
<div class="card"><b>Original: reference substrate</b><p class="sub" style="margin:4px 0 10px">Your photo with the bridge sketch ({len(sk.get('bridges') or [])} bridges, {sk.get('area', {}).get('w', 0):g} × {sk.get('area', {}).get('h', 0):g} mm) drawn in pink; gold = glass corners, red ring = red dot.</p><img src="{ref.get('photo') or ''}" alt="Reference substrate"></div>
<div class="card"><b>Calibrated: {h.escape(sid)} from the camera</b><p class="sub" style="margin:4px 0 10px">Its glass cut from the scan, straightened in printer millimetres and turned like the reference; the bridges it runs in pink ({'its own edited sketch' if own else 'the reference bridges, unchanged'}).</p><img src="{new_img}" alt="Calibrated substrate"></div>
</div>

{_on_glass_html(c)}
<h2>2 · Toolpaths on the printer (mm, seen from above)</h2>
<div class="card">{_cmp_svg(c)}
<div class="leg" style="margin-top:10px"><span><i style="background:#9a9a9a"></i>reference glass + toolpath (original)</span><span><i style="background:#3fd0e0"></i>{h.escape(sid)}'s glass (measured)</span><span><i style="background:#ff8a2a"></i>modified toolpath</span><span>□ bridges · <span class="g">green</span> added · <span class="r">×</span> removed</span></div></div>

<h2>3 · Bridge by bridge (printer X, Y mm)</h2>
<div class="card"><table><thead><tr><th>Bridge</th><th>Original</th><th>Calibrated</th><th>Moved (total)</th><th>Sketch edit</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p class="sub" style="font-size:12.5px">Moved = original → calibrated position. Sketch edit = the part that comes from changing the bridges for this substrate; the rest is the glass being turned and shifted (measured by the camera).</p></div>

<h2>4 · How it was measured</h2>
<div class="card"><p style="margin-top:0">Camera → printer calibration: <b>{fit.get('points', 0)}</b> camera points, largest error <b>{(max(errs) if errs else 0):.2f} mm</b>{', X/Y scale differ ' + format(fit.get('xy_scale_diff_pct', 0), '.2f') + ' %' if fit.get('xy_scale_diff_pct') is not None else ''}. Glass corners: {h.escape(glass_src)}.</p>
<p class="sub">Every pixel of the fixed camera is turned into printer X/Y with those points; the substrate's glass corners are measured in each scan and matched to the reference glass (the red dot fixes which way round). The bridges are placed from that measured corner, so the toolpath follows the glass.</p></div>

<h2>5 · G-code</h2>
<div class="grid">
<div class="card"><b>Original (reference)</b><div>{dl(ref_gc, 'REFERENCE_scrub.gcode')}</div><pre>{h.escape(chr(10).join(ref_gc.splitlines()[:40]))}{chr(10) + '…' if len(ref_gc.splitlines()) > 40 else ''}</pre></div>
<div class="card"><b>Calibrated ({h.escape(sid)})</b><div>{dl(new_gc, f'{sid}_scrub.gcode')}</div><pre>{h.escape(chr(10).join(head_lines + [ln for ln in new_gc.splitlines() if not ln.startswith(';')][:40 - min(len(head_lines), 30)]))}{chr(10) + '…'}</pre></div>
</div>
</main></body></html>"""
    return Response(page, media_type="text/html",
                    headers={"Content-Disposition": f'attachment; filename="PAPA_{sid}_vs_reference.html"'})


@app.get("/api/align/substrate/{sid}/compare")
def align_substrate_compare(sid: str) -> dict:
    return _compare(sid)


@app.get("/api/align/substrate/{sid}/gcode")
def align_substrate_gcode(sid: str, z: float | None = None) -> Response:
    """This substrate's toolpath as G-code: the reference G-code file moved onto
    its glass when there is one, otherwise its scrub plan (the reference sketch
    on its glass, or its own pattern on its array) written out. z: contact Z
    when the Scrub tab has none yet."""
    sc = _scan_or_400()
    i = _sid_index(sc, sid)
    if _camera_axes()[0] is None or sc.get("result") is None:
        raise HTTPException(400, "Teach the camera points first.")
    info = (sc.get("mount_info") or [None] * (i + 1))[i]
    name = _ref_cfg().get("gcode_name") or "toolpath.gcode"
    vm, mst = _vs_master(sc, sid), _master()
    if mst.get("gcode") and vm is not None and _bridges_from(sid) != "own":
        # the master automation, turned and shifted from the master's array onto this one
        head = "\n".join([
            f"; PAPA: master path ({mst.get('gcode_name') or 'master G-code'}) moved onto {sid}" + _slot_txt(sc, sid),
            f"; scan {sc.get('scan_id', '-')} at {sc['time']}; master recorded on slot {vm['master_slot']}",
            f"; slot step X{vm['step_mm'][0]:+.3f} Y{vm['step_mm'][1]:+.3f} mm (mount spacing: {vm['spacing']})",
            f"; vs master: array turned {vm['rotation_deg']:+.3f} deg, shifted X{vm['shift_mm'][0]:+.3f} "
            f"Y{vm['shift_mm'][1]:+.3f} mm from where the master array would be"])
        try:
            text, _ = refmod.transform_gcode(mst["gcode"], vm["R"], vm["t"], header=head)
        except refmod.ReferenceError as exc:
            raise HTTPException(400, str(exc)) from exc
        return Response(text, media_type="text/plain",
                        headers={"Content-Disposition": f'attachment; filename="{sid}_{mst.get("gcode_name") or "master.gcode"}"'})
    # the bridge sketch wins: the G-code file is used only when there is no sketch
    if _ref_gcode() is not None and _ref_sketch() is None and _ref_ready()[0]:
        if info is None:
            raise HTTPException(400, f"{sid} has no glass corners yet: set them in the sketcher.")
        mt = info["match"]
        head = "\n".join([
            f"; PAPA: reference toolpath moved onto substrate {sid}" + _slot_txt(sc, sid),
            f"; scan {sc.get('scan_id', '-')} at {sc['time']}; glass corners {info['source']}",
            f"; turned {mt.rotation_deg:+.3f} deg, centre moved {mt.shift_mm[0]:+.3f}, {mt.shift_mm[1]:+.3f} mm; "
            f"fit {mt.rms_mm:.3f} mm; red dot {'found' if mt.red_found else 'NOT found'}",
        ] + [f"; WARNING: {w}" for w in mt.warnings])
        try:
            text, _ = refmod.transform_gcode(_ref_gcode() or "", mt.R, mt.t, header=head)
        except refmod.ReferenceError as exc:
            raise HTTPException(400, str(exc)) from exc
    else:
        p, pattern = _substrate(sid)
        st = alignmod.scrub_settings(_scrub_settings(), pattern, p)
        if not st.get("start") or st["start"].get("z") is None:
            if z is None:
                raise HTTPException(400, "No contact Z yet: set it on the Scrub tab (Set start here) or give one.")
            st["start"] = {"x": round(p.origin_mm[0], 4), "y": round(p.origin_mm[1], 4), "z": float(z)}
        src = sc["result"].pattern_source.get(sid)
        lines = [
            f"; PAPA: {pattern.get('name') or 'pattern'} on substrate {sid}" + _slot_txt(sc, sid)
            + {"reference": " (the REFERENCE toolpath, modified for this glass)",
               "glass": " (the reference toolpath with this substrate's own bridge edits, on its glass)"}.get(
                src, " (placed on its array)"),
            f"; scan {sc.get('scan_id', '-')} at {sc['time']}; origin X{p.origin_mm[0]:.3f} Y{p.origin_mm[1]:.3f}, "
            f"turned {p.rotation_deg:+.3f} deg"]
        if src in ("reference", "glass"):
            cmp_ = _compare(sid, st["start"]["z"])
            lines.append(f"; vs reference: glass turned {cmp_['rotation_deg']:+.3f} deg, centre moved "
                         f"{cmp_['shift_mm'][0]:+.3f}, {cmp_['shift_mm'][1]:+.3f} mm; red dot "
                         f"{'found' if cmp_['red_found'] else 'NOT found'}")
            if src == "glass":
                lines.append(f"; bridge edits vs reference: {cmp_['edited']} changed (up to {cmp_['max_edit_mm']:.3f} mm), "
                             f"{cmp_['added']} added, {len(cmp_['removed'])} removed")
            for b in cmp_["bridges"]:
                if b.get("added"):
                    lines.append(f";   {b['id']}: NEW (not in the reference) at X{b['new'][0]:.3f} Y{b['new'][1]:.3f}")
                    continue
                ed = (f"; edited {b['edit'][0]:+.3f}, {b['edit'][1]:+.3f} mm on the glass" if b["edit_mm"] > 0.0005 else "")
                rs = (f"; resized {b['resized'][0]:+.3f} x {b['resized'][1]:+.3f}" if any(abs(v) > 0.0005 for v in b["resized"]) else "")
                lines.append(f";   {b['id']}: X{b['ref'][0]:.3f} Y{b['ref'][1]:.3f} -> X{b['new'][0]:.3f} Y{b['new'][1]:.3f} "
                             f"(moved {b['moved'][0]:+.3f}, {b['moved'][1]:+.3f}; {b['dist']:.3f} mm{ed}{rs})")
            lines += [f";   {b['id']}: REMOVED (was X{b['ref'][0]:.3f} Y{b['ref'][1]:.3f})" for b in cmp_["removed"]]
        head = "\n".join(lines + [f"; WARNING: {w}" for w in p.warnings])
        try:
            text = scrubmod.to_gcode(st, hub.machine.axes, header=head, safe_z=_travel_z())
        except scrubmod.ScrubError as exc:
            raise HTTPException(400, str(exc)) from exc
        name = "scrub.gcode"
    return Response(text, media_type="text/plain",
                    headers={"Content-Disposition": f'attachment; filename="{sid}_{name}"'})


@app.post("/api/align/settings")
def align_settings(payload: dict) -> dict:
    hub.require_idle()
    ranges = {"size_tolerance_mm": (0.01, 5.0), "max_rotation_deg": (0.1, 45.0)}
    updates = {}
    for key, (lo, hi) in ranges.items():
        if key in payload:
            v = float(payload[key])
            if not lo <= v <= hi:
                raise HTTPException(400, f"{key} must be {lo:g} to {hi:g}")
            updates[key] = v
    if updates:
        _patch_calibration({"alignment": updates})
    _refresh_scan()
    return _align_info()


def _refresh_scan() -> None:
    """Re-place and redraw the last scan after a pattern or setting change (no new photo)."""
    if hub.align_scan:
        _render_scan(hub.align_scan)


@app.post("/api/align/pattern")
def align_pattern(payload: dict) -> dict:
    """Give substrates a pattern. Body: targets ["S1", ...] and one of
    sketch (a bridge-sketcher export), copy_from "S2", or clear true
    (back to the Scrub tab sketch)."""
    hub.require_idle()
    targets = [str(t) for t in payload.get("targets") or []]
    if not targets or not all(t.startswith("S") and t[1:].isdigit() for t in targets):
        raise HTTPException(400, "targets must be substrate names like S1, S2")
    patterns = dict(_align_settings()["patterns"])
    if payload.get("clear"):
        for t in targets:
            patterns.pop(t, None)
    else:
        if payload.get("copy_from"):
            src = patterns.get(str(payload["copy_from"]))
            pattern = dict(src) if src else _scrub_tab_pattern()
        elif payload.get("sketch"):
            pattern = alignmod.pattern_from_sketch(payload["sketch"], str(payload.get("name") or ""))
            if payload.get("frame") == "glass":
                pattern["frame"] = "glass"      # drawn over the whole glass, like the reference sketch
            elif hub.align_scan and hub.align_scan.get("result") is None:
                pattern["drawn_on"] = "camera view"
        else:
            raise HTTPException(400, "send sketch, copy_from or clear")
        try:
            pattern["bridges"] = scrubmod.clean_bridges(pattern["bridges"])
        except scrubmod.ScrubError as exc:
            raise HTTPException(400, str(exc)) from exc
        w, h = pattern["area"]["w"], pattern["area"]["h"]
        if not (1.0 <= w <= 100.0 and 1.0 <= h <= 100.0):
            raise HTTPException(400, "the pattern area must be 1 to 100 mm on each side")
        for t in targets:
            patterns[t] = pattern
    raw = dict(hub.cal.raw.get("alignment") or {})
    raw["patterns"] = patterns
    _patch_calibration({"alignment": raw})
    _refresh_scan()
    return _align_info()


@app.post("/api/align/camera/teach")
def align_teach(payload: dict) -> dict:
    """Pair a clicked camera pixel with where the gantry is now (the tool tip
    jogged over the same mark)."""
    hub.require_idle()
    try:
        px = [float(payload["px"][0]), float(payload["px"][1])]
        if payload.get("view") == "corrected":
            # clicked on the corrected view: find which photo size makes a view that big
            want = (int(payload["image_size"][0]), int(payload["image_size"][1]))
            size = next((list(sz) for sz in corrmod.PHOTO_MODES
                         if corrmod.get_correction(sz).output_size == want), None)
            if size is None:
                raise HTTPException(400, f"no camera frame size gives a {want[0]} x {want[1]} corrected view")
            px = corrmod.get_correction(size).to_original([px])[0].tolist()
        else:
            size = [int(payload["photo_size"][0]), int(payload["photo_size"][1])]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise HTTPException(400, "send px [x, y] and photo_size [w, h]") from exc
    if not corrmod.supported(size):
        raise HTTPException(400, f"no lens calibration for {size[0]} x {size[1]} frames")
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first.")
    pts = _camera_points()
    if pts["points_px"] and list(pts["photo_size"]) != size:
        raise HTTPException(400, f"the saved points were clicked on {pts['photo_size'][0]} x "
                                 f"{pts['photo_size'][1]} frames; clear them to change size")
    zs = pts["points_z"] if len(pts["points_z"]) == len(pts["points_mm"]) else [None] * len(pts["points_mm"])
    pts["points_px"].append([round(px[0], 2), round(px[1], 2)])
    pts["points_mm"].append([round(p.x, 3), round(p.y, 3)])
    pts["points_z"] = zs + [round(float(p.z), 3) if "z" in p.homed else None]     # the tip's Z, for the record
    lvs = pts["points_level"] if len(pts["points_level"]) == len(zs) else [None] * len(zs)
    lv_ = payload.get("level")
    pts["points_level"] = lvs + [lv_ if lv_ in ("mount", "glass", "tip") else "tip"]
    pts["photo_size"] = size
    _patch_calibration({"detection": {"camera_to_machine": pts}})
    return _align_info()


@app.post("/api/align/camera/delete")
def align_teach_delete(payload: dict) -> dict:
    hub.require_idle()
    pts = _camera_points()
    if payload.get("all"):
        pts["points_px"], pts["points_mm"], pts["points_z"], pts["points_level"] = [], [], [], []
    else:
        i = int(payload.get("index", -1))
        if not 0 <= i < len(pts["points_px"]):
            raise HTTPException(400, "no such camera point")
        del pts["points_px"][i]
        del pts["points_mm"][i]
        if i < len(pts["points_z"]):
            del pts["points_z"][i]
        if i < len(pts["points_level"]):
            del pts["points_level"][i]
    _patch_calibration({"detection": {"camera_to_machine": pts}})
    return _align_info()


@app.post("/api/align/scrub")
def align_scrub(payload: dict) -> dict:
    """Scrub one substrate with the swab already in the jaws."""
    hub.require_idle()
    st = _substrate_scrub(str(payload.get("id")), bool(payload.get("force")))
    try:
        hub.thread = hub.scrub.start(st, hub.guard.ref, hub.guard.floor, _travel_z())
    except scrubmod.ScrubError as exc:
        raise HTTPException(400, str(exc)) from exc
    return hub.scrub.status.as_dict()


@app.post("/api/align/routine")
def align_routine(payload: dict) -> dict:
    """Routine 1 (grip, scrub, dispose) on one substrate."""
    hub.require_idle()
    st = _substrate_scrub(str(payload.get("id")), bool(payload.get("force")))
    try:
        hub.thread = hub.routine.start(_auto_settings(), st, hub.guard.ref, hub.guard.floor)
    except (routinemod.RoutineError, scrubmod.ScrubError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return hub.routine.status.as_dict()


# ---------- run every filled slot, in slot order; empty slots are skipped ----------

def _run_plan(sc: dict) -> list[dict]:
    """Slot 1, 2, ... in order: run the substrate found there, or skip an
    empty slot (and say why a filled one cannot run)."""
    sm = _slot_map(sc)
    if not sm:
        raise HTTPException(400, "Set the slot grid first (Slots → Set slot grid).")
    subs = {s["id"]: s for s in ((_align_info().get("scan") or {}).get("substrates") or [])}
    plan = []
    for c in sm["cells"]:
        sid = c["sid"]
        if not sid:
            plan.append({"slot": c["slot"], "sid": None, "run": False, "why": "empty"})
            continue
        s = subs.get(sid) or {}
        probs = list(s.get("problems") or [])
        plan.append({"slot": c["slot"], "sid": sid, "run": True, "problems": probs,
                     "bridges_from": s.get("bridges_from"), "vs_master": s.get("vs_master")})
    return plan


@app.get("/api/align/run-plan")
def align_run_plan() -> dict:
    sc = _scan_or_400()
    plan = _run_plan(sc)
    return {"plan": plan, "runs": [p["slot"] for p in plan if p["run"]],
            "skips": [p["slot"] for p in plan if not p["run"]], "batch": _BATCH.as_dict()}


@app.get("/api/align/run-all/gcode")
def align_run_all_gcode(z: float | None = None) -> Response:
    """One G-code file for the whole mount: each filled slot's own G-code
    (master path moved onto its array, or its own bridges) in slot order;
    empty slots are skipped."""
    sc = _scan_or_400()
    plan = _run_plan(sc)
    runs = [p for p in plan if p["run"]]
    if not runs:
        raise HTTPException(400, "No substrate in any slot.")
    parts = [f"; PAPA: all filled slots, in slot order · scan {sc.get('scan_id', '-')} at {sc['time']}",
             f"; runs slots {', '.join(str(p['slot']) for p in runs)}; empty (skipped): "
             + (", ".join(str(p['slot']) for p in plan if not p['run']) or "none")]
    for p in plan:
        if not p["run"]:
            parts.append(f"\n; ===== slot {p['slot']}: empty, skipped =====")
            continue
        parts.append(f"\n; ===== slot {p['slot']}: {p['sid']} =====")
        parts.append(align_substrate_gcode(p["sid"], z).body.decode())
    return Response("\n".join(parts) + "\n", media_type="text/plain",
                    headers={"Content-Disposition": 'attachment; filename="all_slots.gcode"'})


class _Batch:
    def __init__(self) -> None:
        self.running = False
        self.mode = ""
        self.queue: list[dict] = []
        self.current: dict | None = None
        self.done: list[dict] = []
        self.error: str | None = None
        self.stop = False

    def as_dict(self) -> dict:
        return {"running": self.running, "mode": self.mode, "current": self.current,
                "queue": [{"slot": q["slot"], "sid": q["sid"]} for q in self.queue],
                "done": self.done, "error": self.error, "stopping": self.stop and self.running}


_BATCH = _Batch()


@app.get("/api/align/run-all")
def align_run_all_status() -> dict:
    return _BATCH.as_dict()


@app.post("/api/align/run-all")
def align_run_all(payload: dict) -> dict:
    """Run every filled slot one after the other, in slot order, on the
    printer: mode "routine" (Routine 1: grip a swab, scrub, dispose) or
    "scrub" (scrub with the swab already in the jaws). Empty slots are
    skipped. Every slot is checked before anything moves; a failure stops
    the rest."""
    hub.require_idle()
    sc = _scan_or_400()
    mode = str(payload.get("mode") or "routine")
    if mode not in ("routine", "scrub"):
        raise HTTPException(400, "mode: routine or scrub")
    force = bool(payload.get("force"))
    plan = [p for p in _run_plan(sc) if p["run"]]
    only = payload.get("slots")
    if only:
        plan = [p for p in plan if p["slot"] in {int(v) for v in only}]
    if not plan:
        raise HTTPException(400, "No substrate in any slot to run.")
    jobs = []
    for p in plan:                              # check them all before moving anything
        try:
            st = _substrate_scrub(p["sid"], force)
        except HTTPException as exc:
            raise HTTPException(exc.status_code, f"Slot {p['slot']} ({p['sid']}): {exc.detail}") from exc
        jobs.append({"slot": p["slot"], "sid": p["sid"], "st": st})
    b = _BATCH
    b.__init__()
    b.running, b.mode, b.queue = True, mode, jobs[:]

    def run() -> None:
        try:
            while b.queue and not b.stop:
                job = b.queue.pop(0)
                b.current = {"slot": job["slot"], "sid": job["sid"]}
                if mode == "routine":
                    t = hub.routine.start(_auto_settings(), job["st"], hub.guard.ref, hub.guard.floor)
                    t.join()
                    err = hub.routine.status.error
                else:
                    t = hub.scrub.start(job["st"], hub.guard.ref, hub.guard.floor, _travel_z())
                    t.join()
                    err = getattr(hub.scrub.status, "error", None)
                err = err or None
                b.done.append({"slot": job["slot"], "sid": job["sid"], "error": err})
                if err:
                    b.error = f"Slot {job['slot']} ({job['sid']}): {err}"
                    break
            if b.stop and not b.error:
                b.error = "Stopped" + (f" before slot {b.queue[0]['slot']}" if b.queue else "")
        except Exception as exc:                 # noqa: BLE001
            b.error = str(exc) or type(exc).__name__
        finally:
            b.current, b.running = None, False

    hub.thread = threading.Thread(target=run, daemon=True, name="run-all-slots")
    hub.thread.start()
    return b.as_dict()


@app.post("/api/align/run-all/stop")
def align_run_all_stop(payload: dict | None = None) -> dict:
    """Stop the run: now (stops the slot being worked on, like Stop) or, with
    {after: true}, once the current slot is finished."""
    _BATCH.stop = True
    if not (payload or {}).get("after"):
        for r in (hub.routine, hub.scrub):
            try:
                r.stop()
            except Exception:                    # noqa: BLE001
                pass
    return _BATCH.as_dict()


# ---------- Z home on the load cell, heights, park, routine 2 ----------

def _zhome_settings() -> dict:
    return zhomemod.merged(hub.cal.raw.get("zhome"))


def _zhome_info() -> dict:
    st = _zhome_settings()
    return {"settings": st, "problems": zhomemod.problems(st, hub.guard.ref),
            "floor_would_be": zhomemod.floor_z(st), "target_force_n": hub.machine.zcal["target_force_n"],
            "abs": {k: zhomemod.absolute(st, k) for k in zhomemod.HEIGHTS},
            "positions": _setup_positions(), "loadcell": _lc_status()}


def _setup_positions() -> dict:
    a = _auto_settings()
    lc = hub.cal.load_cell
    slots = {x.id: x for x in hub.cal.slots if x.calibrated}

    def xy(o) -> dict | None:
        return None if o is None else {"x": round(float(o["x"]), 2), "y": round(float(o["y"]), 2)}

    pick = a.get("pickup")
    step = a.get("pickup_step") or {"x": 0.0, "y": 0.0}
    set2 = bool(step.get("x") or step.get("y"))
    return {
        "slide1": xy({"x": slots[1].x, "y": slots[1].y}) if 1 in slots else None,
        "slide2": xy({"x": slots[2].x, "y": slots[2].y}) if 2 in slots else None,
        "bin": xy(a.get("bin")),
        "swab1": xy(pick),
        "swab2": xy({"x": pick["x"] + step["x"], "y": pick["y"] + step["y"]}) if pick and set2 else None,
        "cell": xy(lc) if lc.get("xy_set") else None,
    }


def _lc_status() -> dict:
    lc = hub.loadcell
    return {"scaled": bool(getattr(lc, "scaled", True)),
            "scale": float(getattr(lc, "scale", 1.0) or 1.0),
            "saved": bool(hub.cal.load_cell.get("scale_counts_per_g"))}


@app.get("/api/zhome")
def zhome_info() -> dict:
    return _zhome_info()


_ZH_RANGES = {"ref_z": (10.0, 300.0), "probe_start_mm": (0.5, 20.0), "floor_margin_mm": (0.0, 5.0),
              "up_mm": (5.0, 290.0), "slide_mm": (-100.0, 200.0), "pickup_mm": (-100.0, 200.0),
              "bin_mm": (-100.0, 200.0), "safe_mm": (-100.0, 250.0)}


@app.post("/api/zhome/heights")
def zhome_heights(payload: dict) -> dict:
    """Heights are mm above the load cell contact. If Z is already homed on the
    cell, the taught Zs and the floor follow at once."""
    hub.require_idle()
    upd: dict[str, float] = {}
    for k, (lo, hi) in _ZH_RANGES.items():
        if payload.get(k) is not None:
            v = float(payload[k])
            if not lo <= v <= hi:
                raise HTTPException(400, f"{k} must be {lo:g} to {hi:g}")
            upd[k] = v
    if "ref_z" in upd and _zhome_settings().get("ref") is not None:
        raise HTTPException(400, "ref_z is fixed by the last Z home; home Z again to change it")
    if upd:
        _patch_calibration({"zhome": upd})
    st = _zhome_settings()
    if st.get("ref") is not None and st["ref"] == hub.guard.ref:
        _patch_calibration(zhomemod.patch_for(st, hub.cal.raw.get("autonomous"), hub.cal.raw.get("scrub"), hub.guard.ref))
        hub.guard.set_floor(zhomemod.floor_z(st))
    return _zhome_info()


def _wait_z(target: float, timeout: float = 3.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if abs(hub.printer.position().z - target) < 0.01:
            return
        time.sleep(0.05)


def _loadcell_alive() -> None:
    """Read the cell once before any motion, so a dead wire stops the run at the
    start, not after the head has travelled to the cell."""
    try:
        getattr(hub.loadcell, "wake", hub.loadcell.read_counts)()
        settle = getattr(hub.loadcell, "settle", None)
        steady = settle() if settle else True
    except Exception as exc:                               # noqa: BLE001
        raise HTTPException(409, f"The load cell is not answering ({exc}). Check its four wires and power, then try again. Nothing moved.") from exc
    if not steady:
        raise HTTPException(409, "The load cell is not settling (readings keep jumping). Check its wires and power, then try again. Nothing moved.")


@app.post("/api/zhome/run")
def zhome_run(payload: dict | None = None) -> dict:
    """Probe the cell to the target force, call that Z `ref_z`, re-derive every
    taught Z and the floor from the typed heights, and rise to the safe Z."""
    hub.require_idle()
    hub.stop_sampler()
    _loadcell_alive()
    lc, zc, sp = hub.cal.load_cell, hub.machine.zcal, hub.machine.speeds
    if hub.guard.floor is None:
        raise HTTPException(400, "Set a Z floor first (a few mm below the load cell) so the probe may descend")
    st = _zhome_settings()
    framed = st.get("ref") is not None and st["ref"] == hub.guard.ref
    if not lc.get("xy_set"):
        raise HTTPException(400, "Set the load cell position first (Set here on the Load cell row)")
    if not framed and not lc.get("z_safe_set"):
        raise HTTPException(400, "Set the load cell position first, with the tip 3 to 5 mm above the cell (Set here on the Load cell row)")
    if not getattr(hub.loadcell, "scaled", True):
        raise HTTPException(400, "Scale the load cell first (known mass, once)")
    p = hub.printer.position()
    if not all(a in p.homed for a in "xyz"):
        raise HTTPException(400, "Home X and Y and set Z first")
    if lc.get("z_safe_set") and lc.get("z_safe") is not None:
        # the probe start the operator saved by hand (tip 3-5 mm above the cell): lower there,
        # then step down slowly
        start_z = float(lc["z_safe"])
    else:
        start_z = float(st["ref_z"]) + float(st["probe_start_mm"])
    if start_z < hub.guard.floor or (hub.guard.ceiling is not None and start_z > hub.guard.ceiling):
        raise HTTPException(400, "the probe start Z is outside the Z floor / ceiling")
    if p.z < HOME_LIFT_Z:                      # travel to the cell at the travel height, never lower
        hub.printer.move(z=HOME_LIFT_Z, speed_mm_s=min(float(sp.get("z_lift", 10.0)), 10.0))
    try:
        r = zhomemod.probe(hub.printer, hub.loadcell, lc, zc, sp, start_z=start_z)
    except (GripFailed, OverForce) as exc:
        raise HTTPException(409, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:                               # noqa: BLE001
        import logging, traceback
        logging.getLogger("papa").error("Z probe failed: %s", traceback.format_exc())
        raise HTTPException(500, f"Z probe crashed: {type(exc).__name__}: {exc}") from exc
    new_z = zhomemod.declare(hub.printer._inner if hasattr(hub.printer, "_inner") else hub.printer,
                             float(st["ref_z"]), r.stepped_z, r.contact_z)
    _wait_z(new_z)
    hub.guard.reset_reference(float(st["ref_z"]) + float(st["up_mm"]))
    # Z was just redefined: keep the hand-saved probe start the same height above the contact
    above = start_z - float(r.contact_z)
    _patch_calibration({"load_cell": {"z_safe": round(float(st["ref_z"]) + above, 3), "z_safe_set": True}})
    ref = hub.guard.ref
    _patch_calibration({"zhome": {"ref": ref, "homed_at": time.time(), "last_check": None,
                                  "first_contact_z_before": round(r.contact_z, 4)}})
    st = _zhome_settings()
    hub.guard.set_floor(zhomemod.floor_z(st))
    _patch_calibration(zhomemod.patch_for(st, hub.cal.raw.get("autonomous"), hub.cal.raw.get("scrub"), ref))
    hub.printer.move(z=HOME_LIFT_Z, speed_mm_s=min(float(sp.get("z_lift", 10.0)), 10.0))
    return {"contact_z_before": round(r.contact_z, 4), "force_n": round(r.force_n, 3), "steps": r.steps,
            "ref_z": st["ref_z"], "floor": hub.guard.floor, **_zhome_info()}


@app.post("/api/zhome/check")
def zhome_check() -> dict:
    """Probe the cell with the swab in the jaws and report the drift. Z is not changed."""
    hub.require_idle()
    hub.stop_sampler()
    _loadcell_alive()
    st = _zhome_settings()
    if st.get("ref") is None or st["ref"] != hub.guard.ref:
        raise HTTPException(400, "Home Z on the load cell first")
    safe = zhomemod.absolute(st, "safe_mm")
    if safe is None:
        raise HTTPException(400, "Set the safe height first")
    lc = hub.cal.load_cell
    if not lc.get("xy_set"):
        raise HTTPException(400, "Capture the load cell XY first")
    try:
        r = zhomemod.check(hub.printer, hub.loadcell, lc, hub.machine.zcal, hub.machine.speeds, st, safe)
    except (GripFailed, OverForce) as exc:
        raise HTTPException(409, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:                               # noqa: BLE001
        import logging, traceback
        logging.getLogger("papa").error("Z probe failed: %s", traceback.format_exc())
        raise HTTPException(500, f"Z probe crashed: {type(exc).__name__}: {exc}") from exc
    _patch_calibration({"zhome": {"last_check": r}})
    return r


@app.post("/api/park")
def park() -> dict:
    hub.require_idle()
    st = _zhome_settings()
    safe = _auto_settings().get("safe_z")
    if safe is None:
        raise HTTPException(400, "Save the safe Z first")
    if not zhomemod.park(hub.printer, float(safe)):
        raise HTTPException(400, "Z is not set")
    return position()


@app.on_event("shutdown")
def _park_on_exit() -> None:
    """Leave the head at the safe Z, so the next Z home does not start low."""
    try:
        if hub.busy or not hub.devices["printer"].built:
            return
        safe = _auto_settings().get("safe_z")
        if safe is not None:
            zhomemod.park(hub.printer, float(safe))
    except Exception:                                      # noqa: BLE001
        pass


def _routine2_slides(payload: dict) -> list[dict]:
    ids = payload.get("slides") or ["1", "2"]
    if len(ids) != 2:
        raise HTTPException(400, "Routine 2 needs exactly two slides, e.g. S1 and S2")
    st = _zhome_settings()
    z = zhomemod.absolute(st, "slide_mm")
    out = []
    for sid in ids:
        if str(sid).strip().isdigit():
            # a slot corner captured by hand on the Slide tab: the corner is the pattern's start
            n = int(str(sid).strip())
            slot = next((x for x in hub.cal.slots if x.id == n), None)
            if slot is None or not slot.calibrated:
                raise HTTPException(400, f"Slide {n}: capture its top-left corner on the Slide tab first")
            if z is None:
                raise HTTPException(400, "Set the slide height first")
            s = dict(_scrub_settings())
            s["start"] = {"x": slot.x, "y": slot.y, "z": z, "ref": hub.guard.ref}
            s["rotation_deg"] = 0.0
        else:
            s = _substrate_scrub(str(sid), bool(payload.get("force")))
            if z is not None and s.get("start"):
                s["start"] = {**s["start"], "z": z, "ref": hub.guard.ref}
        out.append(s)
    return out


def _routine2_extra() -> list[str]:
    st = _zhome_settings()
    bad = zhomemod.problems(st, hub.guard.ref)
    lc = hub.cal.load_cell
    if not lc.get("xy_set"):
        bad.append("Capture the load cell XY.")
    if not getattr(hub.loadcell, "scaled", True):
        bad.append("Scale the load cell (known mass, once).")
    return bad


@app.get("/api/routine2")
def routine2_info() -> dict:
    bad = _routine2_extra()
    return {"problems": bad, "ready": not bad, "status": hub.routine2.status.as_dict(),
            "last_check": hub.routine2.last_check or _zhome_settings().get("last_check")}


@app.get("/api/routine2/status")
def routine2_status() -> dict:
    return {**hub.routine2.status.as_dict(), "last_check": hub.routine2.last_check}


@app.post("/api/routine2/run")
def routine2_run(payload: dict | None = None) -> dict:
    hub.require_idle()
    hub.stop_sampler()
    _loadcell_alive()
    body = payload or {}
    slides = _routine2_slides(body)
    st = _zhome_settings()
    safe = float(zhomemod.absolute(st, "safe_mm") or _auto_settings().get("safe_z") or 0)
    lc, zc, sp = hub.cal.load_cell, hub.machine.zcal, hub.machine.speeds

    def check_fn(stop):
        r = zhomemod.check(hub.printer, hub.loadcell, lc, zc, sp, _zhome_settings(), safe, stop)
        _patch_calibration({"zhome": {"last_check": r}})
        return r

    def park_fn():
        zhomemod.park(hub.printer, safe)

    try:
        hub.thread = hub.routine2.start2(_auto_settings(), slides, hub.guard.ref, hub.guard.floor,
                                         check_fn, park_fn, int(body.get("swab_index", 0)), _routine2_extra())
    except (routinemod.RoutineError, scrubmod.ScrubError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return hub.routine2.status.as_dict()


# ---------- Routine 3 x 3: Routine 2 over the whole mount ----------

# Mount-to-mount spacing from the caliper photos (IMG_5118-5122): reading minus
# the 0.205 in mount-edge-to-pocket offset. Columns go +X, rows go down (-Y).
GRID_COL_MM = (1.995 * 25.4, 0.0)        # 50.673 mm
GRID_ROW_MM = (0.0, -2.011 * 25.4)       # -51.079 mm
GRID_ANCHOR_SLOT = 2                     # Routine 2's slide A (Slide 1 corner) is this grid slot


def _grid_spacing() -> tuple[list[float], list[float], str]:
    """Entered mount spacing (Master path panel) if set, else the caliper values."""
    sp = _master().get("spacing") or {}
    col = sp.get("col") or list(GRID_COL_MM)
    row = sp.get("row") or list(GRID_ROW_MM)
    src = "entered" if (sp.get("col") or sp.get("row")) else "caliper photos (1.995 in x 2.011 in)"
    return [float(v) for v in col], [float(v) for v in row], src


CORNER_DEFAULT = "high-x high-y"   # the slot points are the copper corner that is bottom-left in the camera photo
CORNER_REFS = {          # which corner of the array a slot's point is, in printer terms: (X side, Y side)
    "low-x low-y": (-1, -1), "high-x low-y": (1, -1), "low-x high-y": (-1, 1), "high-x high-y": (1, 1),
    "pattern-start": (0, 0),
}


def _travel_z() -> float | None:
    """The height to travel at between places: the saved safe height (Z
    reference panel), else the routine's safe Z. Scrubbing rises to it before
    any XY move and comes down only once over the start."""
    try:
        z = zhomemod.absolute(_zhome_settings(), "safe_mm") or _auto_settings().get("safe_z")
        return float(z) if z is not None else None
    except Exception:                                    # noqa: BLE001
        return None


def _reg_ref() -> tuple:
    """The slot points' corner of the copper as (X side, Y side), for papa.ops.registration."""
    sx, sy = CORNER_REFS[_corner_ref()]
    return (sx or -1, sy or -1)


def _corner_ref() -> str:
    """Which corner of the electrode array each slot's point is (see
    CORNER_REFS); "pattern-start" means the point is the pattern's own (0, 0)."""
    v = _master().get("corner_ref") or CORNER_DEFAULT
    return v if v in CORNER_REFS else CORNER_DEFAULT


def _pattern_top_left(x: float, y: float, h: float, w: float | None = None) -> tuple[float, float]:
    """The pattern's start (its own (0, 0), the sketch's top-left) from a slot's
    point, whichever corner of the array the point is. The array is the
    pattern's w x h rectangle; the point is its corner on the chosen X and Y side."""
    from papa.ops.geometry import axis_matrix

    sx, sy = CORNER_REFS[_corner_ref()]
    if sx == 0:
        return x, y
    if w is None:
        w = float(scrubmod.merged(_scrub_settings())["area"]["w"])
    (ax, ay), (bx, by) = axis_matrix(hub.machine.axes)
    ext_x = abs(w * ax + h * bx)                 # the rectangle's size along machine X and Y
    ext_y = abs(w * ay + h * by)
    x0 = x if sx < 0 else x - ext_x              # rectangle's low X and low Y
    y0 = y if sy < 0 else y - ext_y
    # the pattern's (0, 0) is the corner local +x and local +y run away from
    dx_, dy_ = w * ax + h * bx, w * ay + h * by
    sx0 = x0 if dx_ >= 0 else x0 + ext_x
    sy0 = y0 if dy_ >= 0 else y0 + ext_y
    return sx0, sy0


def _fit_grid(own: dict, cols: int) -> tuple | None:
    """Least-squares grid through the slots set by hand, with a column moving
    X only and a row moving Y only: ((x of column 1, X per column),
    (y of row 1, Y per row), worst distance of a set slot from the grid);
    None unless they span 2+ columns and 2+ rows."""
    import numpy as np

    if len(own) < 2:
        return None
    rc = {k: divmod(k - 1, cols) for k in own}
    c = np.array([rc[k][1] for k in own], float)
    r = np.array([rc[k][0] for k in own], float)
    if len(set(c)) < 2 or len(set(r)) < 2:
        return None
    x = np.array([float(own[k][0]) for k in own])
    y = np.array([float(own[k][1]) for k in own])
    cx, ox = np.polyfit(c, x, 1)
    ry, oy = np.polyfit(r, y, 1)
    res = float(np.max(np.hypot(ox + c * cx - x, oy + r * ry - y)))
    return (float(ox), float(cx)), (float(oy), float(ry)), res


def _grid_plan(payload: dict | None = None) -> dict:
    """Each slot of the 3 x 3 mount: its top-left corner (Slide 1's corner, taken
    as the anchor slot, moved by the mount spacing) and whether it runs: a slot
    runs if the last scan found a substrate in it; empty slots are skipped."""
    body = payload or {}
    anchor = int(body.get("anchor_slot") or _master().get("grid_anchor") or GRID_ANCHOR_SLOT)
    rows = cols = 3
    col, row, src = _grid_spacing()
    s1 = next((x for x in hub.cal.slots if x.id == 1), None)
    corner = (s1.x, s1.y) if s1 is not None and s1.calibrated else None
    ar, ac = divmod(anchor - 1, cols)
    filled, why_unknown = None, None
    if body.get("slots") is not None:
        filled = {int(v) for v in body["slots"]}
    else:
        sc = hub.align_scan
        sm = _slot_map(sc) if sc else None
        if sm is None:
            why_unknown = "Scan the substrates with the slot grid set, so empty slots can be skipped."
        else:
            filled = {c["slot"] for c in sm["cells"] if c["sid"]}
    cells = []
    own_all = {int(k): v for k, v in (_master().get("slot_corners") or {}).items()}
    fit = _fit_grid(own_all, cols)
    if fit is not None:
        # slots set by hand span 2+ columns and 2+ rows: the bases are identical and
        # square to the printer, so a column moves X only and a row moves Y only
        (ox, cx), (oy, ry), res = fit
        col, row = [cx, 0.0], [0.0, ry]
        src = f"fitted to slots {', '.join(map(str, sorted(own_all)))} set by hand"
    sh = _master().get("grid_shift") or [0, 0]          # whole grid moved by whole mounts (columns, rows)
    sc_, sr_ = int(sh[0]), int(sh[1])
    for k in range(1, rows * cols + 1):
        r, c = divmod(k - 1, cols)
        dx = (c - ac + sc_) * col[0] + (r - ar + sr_) * row[0]
        dy = (c - ac + sc_) * col[1] + (r - ar + sr_) * row[1]
        nx, ny = (_master().get("grid_nudge") or [0.0, 0.0])
        xy = None if corner is None else [round(corner[0] + dx + nx, 3), round(corner[1] + dy + ny, 3)]
        if fit is not None:
            xy = [round(ox + c * cx, 3), round(oy + r * ry, 3)]
        own = (_master().get("slot_corners") or {}).get(str(k))
        if own is not None:                       # set by hand for this slot: used as it is
            xy = [round(float(own[0]), 3), round(float(own[1]), 3)]
        run = filled is not None and k in filled
        cells.append({"slot": k, "corner": xy, "own": own is not None, "offset_mm": [round(dx, 3), round(dy, 3)], "run": run,
                      "why": None if run else ("empty" if filled is not None else "unknown")})
    problems = []
    if fit is not None and fit[2] > 1.5:
        problems.append(f"The slots set by hand are up to {fit[2]:.1f} mm off a straight, evenly spaced grid: "
                        "check them.")
    if corner is None and fit is None and not all(c["own"] for c in cells if c["run"]):
        problems.append("Routine 2's first slide is not saved yet: set Slide 1 · top-left in Where everything is "
                        "(it is grid slot %d)." % anchor)
    if why_unknown:
        problems.append(why_unknown)
    runs = [c["slot"] for c in cells if c["run"]]
    if filled is not None and not runs:
        problems.append("No substrate in any slot.")
    return {"anchor_slot": anchor, "corner_ref": _corner_ref(), "shift": [sc_, sr_], "nudge": _master().get("grid_nudge") or [0.0, 0.0], "spacing": {"col": col, "row": row, "source": src},
            "cells": cells, "runs": runs, "skips": [c["slot"] for c in cells if not c["run"]],
            "problems": problems}


def _slot_scrub(k: int, force: bool = False) -> dict:
    """The Scrub tab's pattern and settings for slot k, at the slide height (else
    the Scrub tab's Z). With confirmed alignment required (default), it is
    placed on the confirmed actual array (papa.ops.registration); an
    unconfirmed slot is refused. Otherwise it is placed on the theoretical
    origin."""
    cell = next((c for c in _grid_plan({"slots": [k]})["cells"] if c["slot"] == k), None)
    if cell is None or cell["corner"] is None:
        raise HTTPException(400, f"Slot {k} has no theoretical origin yet: set it (Save tip here / Type X/Y) or save "
                                 "Routine 2's first slide.")
    z = zhomemod.absolute(_zhome_settings(), "slide_mm")
    if z is None:
        z = (_scrub_settings().get("start") or {}).get("z")
    if z is None:
        raise HTTPException(400, "Set the slide height (Routine 2 setup) or the Scrub tab's start first.")
    ot = cell["corner"]
    if _reg_require():
        r = _reg_slot(k, cell=cell)
        if r.get("status") not in ("confirmed", "pushed"):
            why = {"flagged": "its alignment is outside the limits (" + "; ".join(r.get("problems") or []) + ")",
                   "to confirm": "its alignment is not confirmed yet",
                   "empty": "no array found or set on this photo", "incomplete": "only one corner is set",
                   "no calibration": "the camera is not calibrated"}.get(r.get("status"), r.get("status"))
            raise HTTPException(409, f"Slot {k}: {why}. Review it in Array alignment and confirm (or turn off "
                                     "'require confirmed alignment').")
        mm_ = r["measure"]
        s = regmod.corrected_settings(_shifted_bridges(_slot_settings(k), r.get("bridge_shift_mm")), ot,
                                      mm_["origin_actual"], mm_["theta_deg"],
                                      hub.machine.axes, float(z), _reg_ref())
    else:
        s = regmod.corrected_settings(_slot_settings(k), ot, ot, 0.0, hub.machine.axes, float(z), _reg_ref())
    s["start"] = {**s["start"], "ref": hub.guard.ref}
    dx, dy = _slide_nudge(k)
    if dx or dy:                      # one correction for every slide, in printer mm (+X right, +Y back)
        s["start"] = {**s["start"], "x": round(float(s["start"]["x"]) + dx, 4), "y": round(float(s["start"]["y"]) + dy, 4)}
    return s


def _slot_scrub_saved(k: int) -> dict:
    """Slot k's pattern on its saved slot point, no camera at all (+ the slide
    correction). For positioning by hand on any slide, array or not."""
    cell = next((c for c in _grid_plan({"slots": [k]})["cells"] if c["slot"] == k), None)
    if cell is None or cell["corner"] is None:
        raise HTTPException(400, f"Slot {k} has no saved position yet (Setup, Positions & heights).")
    ot = cell["corner"]
    z = _run_heights()["glass"]["z"] or 0.0
    s = regmod.corrected_settings(_slot_settings(k), ot, ot, 0.0, hub.machine.axes, float(z), _reg_ref())
    dx, dy = _slide_nudge(k)
    s["start"] = {**s["start"], "x": round(float(s["start"]["x"]) + dx, 4), "y": round(float(s["start"]["y"]) + dy, 4)}
    return s


def _slot_nudges() -> dict[str, list[float]]:
    out = {}
    for k, v in ((hub.cal.raw.get("run") or {}).get("slot_nudge") or {}).items():
        try:
            out[str(int(k))] = [float(v[0]), float(v[1])]
        except (TypeError, ValueError, IndexError):
            pass
    return out


def _slide_nudge(k: int | None = None) -> tuple[float, float]:
    """The shared slide correction, plus slide k's own correction if given."""
    v = (hub.cal.raw.get("run") or {}).get("slide_nudge") or [0.0, 0.0]
    try:
        dx, dy = float(v[0]), float(v[1])
    except (TypeError, ValueError, IndexError):
        dx, dy = 0.0, 0.0
    if k is not None:
        own = _slot_nudges().get(str(int(k)))
        if own:
            dx, dy = dx + own[0], dy + own[1]
    return dx, dy


@app.get("/api/run/slot-nudge")
def run_slot_nudge_get() -> dict:
    """Each slide's own X/Y correction (mm, +X right, +Y back), where each slide
    sits on the bed (its saved slot point) and the shared correction."""
    own = _slot_nudges()
    cells = {c["slot"]: c for c in _grid_plan({"slots": list(range(1, 10))})["cells"]}
    return {"shared": list(_slide_nudge()),
            "slots": [{"slot": k, "nudge": own.get(str(k), [0.0, 0.0]),
                       "xy": cells[k]["corner"] if k in cells else None} for k in range(1, 10)]}


@app.post("/api/run/slot-nudge")
def run_slot_nudge(payload: dict) -> dict:
    """{slot, dx, dy}: slide k's own correction in printer mm, added to where that
    slide is scribed (on top of the camera and the shared correction). Saved."""
    hub.require_idle()
    k = int(payload.get("slot") or 0)
    if not 1 <= k <= 9:
        raise HTTPException(400, "Slot 1 to 9.")
    try:
        dx, dy = float(payload.get("dx", 0)), float(payload.get("dy", 0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "dx and dy in mm") from exc
    if abs(dx) > 5 or abs(dy) > 5:
        raise HTTPException(400, "A per-slide correction over 5 mm is a setup problem, not a nudge.")
    own = _slot_nudges()
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        own.pop(str(k), None)
    else:
        own[str(k)] = [round(dx, 3), round(dy, 3)]
    _patch_calibration({"run": {**(hub.cal.raw.get("run") or {}), "slot_nudge": own}})
    return run_slot_nudge_get()


@app.get("/api/run/toolpath")
def run_toolpath(slot: int) -> dict:
    """The exact path one slide gets in the run, in the sketch's own frame (mm,
    y down), plus where its start lands on the machine and its turn, from the
    confirmed camera position and the slide correction."""
    try:
        sc_ = _slot_scrub(int(slot))
    except HTTPException as exc:
        raise HTTPException(exc.status_code, f"Slide {slot}: {exc.detail}") from exc
    st = scrubmod.merged(sc_)
    try:
        pl = scrubmod.plan(st)
    except scrubmod.ScrubError as exc:
        raise HTTPException(400, str(exc)) from exc
    keep = ("area", "bridges", "radius_mm", "pitch_mm", "rows", "segments", "hops", "scrub_mm",
            "start", "end", "uncovered_mask", "uncovered_pct", "est_s", "too_narrow", "path")
    return {"slot": int(slot), "plan": {k: pl.get(k) for k in keep},
            "swab_mm": float(st["swab_mm"]), "margin_mm": float(st["margin_mm"]),
            "pitch_frac": float(st["pitch_frac"]), "rows_from": st.get("rows_from"),
            "machine_start": {"x": sc_["start"]["x"], "y": sc_["start"]["y"]},
            "rotation_deg": float(sc_.get("rotation_deg") or 0.0), "nudge": list(_slide_nudge(int(slot))),
            "slot_nudge": _slot_nudges().get(str(int(slot)), [0.0, 0.0])}


@app.post("/api/run/slide-nudge")
def run_slide_nudge(payload: dict) -> dict:
    """{dx, dy} in printer mm added to every slide's scribe start (+X right, +Y back;
    left = negative X, toward the front = negative Y). Saved."""
    hub.require_idle()
    try:
        dx, dy = float(payload.get("dx", 0)), float(payload.get("dy", 0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "dx and dy in mm") from exc
    if abs(dx) > 10 or abs(dy) > 10:
        raise HTTPException(400, "A slide correction over 10 mm is a setup problem, not a nudge.")
    _patch_calibration({"run": {**(hub.cal.raw.get("run") or {}), "slide_nudge": [round(dx, 3), round(dy, 3)]}})
    return {"slide_nudge": [round(dx, 3), round(dy, 3)]}


@app.post("/api/routine3x3/scrub")
def routine3x3_scrub(payload: dict) -> dict:
    """Scrub one slot with the swab already in the jaws: the Scrub tab's
    pattern from that slot's point. Nothing else (no Z check, no swab swap)."""
    hub.require_idle()
    try:
        k = int(payload.get("slot"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "slot: 1 to 9") from exc
    st = _slot_scrub(k, bool(payload.get("force")))
    try:
        hub.thread = hub.scrub.start(st, hub.guard.ref, hub.guard.floor, _travel_z())
    except scrubmod.ScrubError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**hub.scrub.status.as_dict(), "slot": k, "start": st["start"]}


@app.post("/api/routine3x3/corner-ref")
def routine3x3_corner_ref(payload: dict) -> dict:
    v = payload.get("corner")
    if v not in CORNER_REFS:
        raise HTTPException(400, "corner: " + ", ".join(CORNER_REFS))
    m = _master()
    m["corner_ref"] = v
    _save_master(m)
    return routine3x3_info()


@app.post("/api/routine3x3/slot-corner")
def routine3x3_slot_corner(payload: dict) -> dict:
    """Set one slot's array corner by hand: {slot, here: true} takes the tip's
    X and Y now; {slot, x, y} takes typed values; {slot, clear: true} goes back
    to the calculated grid; {clear_all: true} for every slot. Saved."""
    m = _master()
    own = dict(m.get("slot_corners") or {})
    if payload.get("clear_all"):
        own = {}
    else:
        try:
            k = int(payload.get("slot"))
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, "slot: 1 to 9") from exc
        if not 1 <= k <= 9:
            raise HTTPException(400, "slot: 1 to 9")
        if payload.get("clear"):
            own.pop(str(k), None)
        else:
            if payload.get("here"):
                p = hub.printer.position()
                if not all(a in p.homed for a in "xy"):
                    raise HTTPException(400, "Home X and Y first.")
                x, y = p.x, p.y
            else:
                try:
                    x, y = float(payload["x"]), float(payload["y"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise HTTPException(400, "x and y in mm") from exc
            if not hub.machine.in_limits(x, y, hub.machine.limits["z"][1]):
                raise HTTPException(400, f"X {x:.2f} Y {y:.2f} is outside the machine limits.")
            if not payload.get("keep_others_calculated"):
                # lock every other slot where it is now, so changing one never moves the rest
                for c in _grid_plan({"slots": list(range(1, 10))})["cells"]:
                    if c["slot"] != k and str(c["slot"]) not in own and c.get("corner") is not None:
                        own[str(c["slot"])] = [round(float(c["corner"][0]), 3), round(float(c["corner"][1]), 3)]
            own[str(k)] = [round(x, 3), round(y, 3)]
    m["slot_corners"] = own
    _save_master(m)
    return routine3x3_info()


@app.post("/api/routine3x3/correct")
def routine3x3_correct(payload: dict) -> dict:
    """The tip is exactly on this slot's array corner: {slot: k}. The difference
    between where the tip is and where the grid put that corner is applied to
    every slot (the mounts are identical). {reset: true} removes it."""
    m = _master()
    if payload.get("reset"):
        m.pop("grid_nudge", None)
    else:
        try:
            k = int(payload.get("slot"))
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, "slot: 1 to 9") from exc
        p = hub.printer.position()
        if not all(a in p.homed for a in "xy"):
            raise HTTPException(400, "Home X and Y first.")
        cell = next((c for c in _grid_plan()["cells"] if c["slot"] == k), None)
        if cell is None or cell["corner"] is None:
            raise HTTPException(400, "Save Routine 2's first slide (Slide 1 · top-left) first.")
        old = m.get("grid_nudge") or [0.0, 0.0]
        dx, dy = p.x - cell["corner"][0], p.y - cell["corner"][1]
        if abs(dx) > 15 or abs(dy) > 15:
            raise HTTPException(400, f"The tip is {dx:+.2f}, {dy:+.2f} mm from slot {k}'s corner: more than 15 mm. "
                                     "Is it on the right mount? Use the shift buttons for whole mounts.")
        m["grid_nudge"] = [round(old[0] + dx, 3), round(old[1] + dy, 3)]
    _save_master(m)
    return routine3x3_info()


@app.post("/api/routine3x3/shift")
def routine3x3_shift(payload: dict) -> dict:
    """Move every slot's corner by whole mounts: {cols: +1 | -1} (toward slot
    3 / toward slot 1), {rows: +1 | -1} (toward slot 7 / toward slot 1), or
    {reset: true}. Saved."""
    m = _master()
    sh = list(m.get("grid_shift") or [0, 0])
    if payload.get("reset"):
        sh = [0, 0]
    else:
        sh[0] += int(payload.get("cols") or 0)
        sh[1] += int(payload.get("rows") or 0)
    if abs(sh[0]) > 3 or abs(sh[1]) > 3:
        raise HTTPException(400, "That moves the grid more than 3 mounts.")
    m["grid_shift"] = sh
    _save_master(m)
    return routine3x3_info()


@app.post("/api/routine3x3/anchor")
def routine3x3_anchor(payload: dict) -> dict:
    """Which grid slot Routine 2's first slide (Slide 1's saved corner) sits in."""
    try:
        k = int(payload.get("slot"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "slot: 1 to 9") from exc
    if not 1 <= k <= 9:
        raise HTTPException(400, "slot: 1 to 9")
    m = _master()
    m["grid_anchor"] = k
    _save_master(m)
    return routine3x3_info()


@app.post("/api/routine3x3/flip")
def routine3x3_flip(payload: dict) -> dict:
    """Turn round which way the grid's columns ({axis: "col"}) or rows
    ({axis: "row"}) run on the printer. Saved as the mount spacing."""
    col, row, _ = _grid_spacing()
    ax = payload.get("axis")
    if ax == "col":
        col = [-col[0], -col[1]]
    elif ax == "row":
        row = [-row[0], -row[1]]
    else:
        raise HTTPException(400, "axis: col or row")
    m = _master()
    m["spacing"] = {"col": [round(v, 4) for v in col], "row": [round(v, 4) for v in row]}
    _save_master(m)
    return routine3x3_info()


@app.get("/api/routine3x3")
def routine3x3_info() -> dict:
    plan = _grid_plan()
    bad = plan["problems"] + _routine2_extra()
    if _zhome_settings().get("slide_mm") is None and "Set the slide height." not in bad:
        bad.append("Set the slide height.")
    return {**plan, "problems": bad, "ready": not bad, "status": hub.routine2.status.as_dict()}


@app.post("/api/routine3x3/run")
def routine3x3_run(payload: dict | None = None) -> dict:
    """Routine 2 on every filled slot of the 3 x 3 mount, slot 1 to 9: check Z,
    scrub, dispose, grip the next swab; park at the end. Each slot scrubs the
    Scrub tab pattern from its corner at the slide height, like Routine 2's
    slides. Empty slots are skipped."""
    hub.require_idle()
    hub.stop_sampler()
    _loadcell_alive()
    body = payload or {}
    plan = _grid_plan(body)
    if plan["problems"]:
        raise HTTPException(400, " ".join(plan["problems"]))
    st = _zhome_settings()
    z = zhomemod.absolute(st, "slide_mm")
    if z is None:
        raise HTTPException(400, "Set the slide height first")
    slides = []
    for c in plan["cells"]:
        if not c["run"]:
            continue
        s = _slot_scrub(c["slot"], bool(body.get("force")))
        s["start"] = {**s["start"], "z": z}
        slides.append((f"slot {c['slot']}", s))
    safe = float(zhomemod.absolute(st, "safe_mm") or _auto_settings().get("safe_z") or 0)
    lc, zc, sp = hub.cal.load_cell, hub.machine.zcal, hub.machine.speeds

    def check_fn(stop):
        r = zhomemod.check(hub.printer, hub.loadcell, lc, zc, sp, _zhome_settings(), safe, stop)
        _patch_calibration({"zhome": {"last_check": r}})
        return r

    def park_fn():
        zhomemod.park(hub.printer, safe)

    try:
        hub.thread = hub.routine2.start_many(_auto_settings(), slides, hub.guard.ref, hub.guard.floor,
                                             check_fn, park_fn, int(body.get("swab_index", 0)),
                                             _routine2_extra(), action="routine3x3")
    except (routinemod.RoutineError, scrubmod.ScrubError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**hub.routine2.status.as_dict(), "runs": plan["runs"], "skips": plan["skips"]}


class _GridCheck:
    def __init__(self) -> None:
        self.running = False
        self.stop = False
        self.at: dict | None = None
        self.done: list[int] = []
        self.error: str | None = None
        self.z: float | None = None

    def as_dict(self) -> dict:
        return {"running": self.running, "at": self.at, "done": self.done, "error": self.error, "z": self.z}


_GCHECK = _GridCheck()


@app.get("/api/routine3x3/check")
def routine3x3_check_status() -> dict:
    return _GCHECK.as_dict()


@app.post("/api/routine3x3/check")
def routine3x3_check(payload: dict | None = None) -> dict:
    """Dry run of the mount's X/Y: visit each slot's corner high above the
    slides (never lowering, no scrub, no grip) and pause there, optionally
    tracing the pattern's outline. slots: list, or "filled" (default) or
    "all"; height_mm above the slide height (default 30); dwell_s; outline."""
    hub.require_idle()
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first.")
    body = payload or {}
    plan = _grid_plan({k: v for k, v in body.items() if k == "anchor_slot"})
    if any("Slide 1" in m for m in plan["problems"]):
        raise HTTPException(400, plan["problems"][0])
    which = body.get("slots", "filled")
    if which == "all":
        slots = [c["slot"] for c in plan["cells"]]
    elif which == "filled":
        if not plan["runs"]:
            raise HTTPException(400, " ".join(plan["problems"]) or "No filled slot: tour all 9 instead.")
        slots = plan["runs"]
    else:
        slots = [int(v) for v in which]
    cells = {c["slot"]: c for c in plan["cells"]}
    if any(k not in cells for k in slots):
        raise HTTPException(400, "Slots are 1 to 9.")
    st = _zhome_settings()
    slide = zhomemod.absolute(st, "slide_mm")
    safe = zhomemod.absolute(st, "safe_mm") or _auto_settings().get("safe_z")
    height = float(body.get("height_mm", 30.0))
    z_known = "z" in p.homed
    if not z_known and not body.get("z_unknown_ok"):
        raise HTTPException(409, "Z is not known, so it cannot rise to the check height. Raise Z with Z+ until "
                                 "the tip is well clear, then confirm to tour at the current height.")
    if not z_known:
        z = None                                      # Z untouched: X and Y moves only
    else:
        z = slide + height if slide is not None else p.z
        if safe is not None:
            z = max(z, float(safe))
        z = max(z, p.z)                               # never lower
        z = min(z, float(hub.machine.limits["z"][1]))
    dwell = max(0.0, min(30.0, float(body.get("dwell_s", 3.0))))
    outline = bool(body.get("outline"))
    area = scrubmod.merged(_scrub_settings())["area"]
    w, h = float(area["w"]), float(area["h"])
    pts: list[tuple[int, list[tuple[float, float]]]] = []
    from papa.ops.geometry import to_machine
    for k in slots:
        x0, y0 = cells[k]["corner"]
        path = [(x0, y0)]
        if outline:
            tx, ty = _pattern_top_left(x0, y0, h, w)        # trace exactly the area the routine scrubs
            path += [to_machine(hub.machine.axes, tx, ty, lx, ly) for lx, ly in ((0, 0), (w, 0), (w, h), (0, h))]
            path += [(x0, y0)]
        for x, y in path:
            if not hub.machine.in_limits(x, y, z if z is not None else hub.machine.limits["z"][1]):
                raise HTTPException(400, f"Slot {k}: X {x:.2f} Y {y:.2f} is outside the machine limits.")
        pts.append((k, path))
    speed = float(body.get("speed_mm_s", 40.0))
    g = _GCHECK
    g.__init__()
    g.running, g.z = True, (round(z, 3) if z is not None else None)

    def run() -> None:
        try:
            if z is not None and hub.printer.position().z < z - 1e-6:
                hub.printer.move(z=z, speed_mm_s=min(float(hub.machine.speeds.get("z_lift", 10.0)), 10.0))
            for k, path in pts:
                for i, (x, y) in enumerate(path):
                    if g.stop:
                        raise RuntimeError("Stopped")
                    hub.printer.move(x=x, y=y, speed_mm_s=speed)
                    if i == 0:
                        g.at = {"slot": k, "x": round(x, 3), "y": round(y, 3)}
                        t0 = time.monotonic()
                        while time.monotonic() - t0 < dwell and not g.stop:
                            time.sleep(0.05)
                g.done.append(k)
        except Exception as exc:                 # noqa: BLE001
            g.error = str(exc) or type(exc).__name__
        finally:
            g.running = False

    hub.thread = threading.Thread(target=run, daemon=True, name="grid-check")
    hub.thread.start()
    return g.as_dict()


@app.post("/api/routine3x3/check/stop")
def routine3x3_check_stop() -> dict:
    _GCHECK.stop = True
    return _GCHECK.as_dict()


# ---------- per-slot fine tuning from the camera: click the array's two corners ----------

SLOTCAL_MAX_SHIFT_MM = 2.0      # applied automatically up to this far from the norm point...
SLOTCAL_MAX_TURN_DEG = 3.0      # ...and this much turn; beyond, the slot is flagged
SLOTCAL_SIZE_TOL = 0.12         # clicked diagonal within 12 % of the array's diagonal


def _slot_clicks() -> dict:
    return {int(k): v for k, v in (_master().get("slot_clicks") or {}).items()}


def _cam_fit() -> Any:
    """Straightened-view pixels -> printer mm: the affine fit from the norm
    points (or None)."""
    import numpy as np

    f = _master().get("cam_fit")
    return None if not f else np.asarray(f["A"], float)


_RESID_CACHE: dict = {}


def _cam_resid() -> Any:
    """What the camera fit leaves over at each taught point (true mm - fitted mm),
    with where it is: [(mm, residual)]. Used so every taught point maps exactly
    onto its own printer position (a saved slot corner clicked on the photo is
    then exactly that slot's origin), with the correction fading out away from
    the points."""
    import numpy as np

    pts = _camera_points()
    key = repr((pts.get("points_px"), pts.get("points_mm"), pts.get("points_z"), pts.get("photo_size"), _glass_z()))
    if key in _RESID_CACHE:
        return _RESID_CACHE[key]
    axes_fit, _ = _camera_axes()
    out = None
    if axes_fit is not None and len(pts.get("points_px") or []) >= 3:
        c = corrmod.get_correction(tuple(pts["photo_size"]))
        fit = axes_fit.plate_to_mm(c.to_plate(pts["points_px"]))
        true = np.asarray(_camera_glass()["mm"], float)
        out = (true, true - fit)
    _RESID_CACHE.clear()
    _RESID_CACHE[key] = out
    return out


def _resid_at(mm: Any) -> Any:
    """The fit's leftover at printer positions mm: inverse-distance weighted from
    the taught points, exact at each of them, fading to 0 far away (60 mm)."""
    import numpy as np

    r = _cam_resid()
    mm = np.asarray(mm, float).reshape(-1, 2)
    if r is None:
        return np.zeros_like(mm)
    P, R = r
    d2 = ((mm[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    w = 1.0 / (d2 + 1e-6)
    w0 = 1.0 / 60.0 ** 2                                  # weight of "no correction" far from every point
    return (w @ R) / (w.sum(1) + w0)[:, None]


def _view_to_mm(pts: Any, sc: dict | None = None) -> Any:
    """View px -> printer mm: the slot-corner calibration if made, else the
    camera points, else None."""
    import numpy as np

    pts = np.asarray(pts, float).reshape(-1, 2)
    A = _cam_fit()
    if A is not None:
        return np.c_[pts, np.ones(len(pts))] @ A.T
    axes_fit, _ = _camera_axes()
    sc = sc or hub.align_scan
    if axes_fit is None or sc is None:
        return None
    c = corrmod.get_correction(sc["rgb"].shape[1::-1])
    mm = axes_fit.plate_to_mm(c.corrected_to_plate(pts))
    return mm + _resid_at(mm)


def _mm_to_view(pts: Any, sc: dict | None = None) -> Any:
    import numpy as np

    pts = np.asarray(pts, float).reshape(-1, 2)
    A = _cam_fit()
    if A is not None:
        M = np.vstack([A, [0, 0, 1]])
        q = np.c_[pts, np.ones(len(pts))] @ np.linalg.inv(M).T
        return q[:, :2]
    axes_fit, _ = _camera_axes()
    sc = sc or hub.align_scan
    if axes_fit is None or sc is None:
        return None
    c = corrmod.get_correction(sc["rgb"].shape[1::-1])
    raw = pts - _resid_at(pts)
    raw = pts - _resid_at(raw)                         # one more step: the correction is taken where it applies
    return (axes_fit.mm_to_plate(raw) - c._origin) / c._step


def _array_box(x: float, y: float) -> tuple[Any, Any]:
    """From a slot's norm point (the chosen corner): the opposite corner of the
    array (pattern w x h) and the diagonal vector, in printer mm, unturned."""
    import numpy as np

    from papa.ops.geometry import axis_matrix

    area = scrubmod.merged(_scrub_settings())["area"]
    w, h = float(area["w"]), float(area["h"])
    (ax, ay), (bx, by) = axis_matrix(hub.machine.axes)
    ext = np.array([abs(w * ax + h * bx), abs(w * ay + h * by)])
    sx, sy = CORNER_REFS[_corner_ref()]
    sx, sy = (sx or -1), (sy or -1)
    d0 = np.array([-sx * ext[0], -sy * ext[1]])
    return np.array([x, y]) + d0, d0


def _slot_measure(k: int, cell: dict | None = None) -> dict | None:
    """What the clicked corners say about slot k on the current photo: where
    the array's reference corner really is, how far from the norm point, how
    turned, whether the diagonal is the right size, and whether it is applied."""
    import math

    import numpy as np

    clk = _slot_clicks().get(k)
    sc = hub.align_scan
    if not clk or not clk.get("bl") or not clk.get("tr") or sc is None:
        return None
    if clk.get("scan") != sc.get("scan_id") or clk.get("time") != sc.get("time"):
        return {"stale": True}
    mm = _view_to_mm([clk["bl"], clk["tr"]], sc)
    if mm is None:
        return {"no_calibration": True}
    cell = cell or next((c for c in _grid_plan()["cells"] if c["slot"] == k), None)
    if cell is None or cell["corner"] is None:
        return None
    norm = np.asarray(cell["corner"], float)
    _, d0 = _array_box(*norm)
    bl, tr = mm[0], mm[1]
    d = tr - bl
    turn = math.degrees(math.atan2(d[1], d[0]) - math.atan2(d0[1], d0[0]))
    turn = (turn + 180) % 360 - 180
    size = float(np.linalg.norm(d) / max(1e-6, np.linalg.norm(d0)))
    shift = bl - norm
    problems = []
    if abs(size - 1) > SLOTCAL_SIZE_TOL:
        problems.append(f"the clicked corners are {size * 100:.0f} % of the array's diagonal: check which corners")
    if float(np.hypot(*shift)) > SLOTCAL_MAX_SHIFT_MM:
        problems.append(f"{float(np.hypot(*shift)):.2f} mm from the norm point (more than {SLOTCAL_MAX_SHIFT_MM:g})")
    if abs(turn) > SLOTCAL_MAX_TURN_DEG:
        problems.append(f"turned {turn:+.2f} deg (more than {SLOTCAL_MAX_TURN_DEG:g})")
    return {"corner": bl.round(3).tolist(), "opposite": tr.round(3).tolist(), "shift_mm": shift.round(3).tolist(),
            "turn_deg": round(turn, 3), "size": round(size, 3), "problems": problems, "applied": not problems}


def _slot_cell_quad(k: int) -> Any:
    """Slot k's cell of the slot grid in view px, or None."""
    import cv2
    import numpy as np

    sl = _slots()
    if not sl:
        return None
    rows, cols = int(sl["rows"]), int(sl["cols"])
    if not 1 <= k <= rows * cols:
        return None
    r, c = divmod(k - 1, cols)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]), np.float32(sl["corners"]))
    return cv2.perspectiveTransform(np.float64([[[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]]]), H)[0]


@app.get("/api/slotcal")
def slotcal_info() -> dict:
    f = _master().get("cam_fit")
    plan = _grid_plan()
    out = []
    for cell in plan["cells"]:
        k = cell["slot"]
        clk = _slot_clicks().get(k) or {}
        out.append({"slot": k, "norm": cell["corner"], "clicked": {w: bool(clk.get(w)) for w in ("bl", "tr")},
                    "measure": _slot_measure(k, cell)})
    sc = hub.align_scan
    return {"slots": out, "calibrated": bool(f), "fit": {k: f[k] for k in ("rms_mm", "max_mm", "pairs")} if f else None,
            "photo": {"scan_id": sc.get("scan_id"), "time": sc.get("time")} if sc else None,
            "limits": {"shift_mm": SLOTCAL_MAX_SHIFT_MM, "turn_deg": SLOTCAL_MAX_TURN_DEG},
            "use": _master().get("slotcal_use", True), "corner_ref": _corner_ref()}


@app.get("/api/slotcal/photo")
def slotcal_photo(slot: int) -> dict:
    """Slot k's part of the current photo (straightened), with the norm point
    and the clicks in its pixels."""
    import cv2
    import numpy as np

    sc = _scan_or_400()
    view = _view_image(sc)
    H, W = view.shape[:2]
    quad = _slot_cell_quad(slot)
    cell = next((c for c in _grid_plan()["cells"] if c["slot"] == slot), None)
    norm_v = None
    if cell and cell["corner"] is not None:
        nv = _mm_to_view([cell["corner"]], sc)
        if nv is not None:
            norm_v = nv[0]
    if quad is not None:
        (x0, y0), (x1, y1) = quad.min(0), quad.max(0)
        pad = 0.12 * max(x1 - x0, y1 - y0)
    elif norm_v is not None:
        x0, y0, x1, y1 = norm_v[0] - 300, norm_v[1] - 300, norm_v[0] + 300, norm_v[1] + 300
        pad = 0
    else:
        x0, y0, x1, y1, pad = 0, 0, W, H, 0
    X0, Y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
    X1, Y1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
    k = min(1.0, 1400 / max(1, X1 - X0, Y1 - Y0))
    crop = cv2.resize(view[Y0:Y1, X0:X1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    to = lambda p: None if p is None else ((np.asarray(p, float) - [X0, Y0]) * k).round(2).tolist()
    clk = _slot_clicks().get(slot) or {}
    fresh = clk.get("scan") == sc.get("scan_id") and clk.get("time") == sc.get("time")
    return {"image": _jpeg(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), 90), "offset": [X0, Y0], "scale": k,
            "size": [crop.shape[1], crop.shape[0]], "norm": to(norm_v),
            "bl": to(clk.get("bl")) if fresh else None, "tr": to(clk.get("tr")) if fresh else None}


@app.post("/api/slotcal/click")
def slotcal_click(payload: dict) -> dict:
    """{slot, which: "bl" (the reference corner) | "tr" (the opposite corner),
    x, y} in the slot photo's pixels; or {slot, clear: true}."""
    import numpy as np

    sc = _scan_or_400()
    k = int(payload.get("slot") or 0)
    if not 1 <= k <= 9:
        raise HTTPException(400, "slot: 1 to 9")
    m = _master()
    allc = dict(m.get("slot_clicks") or {})
    if payload.get("clear"):
        allc.pop(str(k), None)
    else:
        which = payload.get("which")
        if which not in ("bl", "tr"):
            raise HTTPException(400, "which: bl or tr")
        off, sc_ = np.asarray(payload.get("offset") or [0, 0], float), float(payload.get("scale") or 1)
        v = (np.array([float(payload["x"]), float(payload["y"])]) / sc_ + off).round(2).tolist()
        cur = dict(allc.get(str(k)) or {})
        if cur.get("scan") != sc.get("scan_id") or cur.get("time") != sc.get("time"):
            cur = {}                                    # clicks from an older photo do not count
        cur.update({which: v, "scan": sc.get("scan_id"), "time": sc.get("time")})
        allc[str(k)] = cur
    m["slot_clicks"] = allc
    _save_master(m)
    return slotcal_info()


@app.post("/api/slotcal/calibrate")
def slotcal_calibrate(payload: dict | None = None) -> dict:
    """Fit the camera to the printer from the slots whose norm point was set on
    the printer (Save tip here / typed) and whose reference corner was clicked
    on this photo: each such slot is the same spot seen twice."""
    import numpy as np

    sc = _scan_or_400()
    own = {int(k): v for k, v in (_master().get("slot_corners") or {}).items()}
    pairs = []
    for k, clk in _slot_clicks().items():
        if k in own and clk.get("bl") and clk.get("scan") == sc.get("scan_id") and clk.get("time") == sc.get("time"):
            pairs.append((k, clk["bl"], own[k]))
    if len(pairs) < 3:
        raise HTTPException(400, f"Click the reference corner on at least 3 slots whose point was set on the printer "
                                 f"(have {len(pairs)}).")
    V = np.array([p[1] for p in pairs], float)
    P = np.array([p[2] for p in pairs], float)
    X = np.c_[V, np.ones(len(V))]
    A, *_ = np.linalg.lstsq(X, P, rcond=None)
    A = A.T                                              # 2 x 3
    err = np.hypot(*(X @ A.T - P).T)
    m = _master()
    m["cam_fit"] = {"A": A.round(8).tolist(), "rms_mm": round(float(np.sqrt(np.mean(err ** 2))), 3),
                    "max_mm": round(float(err.max()), 3),
                    "pairs": [{"slot": k, "err_mm": round(float(e), 3)} for (k, _, _), e in zip(pairs, err)],
                    "scan": sc.get("scan_id"), "time": time.strftime("%Y-%m-%d %H:%M")}
    _save_master(m)
    return slotcal_info()


@app.post("/api/slotcal/use")
def slotcal_use(payload: dict) -> dict:
    m = _master()
    m["slotcal_use"] = bool(payload.get("use"))
    _save_master(m)
    return slotcal_info()


# ---------- electrode-array registration (papa.ops.registration) ----------
# State kept apart, per slot, all in straightened full-resolution image px,
# tagged with the photo they belong to (a new photo starts afresh):
#   slot_auto    detected corners {bl, tr, corners4, confidence}
#   slot_clicks  corners set by hand {bl, tr} (each overrides the detected one)
#   slot_confirm the corners the operator confirmed {bl, tr, forced}
# The corrected scrub pattern is never stored: it is rebuilt from the Scrub
# tab's original pattern every time it is needed.

REG_LIMITS = {"shift_mm": 5.0, "turn_deg": 20.0, "size_frac": 0.30}     # the operator's values


def _reg_limits() -> dict:
    return {**REG_LIMITS, **(_master().get("reg_limits") or {})}


def _reg_require() -> bool:
    return bool(_master().get("reg_require", True))


def _photo_tag(sc: dict | None) -> tuple:
    return (sc.get("scan_id"), sc.get("time")) if sc else (None, None)


def _fresh(rec: dict | None, sc: dict | None) -> dict | None:
    if not rec or sc is None or (rec.get("scan"), rec.get("time")) != _photo_tag(sc):
        return None
    return rec


def _slot_pattern(k: int | None) -> dict | None:
    """Slot k's own sketch (made in the bridge sketcher for its substrate S<k>),
    if there is one drawn on the array; else None and the shared Scrub tab
    pattern is used."""
    if k is None:
        return None
    own = _align_settings()["patterns"].get(f"S{int(k)}")
    return own if own and not _on_glass(own) and own.get("area") else None


def _slot_settings(k: int | None) -> dict:
    """The Scrub tab's settings for slot k. The array size is always the Scrub
    tab's; a slot with its own sketch only brings its own bridges, moved and
    sized in proportion to the Scrub tab's size."""
    st = dict(_scrub_settings())
    own = _slot_pattern(k)
    if own:
        a = scrubmod.merged(st)["area"]
        sx = float(a["w"]) / max(1e-6, float(own["area"]["w"]))
        sy = float(a["h"]) / max(1e-6, float(own["area"]["h"]))
        st["bridges"] = [{**b, "cx": round(float(b["cx"]) * sx, 3), "cy": round(float(b["cy"]) * sy, 3),
                          "l": round(float(b["l"]) * sx, 3), "w": round(float(b["w"]) * sy, 3)}
                         for b in own.get("bridges") or []]
    st["bridges"] = _centred_bridges(st, k)
    return st


def _nudge_key(k: int | None) -> str:
    return f"S{int(k)}" if k and _slot_pattern(int(k)) else "shared"


def _bridge_nudge(k: int | None) -> list[float]:
    """The operator's move of slot k's bridges away from the array's centre (mm)."""
    v = ((hub.cal.raw.get("alignment") or {}).get("bridge_nudge") or {}).get(_nudge_key(k))
    try:
        return [float(v[0]), float(v[1])]
    except (TypeError, ValueError, IndexError):
        return [0.0, 0.0]


def _bridges_mid(bridges: list) -> tuple[float, float]:
    xs = [float(b["cx"]) + s_ * float(b["l"]) / 2 for b in bridges for s_ in (-1, 1)]
    ys = [float(b["cy"]) + s_ * float(b["w"]) / 2 for b in bridges for s_ in (-1, 1)]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def _centred_bridges(st: dict, k: int | None) -> list:
    """The bridges, as one group, centred on the middle of the array (the
    bridges always sit down the middle), plus the operator's nudge."""
    br = st.get("bridges") or []
    if not br:
        return br
    a = scrubmod.merged(st)["area"]
    mx, my = _bridges_mid(br)
    n = _bridge_nudge(k)
    dx, dy = float(a["w"]) / 2 + n[0] - mx, float(a["h"]) / 2 + n[1] - my
    return [{**b, "cx": round(float(b["cx"]) + dx, 3), "cy": round(float(b["cy"]) + dy, 3)} for b in br]


def _shifted_bridges(settings: dict, shift: Any) -> dict:
    """The settings with every bridge moved by shift (pattern mm)."""
    if not shift or (abs(shift[0]) < 1e-9 and abs(shift[1]) < 1e-9):
        return settings
    st = dict(settings)
    st["bridges"] = [{**b, "cx": round(float(b["cx"]) + shift[0], 3), "cy": round(float(b["cy"]) + shift[1], 3)}
                     for b in settings.get("bridges") or []]
    return st


def _bridge_shift(k: int, auto: dict | None, sc: dict | None, ot: Any, oa: Any, theta: float) -> list | None:
    """How far (pattern mm) to move slot k's bridges so their middle sits on the
    middle of the copper the camera found, with the glass placed at oa, turned
    theta. The bridges are drawn once for all slots, centred on where the
    copper's gap is expected; the copper is not always printed in the same
    place on the glass. None when there is no copper or the move would be
    implausible (over 4 mm)."""
    import numpy as np

    br = _slot_settings(k).get("bridges") or []
    if not os.environ.get("PAPA_BRIDGES_FOLLOW_COPPER"):
        return None          # bridges sit halfway along the glass (green box) + the operator's nudge
    if not br or not auto or not auto.get("corners4") or sc is None:
        return None
    c4 = _view_to_mm(auto["corners4"], sc)
    if c4 is None:
        return None
    w, h = _reg_area(k)
    axes = hub.machine.axes
    # the copper's centre, taken back onto the unturned theoretical glass
    p = np.asarray(ot, float) + regmod.rot(-theta) @ (np.asarray(c4.mean(0), float) - np.asarray(oa, float))
    S0 = regmod.pattern_start(ot, w, h, axes, _reg_ref())
    ux = np.asarray(to_machine(axes, S0[0], S0[1], 1.0, 0.0)) - S0
    uy = np.asarray(to_machine(axes, S0[0], S0[1], 0.0, 1.0)) - S0
    lx, ly = float((p - S0) @ ux), float((p - S0) @ uy)
    nud = _bridge_nudge(k)                     # the operator's nudge stays on top of the copper's middle
    ncx, ncy = _bridges_mid(br)
    ncx, ncy = ncx - nud[0], ncy - nud[1]
    d = [round(lx - ncx, 3), round(ly - ncy, 3)]
    return d if np.hypot(*d) <= 4.0 else None


def _reg_area(k: int | None = None) -> tuple[float, float]:
    a = scrubmod.merged(_slot_settings(k))["area"]
    return float(a["w"]), float(a["h"])


def _reg_slot(k: int, sc: dict | None = None, cell: dict | None = None, preview: bool = False) -> dict:
    """Everything about slot k on the current photo: theoretical origin and
    outline, detected / hand-set / effective corners, the measurement, its
    problems, confirmation, status; with preview, the original and corrected
    scrub paths in image px."""
    import numpy as np

    sc = sc if sc is not None else hub.align_scan
    cell = cell or next((c for c in _grid_plan()["cells"] if c["slot"] == k), None)
    w, h = _reg_area(k)
    axes = hub.machine.axes
    m = _master()
    auto = _fresh((m.get("slot_auto") or {}).get(str(k)), sc)
    man = _fresh((m.get("slot_clicks") or {}).get(str(k)), sc)
    conf = _fresh((m.get("slot_confirm") or {}).get(str(k)), sc)
    out: dict[str, Any] = {"slot": k, "theoretical": None, "auto": auto, "manual": man, "status": "empty"}
    try:
        out["sid"] = f"S{k}" if sc is not None and f"S{k}" in _ids(sc) else None    # its substrate in the scan
    except Exception:                                                                 # noqa: BLE001
        out["sid"] = None
    if cell is None or cell["corner"] is None:
        out["status"] = "no origin"
        return out
    ot = np.asarray(cell["corner"], float)
    th_out = regmod.theoretical_outline(ot, w, h, axes, _reg_ref())
    v = _mm_to_view(th_out, sc) if sc is not None else None
    out["theoretical"] = {"origin": ot.round(4).tolist(), "outline": th_out.round(4).tolist(),
                          "origin_px": None if v is None else v[0].round(2).tolist(),
                          "outline_px": None if v is None else v.round(2).tolist()}
    S0 = regmod.pattern_start(ot, w, h, axes, _reg_ref())
    fo = {"start": S0.round(4).tolist(),
          "ux": (np.asarray(to_machine(axes, S0[0], S0[1], 1.0, 0.0)) - S0).round(6).tolist(),
          "uy": (np.asarray(to_machine(axes, S0[0], S0[1], 0.0, 1.0)) - S0).round(6).tolist()}
    out["frame"] = {"original": fo, "corrected": None}
    out["seen_mm"] = None
    if auto and auto.get("corners4"):
        c4m = _view_to_mm(auto["corners4"], sc)
        if c4m is not None:
            out["seen_mm"] = [round(float(np.linalg.norm(c4m[1] - c4m[0])), 2), round(float(np.linalg.norm(c4m[3] - c4m[0])), 2)]
            out["seen_outline"] = c4m.round(4).tolist()          # the copper's 4 corners as the camera found them
    if auto and auto.get("mark"):
        mk = _view_to_mm([auto["mark"]], sc)
        out["mark_mm"] = None if mk is None else mk[0].round(4).tolist()       # the red mark at the glass corner
    own_p = _slot_pattern(k)
    out["pattern"] = {"own": bool(own_p), "name": (own_p or {}).get("name") or (f"S{k} sketch" if own_p else "Scrub tab"),
                      "w": w, "h": h, "sketch_size": [own_p["area"]["w"], own_p["area"]["h"]] if own_p else None}
    out["bridges"] = list(_slot_settings(k).get("bridges") or [])
    if preview:
        try:
            out["paths_mm"] = {"original": regmod.path_points(
                regmod.corrected_settings(_slot_settings(k), ot, ot, 0.0, axes, ref=_reg_ref()), axes), "corrected": None}
        except scrubmod.ScrubError:
            out["paths_mm"] = None
    eff = {}
    for which in ("bl", "tr"):
        if man and man.get(which + "_mm"):
            eff[which] = ({"mm": man[which + "_mm"]}, "manual")
        elif man and man.get(which):
            eff[which] = (man[which], "manual")
        elif auto and auto.get(which):
            eff[which] = (auto[which], "auto")
    pts_mm = {}
    for k_, (v_, _src) in eff.items():
        if isinstance(v_, dict):
            pts_mm[k_] = np.asarray(v_["mm"], float)
        else:
            q = _view_to_mm([v_], sc)
            if q is not None:
                pts_mm[k_] = q[0]

    def _px_of(v_: Any) -> Any:
        if not isinstance(v_, dict):
            return v_
        q = _mm_to_view([v_["mm"]], sc)
        return None if q is None else q[0].round(2).tolist()
    out["effective"] = {k_: {"px": _px_of(v_[0]), "raw": v_[0], "source": v_[1],
                             "mm": pts_mm[k_].round(4).tolist() if k_ in pts_mm else None} for k_, v_ in eff.items()}
    if len(eff) < 2:
        out["status"] = "empty" if not eff else "incomplete"
        if auto and auto.get("note") and not eff:
            out["note"] = auto["note"]
        return out
    if len(pts_mm) < 2:
        out["status"] = "no calibration"
        return out
    mm = np.array([pts_mm["bl"], pts_mm["tr"]])
    c4 = None
    if auto and auto.get("corners4") and eff["bl"][1] == "auto" and eff["tr"][1] == "auto":
        c4 = _view_to_mm(auto["corners4"], sc)
    meas = regmod.measure(ot, w, h, axes, mm[0], mm[1], c4, _reg_ref())
    probs = regmod.check(meas, _reg_limits())
    sm, lim_ = out.get("seen_mm"), _reg_limits()
    if sm and (max(sm) > 1.1 * max(w, h) or min(sm) > 1.1 * min(w, h)):
        probs.append(f"the camera sees the copper as {sm[0]:.1f} x {sm[1]:.1f} mm, bigger than the "
                     f"{w:.1f} x {h:.1f} mm area to wipe: check the Scrub tab size")
    shift = _bridge_shift(k, auto, sc, ot, mm[0], meas["theta_deg"])
    out["bridge_shift_mm"] = shift
    out["bridges"] = _shifted_bridges(_slot_settings(k), shift)["bridges"]
    st = regmod.corrected_settings(_shifted_bridges(_slot_settings(k), shift), ot, mm[0], meas["theta_deg"], axes,
                                   ref=_reg_ref())
    if (st.get("start") or {}).get("z") is None:
        st["start"] = {**(st.get("start") or {}), "z": float(hub.machine.limits["z"][1])}
    probs += regmod.footprint_problems(st, hub.machine)
    act = regmod.transform(th_out, ot, mm[0], meas["theta_deg"])
    av = _mm_to_view(act, sc)
    fc = regmod.transform(np.array([S0, S0 + fo["ux"], S0 + fo["uy"]]), ot, mm[0], meas["theta_deg"])
    out["frame"]["corrected"] = {"start": fc[0].round(4).tolist(), "ux": (fc[1] - fc[0]).round(6).tolist(),
                                 "uy": (fc[2] - fc[0]).round(6).tolist()}
    out.update({"measure": {k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in meas.items()},
                "problems": probs, "ok": not probs,
                "actual_outline": act.round(4).tolist(),
                "actual_outline_px": None if av is None else av.round(2).tolist(),
                "source": "manual" if "manual" in (eff["bl"][1], eff["tr"][1]) else "auto",
                "confidence": (auto or {}).get("confidence") if eff["bl"][1] == eff["tr"][1] == "auto" else None})
    same = bool(conf) and conf.get("bl") == eff["bl"][0] and conf.get("tr") == eff["tr"][0]
    out["confirmed"] = bool(same)
    out["forced"] = bool(same and conf.get("forced"))
    out["status"] = ("pushed" if out["forced"] else "confirmed") if same else ("flagged" if probs else "to confirm")
    if preview:
        def px(paths):
            pts = np.array([p for g in paths for p in (g["a"], g["b"])], float)
            if not len(pts):
                return []
            vv = _mm_to_view(pts, sc)
            if vv is None:
                return []
            return [{"kind": g["kind"], "a": vv[2 * i].round(2).tolist(), "b": vv[2 * i + 1].round(2).tolist()}
                    for i, g in enumerate(paths)]
        base = regmod.corrected_settings(_slot_settings(k), ot, ot, 0.0, axes, ref=_reg_ref())
        po, pc = regmod.path_points(base, axes), regmod.path_points(st, axes)
        out["bridges_original"] = list(_slot_settings(k).get("bridges") or [])
        out["preview"] = {"original": px(po), "corrected": px(pc)}
        out["paths_mm"] = {"original": po, "corrected": pc}
    return out


COPPER_SIZE_MM = (24.0, 20.2)   # every array's copper (X across the lines, Y along the rows), centred on its 25 mm glass


def _reg_detect(k: int, sc: dict, used: list) -> dict:
    """Find slot k's array in its own part of the photo: the copper-pattern
    detector, then the candidate whose size matches the array (w x h) and whose
    reference corner is nearest the theoretical origin; one physical array is
    never given to two slots (`used`)."""
    import numpy as np

    from papa.vision import electrodes as el

    tag = {"scan": sc.get("scan_id"), "time": sc.get("time")}
    cell = next((c for c in _grid_plan()["cells"] if c["slot"] == k), None)
    if cell is None or cell["corner"] is None:
        return {**tag, "note": "no theoretical origin"}
    view = _view_image(sc)
    H, W = view.shape[:2]
    ot = np.asarray(cell["corner"], float)
    w, h = _reg_area(k)
    quad = None
    th_mm = regmod.theoretical_outline(ot, w, h, hub.machine.axes, _reg_ref())
    c_mm = th_mm.mean(0)
    hx, hy = 0.52 * abs(GRID_COL_MM[0]), 0.52 * abs(GRID_ROW_MM[1])    # this slot's own mount, a bit wider
    q_ = _mm_to_view(np.array([c_mm + [-hx, hy], c_mm + [hx, hy], c_mm + [hx, -hy], c_mm + [-hx, -hy]]), sc)
    if q_ is None:
        # without camera points nothing found can be put into printer mm: say so plainly
        return {**tag, "note": "camera not calibrated yet: pair camera points in Setup, then take the photo again"}
    quad = q_
    # first: the comb finder on this slot's part of the photo, square to the printer in mm
    from papa.ops import combfind as combmod

    m_ = 12.0
    lo, hi = th_mm.min(0) - m_, th_mm.max(0) + m_
    ppm = 20.0
    img = _mm_image(sc, lo[0], lo[1], hi[0], hi[1], ppm)
    comb, mark, why_not = None, None, "this part of the photo could not be made"
    if img is not None:
        try:
            # the copper sits inside the glass pattern: smaller than it, but not tiny
            comb = combmod.find_comb(img, ppm, (lo[0], lo[1], hi[0], hi[1]), expect_centre_mm=c_mm,
                                     expect_size_mm=regmod.array_extent(w, h, hub.machine.axes),
                                     size_range=(0.35, 1.25))
            why_not = combmod.LAST_REASON
        except Exception as exc:                             # noqa: BLE001
            comb, why_not = None, f"error: {exc}"
        try:
            # the red pen mark at the glass corner, near where the slot point is
            # the glass corner sits in the pocket corner, within a few mm of the slot point:
            # a red speck further away (on the mount, a screw) is not the glass corner
            mark = combmod.find_red_mark(img, ppm, (lo[0], lo[1], hi[0], hi[1]), expect_mm=ot, radius_mm=3.5)
        except Exception:                                    # noqa: BLE001
            mark = None
    if comb is None and img is not None:
        # the copper colour was not found (glare, darker or paler copper): trace the array
        # from its evenly spaced lines instead, inside where the glass should be
        try:
            g0, g1 = th_mm.min(0) - 3.0, th_mm.max(0) + 3.0
            gimg = _mm_image(sc, g0[0], g0[1], g1[0], g1[1], 10.0)
            pat = combmod.find_by_pattern(gimg, 10.0, (g0[0], g0[1], g1[0], g1[1])) if gimg is not None else None
            if pat is not None:
                ctr = np.asarray(pat["corners_mm"], float).mean(0)
                if np.linalg.norm(ctr - c_mm) <= 6.0 and min(pat["size_mm"]) >= 8.0:
                    ext = regmod.array_extent(w, h, hub.machine.axes)
                    if pat["size_mm"][0] < 0.8 * float(ext[0]) or pat["size_mm"][1] < 0.7 * float(ext[1]):
                        pat = {**pat, "angle_deg": 0.0}      # only part traced (glare): its turn is not trusted
                    comb = {**pat, "fingers": pat["fingers"]}
                else:
                    why_not = "line pattern found, but not where this slot's glass is"
            else:
                why_not = combmod.LAST_REASON
        except Exception as exc:                             # noqa: BLE001
            why_not = f"line pattern: {exc}"
    if comb is not None:
        c4 = np.asarray(comb["corners_mm"], float)           # the copper: BL, BR, TR, TL in printer mm
        # every array is the same size: if only part was seen (one half up to the gap,
        # glare), the copper is its full known size, centred on the glass, turned as seen
        ext = np.asarray(COPPER_SIZE_MM, float)              # the copper itself, smaller than the glass
        seen = c4.max(0) - c4.min(0)
        if seen[0] < 0.8 * ext[0] or seen[1] < 0.75 * ext[1] or seen[0] > 1.12 * ext[0] or seen[1] > 1.15 * ext[1]:
            th_ = np.radians(float(comb["angle_deg"]))
            R_ = np.array([[np.cos(th_), -np.sin(th_)], [np.sin(th_), np.cos(th_)]])
            gc = (np.asarray(mark, float) if mark is not None else ot) + R_ @ (c_mm - ot)
            hx, hy = ext / 2
            c4 = np.array([gc + R_ @ np.array(v) for v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))])
            comb = {**comb, "corners_mm": c4.round(3).tolist(), "assumed_full": True}
        centre = c4.mean(0)
        if not any(np.linalg.norm(centre - u) < 2.0 for u in used):
            used.append(centre)
            theta = float(comb["angle_deg"])                 # the glass turns with the copper printed on it
            diag0 = th_mm[2] - ot
            # the glass corner: the red mark if the camera sees it; else, when the copper was
            # seen whole, the glass centred on the copper (it is printed in the middle of the
            # glass); else the saved point
            if mark is not None and not comb.get("assumed_full"):
                from_copper = centre - regmod.rot(theta) @ (c_mm - ot)
                if float(np.linalg.norm(np.asarray(mark, float) - from_copper)) > 2.5:
                    mark = None                              # disagrees with the copper: not the corner
            if mark is not None:
                ref_pt = np.asarray(mark, float)
            elif not comb.get("assumed_full"):
                ref_pt = centre - regmod.rot(theta) @ (c_mm - ot)
            else:
                ref_pt = ot.copy()
            tr = ref_pt + regmod.rot(theta) @ diag0
            lim = _reg_limits()
            dist = float(np.linalg.norm(ref_pt - ot))
            conf = (1.0 if mark is not None else 0.6) * max(0.0, 1.0 - dist / max(1e-6, float(lim.get("shift_mm") or 5.0)))
            to_px = lambda mm_: _mm_to_view([mm_], sc)[0].round(2).tolist()
            rec = {**tag, "bl": to_px(ref_pt), "tr": to_px(tr),
                   "corners4": [to_px(p) for p in c4], "confidence": round(conf, 3),
                   "method": ("red mark + " if mark is not None else "") + ("line pattern" if comb.get("method") == "line pattern" else "copper"),
                   "fingers": comb["fingers"]}
            if mark is not None:
                rec["mark"] = to_px(mark)
            elif not comb.get("assumed_full"):
                rec["note"] = "red mark not seen: glass placed centred on the copper the camera found"
            else:
                rec["note"] = "red mark not seen and copper only partly seen: glass placed at the saved point"
            return rec
    if img is not None:
        # the copper outline was not found (glare, odd colour): look for the comb's evenly
        # spaced lines inside where the glass should be; the glass is then taken at its
        # saved point (or the red mark), unturned
        try:
            g0, g1 = th_mm.min(0) - 2.0, th_mm.max(0) + 2.0
            gimg = _mm_image(sc, g0[0], g0[1], g1[0], g1[1], 10.0)
            score, pitch = combmod.line_pattern(gimg, 10.0) if gimg is not None else (0.0, 0.0)
        except Exception:                                    # noqa: BLE001
            score, pitch = 0.0, 0.0
        if score >= 0.3 and 2.1 <= pitch <= 3.0:
            ref_pt = np.asarray(mark, float) if mark is not None else ot.copy()
            to_px = lambda mm_: _mm_to_view([mm_], sc)[0].round(2).tolist()
            rec = {**tag, "bl": to_px(ref_pt), "tr": to_px(ref_pt + (th_mm[2] - ot)), "confidence": round(0.5 * score / 0.6, 3),
                   "method": "line pattern", "pattern_score": round(score, 2), "pitch_mm": round(pitch, 2),
                   "note": f"array seen by its line pattern ({pitch:.1f} mm lines); the copper outline was not "
                           "found, so turn and shift are not measured: check it in the view"}
            if mark is not None:
                rec["mark"] = to_px(mark)
            return rec
        note = f"copper not recognised here ({why_not or 'nothing like an array'})"
        if mark is not None:
            note += "; a red mark was seen near the slot point"
        return {**tag, "note": note}
    if quad is None:
        th = _mm_to_view(regmod.theoretical_outline(ot, w, h, hub.machine.axes, _reg_ref()), sc)
        if th is None:
            return {**tag, "note": "camera not calibrated"}
        c0 = th.mean(0)
        r = 1.6 * float(np.ptp(th, axis=0).max())
        quad = np.array([c0 - r, c0 + [r, -r], c0 + r, c0 + [-r, r]])
    (x0, y0), (x1, y1) = quad.min(0), quad.max(0)
    pad = 0.1 * max(x1 - x0, y1 - y0)
    X0, Y0, X1, Y1 = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, x1 + pad)), int(min(H, y1 + pad))
    if X1 - X0 < 20 or Y1 - Y0 < 20:
        return {**tag, "note": "slot outside the photo"}
    import cv2

    # the arrays the scan found on the whole photo (pieces split at a bridge
    # already joined), those whose centre is in this slot's mount; if none,
    # look again in this part of the photo alone
    poly = np.float32(quad)
    cands = [np.asarray(v, float) for v in (sc.get("views") or [])
             if cv2.pointPolygonTest(poly, tuple(float(t) for t in np.asarray(v, float).mean(0)), False) >= 0]
    if not cands:
        found = el.detect(np.ascontiguousarray(view[Y0:Y1, X0:X1]))
        cands = [np.asarray(a.corners, float) + [X0, Y0] for a in found]
    # within one mount, pieces of the same comb (split where the fingers pause
    # for a bridge) are joined a little more readily than across the photo
    cands = alignmod.join_split(cands, gap_frac=0.2, band=0.7)
    best, best_score = None, None
    lim = _reg_limits()
    d0 = float(np.hypot(*regmod.array_extent(w, h, hub.machine.axes)))
    for cv_ in cands:
        cm = _view_to_mm(cv_, sc)
        if cm is None:
            return {**tag, "note": "camera not calibrated"}
        rx, ry = _reg_ref()
        s = cm @ np.array([rx, ry], float)
        bl, tr = cm[int(np.argmax(s))], cm[int(np.argmin(s))]           # the slot points' corner and its opposite
        size = float(np.linalg.norm(tr - bl) / d0)
        ex_, ey_ = regmod.array_extent(w, h, hub.machine.axes)
        e1, e2 = float(np.linalg.norm(cm[1] - cm[0])), float(np.linalg.norm(cm[3] - cm[0]))
        a_found, a_want = max(e1, e2) / max(1e-6, min(e1, e2)), max(ex_, ey_) / max(1e-6, min(ex_, ey_))
        if not 0.55 <= size <= 1.6 or not 0.6 <= a_found / a_want <= 1.65:
            continue                                                     # not array-sized or -shaped: a shadow, an edge
        dist = float(np.linalg.norm(bl - ot))
        centre = cm.mean(0)
        if any(np.linalg.norm(centre - u) < 2.0 for u in used):
            continue                                                     # already another slot's array
        score = abs(size - 1) * 10 + dist
        if best_score is None or score < best_score:
            order = np.argsort(np.arctan2(*(cm - centre).T[::-1]))      # BL, BR, TR, TL by angle from the centre
            c4 = cm[order]
            c4 = np.roll(c4, -int(np.argmin(c4.sum(1))), axis=0)
            best, best_score = (cv_, bl, tr, size, dist, centre, c4), score
    if best is None:
        return {**tag, "note": "no array found in this slot"}
    cv_, bl, tr, size, dist, centre, c4 = best
    used.append(centre)
    # the turn comes from the copper's edges, not from its diagonal: a diagonal
    # compared with the pattern's turns into a false angle whenever the found
    # copper is not exactly the pattern's size. The opposite corner is then put
    # where the pattern's own corner falls at that turn.
    edge = regmod.measure(ot, w, h, hub.machine.axes, c4[0], c4[2], c4, _reg_ref()).get("edge_theta_deg", 0.0)
    diag0 = regmod.theoretical_outline(ot, w, h, hub.machine.axes, _reg_ref())[2] - ot
    rx, ry = _reg_ref()
    bl = c4[int(np.argmax(c4 @ np.array([rx, ry], float)))]          # the copper's corner on the slot points' side
    tr = bl + regmod.rot(edge) @ diag0
    conf = max(0.0, 1.0 - abs(size - 1) / max(1e-6, float(lim.get("size_frac") or 0.3)))
    conf *= max(0.0, 1.0 - dist / max(1e-6, float(lim.get("shift_mm") or 5.0)))
    to_px = lambda mm_: _mm_to_view([mm_], sc)[0].round(2).tolist()
    return {**tag, "bl": to_px(bl), "tr": to_px(tr), "corners4": [_mm_to_view([p], sc)[0].round(2).tolist() for p in c4],
            "confidence": round(conf, 3)}


@app.get("/api/reg")
def reg_info(preview: bool = True, preview_slot: int | None = None) -> dict:
    """Every slot; the scrub-path previews (the slow part) only for preview_slot
    when it is given, else for all when preview."""
    sc = hub.align_scan
    plan = _grid_plan()
    slots = [_reg_slot(c["slot"], sc, c, preview=(c["slot"] == preview_slot) if preview_slot else preview)
             for c in plan["cells"]]
    return {"photo": {"scan_id": sc.get("scan_id"), "time": sc.get("time")} if sc else None,
            "calibrated": _cam_fit() is not None or _camera_axes()[0] is not None,
            "calibration": "norm points" if _cam_fit() is not None else ("camera points" if _camera_axes()[0] is not None else None),
            "limits": _reg_limits(), "require": _reg_require(), "area": dict(zip(("w", "h"), _reg_area())),
            "undo": [u.get("label") for u in _undo_load()][-1:],
            "slots": slots}


@app.get("/api/reg/photo")
def reg_photo() -> dict:
    """The straightened photo for the GUI (downscaled for display only: every
    coordinate the GUI sends back is in full-resolution px)."""
    import cv2

    sc = _scan_or_400()
    view = _view_image(sc)
    H, W = view.shape[:2]
    k = min(1.0, 2600 / W)
    small = cv2.resize(view, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else view
    return {"image": _jpeg(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), 88), "scale": k, "full": [W, H]}


def _reg_save(key: str, k: int, rec: dict | None) -> None:
    m = _master()
    d = dict(m.get(key) or {})
    if rec is None:
        d.pop(str(k), None)
    else:
        d[str(k)] = rec
    m[key] = d
    _save_master(m)


@app.post("/api/reg/detect")
def reg_detect(payload: dict | None = None) -> dict:
    """Detect the arrays (all slots, or {slots: [...]}) on the current photo.
    Hand-set corners stay (they override); nothing moves."""
    sc = _scan_or_400()
    want = (payload or {}).get("slots") or list(range(1, 10))
    _reg_snapshot("detect " + ("all slots" if len(want) > 1 else f"slot {want[0]}"))
    used: list = []
    for k in want:
        _reg_save("slot_auto", int(k), _reg_detect(int(k), sc, used))
    return reg_info()


@app.post("/api/reg/corner")
def reg_corner(payload: dict) -> dict:
    """Set a corner by hand: {slot, which: "bl"|"tr", x, y} in full-resolution
    image px. Clears that slot's confirmation (it no longer matches)."""
    sc = _scan_or_400()
    k = int(payload.get("slot") or 0)
    which = payload.get("which")
    if not 1 <= k <= 9 or which not in ("bl", "tr"):
        raise HTTPException(400, "slot 1-9 and which: bl or tr")
    try:
        pt = [round(float(payload["x"]), 2), round(float(payload["y"]), 2)]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "x and y in image px") from exc
    if not payload.get("no_undo"):
        _reg_snapshot(f"move slot {k}'s {'reference' if which == 'bl' else 'opposite'} corner")
    cur = dict(_fresh((_master().get("slot_clicks") or {}).get(str(k)), sc) or {})
    cur.pop(which + "_mm", None)
    cur.update({which: pt, "scan": sc.get("scan_id"), "time": sc.get("time")})
    _reg_save("slot_clicks", k, cur)
    return {"slot": _reg_slot(k, sc, preview=True)}


@app.post("/api/reg/reset")
def reg_reset(payload: dict) -> dict:
    """Back to the detected corners: {slot} or {all: true}."""
    ks = range(1, 10) if payload.get("all") else [int(payload.get("slot") or 0)]
    _reg_snapshot("reset " + ("all slots" if payload.get("all") else f"slot {ks[0]}"))
    for k in ks:
        _reg_save("slot_clicks", k, None)
    return reg_info()


@app.post("/api/reg/confirm")
def reg_confirm(payload: dict) -> dict:
    """Confirm {slot} (or {all: true}: every slot that is within the limits).
    A slot outside the limits is only confirmed with {slot, force: true}
    (Push anyway). {slot, undo: true} withdraws a confirmation."""
    sc = _scan_or_400()
    ks = range(1, 10) if payload.get("all") else [int(payload.get("slot") or 0)]
    _reg_snapshot(("withdraw " if payload.get("undo") else "push " if payload.get("force") else "confirm ")
                  + ("all slots" if payload.get("all") else f"slot {ks[0]}"))
    done, skipped = [], []
    for k in ks:
        if payload.get("undo"):
            _reg_save("slot_confirm", k, None)
            continue
        r = _reg_slot(k, sc)
        if "measure" not in r:
            if not payload.get("all"):
                raise HTTPException(400, f"Slot {k}: no array corners to confirm ({r['status']}).")
            continue
        if not r["ok"] and not payload.get("force"):
            if payload.get("all"):
                skipped.append(k)
                continue
            raise HTTPException(409, f"Slot {k}: {'; '.join(r['problems'])}. Use Push anyway to run it regardless.")
        _reg_save("slot_confirm", k, {"bl": r["effective"]["bl"]["raw"], "tr": r["effective"]["tr"]["raw"],
                                      "forced": not r["ok"], "scan": sc.get("scan_id"), "time": sc.get("time"),
                                      "at": time.strftime("%H:%M:%S")})
        done.append(k)
    return {**reg_info(), "confirmed_now": done, "skipped": skipped}


REG_UNDO_MAX = 60


def _reg_snapshot(label: str) -> None:
    """Remember the alignment state (and the bridges) before a change, for Undo."""
    import copy

    m = _master()
    st = {k: copy.deepcopy(m.get(k)) for k in ("slot_auto", "slot_clicks", "slot_confirm")}
    st["bridges"] = copy.deepcopy(_scrub_settings().get("bridges") or [])
    st["area"] = copy.deepcopy((hub.cal.raw.get("scrub") or {}).get("area"))
    st["patterns"] = copy.deepcopy((hub.cal.raw.get("alignment") or {}).get("patterns") or {})
    st["bridge_nudge"] = copy.deepcopy((hub.cal.raw.get("alignment") or {}).get("bridge_nudge") or {})
    st["label"], st["at"] = label, time.strftime("%H:%M:%S")
    _undo_save((_undo_load() + [st])[-REG_UNDO_MAX:])


@app.post("/api/reg/undo")
def reg_undo() -> dict:
    """Put back the state from before the last alignment or bridge change."""
    m = _master()
    stack = _undo_load()
    if not stack:
        raise HTTPException(400, "Nothing to undo.")
    st = stack.pop()
    for k in ("slot_auto", "slot_clicks", "slot_confirm"):
        if st.get(k) is None:
            m.pop(k, None)
        else:
            m[k] = st[k]
    _undo_save(stack)
    _save_master(m)
    if (_scrub_settings().get("bridges") or []) != st.get("bridges"):
        _patch_calibration({"scrub": {"bridges": st.get("bridges") or []}})
    if st.get("area") and (hub.cal.raw.get("scrub") or {}).get("area") != st["area"]:
        _patch_calibration({"scrub": {"area": st["area"]}})
    if "patterns" in st and ((hub.cal.raw.get("alignment") or {}).get("patterns") or {}) != st["patterns"]:
        raw = dict(hub.cal.raw.get("alignment") or {})
        raw["patterns"] = st["patterns"]
        _patch_calibration({"alignment": raw})
    if "bridge_nudge" in st and ((hub.cal.raw.get("alignment") or {}).get("bridge_nudge") or {}) != st["bridge_nudge"]:
        raw = dict(hub.cal.raw.get("alignment") or {})
        raw["bridge_nudge"] = st["bridge_nudge"]
        _patch_calibration({"alignment": raw})
    return {**reg_info(), "undone": st.get("label")}


@app.post("/api/reg/adjust")
def reg_adjust(payload: dict) -> dict:
    """Set a slot's array position from sliders: {slot, dx, dy, theta} (mm, mm,
    degrees, relative to the theoretical origin). Stored in printer mm, so it
    works with or without camera calibration. {undo_point: false} while a
    slider is being dragged (one undo step per drag)."""
    import numpy as np

    sc = _scan_or_400()
    k = int(payload.get("slot") or 0)
    if not 1 <= k <= 9:
        raise HTTPException(400, "slot 1-9")
    cell = next((c for c in _grid_plan()["cells"] if c["slot"] == k), None)
    if cell is None or cell["corner"] is None:
        raise HTTPException(400, f"Slot {k} has no theoretical origin.")
    try:
        dx, dy, th = (float(payload.get(n) or 0.0) for n in ("dx", "dy", "theta"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "dx, dy, theta must be numbers") from exc
    if abs(dx) > 50 or abs(dy) > 50 or abs(th) > 90:
        raise HTTPException(400, "that is far outside any real misplacement")
    if payload.get("undo_point", True):
        _reg_snapshot(f"adjust slot {k}")
    ot = np.asarray(cell["corner"], float)
    w, h = _reg_area(k)
    diag = regmod.theoretical_outline(ot, w, h, hub.machine.axes, _reg_ref())[2] - ot
    bl = ot + [dx, dy]
    tr = bl + regmod.rot(th) @ diag
    _reg_save("slot_clicks", k, {"bl_mm": bl.round(4).tolist(), "tr_mm": tr.round(4).tolist(),
                                 "scan": sc.get("scan_id"), "time": sc.get("time")})
    return {"slot": _reg_slot(k, sc, preview=True)}


@app.post("/api/reg/bridges")
def reg_bridges(payload: dict) -> dict:
    """The bridges (keep-out rectangles, in the pattern's own mm, as in the
    Scrub tab), shared by every slot: {bridges: [{id, cx, cy, l, w}]}."""
    try:
        bridges = scrubmod.clean_bridges(payload.get("bridges") or [])
    except (scrubmod.ScrubError, TypeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    k = payload.get("slot")
    own = _slot_pattern(int(k)) if k else None
    if payload.get("undo_point", True):
        _reg_snapshot(f"edit slot {k}'s bridges" if own else "edit bridges")
    if bridges:
        # the group's offset from the array's centre is kept as the nudge
        a = scrubmod.merged(_scrub_settings())["area"]
        mx, my = _bridges_mid(bridges)
        nud = [round(mx - float(a["w"]) / 2, 3), round(my - float(a["h"]) / 2, 3)]
        if payload.get("centre"):
            nud = [0.0, 0.0]
        rawa = dict(hub.cal.raw.get("alignment") or {})
        bn = dict(rawa.get("bridge_nudge") or {})
        bn[_nudge_key(int(k) if k else None)] = nud
        rawa["bridge_nudge"] = bn
        _patch_calibration({"alignment": rawa})
    if own:
        a = scrubmod.merged(_scrub_settings())["area"]
        sx = float(own["area"]["w"]) / max(1e-6, float(a["w"]))
        sy = float(own["area"]["h"]) / max(1e-6, float(a["h"]))
        bridges = [{**b, "cx": round(b["cx"] * sx, 3), "cy": round(b["cy"] * sy, 3),
                    "l": round(b["l"] * sx, 3), "w": round(b["w"] * sy, 3)} for b in bridges]
        raw = dict(hub.cal.raw.get("alignment") or {})
        pats = dict(raw.get("patterns") or {})
        pats[f"S{int(k)}"] = {**own, "bridges": bridges}
        raw["patterns"] = pats
        _patch_calibration({"alignment": raw})
    else:
        _patch_calibration({"scrub": {"bridges": bridges}})
    return reg_info(preview_slot=int(k) if k else None)


@app.post("/api/reg/shared")
def reg_use_shared(payload: dict) -> dict:
    """Slot k goes back to the shared Scrub tab pattern (its own sketch is removed)."""
    k = int(payload.get("slot") or 0)
    if not _slot_pattern(k):
        return reg_info()
    _reg_snapshot(f"slot {k} back to the shared pattern")
    raw = dict(hub.cal.raw.get("alignment") or {})
    pats = dict(raw.get("patterns") or {})
    pats.pop(f"S{k}", None)
    raw["patterns"] = pats
    _patch_calibration({"alignment": raw})
    return reg_info()


def _mm_image(sc: dict, x0: float, y0: float, x1: float, y1: float, ppm: float) -> Any:
    """The photo between printer X x0..x1 and Y y0..y1, resampled square to the
    printer (X right, Y up) at ppm pixels per mm; pale where off the photo.
    None without camera calibration."""
    import cv2
    import numpy as np

    W_, H_ = int((x1 - x0) * ppm), int((y1 - y0) * ppm)
    if W_ < 10 or H_ < 10:
        return None
    u, v = np.meshgrid(np.arange(W_) + 0.5, np.arange(H_) + 0.5)
    pts = np.c_[x0 + u.ravel() / ppm, y1 - v.ravel() / ppm]
    q = _mm_to_view(pts, sc)
    if q is None:
        return None
    mx, my = q[:, 0].reshape(H_, W_).astype(np.float32), q[:, 1].reshape(H_, W_).astype(np.float32)
    return cv2.remap(_view_image(sc), mx, my, cv2.INTER_LINEAR, borderValue=(235, 235, 235))


@app.get("/api/reg/crop")
def reg_crop(slot: int, margin: float = 6.0, width: int = 900) -> dict:
    """The photo around a slot's array, resampled square to the printer's X and
    Y (X right, Y up) so the GUI can draw it under the mm diagram."""
    import cv2
    import numpy as np

    sc = _scan_or_400()
    cell = next((c for c in _grid_plan()["cells"] if c["slot"] == slot), None)
    if cell is None or cell["corner"] is None:
        raise HTTPException(400, f"Slot {slot} has no theoretical origin.")
    w, h = _reg_area(slot)
    th = regmod.theoretical_outline(np.asarray(cell["corner"], float), w, h, hub.machine.axes, _reg_ref())
    (x0, y0), (x1, y1) = th.min(0) - margin, th.max(0) + margin
    ppm = max(4.0, min(80.0, width / (x1 - x0)))
    W, H = int((x1 - x0) * ppm), int((y1 - y0) * ppm)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    pts = np.c_[x0 + u.ravel() / ppm, y1 - v.ravel() / ppm]
    q = _mm_to_view(pts, sc)
    approx = False
    if q is None:
        # no camera points yet: line the photo up roughly from the slot grid, taking
        # this slot's grid box as its mount (one mount spacing square, centred on the array)
        quad = _slot_cell_quad(slot)
        if quad is None:
            raise HTTPException(409, "Pair the camera points (Setup) or set the slot grid to see the photo here.")
        c = th.mean(0)
        hx, hy = abs(GRID_COL_MM[0]) / 2, abs(GRID_ROW_MM[1]) / 2
        box = np.float32([c + [-hx, hy], c + [hx, hy], c + [hx, -hy], c + [-hx, -hy]])
        Hm = cv2.getPerspectiveTransform(box, np.float32(quad))
        q = cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float64), Hm)[0]
        approx = True
    mx, my = q[:, 0].reshape(H, W).astype(np.float32), q[:, 1].reshape(H, W).astype(np.float32)
    img = cv2.remap(_view_image(sc), mx, my, cv2.INTER_LINEAR, borderValue=(20, 20, 20))
    return {"image": _jpeg(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 88), "bounds": [x0, y0, x1, y1], "approx": approx}


# ---------- Calibrate: guided camera set-up from the slot corners ----------

CAL_CROP = (-8.0, -8.0, 17.0, 17.0)     # around a slot point (mm): the glass runs +X +Y from it


@app.get("/api/cal/corners")
def cal_corners(ppm: float = 14.0, wide: int = 0) -> dict:
    """A close-up of every slot's corner on the last photo, square to the printer
    (X right, Y up), with the red mark found near the saved slot point. Clicks on
    a close-up are in its own mm frame (bounds) and are paired by /api/cal/pair-slots."""
    import cv2

    from papa.ops import combfind as combmod

    sc = _scan_or_400()
    ppm = max(6.0, min(30.0, float(ppm)))
    out = []
    for c in _grid_plan()["cells"]:
        if c["corner"] is None:
            continue
        sx, sy = float(c["corner"][0]), float(c["corner"][1])
        cr = (-16.0, -16.0, 24.0, 24.0) if wide else CAL_CROP
        b = (sx + cr[0], sy + cr[1], sx + cr[2], sy + cr[3])
        img = _mm_image(sc, *b, ppm)
        if img is None:
            raise HTTPException(409, "No camera mapping yet: pair 2 points first (or run the set-up script).")
        red = combmod.find_red_mark(img, ppm, b, (sx, sy), radius_mm=12.0 if wide else 6.0)
        out.append({"slot": c["slot"], "point": [round(sx, 3), round(sy, 3)], "bounds": [round(v, 3) for v in b],
                    "ppm": ppm, "red": red, "image": _jpeg(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 85)})
    return {"slots": out, "photo": {"time": sc.get("time")}}


@app.post("/api/cal/pair-slots")
def cal_pair_slots(payload: dict) -> dict:
    """Replace the camera points with glass corners marked on the close-ups:
    {marks: [{slot, mm: [x, y]}]}, mm in the close-up's frame. Each is paired
    with that slot's saved point (at glass height)."""
    import numpy as np

    sc = _scan_or_400()
    marks = payload.get("marks") or []
    if len(marks) < 2:
        raise HTTPException(400, "Mark at least 2 corners (best: slots 1, 3, 7, 9 and 5).")
    cells = {c["slot"]: c for c in _grid_plan()["cells"]}
    view = _view_image(sc)
    H, W = view.shape[:2]
    size = next((list(sz) for sz in corrmod.PHOTO_MODES if corrmod.get_correction(sz).output_size == (W, H)), None)
    if size is None:
        raise HTTPException(400, "this photo's size has no lens calibration")
    px, mm = [], []
    for mk in marks:
        k = int(mk["slot"])
        c = cells.get(k)
        if not c or c["corner"] is None:
            raise HTTPException(400, f"Slot {k} has no saved point.")
        q = _mm_to_view([[float(mk["mm"][0]), float(mk["mm"][1])]], sc)
        if q is None:
            raise HTTPException(409, "No camera mapping to place the close-ups.")
        px.append(corrmod.get_correction(size).to_original(q)[0])
        mm.append([round(float(c["corner"][0]), 3), round(float(c["corner"][1]), 3)])
    m = _master()
    if m.pop("cam_fit", None) is not None:
        _save_master(m)
    gz = _glass_z()
    pts = {"points_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in px], "points_mm": mm,
           "points_z": [gz] * len(mm), "points_level": ["glass"] * len(mm), "photo_size": size}
    _patch_calibration({"detection": {"camera_to_machine": pts}})
    if hub.align_scan:
        _cam_save_ref(hub.align_scan["rgb"])
        _render_scan(hub.align_scan)
        reg_detect({})
    out = _run_setup()
    out["paired"] = [int(mk["slot"]) for mk in marks]
    return out


# Teaching slots with the camera: click the mark on a close-up, the tip goes there,
# jog to fix, save. Each save is a slot point and a camera point; once two slots are
# taught this way they replace the old camera points, so each next "go" is closer.

def _teach() -> dict:
    return dict(_master().get("cal_teach") or {"pairs": {}, "pending": {}})


def _teach_put(t: dict) -> None:
    m = _master()
    m["cal_teach"] = t
    _save_master(m)


def _view_to_original(q: Any, sc: dict) -> list:
    view = _view_image(sc)
    H, W = view.shape[:2]
    size = next((list(sz) for sz in corrmod.PHOTO_MODES if corrmod.get_correction(sz).output_size == (W, H)), None)
    if size is None:
        raise HTTPException(400, "this photo's size has no lens calibration")
    return [corrmod.get_correction(size).to_original(q)[0].round(2).tolist(), size]


@app.post("/api/cal/teach/go")
def cal_teach_go(payload: dict) -> dict:
    """{slot, mm: [x, y]} clicked on the slot's close-up: lift, move over that
    point, then come down to 3 mm above the glass (lowering last). The clicked
    photo spot is kept for when the slot is saved."""
    hub.require_idle()
    sc = _scan_or_400()
    k = int(payload.get("slot") or 0)
    try:
        x, y = float(payload["mm"][0]), float(payload["mm"][1])
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise HTTPException(400, "slot and mm: [x, y]") from exc
    q = _mm_to_view([[x, y]], sc)
    if q is None:
        raise HTTPException(409, "No camera mapping to place the close-ups.")
    orig, size = _view_to_original(q, sc)
    t = _teach()
    t.setdefault("pending", {})[str(k)] = {"px": orig, "size": size, "est": [round(x, 3), round(y, 3)]}
    _teach_put(t)
    return _go_above(x, y, payload)                    # lifts, moves X and Y; never lowers


@app.post("/api/heights")
def set_heights(payload: dict) -> dict:
    """Heights as PRINTER Z (what the Position panel shows):
    {glass, pickup, bin, safe} numbers, or {name: "glass", here: true} for the
    current Z, or {name, clear: true}. These win over every older offset."""
    names = {"glass": "slide_mm", "pickup": "pickup_mm", "bin": "bin_mm", "safe": "safe_mm"}
    raw = dict(hub.cal.raw.get("zhome") or {})
    ab = dict(raw.get("abs") or {})
    lo, hi = hub.machine.limits["z"]
    if payload.get("name"):
        n = names.get(str(payload["name"]))
        if n is None:
            raise HTTPException(400, "name: glass, pickup, bin or safe")
        if payload.get("clear"):
            ab.pop(n, None)
        else:
            p = hub.printer.position()
            if payload.get("here"):
                if "z" not in p.homed:
                    raise HTTPException(400, "Z is not known to the printer.")
                ab[n] = round(float(p.z), 3)
            else:
                ab[n] = round(float(payload["z"]), 3)
    else:
        for k, n in names.items():
            if payload.get(k) is not None:
                ab[n] = round(float(payload[k]), 3)
    for n, v in ab.items():
        if v is not None and not lo <= float(v) <= hi:
            raise HTTPException(400, f"{n}: Z {v} is outside {lo} to {hi}")
    if ab.get("safe_mm") is not None:
        top = max([float(v) for k, v in ab.items() if k != "safe_mm" and v is not None] or [-1e9])
        if float(ab["safe_mm"]) < top:
            raise HTTPException(400, "The travel (safe) Z must be at or above the glass, pickup and bin Z.")
    raw["abs"] = ab
    _patch_calibration({"zhome": raw})
    st = _zhome_settings()
    _floor_from_heights(st)
    return {"heights": {k: zhomemod.absolute(st, n) for k, n in names.items()}, "typed": {k: ab.get(n) for k, n in names.items()}}


def _floor_from_heights(st: dict | None = None) -> None:
    """The lowest Z allowed comes from the printer-Z heights (just under the
    glass), never from a declared reference; no ceiling but the machine's."""
    st = st or _zhome_settings()
    if any(v is not None for v in (st.get("abs") or {}).values()):
        hub.guard.set_floor(zhomemod.floor_z(st))
        hub.guard.set_ceiling(None)


@app.get("/api/heights")
def get_heights() -> dict:
    names = {"glass": "slide_mm", "pickup": "pickup_mm", "bin": "bin_mm", "safe": "safe_mm"}
    st = _zhome_settings()
    ab = st.get("abs") or {}
    if ab and hub.guard.floor is None:
        _floor_from_heights(st)
    p = hub.printer.position()
    return {"heights": {k: zhomemod.absolute(st, n) for k, n in names.items()}, "typed": {k: ab.get(n) for k, n in names.items()},
            "z_now": round(float(p.z), 3) if "z" in p.homed else None}


@app.post("/api/cal/teach/save")
def cal_teach_save(payload: dict) -> dict:
    """{slot}: the tip is on the red mark. Saves it as the slot point and pairs
    the clicked photo spot with it; two or more such pairs become the camera points."""
    k = int(payload.get("slot") or 0)
    # camera teaching works exactly as before: the slots not taught yet keep following the fit
    routine3x3_slot_corner({"slot": k, "here": True, "keep_others_calculated": True})
    import math

    x, y = _tip_xy()
    t = _teach()
    pend = (t.get("pending") or {}).pop(str(k), None)
    note = ""
    if pend:
        t.setdefault("pairs", {})[str(k)] = {"px": pend["px"], "size": pend["size"], "mm": [x, y],
                                             "est_err_mm": round(math.hypot(x - pend["est"][0], y - pend["est"][1]), 3)}
    else:
        note = "Saved the slot point; no close-up click for it, so the camera did not learn from this one."
    _teach_put(t)
    pairs = list((t.get("pairs") or {}).values())
    if len(pairs) >= 2:
        size = pairs[-1]["size"]
        same = [v for v in pairs if v["size"] == size]
        gz = _glass_z()
        m = _master()
        if m.pop("cam_fit", None) is not None:
            _save_master(m)
        _patch_calibration({"detection": {"camera_to_machine": {
            "points_px": [v["px"] for v in same], "points_mm": [v["mm"] for v in same],
            "points_z": [gz] * len(same), "points_level": ["glass"] * len(same), "photo_size": size}}})
    out = _run_setup()
    out["teach"] = {"pairs": {kk: {"mm": v["mm"], "est_err_mm": v.get("est_err_mm")} for kk, v in (t.get("pairs") or {}).items()},
                    "note": note}
    return out


@app.post("/api/cal/teach/restore-slots")
def cal_teach_restore_slots() -> dict:
    """Put the slot points back to the ones saved by the camera teaching (each
    taught slot's tip position); the slots not taught follow the fit again.
    The camera points are not touched."""
    t = _teach()
    pairs = t.get("pairs") or {}
    if not pairs:
        raise HTTPException(409, "No slots saved by the camera teaching to restore from.")
    m = _master()
    m["slot_corners"] = {str(k): [round(float(v["mm"][0]), 3), round(float(v["mm"][1]), 3)] for k, v in pairs.items()}
    m.pop("grid_nudge", None)
    _save_master(m)
    out = routine3x3_info()
    out["restored"] = sorted(int(k) for k in pairs)
    return out


@app.post("/api/cal/teach/reset")
def cal_teach_reset() -> dict:
    """Start the camera teaching over (the camera points stay until two new slots are saved)."""
    _teach_put({"pairs": {}, "pending": {}})
    return {"teach": {"pairs": {}}}


@app.get("/api/cal/teach")
def cal_teach_info() -> dict:
    t = _teach()
    return {"teach": {"pairs": {k: {"mm": v["mm"], "est_err_mm": v.get("est_err_mm")} for k, v in (t.get("pairs") or {}).items()},
                      "pending": list((t.get("pending") or {}).keys())}}


# ---------- Run tab: everything in one place ----------

def _run_setup() -> dict:
    """What is set up and what is missing, in the order the Run tab asks for it."""
    import numpy as np

    pts = _camera_points()
    axes_fit, warn = _camera_axes()
    n = len(pts.get("points_px") or [])
    cam = {"points": n, "ok": _cam_fit() is not None or axes_fit is not None,
           "via": "old norm-point fit" if _cam_fit() is not None else ("camera points" if axes_fit is not None else None),
           "list": []}
    rep = axes_fit.report() if axes_fit is not None else {}
    errs = rep.get("errors_mm") or []
    cam["worst_mm"] = round(max(errs), 3) if errs else None
    g_ = _camera_glass()
    cam["camera_height_mm"], cam["height_note"] = g_.get("camera_height_mm"), g_.get("note")
    cam["heights"] = _camera_heights()
    if axes_fit is not None:
        c0 = corrmod.get_correction(tuple(pts["photo_size"]))
        o = axes_fit.plate_to_mm(c0.corrected_to_plate(np.array([[1000.0, 1000.0], [1100.0, 1000.0], [1000.0, 1100.0]])))
        rx, dy = o[1] - o[0], o[2] - o[0]
        name = lambda v: ("+X" if v[0] > 0 else "-X") if abs(v[0]) >= abs(v[1]) else ("+Y" if v[1] > 0 else "-Y")
        cam["photo_right"], cam["photo_down"] = name(rx), name(dy)
        try:
            inv = np.linalg.inv(np.array([rx, dy]).T / 100.0)          # photo px per printer mm
            cam["dirs_fit"] = {"x": inv[:, 0].round(4).tolist(), "y": inv[:, 1].round(4).tolist()}
        except np.linalg.LinAlgError:
            pass
    cam["warnings"] = rep.get("warnings") or ([warn] if warn and n else [])
    cam["dirs"] = _camera_dirs()
    sc = hub.align_scan
    for i, (p, m) in enumerate(zip(pts.get("points_px") or [], pts.get("points_mm") or [])):
        v = None
        if sc is not None and list(pts.get("photo_size") or []) == list(sc["rgb"].shape[1::-1]):
            v = corrmod.get_correction(tuple(pts["photo_size"])).to_corrected([p])[0].round(1).tolist()
        hs = g_.get("heights") or []
        lv = pts.get("points_level") or []
        cam["list"].append({"i": i, "view_px": v, "mm": m, "err_mm": errs[i] if i < len(errs) else None,
                            "h_mm": hs[i] if i < len(hs) else None, "level": lv[i] if i < len(lv) else None})
    w, h = _reg_area()
    measured = []
    m_ = _master()
    for k, rec in (m_.get("slot_auto") or {}).items():
        rec = _fresh(rec, sc)
        if rec and rec.get("corners4"):
            c = _view_to_mm(rec["corners4"], sc)
            if c is not None:
                measured.append([float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[3] - c[0]))])
    meas = np.median(np.array(measured), 0).round(2).tolist() if measured else None
    plan = _grid_plan()
    zs = _zhome_settings()
    return {"camera": cam,
            "array": {"w": w, "h": h, "measured": meas, "bridges": len(_scrub_settings().get("bridges") or [])},
            "slots": {"set": sum(1 for c in plan["cells"] if c["corner"] is not None), "of": len(plan["cells"]),
                      "own": sum(1 for c in plan["cells"] if c["own"]),
                      "points": [{"slot": c["slot"], "xy": c["corner"], "own": c["own"]} for c in plan["cells"]]},
            "slide": {"mm": zs.get("slide_mm"), "abs": zhomemod.absolute(zs, "slide_mm")},
            "ref": _corner_ref()}


@app.get("/api/run/setup")
def run_setup() -> dict:
    return _run_setup()


@app.post("/api/run/camera/pair")
def run_camera_pair(payload: dict) -> dict:
    """Pair a mark clicked on the last photo (full-size straightened px) with
    where the tool tip is now. New camera points replace any older fit."""
    sc = _scan_or_400()
    view = _view_image(sc)
    H, W = view.shape[:2]
    try:
        px = [float(payload["x"]), float(payload["y"])]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "x and y in photo px") from exc
    m = _master()
    if m.pop("cam_fit", None) is not None:          # an older calibration would otherwise win
        _save_master(m)
    if payload.get("slot"):
        # pair with a slot corner saved on the printer instead of the tip position
        k = int(payload["slot"])
        cell = next((c for c in _grid_plan()["cells"] if c["slot"] == k), None)
        if cell is None or cell["corner"] is None:
            raise HTTPException(400, f"Slot {k} has no saved corner.")
        size = next((list(sz) for sz in corrmod.PHOTO_MODES if corrmod.get_correction(sz).output_size == (W, H)), None)
        if size is None:
            raise HTTPException(400, "this photo's size has no lens calibration")
        pts = _camera_points()
        if pts["points_px"] and list(pts["photo_size"]) != size:
            raise HTTPException(400, f"the saved points were clicked on {pts['photo_size'][0]} x "
                                     f"{pts['photo_size'][1]} frames; delete them to change size")
        orig = corrmod.get_correction(size).to_original([px])[0].tolist()
        zs = pts["points_z"] if len(pts["points_z"]) == len(pts["points_mm"]) else [None] * len(pts["points_mm"])
        pts["points_px"].append([round(orig[0], 2), round(orig[1], 2)])
        pts["points_mm"].append([round(float(cell["corner"][0]), 3), round(float(cell["corner"][1]), 3)])
        pts["points_z"] = zs + [_glass_z()]                      # a slot corner is on the glass
        lvs = pts["points_level"] if len(pts["points_level"]) == len(zs) else [None] * len(zs)
        pts["points_level"] = lvs + ["glass"]
        pts["photo_size"] = size
        _patch_calibration({"detection": {"camera_to_machine": pts}})
    else:
        align_teach({"px": px, "view": "corrected", "image_size": [W, H], "level": payload.get("level")})
    if hub.align_scan:
        _render_scan(hub.align_scan)
        reg_detect({})                                 # find the arrays again with the new calibration
    return _run_setup()


@app.post("/api/run/camera/heights")
def run_camera_heights(payload: dict) -> dict:
    """{mount_mm, camera_mm}: mount tops above the glass, camera lens above the
    glass (either may be null; camera_mm null = work it out from the points)."""
    cur = _camera_heights()
    for k in ("mount_mm", "camera_mm"):
        if k in payload:
            v = payload[k]
            if v in (None, ""):
                cur[k] = None
            else:
                try:
                    cur[k] = round(float(v), 3)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(400, f"{k} must be a number in mm") from exc
    if cur["camera_mm"] is not None and not 30.0 <= cur["camera_mm"] <= 3000.0:
        raise HTTPException(400, "the camera height should be 30 to 3000 mm above the glass")
    if cur["mount_mm"] is not None and abs(cur["mount_mm"]) > 100.0:
        raise HTTPException(400, "the mount height should be within 100 mm of the glass")
    _patch_calibration({"camera_heights": cur})
    if hub.align_scan:
        _render_scan(hub.align_scan)
        reg_detect({})
    return _run_setup()


@app.post("/api/run/camera/delete")
def run_camera_delete(payload: dict) -> dict:
    m = _master()
    if m.pop("cam_fit", None) is not None:
        _save_master(m)
    align_teach_delete(payload)
    if hub.align_scan:
        reg_detect({})
    return _run_setup()


@app.get("/api/run/debug")
def run_debug() -> dict:
    """Every number between the camera and the printer, to find where they disagree."""
    import numpy as np

    sc = hub.align_scan
    pts = _camera_points()
    axes_fit, warn = _camera_axes()
    out: dict[str, Any] = {
        "camera_points": {"photo_size": pts.get("photo_size"), "px": pts.get("points_px"), "mm": pts.get("points_mm"),
                          "fit": axes_fit.report() if axes_fit else None, "error": warn,
                          "mm_per_view_px": None},
        "old_norm_fit": _master().get("cam_fit") is not None,
        "photo": None, "slot_points": {c["slot"]: c["corner"] for c in _grid_plan()["cells"]},
        "scrub_area": _scrub_settings().get("area"),
        "slot_patterns": {k: (v.get("area"), v.get("drawn_on"), v.get("frame"))
                          for k, v in (_align_settings()["patterns"] or {}).items()},
    }
    if sc is not None:
        view = _view_image(sc)
        out["photo"] = {"original_size": list(sc["rgb"].shape[1::-1]), "view_size": list(view.shape[1::-1]),
                        "scan_id": sc.get("scan_id"), "time": sc.get("time")}
        q = _view_to_mm([[1000, 1000], [1100, 1000]], sc)
        if q is not None:
            out["camera_points"]["mm_per_view_px"] = round(float(np.linalg.norm(q[1] - q[0]) / 100), 5)
        finds = []
        for i, v in enumerate(sc.get("views") or []):
            v = np.asarray(v, float)
            m = _view_to_mm(v, sc)
            finds.append({"id": _ids(sc)[i] if i < len(_ids(sc)) else i,
                          "px_size": [round(float(np.linalg.norm(v[1] - v[0])), 1), round(float(np.linalg.norm(v[3] - v[0])), 1)],
                          "px_centre": v.mean(0).round(1).tolist(),
                          "mm_size": None if m is None else [round(float(np.linalg.norm(m[1] - m[0])), 2),
                                                             round(float(np.linalg.norm(m[3] - m[0])), 2)],
                          "mm_corners": None if m is None else m.round(2).tolist()})
        out["finds"] = finds
    return out


@app.get("/api/run/tip")
def run_tip() -> dict:
    """Where the software thinks the tool tip is on the last photo (full-size px)."""
    p = hub.printer.position()
    sc = hub.align_scan
    if sc is None or not all(a in p.homed for a in "xy"):
        return {"px": None, "mm": [p.x, p.y]}
    q = _mm_to_view([[p.x, p.y]], sc)
    return {"px": None if q is None else q[0].round(1).tolist(), "mm": [round(p.x, 3), round(p.y, 3)]}


# ---------- Calibrate tab: every XY position in one place ----------

def _go_above(x: float, y: float, payload: dict | None = None) -> dict:
    """Lift (never lower) to the travel height, then move X and Y."""
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first.")
    z = None
    if "z" in p.homed:
        tz = _travel_z()
        z = max(p.z, tz) if tz is not None else p.z
        z = min(z, float(hub.machine.limits["z"][1]))
    elif not (payload or {}).get("z_unknown_ok"):
        raise HTTPException(409, "Z is not known: raise it by hand so the tip is clear, then confirm to move X and Y only.")
    if not hub.machine.in_limits(x, y, z if z is not None else hub.machine.limits["z"][1]):
        raise HTTPException(400, f"X {x:.2f} Y {y:.2f} is outside the machine limits.")
    if z is not None and p.z < z - 1e-6:
        hub.printer.move(z=z, speed_mm_s=min(float(hub.machine.speeds.get("z_lift", 10.0)), 10.0))
    hub.printer.move(x=x, y=y, speed_mm_s=30.0)
    return {"x": round(x, 3), "y": round(y, 3), "z": z}


def _tip_xy() -> tuple[float, float]:
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first.")
    return round(float(p.x), 3), round(float(p.y), 3)


def _camera_dirs() -> dict | None:
    """Which way printer +X and +Y point in the camera photo, taught by moving
    the head and clicking it: {x: [px, py], y: [px, py]} photo px per mm."""
    d = (hub.cal.raw.get("camera_view") or {})
    try:
        return {"x": [float(d["x"][0]), float(d["x"][1])], "y": [float(d["y"][0]), float(d["y"][1])],
                "mm": float(d.get("mm", 0)), "time": d.get("time")}
    except (KeyError, TypeError, ValueError, IndexError):
        return None


@app.post("/api/cal/dirs/step")
def cal_dirs_step(payload: dict) -> dict:
    """Move the head by {dx, dy} mm (X and Y only) for teaching directions.
    Lifts to the travel height first if lower; never lowers."""
    hub.require_idle()
    dx, dy = float(payload.get("dx", 0)), float(payload.get("dy", 0))
    if abs(dx) > 60 or abs(dy) > 60:
        raise HTTPException(400, "Steps are limited to 60 mm.")
    x, y = _tip_xy()
    return _go_above(x + dx, y + dy, payload)


@app.post("/api/cal/dirs")
def cal_dirs(payload: dict) -> dict:
    """Save the directions from three clicks on the same feature of the head:
    {p0, px, py (photo px after +X, then after +Y), mm} or {clear: true}."""
    raw = dict(hub.cal.raw.get("camera_view") or {})
    if payload.get("clear"):
        _patch_calibration({"camera_view": None})
        return _run_setup()
    import math

    import numpy as np

    try:
        p0, p1, p2 = (np.asarray(payload[k], float)[:2] for k in ("p0", "px", "py"))
        mm = float(payload.get("mm", 20.0))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "p0, px and py in photo px") from exc
    vx, vy = (p1 - p0) / mm, (p2 - p1) / mm
    if min(np.hypot(*vx), np.hypot(*vy)) < 0.2:
        raise HTTPException(400, "The clicks are too close together: click the same spot on the head in each photo.")
    ang = abs(math.degrees(math.atan2(vx[0] * vy[1] - vx[1] * vy[0], vx @ vy)))
    if not 45 <= ang <= 135:
        raise HTTPException(400, f"+X and +Y came out {ang:.0f} deg apart instead of about 90: "
                                 "click the same spot on the head in all three photos and try again.")
    raw.update({"x": vx.round(4).tolist(), "y": vy.round(4).tolist(), "mm": mm, "time": time.strftime("%Y-%m-%d %H:%M")})
    _patch_calibration({"camera_view": raw})
    return _run_setup()


@app.post("/api/cal/check")
def cal_check(payload: dict) -> dict:
    """Where the camera puts a clicked point {x, y} (photo px) against where the
    tip is now: the tip should be parked exactly on that mark."""
    sc = _scan_or_400()
    try:
        px = [float(payload["x"]), float(payload["y"])]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "x and y in photo px") from exc
    mm = _view_to_mm([px], sc)
    if mm is None:
        raise HTTPException(409, "Pair at least 2 camera points first.")
    import math

    tx, ty = _tip_xy()
    cx, cy = float(mm[0][0]), float(mm[0][1])
    return {"camera": [round(cx, 3), round(cy, 3)], "tip": [tx, ty], "dx": round(cx - tx, 3),
            "dy": round(cy - ty, 3), "err_mm": round(math.hypot(cx - tx, cy - ty), 3)}


def _cal_info() -> dict:
    a = _auto_settings()
    zs = _zhome_settings()
    sw = list(a.get("swabs") or [])
    swabs = []
    for n in range(automod.SWAB_COUNT):
        own = sw[n] if n < len(sw) else None
        xy = automod.swab_xy(a, n)
        swabs.append({"n": n + 1, "xy": [round(xy[0], 3), round(xy[1], 3)] if xy else None, "own": bool(own),
                      "z": own.get("z") if own else None})
    b = a.get("bin")
    heights = {k: zhomemod.absolute(zs, k) for k in ("pickup_mm", "bin_mm", "slide_mm", "safe_mm")}
    return {"swabs": swabs, "bin": {"xy": [b["x"], b["y"]] if b else None, "z": b.get("z") if b else None},
            "pickup_z": (a.get("pickup") or {}).get("z"), "heights_abs": heights,
            "heights_rel": {k: zs.get(k) for k in ("pickup_mm", "bin_mm", "slide_mm", "safe_mm")}}


@app.get("/api/cal")
def cal_info() -> dict:
    return _cal_info()


@app.post("/api/cal/swab")
def cal_swab(payload: dict) -> dict:
    """Swab position n (1-24): {n, here: true} or {n, x, y} or {n, clear: true}.
    XY only; its Z is the pickup height from the load cell. Swab 1 is also the
    pickup the one-button grip uses."""
    hub.require_idle()
    n = int(payload.get("n") or 0)
    if not 1 <= n <= automod.SWAB_COUNT:
        raise HTTPException(400, f"swab 1-{automod.SWAB_COUNT}")
    a = _auto_settings()
    sw = list(a.get("swabs") or [])
    sw += [None] * (automod.SWAB_COUNT - len(sw))
    if payload.get("clear"):
        sw[n - 1] = None
    else:
        if payload.get("here"):
            x, y = _tip_xy()
        else:
            try:
                x, y = round(float(payload["x"]), 3), round(float(payload["y"]), 3)
            except (KeyError, TypeError, ValueError) as exc:
                raise HTTPException(400, "x and y in mm, or here: true") from exc
        if not hub.machine.in_limits(x, y, hub.machine.limits["z"][1]):
            raise HTTPException(400, f"X {x} Y {y} is outside the machine limits")
        old_z = (sw[n - 1] or {}).get("z")
        sw[n - 1] = {"x": x, "y": y}
        if old_z is not None and payload.get("z") is None:
            sw[n - 1]["z"] = old_z                       # keep its grip height when only XY changes
        if payload.get("z") is not None:                 # this swab's own grip height (absolute Z)
            zz = round(float(payload["z"]), 3)
            if not hub.machine.in_limits(x, y, zz):
                raise HTTPException(400, f"Z {zz} is outside the machine limits")
            sw[n - 1]["z"] = zz
    upd: dict[str, Any] = {"swabs": sw}
    if n == 1 and sw[0]:
        z = sw[0].get("z")
        if z is None:
            z = zhomemod.absolute(_zhome_settings(), "pickup_mm")
        if z is None:
            z = (a.get("pickup") or {}).get("z")
        upd["pickup"] = {"x": sw[0]["x"], "y": sw[0]["y"], "z": z}
    _patch_calibration({"autonomous": upd})
    return _cal_info()


@app.post("/api/cal/bin")
def cal_bin(payload: dict) -> dict:
    """The bin's XY: {here: true} or {x, y}. Its Z is the bin height from the load cell."""
    hub.require_idle()
    if payload.get("here"):
        x, y = _tip_xy()
    else:
        try:
            x, y = round(float(payload["x"]), 3), round(float(payload["y"]), 3)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, "x and y in mm, or here: true") from exc
    if not hub.machine.in_limits(x, y, hub.machine.limits["z"][1]):
        raise HTTPException(400, f"X {x} Y {y} is outside the machine limits")
    a = _auto_settings()
    z = zhomemod.absolute(_zhome_settings(), "bin_mm")
    if z is None:
        z = (a.get("bin") or {}).get("z")
    _patch_calibration({"autonomous": {"bin": {"x": x, "y": y, "z": z}}})
    return _cal_info()


@app.post("/api/cal/goto")
def cal_goto(payload: dict) -> dict:
    """Lift, then go above a taught position: {kind: swab|bin|slot, n}."""
    hub.require_idle()
    kind, n = payload.get("kind"), int(payload.get("n") or 0)
    if kind == "swab":
        xy = automod.swab_xy(_auto_settings(), n - 1)
    elif kind == "bin":
        b = _auto_settings().get("bin")
        xy = (float(b["x"]), float(b["y"])) if b else None
    elif kind == "slot":
        cell = next((c for c in _grid_plan()["cells"] if c["slot"] == n), None)
        xy = tuple(cell["corner"]) if cell and cell["corner"] is not None else None
    else:
        raise HTTPException(400, "kind is swab, bin or slot")
    if xy is None:
        raise HTTPException(400, f"{kind} {n or ''} has no XY yet".replace("  ", " "))
    return _go_above(float(xy[0]), float(xy[1]), payload)


@app.post("/api/run/goto-slot")
def run_goto_slot(payload: dict) -> dict:
    """Lift (never lower), then move X and Y to slot k's saved point, to see
    which physical mount that number really is."""
    hub.require_idle()
    k = int(payload.get("slot") or 0)
    cell = next((c for c in _grid_plan()["cells"] if c["slot"] == k), None)
    if cell is None or cell["corner"] is None:
        raise HTTPException(400, f"Slot {k} has no saved point.")
    x, y = float(cell["corner"][0]), float(cell["corner"][1])
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first.")
    z = None
    if "z" in p.homed:
        tz = _travel_z()
        z = max(p.z, tz) if tz is not None else p.z
        z = min(z, float(hub.machine.limits["z"][1]))
    elif not payload.get("z_unknown_ok"):
        raise HTTPException(409, "Z is not known: raise it by hand so the tip is clear, then confirm to move X and Y only.")
    if not hub.machine.in_limits(x, y, z if z is not None else hub.machine.limits["z"][1]):
        raise HTTPException(400, f"X {x:.2f} Y {y:.2f} is outside the machine limits.")
    if z is not None and p.z < z - 1e-6:
        hub.printer.move(z=z, speed_mm_s=min(float(hub.machine.speeds.get("z_lift", 10.0)), 10.0))
    hub.printer.move(x=x, y=y, speed_mm_s=30.0)
    return {"slot": k, "x": round(x, 3), "y": round(y, 3), "z": z}


@app.post("/api/run/goto")
def run_goto(payload: dict) -> dict:
    """Move the tip just above a point clicked on the photo, to see whether the
    camera calibration sends the printer where the photo shows. Lifts first
    (never lowers), then moves X and Y. {x, y} full-size photo px; hover_mm
    above the slide height (default 3)."""
    hub.require_idle()
    sc = _scan_or_400()
    try:
        px = [float(payload["x"]), float(payload["y"])]
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "x and y in photo px") from exc
    mm = _view_to_mm([px], sc)
    if mm is None:
        raise HTTPException(409, "Pair at least 2 camera points first.")
    x, y = float(mm[0][0]), float(mm[0][1])
    p = hub.printer.position()
    if not all(a in p.homed for a in "xy"):
        raise HTTPException(400, "Home X and Y first.")
    z = None
    if "z" in p.homed:
        slide = zhomemod.absolute(_zhome_settings(), "slide_mm")
        hover = max(0.5, min(50.0, float(payload.get("hover_mm", 3.0))))
        z = max(p.z, slide + hover) if slide is not None else p.z
        z = min(z, float(hub.machine.limits["z"][1]))
    elif not payload.get("z_unknown_ok"):
        raise HTTPException(409, "Z is not known: raise it by hand so the tip is clear, then confirm to move X and Y only.")
    if not hub.machine.in_limits(x, y, z if z is not None else hub.machine.limits["z"][1]):
        raise HTTPException(400, f"X {x:.2f} Y {y:.2f} is outside the machine limits.")
    if z is not None and p.z < z - 1e-6:
        hub.printer.move(z=z, speed_mm_s=min(float(hub.machine.speeds.get("z_lift", 10.0)), 10.0))
    hub.printer.move(x=x, y=y, speed_mm_s=float(payload.get("speed_mm_s", 30.0)))
    return {"x": round(x, 3), "y": round(y, 3), "z": z}


@app.post("/api/run/array")
def run_array(payload: dict) -> dict:
    """The array's real size (w along the pattern's x, h along its y), saved
    as the Scrub tab's pattern size."""
    hub.require_idle()
    try:
        w, h = float(payload["w"]), float(payload["h"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, "w and h in mm") from exc
    if not (1.0 <= w <= 100.0 and 1.0 <= h <= 100.0):
        raise HTTPException(400, "the array must be 1 to 100 mm on each side")
    _reg_snapshot("array size")
    _patch_calibration({"scrub": {"area": {"w": round(w, 3), "h": round(h, 3)}}})
    return _run_setup()


# ---------- Run tab, simple: find arrays -> load-cell Z -> swab N on substrate N ----------

RUN_WARN_SHIFT_MM = 1.0     # warn when an array sits this far from where its slot point says
RUN_WARN_TURN_DEG = 2.0     # or is turned this much


def _run_find_summary() -> list[dict]:
    import math

    out = []
    for c in _grid_plan()["cells"]:
        k = c["slot"]
        r = _reg_slot(k, cell=c)
        m = r.get("measure") or {}
        st = r.get("status")
        item = {"slot": k, "status": st, "found": bool(m), "warnings": list(r.get("problems") or [])}
        if m:
            sh = math.hypot(float(m.get("dx", 0)), float(m.get("dy", 0)))
            item.update({"dx": round(float(m.get("dx", 0)), 2), "dy": round(float(m.get("dy", 0)), 2),
                         "shift_mm": round(sh, 2), "turn_deg": round(float(m.get("theta_deg", 0)), 2)})
            if abs(float(m.get("theta_deg", 0))) > RUN_WARN_TURN_DEG:
                item["warnings"].append(f"turned {m['theta_deg']:+.1f} deg")
            if sh > RUN_WARN_SHIFT_MM:
                item["warnings"].append(f"shifted {sh:.1f} mm from its slot point "
                                        f"(X {m.get('dx', 0):+.1f}, Y {m.get('dy', 0):+.1f})")
        elif r.get("note"):
            item["note"] = r["note"]
        # the copper's own centre against where the glass should be: catches a shifted
        # substrate even when no red mark is seen (then the glass is put at the saved point)
        try:
            import numpy as np

            a = _fresh((_master().get("slot_auto") or {}).get(str(k)), hub.align_scan) or {}
            if m and a.get("corners4") and c["corner"] is not None:
                c4 = _view_to_mm(a["corners4"], hub.align_scan)
                w, h = _reg_area(k)
                th = regmod.theoretical_outline(np.asarray(c["corner"], float), w, h, hub.machine.axes, _reg_ref())
                size = c4.max(0) - c4.min(0)
                if size[0] >= 0.75 * w and size[1] >= 0.6 * h:
                    off = c4.mean(0) - th.mean(0)
                    item["copper_offset_mm"] = [round(float(off[0]), 2), round(float(off[1]), 2)]
                    d = float(np.hypot(*off))
                    if d > RUN_WARN_SHIFT_MM and not any(w_.startswith("shifted") for w_ in item["warnings"]):
                        item["warnings"].append(f"copper sits {d:.1f} mm off centre (X {off[0]:+.1f}, Y {off[1]:+.1f})")
                    item["shift_mm"] = round(max(float(item.get("shift_mm") or 0), d), 2)
                else:
                    item["warnings"].append(f"copper only partly seen ({size[0]:.0f} x {size[1]:.0f} mm): check this one")
            elif m and not a.get("corners4"):
                item["warnings"].append("found by its line pattern only (glare or odd colour): turn and shift "
                                        "not measured, the saved slot point is used")
        except Exception:  # noqa: BLE001
            pass
        out.append(item)
    return out


@app.post("/api/run/find")
async def run_find(payload: dict | None = None) -> dict:
    """Take a photo, find every array and say, per slot, how far it is shifted
    and turned from where its slot point says, with a warning past the limits."""
    await align_scan({})
    reg_detect({})
    tr = (hub.align_scan or {}).get("cam_track") or {}
    return {"slots": _run_find_summary(), "photo": (hub.align_scan or {}).get("time"),
            "camera_warning": tr.get("warning"), "camera_moved": tr if tr.get("applied") else None}


@app.get("/api/run/find")
def run_find_last() -> dict:
    if not hub.align_scan:
        return {"slots": [], "photo": None}
    return {"slots": _run_find_summary(), "photo": hub.align_scan.get("time")}


@app.post("/api/run/camera/recentre")
def run_camera_recentre(payload: dict | None = None) -> dict:
    """The camera was nudged: every array the camera sees is off by the same
    amount from where its slot point says. Move the camera mapping by that
    average (the copper centred on its glass), then find the arrays again."""
    import numpy as np

    offs = [x["copper_offset_mm"] for x in _run_find_summary() if x.get("copper_offset_mm")]
    if len(offs) < 2:
        raise HTTPException(409, "Need at least 2 arrays found whole to re-centre the camera.")
    o = np.asarray(offs, float)
    mean = o.mean(0)
    if np.abs(o - mean).max() > 1.5:
        raise HTTPException(409, "The arrays are off by different amounts, so it is not the camera that moved: "
                                 "check how the substrates sit.")
    pts = dict(hub.cal.detection.get("camera_to_machine") or {})
    pts["points_mm"] = [[round(float(p[0] - mean[0]), 3), round(float(p[1] - mean[1]), 3)] for p in pts.get("points_mm") or []]
    _patch_calibration({"detection": {"camera_to_machine": pts}})
    m = _master()
    if m.pop("cam_fit", None) is not None:
        _save_master(m)
    if hub.align_scan:
        _render_scan(hub.align_scan)
    reg_detect({})
    return {"moved_mm": [round(float(mean[0]), 2), round(float(mean[1]), 2)], "slots": _run_find_summary()}


@app.post("/api/run/lc-over")
def run_lc_over(payload: dict | None = None) -> dict:
    """Move X and Y over the load cell at the current Z (Z does not move)."""
    hub.require_idle()
    lc = hub.cal.load_cell
    if not lc.get("xy_set"):
        raise HTTPException(400, "The load cell position is not set (Autonomous tab, Load cell row: Set here).")
    _tip_xy()
    hub.printer.move(x=float(lc["x"]), y=float(lc["y"]), speed_mm_s=30.0)
    return position()


def _lc_calibrate_here() -> dict:
    """Load-cell Z calibration starting from where the tip is now (it must be
    over the cell, a few mm above it): probes down at most the probe travel,
    sets Z from the contact, then rises to safe Z. Needs no earlier Z."""
    lc, zc, sp = hub.cal.load_cell, hub.machine.zcal, hub.machine.speeds
    if not lc.get("xy_set"):
        raise HTTPException(400, "The load cell position is not set (Autonomous tab, Load cell row).")
    if not getattr(hub.loadcell, "scaled", True):
        raise HTTPException(400, "Scale the load cell first (known mass, once).")
    p = hub.printer.position()
    if not all(a in p.homed for a in "xyz"):
        raise HTTPException(400, "The printer needs X, Y and Z known (Home XY; lift Z if it was forgotten).")
    if abs(p.x - float(lc["x"])) > 3 or abs(p.y - float(lc["y"])) > 3:
        raise HTTPException(400, "Move over the load cell first (button 'Move over the load cell').")
    start_z = float(p.z)
    hub.guard.set_floor(start_z - float(zc["max_travel_mm"]) - 1.0)        # may go down only this far
    try:
        r = zhomemod.probe(hub.printer, hub.loadcell, lc, zc, sp, start_z=start_z)
    except (GripFailed, OverForce) as exc:
        raise HTTPException(409, str(exc)) from exc
    st = _zhome_settings()
    new_z = zhomemod.declare(hub.printer._inner if hasattr(hub.printer, "_inner") else hub.printer,
                             float(st["ref_z"]), r.stepped_z, r.contact_z)
    _wait_z(new_z)
    hub.guard.reset_reference(None)
    _patch_calibration({"zhome": {"ref": hub.guard.ref, "homed_at": time.time(), "last_check": None,
                                  "first_contact_z_before": round(r.contact_z, 4)}})
    st = _zhome_settings()
    hub.guard.set_floor(zhomemod.floor_z(st))
    _patch_calibration(zhomemod.patch_for(st, hub.cal.raw.get("autonomous"), hub.cal.raw.get("scrub"), hub.guard.ref))
    safe = zhomemod.absolute(st, "safe_mm") or (float(st["ref_z"]) + 10.0)
    hub.printer.move(z=safe, speed_mm_s=min(float(sp.get("z_lift", 10.0)), 10.0))
    return {"contact_z_before": round(r.contact_z, 4), "force_n": round(r.force_n, 3), "ref_z": st["ref_z"],
            "floor": hub.guard.floor}


@app.post("/api/run/lc-calibrate")
def run_lc_calibrate(payload: dict | None = None) -> dict:
    hub.require_idle()
    hub.stop_sampler()
    _loadcell_alive()
    return _lc_calibrate_here()


@app.post("/api/run/one")
def run_one(payload: dict) -> dict:
    """Grab swab N and scrub substrate (slot) K with it, on the array the camera
    found: {slot, swab}. Refused if that array is turned or shifted past the
    limits, unless {use_anyway: true}."""
    hub.require_idle()
    hub.stop_sampler()
    k = int(payload.get("slot") or 1)
    n = int(payload.get("swab") or 1)
    if not 1 <= n <= automod.SWAB_COUNT:
        raise HTTPException(400, f"swab 1-{automod.SWAB_COUNT}")
    cell = next((c for c in _grid_plan()["cells"] if c["slot"] == k), None)
    if cell is None or cell["corner"] is None:
        raise HTTPException(400, f"Slot {k} has no saved point.")
    st = _zhome_settings()
    z = zhomemod.absolute(st, "slide_mm")
    if z is None:
        raise HTTPException(400, "Set the glass height first (Calibrate, Heights).")
    use_camera = str(payload.get("position") or "slot") == "camera"
    if use_camera:
        r = _reg_slot(k, cell=cell)
        m = r.get("measure")
        summ = next((x for x in _run_find_summary() if x["slot"] == k), {})
        if not m:
            raise HTTPException(409, f"Substrate {k}: no array found on the last photo. Press 'Find arrays' "
                                     "with a substrate in that slot.")
        if (summ.get("warnings") or r.get("status") == "flagged") and not payload.get("use_anyway"):
            raise HTTPException(409, f"Substrate {k}: " + "; ".join(summ.get("warnings") or ["outside the limits"])
                                + ". Check it, then press Run again to use it anyway.")
        s = regmod.corrected_settings(_shifted_bridges(_slot_settings(k), r.get("bridge_shift_mm")), cell["corner"],
                                      m["origin_actual"], m["theta_deg"], hub.machine.axes, float(z), _reg_ref())
    else:
        # the saved slot point (Calibrate) is where the glass corner is: the scrub goes exactly there, unturned
        s = regmod.corrected_settings(_slot_settings(k), cell["corner"], cell["corner"], 0.0,
                                      hub.machine.axes, float(z), _reg_ref())
    safe = float(zhomemod.absolute(st, "safe_mm") or _auto_settings().get("safe_z") or 0)
    before = []
    if payload.get("calibrate", True):
        def cal() -> None:
            p = hub.printer.position()
            lc = hub.cal.load_cell
            if abs(p.x - float(lc["x"])) > 3 or abs(p.y - float(lc["y"])) > 3:
                raise routinemod.RoutineError("Move over the load cell (a few mm above it) before Run.")
            _lc_calibrate_here()
        before = [("Calibrate Z on the load cell", cal)]
        _loadcell_alive()
    try:
        # Z is calibrated on the load cell first, so the older Z-frame tags don't apply; the floor
        # is the one the heights give (the guard enforces it on every move while running)
        hub.thread = hub.routine2.start_simple(_auto_settings(), n - 1, f"substrate {k}", s, None,
                                                zhomemod.floor_z(st), lambda: zhomemod.park(hub.printer, safe), before,
                                                auto_fn=_auto_settings)
    except (routinemod.RoutineError, scrubmod.ScrubError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return hub.routine2.status.as_dict()


@app.post("/api/run/scrub")
def run_scrub_slots(payload: dict) -> dict:
    """Scrub only (swab already in the jaws) on the given slots, one after the
    other, each on its confirmed, corrected position. Every slot is checked
    before anything moves."""
    hub.require_idle()
    want = [int(v) for v in (payload.get("slots") or [])]
    if not want:
        raise HTTPException(400, "No slot chosen.")
    jobs = []
    for k in want:
        try:
            jobs.append({"slot": k, "sid": f"slot {k}", "st": _slot_scrub(k, bool(payload.get("force")))})
        except HTTPException as exc:
            raise HTTPException(exc.status_code, f"Slot {k}: {exc.detail}") from exc
    b = _BATCH
    b.__init__()
    b.running, b.mode, b.queue = True, "scrub", jobs[:]

    def run() -> None:
        try:
            while b.queue and not b.stop:
                job = b.queue.pop(0)
                b.current = {"slot": job["slot"], "sid": job["sid"]}
                t = hub.scrub.start(job["st"], hub.guard.ref, hub.guard.floor, _travel_z())
                t.join()
                err = getattr(hub.scrub.status, "error", None) or None
                b.done.append({"slot": job["slot"], "sid": job["sid"], "error": err})
                if err:
                    b.error = f"Slot {job['slot']}: {err}"
                    break
            if b.stop and not b.error:
                b.error = "Stopped" + (f" before slot {b.queue[0]['slot']}" if b.queue else "")
        except Exception as exc:                 # noqa: BLE001
            b.error = str(exc) or type(exc).__name__
        finally:
            b.current, b.running = None, False

    hub.thread = threading.Thread(target=run, daemon=True, name="run-scrub-slots")
    hub.thread.start()
    return run_status()


def _run_next_swab() -> int:
    """1-based number of the next fresh swab in the rack (kept across restarts)."""
    try:
        return max(1, min(automod.SWAB_COUNT, int((hub.cal.raw.get("run") or {}).get("next_swab") or 1)))
    except (TypeError, ValueError):
        return 1


def _run_heights() -> dict:
    """The Run's heights, ONLY from Routine 2's offsets above the load-cell
    contact (ref_z + offset). The Heights panel's printer-Z values are shown
    beside them but never used here."""
    st = _zhome_settings()
    ref = float(st["ref_z"])
    names = {"glass": "slide_mm", "pickup": "pickup_mm", "bin": "bin_mm"}
    out = {}
    for k, n in names.items():
        off = st.get(n)
        out[k] = {"offset_mm": off, "z": None if off is None else round(ref + float(off), 3),
                  "panel_z": (st.get("abs") or {}).get(n)}
    out["safe"] = {"offset_mm": None, "z": RUN_SAFE_Z, "panel_z": None, "fixed": True}
    return out


RUN_SAFE_Z = HOME_LIFT_Z      # every move between places in a run happens at this printer Z


def _run_build(slots: list[int], swabs: list[int], jaws: bool = False) -> dict:
    """Everything the Run would do, checked, without moving: heights, the
    swab for each slide (taught XY only, one fixed grip Z), the load cell,
    and every problem that blocks Start."""
    bad: list[str] = []
    p = hub.printer.position()
    st = _zhome_settings()
    framed = st.get("ref") is not None and st.get("ref") == hub.guard.ref and "z" in p.homed
    checks = {"xy_homed": all(a in p.homed for a in "xy"), "z_known": "z" in p.homed,
              "z_on_cell": bool(framed), "load_cell_xy": bool(hub.cal.load_cell.get("xy_set")),
              "load_cell_scaled": bool(getattr(hub.loadcell, "scaled", True))}
    if not checks["xy_homed"]:
        bad.append("Home X and Y (step 1).")
    if not checks["z_on_cell"]:
        bad.append("Home Z on the load cell with a swab in the jaws (step 1).")
    if not checks["load_cell_xy"]:
        bad.append("Save the load cell X Y (step 1).")
    if not checks["load_cell_scaled"]:
        bad.append("Scale the load cell (Manual, Load cell).")
    h = _run_heights()
    for k, label in (("glass", "glass"), ("pickup", "swab pickup"), ("bin", "bin")):
        if h[k]["z"] is None:
            bad.append(f"Set the {label} height (step 4).")
    if h["safe"]["z"] is not None and any(h[k]["z"] is not None and h[k]["z"] > h["safe"]["z"]
                                          for k in ("glass", "pickup", "bin")):
        bad.append(f"Glass, pickup and bin must all be below the travel height Z {RUN_SAFE_Z:g}.")
    a = _auto_settings()
    sw = list(a.get("swabs") or [])
    if not slots:
        bad.append("Tick at least one confirmed slide (step 3).")
    need = len(slots) - (1 if jaws else 0)
    if slots and len(swabs) != need:
        if jaws:
            bad.append(f"Choose {need} swab{'' if need == 1 else 's'} for slides 2 to {len(slots)} "
                       "(slide 1 uses the swab in the jaws)." if need else "A one-slide run with the swab in the jaws uses no rack swab.")
        else:
            bad.append(f"Choose {need} swab{'' if need == 1 else 's'}, one for each slide (slide 1's comes from the rack too).")
    if len(set(swabs)) != len(swabs):
        bad.append("Each swab can be used once.")
    if any(not 1 <= n <= automod.SWAB_COUNT for n in swabs):
        bad.append(f"Swabs are 1 to {automod.SWAB_COUNT}.")
    if not a.get("bin"):
        bad.append("Save the bin position (Setup, Positions & heights).")
    rows, jobs = [], []
    for i, k in enumerate(slots):
        j = i - 1 if jaws else i
        n = None if j < 0 else (swabs[j] if j < len(swabs) else None)
        own = sw[n - 1] if n and 0 < n <= len(sw) else None
        row = {"slot": k, "swab": n, "in_jaws": jaws and i == 0, "swab_xy": [own["x"], own["y"]] if own else None,
               "problem": None}
        if n and not own:
            row["problem"] = f"swab {n} has no saved position"
            bad.append(f"Swab {n} has no saved X Y (Setup, Positions & heights).")
        try:
            sc_ = _slot_scrub(k)
            gz, own_z = _slot_glass_z(k)
            if gz is not None:
                sc_["start"] = {**sc_["start"], "z": gz, "ref": None}
            row["glass_z"], row["glass_own"] = gz, own_z
            row["start_xy"] = [sc_["start"]["x"], sc_["start"]["y"]]
            row["turn_deg"] = sc_.get("rotation_deg")
            jobs.append((f"slide {k}", sc_))
        except HTTPException as exc:
            row["problem"] = str(exc.detail)
            bad.append(f"Slide {k}: {exc.detail}")
        rows.append(row)
    lc = hub.cal.load_cell
    return {"ready": not bad, "problems": bad, "checks": checks, "heights": h, "slides": rows,
            "load_cell": {"x": lc.get("x"), "y": lc.get("y"), "set": bool(lc.get("xy_set"))},
            "bin": [a["bin"]["x"], a["bin"]["y"]] if a.get("bin") else None,
            "swabs_taught": [i + 1 for i, w in enumerate(sw[:automod.SWAB_COUNT]) if w],
            "safe_z": RUN_SAFE_Z, "slide_nudge": list(_slide_nudge()), "last_z": hub.guard.last_z,
            "jaws": bool(jaws), "_jobs": jobs}


def _slot_glass_offsets() -> dict[str, float]:
    return {str(k): float(v) for k, v in ((hub.cal.raw.get("run") or {}).get("slot_glass_mm") or {}).items()}


def _slot_glass_z(k: int) -> tuple[float | None, bool]:
    """Slide k's glass height: its own (measured once, mm above the load-cell
    contact) if saved, else the shared glass height."""
    st = _zhome_settings()
    own = _slot_glass_offsets().get(str(int(k)))
    if own is not None:
        return round(float(st["ref_z"]) + own, 3), True
    return _run_heights()["glass"]["z"], False


@app.get("/api/run/slot-glass")
def run_slot_glass_get() -> dict:
    st = _zhome_settings()
    ref = float(st["ref_z"])
    own = _slot_glass_offsets()
    return {"shared_offset_mm": st.get("slide_mm"), "ref_z": ref,
            "slots": [{"slot": k, "offset_mm": own.get(str(k)),
                       "z": round(ref + own[str(k)], 3) if str(k) in own else None} for k in range(1, 10)]}


@app.post("/api/run/slot-glass")
def run_slot_glass(payload: dict) -> dict:
    """{slot, capture: true} saves the current Z as slide k's glass height (swab
    just touching its glass), kept as mm above the load-cell contact so it stays
    right after every Z home. {slot, clear: true} goes back to the shared height."""
    hub.require_idle()
    k = int(payload.get("slot") or 0)
    if not 1 <= k <= 9:
        raise HTTPException(400, "Slot 1 to 9.")
    st = _zhome_settings()
    if not (st.get("ref") is not None and st.get("ref") == hub.guard.ref):
        raise HTTPException(400, "Home Z on the load cell first (Run, step 1): the height is kept relative to it.")
    own = _slot_glass_offsets()
    if payload.get("clear"):
        own.pop(str(k), None)
    elif payload.get("z") is not None:                     # typed in: the printer Z itself
        try:
            zt = float(payload["z"])
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, "Z in mm") from exc
        if hub.guard.floor is not None and zt < float(hub.guard.floor):
            raise HTTPException(400, f"Z {zt:g} is below the Z floor {float(hub.guard.floor):g}.")
        own[str(k)] = round(zt - float(st["ref_z"]), 3)
    else:
        p = hub.printer.position()
        if "z" not in p.homed:
            raise HTTPException(400, "Z is not known.")
        off = round(float(p.z) - float(st["ref_z"]), 3)
        shared = st.get("slide_mm")
        if shared is not None and abs(off - float(shared)) > 5.0:
            raise HTTPException(400, f"That is {off - float(shared):+.2f} mm from the shared glass height: "
                                     "more than 5 mm off, so it is probably not the glass. Not saved.")
        own[str(k)] = off
    _patch_calibration({"run": {**(hub.cal.raw.get("run") or {}), "slot_glass_mm": own}})
    return run_slot_glass_get()


@app.post("/api/run/slot-above")
def run_slot_above(payload: dict) -> dict:
    """Go above slide k's first scribing point at the travel height (Z only rises,
    then X Y), so it can be lowered by hand onto its glass."""
    hub.require_idle()
    k = int(payload.get("slot") or 0)
    p = hub.printer.position()
    if not all(a in p.homed for a in "xyz"):
        raise HTTPException(400, "Home X and Y and restore Z first.")
    st = scrubmod.merged(_slot_scrub_saved(k))       # saved slot point: no photo, no array needed
    lx, ly = scrubmod.plan(st)["start"]
    x, y = to_machine(hub.machine.axes, float(st["start"]["x"]), float(st["start"]["y"]), lx, ly,
                      float(st.get("rotation_deg") or 0.0))
    if p.z < RUN_SAFE_Z:
        hub.printer.move(z=RUN_SAFE_Z, speed_mm_s=min(float(hub.machine.speeds.get("z_lift", 10.0)), 10.0))
    hub.printer.move(x=x, y=y, speed_mm_s=30.0)
    return position()


def _run_slots_arg(v) -> list[int]:
    if isinstance(v, str):
        v = [x for x in v.split(",") if x.strip()]
    return [int(x) for x in (v or [])]


@app.get("/api/run/preview")
def run_preview(slots: str = "", swabs: str = "", jaws: int = 0) -> dict:
    b = _run_build(_run_slots_arg(slots), _run_slots_arg(swabs), bool(jaws))
    b.pop("_jobs")
    return b


@app.post("/api/run/lc-above")
def run_lc_above(payload: dict | None = None) -> dict:
    """Go above the load cell at the safe height: Z only rises, then X Y. For
    checking by eye that the tip is centred on the cell."""
    hub.require_idle()
    lc = hub.cal.load_cell
    if not lc.get("xy_set"):
        raise HTTPException(400, "The load cell X Y is not saved yet.")
    p = hub.printer.position()
    if not all(a in p.homed for a in "xyz"):
        raise HTTPException(400, "Home X and Y and restore Z first: the head must be able to rise before it moves.")
    safe = RUN_SAFE_Z
    if p.z < float(safe):
        hub.printer.move(z=float(safe), speed_mm_s=min(float(hub.machine.speeds.get("z_lift", 10.0)), 10.0))
    hub.printer.move(x=float(lc["x"]), y=float(lc["y"]), speed_mm_s=30.0)
    return position()


@app.post("/api/run/routine")
def run_routine(payload: dict) -> dict:
    """Start, on Routine 2's proven sequence (demo 2): the swab is already in
    the jaws; for every chosen slide, in order: check Z on the load cell (Z is
    NOT changed, the drift is reported), scribe the slide on its confirmed
    position, swab into the bin, grip the next swab at its saved X Y and the
    one fixed pickup height. Park at safe Z at the end. Heights come only from
    Routine 2's offsets. Everything is checked before anything moves."""
    hub.require_idle()
    hub.stop_sampler()
    slots = _run_slots_arg(payload.get("slots"))
    swabs = _run_slots_arg(payload.get("swabs"))
    jaws = bool(payload.get("jaws"))
    b = _run_build(slots, swabs, jaws)
    if not b["ready"]:
        raise HTTPException(400, " ".join(b["problems"]))
    _loadcell_alive()
    h = b["heights"]
    safe = RUN_SAFE_Z
    a = dict(_auto_settings())
    a["pickup"] = {**(a.get("pickup") or {"x": 0.0, "y": 0.0}), "z": h["pickup"]["z"]}
    a["bin"] = {**a["bin"], "z": h["bin"]["z"]}
    a["safe_z"] = safe
    a["swabs"] = [({"x": w["x"], "y": w["y"]} if w else None) for w in (a.get("swabs") or [])]   # one grip Z for all
    lc, zc, sp = hub.cal.load_cell, hub.machine.zcal, hub.machine.speeds
    jobs = b["_jobs"]
    hub.routine2.zlog = []
    hub.routine2.trace = None

    def check_fn(stop):
        n = len(hub.routine2.zlog)
        try:   # the first check keeps the saved zero; every later swab zeroes the cell at the probe start
            r = zhomemod.check(hub.printer, hub.loadcell, lc, zc, sp, _zhome_settings(), safe, stop, tare=n > 0)
        finally:
            hub.routine2.trace = {"check": n + 1, "tared": n > 0, "readings": list(zcalmod.LAST_TRACE)}
        _patch_calibration({"zhome": {"last_check": r}})
        hub.routine2.zlog.append({"slide": jobs[n][0] if n < len(jobs) else "", "swab": None,
                                  "contact_moved_mm": round(float(r["drift_mm"]), 2), "force_n": r["force_n"],
                                  "retried": bool(r.get("retried"))})
        return r

    try:
        hub.thread = hub.routine2.start_many(a, jobs, None, hub.guard.floor, check_fn,
                                             lambda: zhomemod.park(hub.printer, safe), 0, None,
                                             action="routine3x3",
                                             swab_list=[n - 1 for n in (swabs if jaws else swabs[1:])],
                                             first_swab=None if jaws else swabs[0] - 1,
                                             zero_after_first=True,
                                             end_steps=[("Home X and Y (at the travel height)", _home_xy_keep_z)])
    except (routinemod.RoutineError, scrubmod.ScrubError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return run_routine_status()


@app.get("/api/run/routine")
def run_routine_status() -> dict:
    r = hub.routine2
    busy = bool(hub.thread is not None and hub.thread.is_alive())
    st = r.status.as_dict()
    return {"busy": busy, "status": st if st.get("action") in ("runall", "routine3x3") else None,
            "zlog": list(getattr(r, "zlog", []) or []), "next_swab": _run_next_swab(),
            "trace": getattr(r, "trace", None),
            "last_zcal": _last_check_view()}


def _last_check_view() -> dict | None:
    c = (hub.cal.raw.get("zhome") or {}).get("last_check")
    if not c:
        return None
    return {"contact_moved_mm": round(float(c.get("drift_mm", 0)), 2), "force_n": c.get("force_n"), "at": c.get("at")}


@app.post("/api/run/next-swab")
def run_set_next_swab(payload: dict) -> dict:
    n = int(payload.get("swab") or 0)
    if not 1 <= n <= automod.SWAB_COUNT:
        raise HTTPException(400, f"Swab must be 1 to {automod.SWAB_COUNT}.")
    _patch_calibration({"run": {**(hub.cal.raw.get("run") or {}), "next_swab": n}})
    return run_routine_status()


@app.get("/api/run/status")
def run_status() -> dict:
    r2 = hub.routine2.status.as_dict()
    sc_ = hub.scrub.status.as_dict()
    busy = bool(hub.thread is not None and hub.thread.is_alive())
    return {"busy": busy, "routine": r2, "scrub": sc_, "batch": _BATCH.as_dict()}


@app.post("/api/run/stop")
def run_stop(payload: dict | None = None) -> dict:
    """Stop now, or {after: true}: once the slot being worked on is done."""
    after = bool((payload or {}).get("after"))
    _BATCH.stop = True
    if not after:
        for r in (hub.routine2, hub.routine, hub.scrub):
            try:
                r.stop()
            except Exception:                    # noqa: BLE001
                pass
    return run_status()


@app.post("/api/reg/settings")
def reg_settings(payload: dict) -> dict:
    """{limits: {shift_mm, turn_deg, size_frac}} and/or {require: bool}."""
    m = _master()
    if payload.get("limits") is not None:
        lim = dict(_reg_limits())
        for k in ("shift_mm", "turn_deg", "size_frac"):
            if payload["limits"].get(k) is not None:
                v = float(payload["limits"][k])
                if v <= 0:
                    raise HTTPException(400, f"{k} must be above 0")
                lim[k] = v
        m["reg_limits"] = lim
    if payload.get("require") is not None:
        m["reg_require"] = bool(payload["require"])
    _save_master(m)
    return reg_info(preview=False)


@app.get("/api/reg/gcode")
def reg_gcode(slots: str = "", z: float | None = None) -> Response:
    """Corrected G-code for confirmed slots (comma separated, default every
    confirmed slot), one after the other; travel between arrays is a lift and
    a move, separate from each array's pattern. Unconfirmed or invalid slots
    are refused."""
    want = [int(v) for v in slots.split(",") if v.strip()] or \
        [r["slot"] for r in reg_info(preview=False)["slots"] if r.get("confirmed")]
    if not want:
        raise HTTPException(400, "No confirmed slot: confirm the alignment first.")
    parts = [f"; PAPA: corrected scrub patterns for slots {', '.join(map(str, want))}"]
    for k in want:
        st = _slot_scrub(k)
        if z is not None:
            st["start"] = {**st["start"], "z": float(z)}
        r = _reg_slot(k)
        mm_ = r.get("measure") or {}
        head = (f"\n; ===== slot {k}: dX {mm_.get('dx', 0):+.3f} dY {mm_.get('dy', 0):+.3f} mm, "
                f"turn {mm_.get('theta_deg', 0):+.3f} deg ({r.get('status')}) =====")
        try:
            parts.append(scrubmod.to_gcode(st, hub.machine.axes, head, safe_z=_travel_z()))
        except scrubmod.ScrubError as exc:
            raise HTTPException(400, f"Slot {k}: {exc}") from exc
    return Response("\n".join(parts), media_type="text/plain",
                    headers={"Content-Disposition": f'attachment; filename="slots_{"-".join(map(str, want))}_corrected.gcode"'})


@app.post("/api/routine2/stop")
def routine2_stop() -> dict:
    hub.routine2.stop()
    return hub.routine2.status.as_dict()


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(HTTPException)
async def http_error(_req: Any, exc: HTTPException) -> JSONResponse:
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


def _restart_soon(delay: float = 1.5) -> bool:
    """Exit with an error code so systemd (Restart=on-failure) starts the
    server again. Only under systemd; returns whether a restart is coming."""
    if not os.environ.get("INVOCATION_ID"):
        return False
    threading.Timer(delay, lambda: os._exit(3)).start()
    return True


@app.exception_handler(CameraStuck)
async def camera_stuck(_req: Any, exc: CameraStuck) -> JSONResponse:
    # A hung capture can only be cleared by a fresh process. Restart by itself
    # when nothing is running; otherwise say so and leave the job alone.
    mark = STATE_DIR / "camera_auto_restart"
    recent = mark.exists() and time.time() - mark.stat().st_mtime < 120
    restarting = not hub.busy and not recent and _restart_soon()
    if restarting:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
    elif recent:
        exc = CameraStuck(f"{exc} (again right after a restart, so it was not restarted automatically: "
                          "check the camera ribbon cable at both ends, then press Restart server)")
    msg = f"Camera: {exc}. " + ("Restarting the server to reset it; the page reconnects in about 10 s."
                                if restarting else
                                "Restart the server (Software panel) once the job has stopped. "
                                "If it keeps happening, check the camera ribbon cable.")
    return JSONResponse({"error": msg, "restarting": restarting}, status_code=503)


@app.exception_handler(TimeoutError)
async def timeout_error(_req: Any, exc: TimeoutError) -> JSONResponse:
    msg = str(exc) or "timed out"
    if "HX711" in msg:
        msg = ("Load cell: the HX711 amplifier did not answer. Check its 4 wires to the Pi (VCC, GND, DAT, CLK) "
               "and the 4 to the load cell are firmly seated, then try again.")
    return JSONResponse({"error": msg}, status_code=503)


@app.exception_handler(MoonrakerError)
async def printer_error(_req: Any, exc: MoonrakerError) -> JSONResponse:
    m = str(exc)
    hint = ""
    if "shutdown" in m.lower():
        hint = " The printer is shut down (E-stop or error): restart it (firmware restart), then lift Z."
    elif "home" in m.lower():
        hint = " The printer has forgotten its position."
    return JSONResponse({"error": "Printer: " + m[:300] + hint}, status_code=409)


@app.exception_handler(ZFloorError)
async def floor_error(_req: Any, exc: ZFloorError) -> JSONResponse:
    return JSONResponse({"error": str(exc)}, status_code=400)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)


if __name__ == "__main__":
    main()
