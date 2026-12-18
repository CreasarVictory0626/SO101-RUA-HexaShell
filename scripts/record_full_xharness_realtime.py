#!/usr/bin/env python3
"""True 1x Real-Time Full X-Harness Demo Recorder:
  - SHA-256 verified Gemini 3.8 Flash evolved frozen policy (loaded via xh.load_frozen)
  - Live RTX 5090D Grounding DINO + SAM 2.1 open-vocabulary perception server (HTTP)
  - Custom flat-sensor SO-101 gripper in MuJoCo at exact 1x real-time (1.5s motion segments)

Supports both clean unseen test seed (--seed 0) and perturbed unseen test seed (--seed 3).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SO101_ROOT = Path("/home/zhuqs/GeminiRobotics-SO101")
POSTER_ROOT = Path("/home/zhuqs/rua-poster")
for p in (str(SO101_ROOT), str(POSTER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import imageio_ffmpeg
import numpy as np

import x_harness as xh
from x_harness.tools.perception import PerceptionClient
import so101_benchmark  # noqa: F401


class ObservingPerceptionBackend:
    """Thin telemetry wrapper around PerceptionClient so HUD can display Grounding DINO + SAM 2.1 boxes & ms."""

    def __init__(self, url: str) -> None:
        self.client = PerceptionClient(url, timeout=60.0, check=True)
        self.server_config = self.client.config or {}
        self.last_dets: list[dict[str, Any]] = []
        self.last_ms: float = 0.0
        self.total_calls: int = 0

    def post(self, route: str, payload: dict[str, Any]) -> Any:
        t0 = time.perf_counter()
        res = self.client.post(route, payload)
        ms = (time.perf_counter() - t0) * 1000.0
        self.total_calls += 1
        self.last_ms = ms
        if route in ("detect", "detect_masks") and isinstance(res, list):
            self.last_dets = res
        return res


class RealtimeFullXHarnessRecorder:
    """Background 25 FPS recorder owning the sole MuJoCo EGL renderer context."""

    def __init__(self, robot, raw_path: Path, banner: str, subtitle: str, fps: float = 25.0) -> None:
        self.robot = robot
        self.raw_path = raw_path
        self.fps = fps
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.first_frame_ready = threading.Event()
        self.latest_rgb: np.ndarray | None = None

        self.t_start: float | None = None
        self.t_end: float | None = None
        self.banner_text = banner
        self.banner_bgr = (53, 130, 84)
        self.subtitle = subtitle
        self.current_action = "Initializing..."
        self.detections: list[dict[str, Any]] = []
        self.last_perc_ms: float = 0.0
        self.perc_calls: int = 0
        self.sha_short: str = ""
        self.logs: list[str] = []
        self.frames_written = 0

        self.writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def get_latest_rgb(self) -> np.ndarray:
        self.first_frame_ready.wait(timeout=10.0)
        with self.lock:
            assert self.latest_rgb is not None
            return self.latest_rgb.copy()

    def start_clock(self) -> None:
        with self.lock:
            self.t_start = time.monotonic()

    def stop_clock(self) -> float:
        with self.lock:
            self.t_end = time.monotonic()
            return (self.t_end - self.t_start) if self.t_start is not None else 0.0

    def log(self, line: str) -> None:
        with self.lock:
            self.logs.append(line)

    def _compose_frame(self, rgb: np.ndarray) -> np.ndarray:
        with self.lock:
            t_start = self.t_start
            t_end = self.t_end
            banner = self.banner_text
            banner_bgr = self.banner_bgr
            cur_act = self.current_action
            dets = list(self.detections)
            perc_ms = self.last_perc_ms
            perc_calls = self.perc_calls
            sha_short = self.sha_short
            subtitle = self.subtitle
            logs = list(self.logs[-14:])

        elapsed = 0.0
        if t_start is not None:
            elapsed = (t_end if t_end is not None else time.monotonic()) - t_start

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        for d in dets[:2]:
            box = d.get("box")
            if box and len(box) == 4:
                r0, c0, r1, c1 = [int(round(v)) for v in box]
                cv2.rectangle(bgr, (c0, r0), (c1, r1), (60, 235, 95), 2)
                lbl = f"{d.get('label', 'red cube')} {d.get('score', 0.0):.2f} | SAM2 IoU {d.get('mask_iou', 0.0):.2f}"
                cv2.putText(bgr, lbl, (max(4, c0 - 10), max(18, r0 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 235, 95), 1, cv2.LINE_AA)
            mbox = d.get("mask_box")
            if mbox and len(mbox) == 4:
                mr0, mc0, mr1, mc1 = [int(round(v)) for v in mbox]
                cv2.rectangle(bgr, (mc0, mr0), (mc1, mr1), (0, 225, 255), 1)
            cen = d.get("centroid")
            if cen and len(cen) == 2:
                cv2.drawMarker(bgr, (int(round(cen[1])), int(round(cen[0]))), (0, 240, 255), cv2.MARKER_CROSS, 14, 2)

        canvas = np.full((720, 1280, 3), (18, 22, 20), dtype=np.uint8)
        canvas[0:58, :] = banner_bgr
        cv2.putText(canvas, banner, (18, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        timer_str = f"WALL-CLOCK: {elapsed:05.2f} s"
        cv2.rectangle(canvas, (985, 10), (1264, 48), (22, 32, 24), -1)
        cv2.rectangle(canvas, (985, 10), (1264, 48), (190, 235, 175), 1)
        cv2.putText(canvas, timer_str, (1000, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (130, 255, 145), 2, cv2.LINE_AA)

        cam_view = cv2.resize(bgr, (854, 640), interpolation=cv2.INTER_LINEAR)
        canvas[68:708, 16:870] = cam_view
        cv2.rectangle(canvas, (16, 68), (870, 708), (70, 95, 74), 1)

        # Right telemetry panel
        cv2.rectangle(canvas, (886, 68), (1264, 708), (28, 34, 30), -1)
        cv2.rectangle(canvas, (886, 68), (1264, 708), (84, 130, 53), 1)
        cv2.putText(canvas, "FULL X-HARNESS STACK", (902, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (150, 235, 135), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Code: Gemini-ER2 Evolved ({sha_short})", (902, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 235, 222), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Vision: 5090D GDINO+SAM2 ({perc_ms:.0f}ms x{perc_calls})", (902, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, subtitle[:42], (902, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 245, 145), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Active: {cur_act[:30]}", (902, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 215, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (900, 212), (1250, 212), (70, 90, 74), 1)

        y_cur = 238
        for ln in logs:
            col = (228, 234, 230)
            if "SUCCESS" in ln or "holding=True" in ln:
                col = (115, 245, 125)
            elif "CLOSED_ON_AIR" in ln or "PERTURB" in ln or "RETRY" in ln:
                col = (70, 180, 255)
            elif "GDINO" in ln or "set_task" in ln:
                col = (150, 225, 255)
            cv2.putText(canvas, ln[:43], (902, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)
            y_cur += 30
            if y_cur > 696:
                break
        return canvas

    def _loop(self) -> None:
        period = 1.0 / self.fps
        next_t = time.monotonic()
        while not self.stop_event.is_set():
            try:
                rgb = self.robot.render_rgb_frame(width=640, height=480)
                with self.lock:
                    self.latest_rgb = rgb
                self.first_frame_ready.set()
                frame = self._compose_frame(rgb)
                self.writer.write(frame)
                self.frames_written += 1
            except Exception:
                pass
            next_t += period
            rem = next_t - time.monotonic()
            if rem > 0:
                time.sleep(rem)
            else:
                next_t = time.monotonic()

    def stop_and_close(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5.0)
        self.writer.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--program", default=str(POSTER_ROOT / "evolved" / "gemini_3_8_flash_so101.py"))
    parser.add_argument("--perception-url", default="http://127.0.0.1:8765")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(POSTER_ROOT / "sim_full_xharness_evolved_5090d.mp4"))
    args = parser.parse_args()

    # 1. Load & SHA-256 verify evolved frozen program
    source, entry = xh.load_frozen(args.program)
    sha_short = (entry or {}).get("sha256", "unverified")[:10]
    print(f"[Frozen] Verified {args.program} (sha256={sha_short}...)", flush=True)

    # 2. Connect to RTX 5090D Grounding DINO + SAM 2.1
    backend = ObservingPerceptionBackend(args.perception_url)
    vision = xh.Vision(backend=backend)
    print(f"[Perception] {backend.server_config}", flush=True)

    # 3. Create real-time SO-101 benchmark & unseen test episode
    bm = xh.make_benchmark("so101_sim", perception_url=args.perception_url, realtime=True, allow_test=True)
    raw_mp4 = Path(args.out).with_suffix(".raw.mp4")
    is_perturb = so101_benchmark.SEED_LAYOUTS.get(args.seed, {}).get("perturb_dxy") is not None
    banner = (
        f"FULL X-HARNESS (Evolved + 5090D GDINO/SAM2) | Test Seed {args.seed}"
        + (" [Perturbed]" if is_perturb else " [0 VLM calls]")
    )
    subtitle = "Test-Time VLM Calls: 0 (Frozen Evolved Code)"
    rec = RealtimeFullXHarnessRecorder(bm.robot, raw_mp4, banner=banner, subtitle=subtitle, fps=25.0)
    rec.sha_short = sha_short

    ep = bm.make_episode("pick_red_cube_left", args.seed, split="test", rgb_provider=rec.get_latest_rgb)
    host = xh.ProgramHost(source)
    host.new()

    rec.start()
    time.sleep(0.8)

    rec.start_clock()
    obs = ep.observe()
    vision.start_window()
    t_set = time.perf_counter()
    host.call("set_task", ep.instruction, obs, vision)
    set_ms = (time.perf_counter() - t_set) * 1000.0
    with rec.lock:
        rec.detections = list(backend.last_dets)
        rec.last_perc_ms = backend.last_ms
        rec.perc_calls = backend.total_calls
    rec.log(f"set_task: {set_ms:.0f}ms (GDINO+SAM2 {backend.last_ms:.0f}ms)")
    print(f"[Seed {args.seed}] set_task={set_ms:.1f}ms (5090D detect={backend.last_ms:.1f}ms, dets={len(backend.last_dets)})", flush=True)

    dec_ms_list: list[float] = []
    step_idx = 0
    while not ep.over:
        step_idx += 1
        vision.start_window()
        t_dec = time.perf_counter()
        action = host.call("get_action")
        dec_ms = (time.perf_counter() - t_dec) * 1000.0
        dec_ms_list.append(dec_ms)

        ctrl = action["control"]
        note = action.get("note", ctrl) or ctrl
        rec.current_action = f"#{step_idx} {ctrl}:{note}"
        was_perturbed = ep._perturbed
        outcome = ep.execute(action)
        if ep._perturbed and not was_perturbed:
            rec.log("!! PERTURBATION: cube shifted mid-approach")
            print("  [PERTURBATION] Cube shifted mid-approach!", flush=True)

        obs = ep.observe()
        vision.start_window()
        prev_calls = backend.total_calls
        host.call("update_step", outcome, obs, vision)
        if backend.total_calls > prev_calls:
            with rec.lock:
                rec.detections = list(backend.last_dets)
                rec.last_perc_ms = backend.last_ms
                rec.perc_calls = backend.total_calls
            rec.log(f"RE-DETECT on 5090D ({backend.last_ms:.0f}ms)")

        if ctrl == "gripper" and outcome.get("gripper_state") == "closed":
            if outcome.get("holding"):
                rec.log(f"#{step_idx:02d} grasp -> holding=True ({outcome['aperture_deg']}deg)")
            else:
                rec.log(f"#{step_idx:02d} CLOSED_ON_AIR ({outcome['aperture_deg']}deg) -> RETRY")
        elif ctrl == "move":
            xyz = action["xyz"]
            rec.log(f"#{step_idx:02d} move [{xyz[0]:.2f},{xyz[1]:.2f},{xyz[2]:.2f}] ({dec_ms:.2f}ms)")
        elif ctrl == "done":
            elapsed = rec.stop_clock()
            status_txt = "SUCCESS" if ep.success else "FAILED"
            rec.banner_text = f"FULL X-HARNESS {status_txt} | 0 VLM calls | {elapsed:.2f} s"
            rec.banner_bgr = (42, 148, 72) if ep.success else (45, 55, 185)
            rec.current_action = status_txt
            rec.log(f"{status_txt} in {elapsed:.2f}s | med_dec={np.median(dec_ms_list):.3f}ms")
            print(f"=== FULL X-HARNESS {status_txt} | seed={args.seed} | wall_clock={elapsed:.2f}s | "
                  f"steps={ep.steps} | 5090D calls={backend.total_calls} | med_dec={np.median(dec_ms_list):.3f}ms ===", flush=True)
        else:
            rec.log(f"#{step_idx:02d} {ctrl} ({dec_ms:.2f}ms)")

    if rec.t_end is None:
        elapsed = rec.stop_clock()
        rec.log(f"ENDED ({ep.success}) in {elapsed:.2f}s")

    time.sleep(1.8)
    rec.stop_and_close()
    bm.close()

    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-i", str(raw_mp4),
            "-r", "25", "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
            "-pix_fmt", "yuv420p", "-color_range", "tv", "-crf", "20", "-preset", "medium",
            "-an", "-movflags", "+faststart", str(args.out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_mp4.unlink(missing_ok=True)
    os.chmod(args.out, 0o644)
    print(f"Saved universal H.264 MP4 -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
