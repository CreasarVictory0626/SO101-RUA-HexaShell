#!/usr/bin/env python3
"""True 1x Real-Time X-Harness Semi-Online Video with REAL Cloud Gemini Robotics-ER 2 Rescue.

Demonstrates Paper Takeaway 7 on SO-101 (with custom flat-sensor gripper):
  1. Starts in OFFLINE tier (0 VLM calls, ~0.04 ms decisions, audited ProgramHost)
  2. Mid-descent disturbance (+5.5 cm cube nudge) -> physical gripper measures closed_on_air
  3. Watchdog triggers -> sends fresh tabletop JPEG to REAL cloud `gemini-robotics-er-2-preview`
  4. Displays Gemini's real diagnosis + rescued [y, x] crosshair + API latency live on HUD
  5. Re-executes pick using Gemini's rescued coordinate -> grasps cleanly & places on left!
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SO101_ROOT = Path("/home/zhuqs/GeminiRobotics-SO101")
if str(SO101_ROOT) not in sys.path:
    sys.path.insert(0, str(SO101_ROOT))

import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

import x_harness as xh
from agent.motion import plan_approach_segments, run_segments
from agent.tools import execute_tool_call
from robot.cartesian_ik import CartesianIK
from robot.registry import set_active_robot
from robot.settings import table_height_to_robot_z_m
from simulation.sim_robot import SO101Robot
from vision.calibrator import get_ready_calibrator

SEMI_ONLINE_POLICY = '''
class Program:
    """Audited closed-loop policy code with Semi-online Watchdog VLM rescue hook."""

    def _norm_yx(self, centroid_rc, shape):
        h, w = shape[0], shape[1]
        y = int(round(max(0.0, min(1000.0, float(centroid_rc[0]) / float(h) * 1000.0))))
        x = int(round(max(0.0, min(1000.0, float(centroid_rc[1]) / float(w) * 1000.0))))
        return [y, x]

    def _build_queue(self, pick_yx, place_yx):
        return [
            {"control": "open_gripper", "tag": "open_gripper"},
            {"control": "move_to_spatial_point", "point": pick_yx, "z_height_cm": 5.0, "tag": "hover_pick"},
            {"control": "move_to_spatial_point", "point": pick_yx, "z_height_cm": 0.0, "tag": "descend_pick"},
            {"control": "close_gripper", "tag": "close_gripper"},
            {"control": "move_to_spatial_point", "point": pick_yx, "z_height_cm": 7.0, "tag": "lift"},
            {"control": "move_to_spatial_point", "point": place_yx, "z_height_cm": 7.0, "tag": "transit_left"},
            {"control": "move_to_spatial_point", "point": place_yx, "z_height_cm": 2.5, "tag": "lower_place"},
            {"control": "open_gripper", "tag": "open_gripper"},
            {"control": "move_to_preset", "pose_name": "HOME", "tag": "return_home"},
            {"control": "done", "status": "completed"},
        ]

    def set_task(self, instruction, obs, vision):
        self.place_yx = list(obs["place_yx"])
        rgb = obs["rgb"]
        dets = vision.detect(rgb, ["red"])
        if not dets:
            self.queue = [{"control": "done", "status": "not_found"}]
            return
        pick_yx = self._norm_yx(dets[0]["centroid"], rgb.shape)
        self.queue = self._build_queue(pick_yx, self.place_yx)

    def get_action(self):
        return self.queue.pop(0) if self.queue else {"control": "done", "status": "completed"}

    def update_step(self, outcome, obs, vision):
        if outcome.get("gemini_rescue_point"):
            self.queue = self._build_queue(list(outcome["gemini_rescue_point"]), self.place_yx)
'''


class LocalVision:
    def __init__(self) -> None:
        self.client = xh.ColorPerception()
        self.last_detections: list[dict[str, Any]] = []
        self.last_ms: float = 0.0

    def detect(self, image: np.ndarray, text: list[str]) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        dets = self.client.post("detect", {"image": image, "text": text})
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.last_detections = dets or []
        return self.last_detections


def call_gemini_er2_rescue(rgb: np.ndarray, target_phrase: str = "red cube") -> tuple[list[int], str, float]:
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY missing in .env")
    client = genai.Client(api_key=api_key)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    prompt = (
        f'The offline robot policy closed the gripper on empty air because the "{target_phrase}" '
        "was displaced mid-approach. Inspect this tabletop frame, write a concise diagnosis (<=14 words), "
        'and output the center of the red cube in normalized [y, x] coordinates (0-1000). '
        'Return JSON only: {"diagnosis": "<short reason>", "point": [y, x]}'
    )
    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model="gemini-robotics-er-2-preview",
        contents=[types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"), prompt],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    txt = (resp.text or "").strip()
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        raise RuntimeError(f"Unexpected Gemini reply: {txt}")
    data = json.loads(m.group(0))
    pt = [int(round(float(data["point"][0]))), int(round(float(data["point"][1])))]
    diag = str(data.get("diagnosis", "Target displaced; re-localized."))
    return pt, diag, dt_ms


def perturb_cube(robot: SO101Robot, dx: float = 0.0, dy: float = 0.055) -> None:
    with robot._sim_lock:
        body_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        jnt_id = int(robot.model.body_jntadr[body_id])
        adr = int(robot.model.jnt_qposadr[jnt_id])
        robot.data.qpos[adr] += dx
        robot.data.qpos[adr + 1] += dy
        mujoco.mj_forward(robot.model, robot.data)
        print(f"[Perturbation] Displaced red cube +5.5cm -> {robot.data.qpos[adr:adr+3].round(3)}")


class SemiOnlineRecorder:
    def __init__(self, robot: SO101Robot, raw_path: Path, fps: float = 25.0) -> None:
        self.robot = robot
        self.fps = fps
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.first_ready = threading.Event()
        self.latest_rgb: np.ndarray | None = None
        self.t_start: float | None = None
        self.t_end: float | None = None
        self.banner_text = "X-HARNESS [OFFLINE -> SEMI-ONLINE] | SO-101 Custom Gripper"
        self.banner_bgr = (53, 130, 84)
        self.tier_text = "OFFLINE (0 VLM calls)"
        self.vlm_calls = 0
        self.current_action = "Init..."
        self.detections: list[dict[str, Any]] = []
        self.gemini_point_yx: list[int] | None = None
        self.place_yx: list[int] = [520, 260]
        self.logs: list[str] = []
        self.frames_written = 0
        self.writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def get_latest_rgb(self) -> np.ndarray:
        self.first_ready.wait(timeout=5.0)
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

    def _compose(self, rgb: np.ndarray) -> np.ndarray:
        with self.lock:
            t_s, t_e = self.t_start, self.t_end
            banner, banner_bgr = self.banner_text, self.banner_bgr
            tier_txt, vlm_n = self.tier_text, self.vlm_calls
            cur_act = self.current_action
            dets = list(self.detections)
            gem_pt = list(self.gemini_point_yx) if self.gemini_point_yx else None
            plc = list(self.place_yx)
            logs = list(self.logs[-16:])

        elapsed = 0.0 if t_s is None else ((t_e if t_e is not None else time.monotonic()) - t_s)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        # Initial offline detection box (only before rescue overrides it)
        if dets and gem_pt is None:
            d = dets[0]
            box = d.get("box")
            if box:
                r0, c0, r1, c1 = [int(round(v)) for v in box]
                cv2.rectangle(bgr, (c0, r0), (c1, r1), (50, 225, 85), 2)
                cv2.putText(bgr, "Offline detect", (c0, max(16, r0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (50, 225, 85), 1, cv2.LINE_AA)

        # Gemini ER 2 Rescued Point crosshair (distinct magenta-orange!)
        if gem_pt is not None:
            gy = int(round(gem_pt[0] / 1000.0 * h))
            gx = int(round(gem_pt[1] / 1000.0 * w))
            cv2.circle(bgr, (gx, gy), 13, (60, 140, 255), 2)
            cv2.drawMarker(bgr, (gx, gy), (255, 80, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(bgr, f"GEMINI ER2 [{gem_pt[0]},{gem_pt[1]}]", (max(8, gx - 55), min(h - 10, gy + 28)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 180, 255), 2, cv2.LINE_AA)

        py, px = int(round(plc[0] / 1000.0 * h)), int(round(plc[1] / 1000.0 * w))
        cv2.circle(bgr, (px, py), 10, (255, 195, 50), 2)
        cv2.putText(bgr, "PLACE (LEFT)", (px - 36, py - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 195, 50), 1, cv2.LINE_AA)

        canvas = np.full((720, 1280, 3), (20, 24, 22), dtype=np.uint8)
        canvas[0:58, :] = banner_bgr
        cv2.putText(canvas, banner, (18, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (980, 10), (1260, 48), (22, 28, 24), -1)
        cv2.rectangle(canvas, (980, 10), (1260, 48), (200, 235, 185), 1)
        cv2.putText(canvas, f"WALL-CLOCK: {elapsed:05.2f} s", (996, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (130, 255, 145), 2, cv2.LINE_AA)

        cam_view = cv2.resize(bgr, (854, 640), interpolation=cv2.INTER_LINEAR)
        canvas[68:708, 16:870] = cam_view
        cv2.rectangle(canvas, (16, 68), (870, 708), (75, 95, 78), 1)

        cv2.rectangle(canvas, (886, 68), (1264, 708), (30, 36, 32), -1)
        cv2.rectangle(canvas, (886, 68), (1264, 708), (84, 130, 53), 1)
        cv2.putText(canvas, "X-HARNESS SEMI-ONLINE HUD", (900, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (150, 230, 135), 2, cv2.LINE_AA)
        t_col = (80, 190, 255) if vlm_n > 0 else (130, 245, 145)
        cv2.putText(canvas, f"Tier: {tier_txt}", (900, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.46, t_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Cloud Gemini API Calls: {vlm_n}", (900, 154), cv2.FONT_HERSHEY_SIMPLEX, 0.48, t_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Active: {cur_act[:29]}", (900, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 232, 224), 1, cv2.LINE_AA)
        cv2.line(canvas, (900, 196), (1250, 196), (70, 90, 74), 1)

        y_cur = 222
        for ln in logs:
            col = (228, 234, 230)
            if "WATCHDOG" in ln or "PERTURB" in ln or "Gemini" in ln or "Diag:" in ln:
                col = (70, 195, 255)
            elif "COMPLETED" in ln or "grasped=True" in ln:
                col = (115, 245, 125)
            cv2.putText(canvas, ln[:43], (900, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            y_cur += 28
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
                self.first_ready.set()
                self.writer.write(self._compose(rgb))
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


async def main() -> None:
    os.chdir(SO101_ROOT)
    load_dotenv(SO101_ROOT / ".env")

    robot = SO101Robot()
    robot.reset("HOME")
    set_active_robot(robot)
    calib = get_ready_calibrator("sim")
    ik_solver = CartesianIK()

    vision = LocalVision()
    host = xh.ProgramHost(SEMI_ONLINE_POLICY)
    host.new()

    raw_mp4 = Path("/home/zhuqs/rua-poster/_tmp_semionline_raw.mp4")
    final_mp4 = Path("/home/zhuqs/rua-poster/sim_xharness_semionline_gemini.mp4")
    rec = SemiOnlineRecorder(robot, raw_mp4, fps=25.0)
    place_yx = [520, 260]
    rec.place_yx = place_yx
    rec.start()
    time.sleep(0.8)

    # --- START WALL-CLOCK ---
    rec.start_clock()
    rgb0 = rec.get_latest_rgb()
    t_set = time.perf_counter()
    host.call("set_task", "pick up the red cube and place it on the left", {"rgb": rgb0, "place_yx": place_yx}, vision)
    set_ms = (time.perf_counter() - t_set) * 1000.0
    rec.detections = vision.last_detections
    rec.log(f"Offline set_task: {set_ms:.0f}ms (0 VLM calls)")

    perturbed = False
    rescued = False
    grasped_ok = False
    step = 0
    while step < 25:
        step += 1
        t_dec = time.perf_counter()
        action = host.call("get_action")
        dec_ms = (time.perf_counter() - t_dec) * 1000.0
        ctrl = action["control"]
        tag = action.get("tag", ctrl)
        rec.current_action = f"#{step} {tag} ({dec_ms:.2f}ms)"
        print(f"[Step {step:02d}] {tag:14s} action={action} (dec={dec_ms:.3f}ms)")

        if ctrl == "done":
            elapsed = rec.stop_clock()
            rec.banner_text = f"SEMI-ONLINE RESCUE COMPLETED | 1 Gemini Call | Total: {elapsed:.2f} s"
            rec.banner_bgr = (42, 148, 72)
            rec.current_action = "DONE"
            rec.log(f"COMPLETED in {elapsed:.2f}s | grasped={grasped_ok}")
            print(f"=== SEMI-ONLINE COMPLETED | wall_clock={elapsed:.2f}s | vlm_calls={rec.vlm_calls} | grasped={grasped_ok} ===")
            break

        # Inject mid-approach disturbance right before first descent
        if not perturbed and tag == "descend_pick":
            perturb_cube(robot, dx=0.0, dy=0.055)
            perturbed = True
            rec.banner_text = "DISTURBANCE: Target Cube Nudged +5.5 cm Mid-Approach!"
            rec.banner_bgr = (35, 85, 190)
            rec.log("!! PERTURB: cube displaced +5.5cm")

        if ctrl == "move_to_spatial_point":
            pt = action["point"]
            z_m = float(action.get("z_height_cm", 3.0)) / 100.0
            geom = calib.geometry_snapshot()
            u_px = float(pt[1]) / 1000.0 * 640.0
            v_px = float(pt[0]) / 1000.0 * 480.0
            h_mm = 24.0 if tag in ("hover_pick", "descend_pick", "lift") else 0.0
            robot_z = table_height_to_robot_z_m(z_m, "sim")
            if geom is not None and geom.camera is not None and h_mm > 0.0:
                x_mm, y_mm = geom.pixel_to_plane_mm(u_px, v_px, h_mm)
                target_xyz = np.array([x_mm / 1000.0, y_mm / 1000.0, robot_z], dtype=np.float64)
            else:
                target_xyz = calib.gemini_to_robot_xyz(pt, img_shape=(480, 640), z_m=robot_z)
            segs = plan_approach_segments(
                ik=ik_solver,
                current_qpos_rad=robot.get_joint_positions(),
                target_xyz_m=target_xyz,
                travel_duration_sec=1.5,
                mode="sim",
            )
            run_segments(robot, segs)
            rec.log(f"#{step:02d} {tag} ({dec_ms:.2f}ms)")
        else:
            tool_args = {k: v for k, v in action.items() if k not in ("control", "tag")}
            res = await execute_tool_call(
                SimpleNamespace(name=ctrl, args=tool_args),
                robot=robot,
                mode="sim",
                guardrail_state=None,
            )
            grasp = res.get("grasp") if isinstance(res, dict) else None
            if isinstance(grasp, dict):
                grasped_ok = bool(grasp.get("grasped"))
                print(f"          grasp={grasp}")
                if not grasped_ok and not rescued:
                    rescued = True
                    rec.banner_text = "WATCHDOG TRIGGERED (empty_jaw) -> CALLING CLOUD GEMINI ER 2..."
                    rec.banner_bgr = (20, 125, 225)
                    rec.tier_text = "SEMI-ONLINE RESCUE (Gemini ER 2)"
                    rec.log(f"WATCHDOG: closed_on_air ({grasp.get('aperture_deg', 0):.1f}deg)")
                    rec.log("-> Retracting HOME for clean view")
                    # Retract cleanly so arm doesn't block camera
                    await execute_tool_call(SimpleNamespace(name="open_gripper", args={}), robot=robot, mode="sim")
                    await execute_tool_call(SimpleNamespace(name="move_to_preset", args={"pose_name": "HOME"}), robot=robot, mode="sim")
                    time.sleep(0.25)
                    fresh_rgb = rec.get_latest_rgb()
                    rec.current_action = "Calling Gemini ER 2 API..."
                    rec.log("-> Querying gemini-robotics-er-2...")
                    gem_pt, diag, gem_ms = call_gemini_er2_rescue(fresh_rgb, "red cube")
                    rec.vlm_calls += 1
                    rec.gemini_point_yx = gem_pt
                    rec.banner_text = f"GEMINI ER 2 RESCUE [{gem_pt[0]},{gem_pt[1]}] ({gem_ms/1000:.2f}s) -> RETRYING"
                    rec.log(f"Gemini ER 2 ({gem_ms/1000:.2f}s): {gem_pt}")
                    # Wrap diagnosis cleanly across 2 short lines
                    rec.log(f"Diag: {diag[:36]}")
                    if len(diag) > 36:
                        rec.log(f"      {diag[36:72]}")
                    print(f"[REAL GEMINI RESCUE] ({gem_ms:.0f}ms) point={gem_pt} | diag={diag}")
                    host.call("update_step", {"gemini_rescue_point": gem_pt}, {"rgb": fresh_rgb}, vision)
                    continue
                else:
                    rec.log(f"#{step:02d} close -> grasped={grasped_ok} ({grasp.get('aperture_deg', 0):.1f}deg)")
            else:
                rec.log(f"#{step:02d} {tag} ({dec_ms:.2f}ms)")

    time.sleep(1.8)
    rec.stop_and_close()
    robot.disconnect()

    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-i", str(raw_mp4),
            "-r", "25", "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
            "-pix_fmt", "yuv420p", "-color_range", "tv", "-crf", "20", "-preset", "medium",
            "-an", "-movflags", "+faststart", str(final_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_mp4.unlink(missing_ok=True)
    os.chmod(final_mp4, 0o644)
    print(f"Saved Semi-online Gemini Rescue H.264 video: {final_mp4} ({final_mp4.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    asyncio.run(main())
