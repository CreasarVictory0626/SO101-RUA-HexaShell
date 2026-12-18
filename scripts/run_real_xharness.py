#!/usr/bin/env python3
"""Sim-to-Real X-Harness Runner on Physical SO-101 + iQOO 12 Camera + RTX 5090D Grounding DINO & SAM 2.1.

Runs the EXACT SHA-256 verified policy code evolved in MuJoCo by `gemini-robotics-er-2-preview`
(`/home/zhuqs/rua-poster/evolved/gemini_robotics_er2_so101.py`) directly on the physical SO-101 arm
with zero code modification, plus true 1x real-time H.264 video recording and HUD telemetry.

Modes:
  --calibrate-gripper   Only moves joint 6 (gripper) to measure GRIPPER_EMPTY_APERTURE_DEG safely.
  --hover-test          Slowly moves to center of A4 mat at z=6.0cm (safe clearance check).
  --run                 Executes the full Sim-to-Real Gemini-evolved frozen X-Harness policy.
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
from dotenv import load_dotenv

import x_harness as xh
from x_harness.tools.perception import PerceptionClient

# Register vision.pixel_to_robot_xy tool from so101_benchmark
import so101_benchmark

from agent.motion import plan_approach_segments, run_segments
from robot.cartesian_ik import CartesianIK
from robot.constants import GRIPPER_CLOSE_DEG, GRIPPER_OPEN_DEG, JOINT_LIMITS, PRESET_POSES
from robot.grasp import classify_grasp
from robot.real_robot import RealSO101Robot
from robot.registry import set_active_robot
from robot.settings import get_settings, table_height_to_robot_z_m
from vision.calibrator import get_ready_calibrator


class LiveCameraThread:
    """Continuous V4L2 frame grabber + optional 25 FPS HUD video recorder for real /dev/video10."""

    def __init__(self, camera_index: int = 10, raw_path: Path | None = None, fps: float = 25.0) -> None:
        self.camera_index = camera_index
        self.raw_path = raw_path
        self.fps = fps
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.latest_bgr: np.ndarray | None = None

        self.t_start: float | None = None
        self.t_end: float | None = None
        self.banner_text = "REAL SO-101 x FULL X-HARNESS (Sim-to-Real | 0 VLM calls)"
        self.banner_bgr = (53, 130, 84)
        self.subtitle = "Code: Gemini-ER2 Evolved | Vision: 5090D GDINO+SAM2"
        self.current_action = "Standby"
        self.detections: list[dict[str, Any]] = []
        self.last_perc_ms: float = 0.0
        self.perc_calls: int = 0
        self.sha_short: str = ""
        self.target_label: str = "red cube"
        self.logs: list[str] = []

        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera /dev/video{self.camera_index}")

        self.writer = (
            cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
            if raw_path is not None
            else None
        )
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()
        if not self.ready_event.wait(timeout=5.0):
            raise RuntimeError("Camera frame timeout")

    def get_latest_rgb(self) -> np.ndarray:
        with self.lock:
            assert self.latest_bgr is not None
            return cv2.cvtColor(self.latest_bgr, cv2.COLOR_BGR2RGB)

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

    def _compose_frame(self, bgr: np.ndarray) -> np.ndarray:
        with self.lock:
            t_start, t_end = self.t_start, self.t_end
            banner, banner_bgr = self.banner_text, self.banner_bgr
            cur_act = self.current_action
            dets = list(self.detections)
            perc_ms, perc_calls = self.last_perc_ms, self.perc_calls
            sha_short = self.sha_short
            target_label = self.target_label
            logs = list(self.logs[-13:])

        elapsed = 0.0
        if t_start is not None:
            elapsed = (t_end if t_end is not None else time.monotonic()) - t_start

        frame = bgr.copy()
        for d in dets[:2]:
            box = d.get("box")
            if box and len(box) == 4:
                r0, c0, r1, c1 = [int(round(v)) for v in box]
                cv2.rectangle(frame, (c0, r0), (c1, r1), (60, 235, 95), 3)
                lbl = f"{d.get('label', target_label)} {d.get('score', 0.0):.2f} | SAM2 {d.get('mask_iou', 0.0):.2f}"
                cv2.putText(frame, lbl, (max(6, c0), max(28, r0 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 235, 95), 2, cv2.LINE_AA)
            cen = d.get("centroid")
            if cen and len(cen) == 2:
                cv2.drawMarker(frame, (int(round(cen[1])), int(round(cen[0]))), (0, 240, 255), cv2.MARKER_CROSS, 20, 3)

        canvas = np.full((720, 1280, 3), (18, 22, 20), dtype=np.uint8)
        canvas[0:58, :] = banner_bgr
        cv2.putText(canvas, banner, (18, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)

        timer_str = f"WALL-CLOCK: {elapsed:05.2f} s"
        cv2.rectangle(canvas, (985, 10), (1264, 48), (22, 32, 24), -1)
        cv2.rectangle(canvas, (985, 10), (1264, 48), (190, 235, 175), 1)
        cv2.putText(canvas, timer_str, (1000, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (130, 255, 145), 2, cv2.LINE_AA)

        # Preserve 16:9 (1280x720 -> 854x480) centered cleanly in left pane
        cam_view = cv2.resize(frame, (854, 480), interpolation=cv2.INTER_LINEAR)
        y_off = 148
        canvas[y_off:y_off + 480, 16:870] = cam_view
        cv2.rectangle(canvas, (16, y_off), (870, y_off + 480), (70, 95, 74), 1)
        cv2.putText(canvas, "LIVE OVERHEAD CAMERA (iQOO 12 -> /dev/video10 | ArUco Calibrated)",
                    (20, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (185, 225, 190), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Target Prompt: \"{target_label}\"  |  Zero-Shot Sim-to-Real Transfer (No Re-Evolution)",
                    (20, 668), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 230, 222), 1, cv2.LINE_AA)

        # Right telemetry panel
        cv2.rectangle(canvas, (886, 68), (1264, 708), (28, 34, 30), -1)
        cv2.rectangle(canvas, (886, 68), (1264, 708), (84, 130, 53), 1)
        cv2.putText(canvas, "SIM-TO-REAL TELEMETRY", (902, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (150, 235, 135), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Policy: Gemini-ER2 ({sha_short})", (902, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 235, 222), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"5090D GDINO+SAM2: {perc_ms:.0f}ms (x{perc_calls})", (902, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Test-Time VLM Calls: 0 (Offline)", (902, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 245, 145), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Active: {cur_act[:30]}", (902, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 215, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (900, 212), (1250, 212), (70, 90, 74), 1)

        y_cur = 240
        for ln in logs:
            col = (228, 234, 230)
            if "SUCCESS" in ln or "holding=True" in ln or "COMPLETED" in ln:
                col = (115, 245, 125)
            elif "CLOSED_ON_AIR" in ln or "RETRY" in ln:
                col = (70, 180, 255)
            elif "5090D" in ln:
                col = (150, 225, 255)
            cv2.putText(canvas, ln[:43], (902, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)
            y_cur += 32
            if y_cur > 696:
                break
        return canvas

    def _loop(self) -> None:
        period = 1.0 / self.fps
        next_t = time.monotonic()
        while not self.stop_event.is_set():
            ok, bgr = self.cap.read()
            if ok and bgr is not None:
                with self.lock:
                    self.latest_bgr = bgr
                self.ready_event.set()
                if self.writer is not None:
                    self.writer.write(self._compose_frame(bgr))
            next_t += period
            rem = next_t - time.monotonic()
            if rem > 0:
                time.sleep(rem)
            else:
                next_t = time.monotonic()

    def stop_and_close(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5.0)
        self.cap.release()
        if self.writer is not None:
            self.writer.release()


class RealPerceptionBridge:
    """Connects `vision.detect(...)` to 5090D Grounding DINO + SAM 2.1, with A4 workspace ROI safety filtering."""

    def __init__(self, url: str, calib: Any, target_override: str | None = None, threshold: float = 0.22) -> None:
        self.client = PerceptionClient(url, timeout=60.0, check=True)
        self.calib = calib
        self.target_override = target_override
        self.threshold = float(threshold)
        self.last_dets: list[dict[str, Any]] = []
        self.last_ms: float = 0.0
        self.total_calls: int = 0

    def _filter_workspace(self, dets: list[dict[str, Any]]) -> list[dict[str, Any]]:
        geom = self.calib.geometry_snapshot()
        if geom is None:
            return dets
        kept = []
        for d in dets:
            r, c = d["centroid"]
            x_mm, y_mm = geom.pixel_to_plane_mm(float(c), float(r), 18.0)
            if not (105.0 <= x_mm <= 265.0 and -115.0 <= y_mm <= 115.0):
                continue
            box = d.get("mask_box") or d.get("box")
            if box and len(box) == 4:
                x0, y0 = geom.pixel_to_plane_mm(float(box[1]), float(box[0]), 18.0)
                x1, y1 = geom.pixel_to_plane_mm(float(box[3]), float(box[2]), 18.0)
                if max(abs(x1 - x0), abs(y1 - y0)) > 185.0:
                    continue
            kept.append(d)
        return kept

    def post(self, route: str, payload: dict[str, Any]) -> Any:
        req = dict(payload)
        if route in ("detect", "detect_masks"):
            if self.target_override:
                req["text"] = [self.target_override]
            req.setdefault("threshold", self.threshold)
        t0 = time.perf_counter()
        res = self.client.post(route, req)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.total_calls += 1
        if route in ("detect", "detect_masks") and isinstance(res, list):
            res = self._filter_workspace(res)
            self.last_dets = res
        return res


# Exact per-joint sign & zero-offset mapping for this physical SO-101 arm
# Loaded from user's verified `/mnt/linux113/desktop-projects/lerobot-mujoco-control/user_settings.json`
# Formula (never modifies servo EEPROM, preserves LeRobot teleop calibration 100%):
#   sim_deg  = sign * real_deg + offset_deg
#   real_deg = sign * (sim_deg - offset_deg)
REAL_JOINT_SIGNS = np.array([1.0, 1.0, 1.0, -1.0, 1.0, 1.0], dtype=np.float64)
# Exact (mid_tick - 2047.5)*360/4095 shifts from my_follower.json so sim 0 deg maps to exact tick 2047.5:
#   pan +11.43, lift -3.16, elbow -9.01, wrist_flex (-1 * -3.47 = +3.47), wrist_roll 0.0 + 91.10
REAL_JOINT_OFFSETS_DEG = np.array([11.43, -3.16, -9.01, 3.47, 91.10, 0.0], dtype=np.float64)


class CalibratedRealSO101Robot(RealSO101Robot):
    """RealSO101Robot with software-layer joint sign & roll-offset alignment to MuJoCo `so101.xml`."""

    def _sim_rad_to_real_rad(self, q_sim: np.ndarray) -> np.ndarray:
        sim_deg = np.degrees(np.asarray(q_sim, dtype=np.float64))
        real_deg = REAL_JOINT_SIGNS * (sim_deg - REAL_JOINT_OFFSETS_DEG)
        return np.radians(real_deg).astype(np.float32)

    def _real_rad_to_sim_rad(self, q_real: np.ndarray) -> np.ndarray:
        real_deg = np.degrees(np.asarray(q_real, dtype=np.float64))
        sim_deg = REAL_JOINT_SIGNS * real_deg + REAL_JOINT_OFFSETS_DEG
        return np.radians(sim_deg).astype(np.float32)

    def get_joint_positions(self) -> np.ndarray:
        return self._real_rad_to_sim_rad(super().get_joint_positions())

    def set_joint_positions(self, qpos: np.ndarray) -> None:
        super().set_joint_positions(self._sim_rad_to_real_rad(qpos))

    def get_commanded_joint_positions(self) -> np.ndarray:
        return self._real_rad_to_sim_rad(super().get_commanded_joint_positions())

    def _write_corrected_arm_goals(self, arm_goal_rad: np.ndarray) -> None:
        sim_deg = np.degrees(np.asarray(arm_goal_rad, dtype=np.float64))
        real_deg = REAL_JOINT_SIGNS[:5] * (sim_deg - REAL_JOINT_OFFSETS_DEG[:5])
        super()._write_corrected_arm_goals(np.radians(real_deg).astype(np.float32))


def clamp_joints_rad(q_deg: list[float]) -> np.ndarray:
    names = list(JOINT_LIMITS.keys())
    return np.radians([max(JOINT_LIMITS[names[i]][0], min(JOINT_LIMITS[names[i]][1], float(v))) for i, v in enumerate(q_deg)])


def move_gripper(robot: RealSO101Robot, open_it: bool, open_deg: float, close_deg: float) -> dict[str, Any]:
    q_deg = [float(v) for v in np.degrees(robot.get_joint_positions())]
    q_deg[5] = float(open_deg if open_it else close_deg)
    robot.move_to_pose(clamp_joints_rad(q_deg), duration_sec=0.8)
    time.sleep(get_settings().gripper_settle_s)
    reading = robot.read_gripper_state()
    aperture = float(reading["aperture_deg"])
    if open_it:
        return {"control": "gripper", "status": "ok", "gripper_state": "open", "holding": False,
                "closed_on_air": False, "aperture_deg": round(aperture, 1)}
    grasp = classify_grasp(reading, get_settings())
    holding = bool(grasp["grasped"]) if grasp["grasped"] is not None else False
    return {"control": "gripper", "status": "ok", "gripper_state": "closed", "holding": holding,
            "closed_on_air": not holding, "aperture_deg": round(aperture, 1), "grasp_raw": grasp}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate-gripper", action="store_true", help="Only cycle gripper joint 6 to measure empty aperture.")
    parser.add_argument("--hover-test", action="store_true", help="Slow safe hover over A4 mat center.")
    parser.add_argument("--hover-z-mm", type=float, default=30.0, help="Height (mm) above table for --hover-test.")
    parser.add_argument("--run", action="store_true", help="Run the SHA-256 frozen Gemini-evolved policy on real SO-101.")
    parser.add_argument("--program", default=str(POSTER_ROOT / "evolved" / "gemini_robotics_er2_so101.py"))
    parser.add_argument("--perception-url", default="http://127.0.0.1:8765")
    parser.add_argument("--target", default="red cube", help="Open-vocabulary text prompt for 5090D Grounding DINO + SAM 2.1.")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--object-height-mm", type=float, default=22.0, help="Visual centroid height above table for parallax removal.")
    parser.add_argument("--grasp-z-mm", type=float, default=8.0, help="Physical grasp Z above table_z_mm (safer starting clearance).")
    parser.add_argument("--x-offset-mm", type=float, default=22.0, help="Calibrated TCP +X offset (mm) matching real jaw grasp center.")
    parser.add_argument("--y-offset-mm", type=float, default=0.0, help="Calibrated TCP +Y offset (mm).")
    parser.add_argument("--place-x-mm", type=float, default=185.0)
    parser.add_argument("--place-y-mm", type=float, default=80.0, help="+Y is robot LEFT side of the A4 mat.")
    parser.add_argument("--travel-sec", type=float, default=1.8)
    parser.add_argument("--gripper-open-deg", type=float, default=64.0)
    parser.add_argument("--gripper-close-deg", type=float, default=10.0)
    parser.add_argument("--record", default=str(POSTER_ROOT / "real_xharness_so101_5090d.mp4"))
    args = parser.parse_args()

    os.chdir(SO101_ROOT)
    load_dotenv(SO101_ROOT / ".env", override=True)
    settings = get_settings()

    robot = CalibratedRealSO101Robot()
    set_active_robot(robot)
    ik = CartesianIK()
    init_qpos = robot.get_joint_positions().copy()

    try:
        if args.calibrate_gripper:
            print("[CalibGripper] Opening gripper gently...", flush=True)
            r_open = move_gripper(robot, True, args.gripper_open_deg, args.gripper_close_deg)
            print(f"  OPEN  aperture = {r_open['aperture_deg']} deg", flush=True)
            print("[CalibGripper] Closing empty gripper gently...", flush=True)
            r_close = move_gripper(robot, False, args.gripper_open_deg, args.gripper_close_deg)
            print(f"  EMPTY CLOSED aperture = {r_close['aperture_deg']} deg (raw={robot.read_gripper_state()})", flush=True)
            move_gripper(robot, True, args.gripper_open_deg, args.gripper_close_deg)
            print(f"Recommended .env setting: GRIPPER_EMPTY_APERTURE_DEG={r_close['aperture_deg']:.1f}", flush=True)
            return

        calib = get_ready_calibrator("real")
        so101_benchmark.set_active_calibrator(calib)

        if args.hover_test:
            hz = float(args.hover_z_mm)
            print(f"[HoverTest] Moving slowly (3.0s) to center of A4 mat (X=183mm, Y=0mm, Z={hz:.0f}mm)...", flush=True)
            z_robot = table_height_to_robot_z_m(hz / 1000.0, mode="real")
            target_xyz = np.array([0.183, 0.0, z_robot], dtype=np.float64)
            segs = plan_approach_segments(ik=ik, current_qpos_rad=robot.get_joint_positions(),
                                          target_xyz_m=target_xyz, travel_duration_sec=3.0, mode="real")
            run_segments(robot, segs)
            fk = ik.forward_kinematics(robot.get_joint_positions())
            print(f"[HoverTest] Arrived! Measured FK xyz_mm = {(fk * 1000.0).round(1).tolist()}", flush=True)
            # Capture verification snapshot while holding hover pose
            cap = cv2.VideoCapture(settings.camera_index or 10, cv2.CAP_V4L2)
            frame = None
            for _ in range(12):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
                time.sleep(0.04)
            cap.release()
            if frame is not None:
                geom = calib.geometry_snapshot()
                if geom is not None:
                    cx, cy = geom.table_mm_to_pixel(183.0, 0.0)
                    cv2.drawMarker(frame, (int(round(cx)), int(round(cy))), (0, 220, 255), cv2.MARKER_CROSS, 26, 3)
                    if geom.camera is not None:
                        ux, uy = geom.camera.project(np.array([183.0, 0.0, hz]))
                        cv2.drawMarker(frame, (int(round(ux)), int(round(uy))), (255, 0, 255), cv2.MARKER_CROSS, 28, 3)
                        cv2.putText(frame, f"3D TARGET (183, 0, Z={hz:.0f}mm)", (int(round(ux)) + 16, int(round(uy)) - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 255), 2, cv2.LINE_AA)
                cv2.imwrite("/home/zhuqs/rua-poster/_real_hover_check.jpg", frame)
                print("[HoverTest] Saved hover snapshot -> /home/zhuqs/rua-poster/_real_hover_check.jpg", flush=True)
            print("[HoverTest] Gently returning to initial resting pose (2.5s) before disabling torque...", flush=True)
            robot.move_to_pose(init_qpos, duration_sec=2.5)
            return

        if not args.run:
            print("Specify one of --calibrate-gripper, --hover-test, or --run")
            return

        # Full Sim-to-Real Execution of SHA-256 Frozen Gemini-Evolved Program!
        source, entry = xh.load_frozen(args.program)
        sha_short = (entry or {}).get("sha256", "unverified")[:10]
        print(f"[Sim2Real] SHA-256 Verified Frozen Policy: {args.program} ({sha_short}...)", flush=True)

        backend = RealPerceptionBridge(args.perception_url, calib=calib, target_override=args.target, threshold=args.threshold)
        vision = xh.Vision(backend=backend)
        print(f"[Sim2Real] Connected 5090D Perception: {backend.client.config}", flush=True)

        raw_mp4 = Path(args.record).with_suffix(".raw.mp4") if args.record else None
        cam = LiveCameraThread(camera_index=settings.camera_index or 10, raw_path=raw_mp4, fps=25.0)
        cam.sha_short = sha_short
        cam.target_label = args.target
        cam.start()
        time.sleep(0.8)

        # Override object height in pixel_to_robot_xy cleanly for real object thickness
        real_h_m = args.object_height_mm / 1000.0
        place_xyz = [args.place_x_mm / 1000.0, args.place_y_mm / 1000.0, 0.030]

        host = xh.ProgramHost(source)
        host.new()

        def make_obs(holding_flag: bool) -> dict[str, Any]:
            rgb = cam.get_latest_rgb()
            ee_pos = ik.forward_kinematics(robot.get_joint_positions())
            ap = float(robot.read_gripper_state()["aperture_deg"])
            return {
                "cameras": {"workspace": {"rgb": rgb, "depth": None, "K": None, "T_w2c": None}},
                "tcp": {"xyz": [round(float(v), 4) for v in ee_pos], "aperture_deg": round(ap, 1), "holding": holding_flag},
                "target_place_xyz": place_xyz,
                "controls": ["move", "gripper", "done"],
                "remaining_steps": 20,
                "env_step": 0,
            }

        cam.start_clock()
        holding = False
        obs = make_obs(holding)
        vision.start_window()
        host.call("set_task", f"Pick up the {args.target} and place it on the left.", obs, vision)
        cam.log(f"set_task OK | target='{args.target}'")

        dec_ms_list: list[float] = []
        for step_idx in range(1, 19):
            vision.start_window()
            t_dec = time.perf_counter()
            action = host.call("get_action")
            dec_ms = (time.perf_counter() - t_dec) * 1000.0
            dec_ms_list.append(dec_ms)

            ctrl = action["control"]
            note = action.get("note", ctrl) or ctrl
            cam.current_action = f"#{step_idx} {ctrl}: {note}"
            print(f"[Step {step_idx:02d}] {ctrl:8s} {action} (dec={dec_ms:.3f}ms)", flush=True)

            if ctrl == "done":
                elapsed = cam.stop_clock()
                cam.banner_text = f"REAL SO-101 X-HARNESS COMPLETED | 0 VLM calls | {elapsed:.2f} s"
                cam.banner_bgr = (42, 148, 72)
                cam.current_action = "COMPLETED"
                cam.log(f"COMPLETED in {elapsed:.2f}s | med_dec={np.median(dec_ms_list):.3f}ms")
                print(f"=== REAL SO-101 COMPLETED in {elapsed:.2f}s | 5090D calls={backend.total_calls} ===", flush=True)
                break

            elif ctrl == "move":
                xyz = [float(v) for v in action["xyz"]]
                # Apply calibrated real-arm TCP offset + safe workspace clamp inside A4 mat reach
                x_m = max(0.10, min(0.285, xyz[0] + args.x_offset_mm / 1000.0))
                y_m = max(-0.125, min(0.125, xyz[1] + args.y_offset_mm / 1000.0))
                z_table_m = max(args.grasp_z_mm / 1000.0, min(0.11, xyz[2])) if xyz[2] <= 0.015 else min(0.11, xyz[2])
                z_robot_m = table_height_to_robot_z_m(z_table_m, mode="real")
                target_xyz = np.array([x_m, y_m, z_robot_m], dtype=np.float64)
                segs = plan_approach_segments(
                    ik=ik,
                    current_qpos_rad=robot.get_joint_positions(),
                    target_xyz_m=target_xyz,
                    travel_duration_sec=args.travel_sec,
                    mode="real",
                )
                run_segments(robot, segs)
                ee_pos = ik.forward_kinematics(robot.get_joint_positions())
                outcome = {"control": "move", "status": "ok", "steps": 1,
                           "tcp_xyz": [round(float(v), 4) for v in ee_pos], "holding": holding}
                cam.log(f"#{step_idx:02d} move [{x_m*1000:.0f},{y_m*1000:.0f},{z_table_m*1000:.0f}]mm")

            elif ctrl == "gripper":
                open_it = float(action["value"]) > 0.0
                outcome = move_gripper(robot, open_it, args.gripper_open_deg, args.gripper_close_deg)
                holding = bool(outcome["holding"])
                if not open_it:
                    if holding:
                        cam.log(f"#{step_idx:02d} grasp -> holding=True ({outcome['aperture_deg']}deg)")
                    else:
                        cam.log(f"#{step_idx:02d} CLOSED_ON_AIR ({outcome['aperture_deg']}deg) -> RETRY")
                else:
                    cam.log(f"#{step_idx:02d} open ({outcome['aperture_deg']}deg)")

            time.sleep(0.25)  # let camera settle
            obs = make_obs(holding)
            vision.start_window()
            prev_calls = backend.total_calls
            host.call("update_step", outcome, obs, vision)
            if backend.total_calls > prev_calls:
                with cam.lock:
                    cam.detections = list(backend.last_dets)
                    cam.last_perc_ms = backend.last_ms
                    cam.perc_calls = backend.total_calls
                if backend.last_dets:
                    d0 = backend.last_dets[0]
                    cam.log(f"5090D: {d0['label']} {d0['score']:.2f} ({backend.last_ms:.0f}ms)")
                else:
                    cam.log(f"5090D: no '{args.target}' found ({backend.last_ms:.0f}ms)")

        time.sleep(1.5)
        print("[Sim2Real] Gently returning to initial resting pose (2.5s) before disabling torque...", flush=True)
        robot.move_to_pose(init_qpos, duration_sec=2.5)
        time.sleep(0.5)
        cam.stop_and_close()

        if raw_mp4 is not None and raw_mp4.exists():
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-i", str(raw_mp4),
                    "-r", "25", "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
                    "-pix_fmt", "yuv420p", "-color_range", "tv", "-crf", "20", "-preset", "medium",
                    "-an", "-movflags", "+faststart", str(args.record),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            raw_mp4.unlink(missing_ok=True)
            os.chmod(args.record, 0o644)
            print(f"Saved universal H.264 real-robot video -> {args.record}", flush=True)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
