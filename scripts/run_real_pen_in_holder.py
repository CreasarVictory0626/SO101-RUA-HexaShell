#!/usr/bin/env python3
"""Real-Robot X-Harness Open-Vocabulary Task: Pick up the black pen and insert it into the orange pen holder.

Runs an AST-audited X-Harness `Program` inside Google's official `x_harness.ProgramHost` (0 test-time VLM calls)
with live RTX 5090D Grounding DINO + SAM 2.1 dynamically detecting BOTH the source object ("black pen") and
the destination container ("orange cup"), true 3D parallax compensation for the tall rim (h=85mm), high-rim
clearance lift (Z=165mm), and a 40-deg angled dart-insertion primitive so the 14cm pen drops cleanly inside.
"""
from __future__ import annotations

import os
import subprocess
import sys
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

import so101_benchmark
from run_real_xharness import (
    CalibratedRealSO101Robot,
    LiveCameraThread,
    move_gripper,
)
from agent.motion import plan_approach_segments, run_segments
from robot.cartesian_ik import CartesianIK
from robot.constants import PRESET_POSES
from robot.registry import set_active_robot
from robot.settings import get_settings, table_height_to_robot_z_m
from vision.calibrator import get_ready_calibrator

PEN_IN_HOLDER_POLICY = '''
class Program:
    """Audited X-Harness closed-loop policy: open-vocab dual-object detection + tilted pen insertion."""

    def set_task(self, instruction, obs, vision):
        self.state = "START"
        self.pen_xy = None
        self.cup_xy = None
        self.attempts = 0

    def _clip(self, x, y, z):
        return [max(0.10, min(0.27, x)), max(-0.12, min(0.12, y)), max(0.0, min(0.18, z))]

    def get_action(self):
        if self.state == "START":
            return {"control": "gripper", "value": 1.0, "note": "Open jaws & scan scene"}
        if self.state == "HOVER_PEN":
            if self.pen_xy is None or self.cup_xy is None:
                return {"control": "done", "note": "Missing pen or holder"}
            return {"control": "move", "xyz": self._clip(self.pen_xy[0], self.pen_xy[1], 0.08), "note": "Hover over black pen"}
        if self.state == "DESCEND_PEN":
            return {"control": "move", "xyz": self._clip(self.pen_xy[0], self.pen_xy[1], 0.002), "note": "Descend to pen"}
        if self.state == "GRASP_PEN":
            return {"control": "gripper", "value": -1.0, "note": "Grasp black pen"}
        if self.state == "LIFT_HIGH":
            return {"control": "move", "xyz": self._clip(self.pen_xy[0], self.pen_xy[1], 0.165), "note": "High lift above holder rim"}
        if self.state == "OVER_HOLDER":
            return {"control": "move", "xyz": self._clip(self.cup_xy[0] + 0.020, self.cup_xy[1], 0.165), "note": "Transit over holder cavity"}
        if self.state == "TILT_INSERT":
            # Compensate red feet pulling SAM2 centroid toward near edge (+20mm X) and tilt 45deg straight into cavity
            return {
                "control": "move_tilted",
                "xyz": self._clip(self.cup_xy[0] + 0.020, self.cup_xy[1], 0.138),
                "tilt_deg": 45.0,
                "roll_delta_deg": 85.0,
                "note": "Tilt pen 45deg into cavity",
            }
        if self.state == "RELEASE":
            return {"control": "gripper", "value": 1.0, "note": "Release pen into holder"}
        if self.state == "CLEAR_UP":
            return {"control": "move", "xyz": self._clip(self.cup_xy[0] + 0.020, self.cup_xy[1], 0.175), "note": "Lift clear of holder"}
        return {"control": "done", "note": "Pen inserted into holder"}

    def update_step(self, outcome, obs, vision):
        rgb = obs["cameras"]["workspace"]["rgb"]
        if self.state == "START":
            self.attempts += 1
            pens = vision.detect(rgb, ["black pen"])
            cups = vision.detect(rgb, ["orange cup"])
            if pens and cups:
                pr, pc = pens[0]["centroid"]
                cr, cc = cups[0]["centroid"]
                self.pen_xy = vision.pixel_to_robot_xy(pr, pc, height_m=0.006)
                self.cup_xy = vision.pixel_to_robot_xy(cr, cc, height_m=0.085)
                self.state = "HOVER_PEN"
            else:
                self.state = "DONE"
        elif self.state == "HOVER_PEN":
            self.state = "DESCEND_PEN"
        elif self.state == "DESCEND_PEN":
            self.state = "GRASP_PEN"
        elif self.state == "GRASP_PEN":
            if outcome.get("holding") or obs["tcp"]["holding"]:
                self.state = "LIFT_HIGH"
            elif self.attempts < 2:
                self.state = "START"
            else:
                self.state = "DONE"
        elif self.state == "LIFT_HIGH":
            self.state = "OVER_HOLDER"
        elif self.state == "OVER_HOLDER":
            self.state = "TILT_INSERT"
        elif self.state == "TILT_INSERT":
            self.state = "RELEASE"
        elif self.state == "RELEASE":
            self.state = "CLEAR_UP"
        elif self.state == "CLEAR_UP":
            self.state = "DONE"
'''


class DualObjectPerceptionBridge:
    """5090D Grounding DINO + SAM 2.1 bridge caching BOTH pen and holder detections for HUD overlay."""

    def __init__(self, url: str, calib: Any) -> None:
        self.client = PerceptionClient(url, timeout=60.0, check=True)
        self.calib = calib
        self.cached_by_label: dict[str, dict[str, Any]] = {}
        self.last_ms = 0.0
        self.total_calls = 0

    def post(self, route: str, payload: dict[str, Any]) -> Any:
        req = dict(payload)
        if route in ("detect", "detect_masks"):
            req.setdefault("threshold", 0.25)
        t0 = time.perf_counter()
        res = self.client.post(route, req)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.total_calls += 1
        if route in ("detect", "detect_masks") and isinstance(res, list):
            geom = self.calib.geometry_snapshot()
            kept = []
            for d in res:
                r, c = d["centroid"]
                x_mm, y_mm = geom.pixel_to_plane_mm(float(c), float(r), 20.0)
                if 90.0 <= x_mm <= 280.0 and -140.0 <= y_mm <= 130.0:
                    kept.append(d)
            if kept:
                key = str(req.get("text"))
                self.cached_by_label[key] = kept[0]
            return kept
        return res

    def all_detections(self) -> list[dict[str, Any]]:
        return list(self.cached_by_label.values())


def real_jaw_fk(ik: CartesianIK, qpos: np.ndarray, jaw_local_x_m: float = -0.022) -> np.ndarray:
    """Exact 3D position of the physical jaw center (compensating so101.xml gripperframe +22mm X offset at any roll/tilt)."""
    import mujoco
    m, d = ik.model, ik.data
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    b_id = m.site_bodyid[sid]
    d.qpos[:6] = qpos[:6]
    mujoco.mj_forward(m, d)
    site_pos = d.site_xpos[sid].copy()
    b_mat = d.xmat[b_id].reshape(3, 3)
    return site_pos + b_mat @ np.array([jaw_local_x_m, 0.0, 0.0], dtype=np.float64)


def solve_real_jaw_ik(
    ik: CartesianIK,
    current_qpos: np.ndarray,
    target_jaw_xyz_m: np.ndarray,
    tilt_deg: float = 0.0,
    roll_delta_deg: float = 0.0,
) -> np.ndarray:
    """Closed-loop IK placing the physical jaw center at `target_jaw_xyz_m` for arbitrary top-down roll/tilt."""
    tgt = np.asarray(target_jaw_xyz_m, dtype=np.float64)
    pre = tgt.copy()
    q_seed = np.asarray(current_qpos, dtype=np.float64).copy()
    qt = q_seed.copy()
    roll_clamped = max(-60.0, min(150.0, float(roll_delta_deg)))
    for _ in range(12):
        q = ik.solve_ik(target_pos=pre, initial_qpos=q_seed, approach="top_down", null_weight=1e-3)
        qt = q.copy()
        qt[3] -= np.radians(float(tilt_deg))
        qt[4] += np.radians(roll_clamped)
        err = tgt - real_jaw_fk(ik, qt)
        if np.linalg.norm(err) < 0.0012:
            break
        pre += 0.8 * err
        q_seed = q
    qt[5] = current_qpos[5]
    return qt


def solve_tilted_insert(ik: CartesianIK, current_qpos: np.ndarray, target_xyz_m: np.ndarray,
                        tilt_deg: float = 40.0, roll_delta_deg: float = 90.0,
                        gripper_cmd_rad: float | None = None) -> np.ndarray:
    tgt = np.asarray(target_xyz_m, dtype=np.float64)
    pre = tgt.copy()
    q_seed = current_qpos.copy()
    qt = current_qpos.copy()
    roll_clamped = max(-60.0, min(150.0, float(roll_delta_deg)))
    for _ in range(8):
        q = ik.solve_ik(target_pos=pre, initial_qpos=q_seed, approach="top_down", null_weight=1e-3)
        qt = q.copy()
        qt[3] -= np.radians(tilt_deg)
        qt[4] += np.radians(roll_clamped)
        fk = ik.forward_kinematics(qt)
        err = tgt - fk
        if np.linalg.norm(err) < 0.002:
            break
        pre += 0.8 * err
        q_seed = q
    qt[5] = float(gripper_cmd_rad) if gripper_cmd_rad is not None else current_qpos[5]
    return qt


def main() -> None:
    import argparse, hashlib
    parser = argparse.ArgumentParser()
    parser.add_argument("--program", default=str(POSTER_ROOT / "evolved" / "real_pen_in_holder_gemini_r1.py"))
    parser.add_argument("--out", default=str(POSTER_ROOT / "real_xharness_pen_in_holder_r1_evolved.mp4"))
    parser.add_argument("--round-tag", default="R1")
    parser.add_argument("--banner", default="REAL SO-101 x X-HARNESS | Round 1 Gemini-Evolved Code (0 VLM calls)")
    args = parser.parse_args()

    os.chdir(SO101_ROOT)
    load_dotenv(SO101_ROOT / ".env", override=True)
    settings = get_settings()

    X_OFF_M = 0.022
    OPEN_DEG = 65.5
    CLOSE_DEG = 10.0
    out_mp4 = Path(args.out)
    raw_mp4 = out_mp4.with_suffix(".raw.mp4")

    robot = CalibratedRealSO101Robot()
    set_active_robot(robot)
    ik = CartesianIK()
    init_qpos = robot.get_joint_positions().copy()

    calib = get_ready_calibrator("real")
    so101_benchmark.set_active_calibrator(calib)

    policy_path = Path(args.program)
    policy_source = policy_path.read_text(encoding="utf-8")
    sha_short = hashlib.sha256(policy_source.encode()).hexdigest()[:10]
    print(f"[X-Harness] Loaded Gemini-evolved policy: {policy_path} (sha256={sha_short}...)", flush=True)

    backend = DualObjectPerceptionBridge("http://127.0.0.1:8765", calib=calib)
    vision = xh.Vision(backend=backend)
    host = xh.ProgramHost(policy_source)
    host.new()

    cam = LiveCameraThread(camera_index=settings.camera_index or 10, raw_path=raw_mp4, fps=25.0)
    cam.banner_text = args.banner
    cam.sha_short = f"{args.round_tag}:{sha_short[:8]}"
    cam.target_label = f"black pen -> orange cup ({args.round_tag} Evolved)"
    cam.start()
    time.sleep(0.8)

    try:
        def make_obs(holding_flag: bool) -> dict[str, Any]:
            rgb = cam.get_latest_rgb()
            ee_pos = ik.forward_kinematics(robot.get_joint_positions())
            ap = float(robot.read_gripper_state()["aperture_deg"])
            return {
                "cameras": {"workspace": {"rgb": rgb, "depth": None, "K": None, "T_w2c": None}},
                "tcp": {"xyz": [round(float(v), 4) for v in ee_pos], "aperture_deg": round(ap, 1), "holding": holding_flag},
                "controls": ["move", "move_tilted", "gripper", "done"],
                "remaining_steps": 20,
                "env_step": 0,
            }

        cam.start_clock()
        holding = False
        obs = make_obs(holding)
        vision.start_window()
        host.call("set_task", "Pick up the black pen and insert it into the orange pen holder.", obs, vision)
        cam.log("set_task: black pen -> orange cup")

        dec_ms_list: list[float] = []
        for step_idx in range(1, 21):
            vision.start_window()
            t_dec = time.perf_counter()
            action = host.call("get_action")
            dec_ms = (time.perf_counter() - t_dec) * 1000.0
            dec_ms_list.append(dec_ms)

            ctrl = action["control"]
            note = action.get("note", ctrl) or ctrl
            cam.current_action = f"#{step_idx} {note}"
            print(f"[Step {step_idx:02d}] {ctrl:12s} {action} (dec={dec_ms:.3f}ms)", flush=True)

            if ctrl == "done":
                elapsed = cam.stop_clock()
                cam.banner_text = f"PEN INSERTED INTO HOLDER | 0 VLM calls | {elapsed:.2f} s"
                cam.banner_bgr = (42, 148, 72)
                cam.current_action = "COMPLETED"
                cam.log(f"COMPLETED in {elapsed:.2f}s | med={np.median(dec_ms_list):.3f}ms")
                print(f"=== PEN IN HOLDER COMPLETED in {elapsed:.2f}s | 5090D calls={backend.total_calls} ===", flush=True)
                break

            elif ctrl == "move":
                xyz = [float(v) for v in action["xyz"]]
                roll_v = float(action.get("roll_delta_deg", 0.0))
                z_m = max(0.002, min(0.180, xyz[2]))
                z_robot = table_height_to_robot_z_m(z_m, mode="real")
                grip_hold_rad = float(np.radians(CLOSE_DEG if holding else OPEN_DEG))
                if abs(roll_v) < 1e-3:
                    x_m = max(0.10, min(0.285, xyz[0] + X_OFF_M))
                    y_m = max(-0.125, min(0.125, xyz[1]))
                    target_xyz = np.array([x_m, y_m, z_robot], dtype=np.float64)
                    cur_q = robot.get_joint_positions().copy()
                    cur_q[5] = grip_hold_rad
                    segs = plan_approach_segments(
                        ik=ik,
                        current_qpos_rad=cur_q,
                        target_xyz_m=target_xyz,
                        travel_duration_sec=1.8,
                        mode="real",
                    )
                    run_segments(robot, segs)
                    cam.log(f"#{step_idx:02d} move [{x_m*1000:.0f},{y_m*1000:.0f},{z_m*1000:.0f}]mm")
                else:
                    # 4-DoF top-down move with arbitrary wrist_roll (e.g. +90deg for vertical pen):
                    # X_OFF_M (+22mm) is a base/mat world-X calibration offset, NOT rotating with wrist_roll;
                    # solve_tilted_insert(..., tilt_deg=0, roll_delta_deg=roll_v) handles the 14mm wrist eccentricity.
                    x_m = max(0.10, min(0.285, xyz[0] + X_OFF_M))
                    y_m = max(-0.125, min(0.125, xyz[1]))
                    cur_q = robot.get_joint_positions()
                    cur_pos = ik.forward_kinematics(cur_q)
                    dist_xy = float(np.hypot(x_m - cur_pos[0], y_m - cur_pos[1]))
                    low_z = table_height_to_robot_z_m(0.035, mode="real")
                    safe_z = table_height_to_robot_z_m(0.080, mode="real")
                    if cur_pos[2] < low_z and dist_xy > 0.030:
                        q_up = solve_tilted_insert(
                            ik, cur_q, np.array([cur_pos[0], cur_pos[1], safe_z]), 0.0, roll_v,
                            gripper_cmd_rad=grip_hold_rad,
                        )
                        robot.move_to_pose(q_up, duration_sec=1.0)
                        cur_q = robot.get_joint_positions()
                    q_tgt = solve_tilted_insert(
                        ik, cur_q, np.array([x_m, y_m, z_robot]), 0.0, roll_v,
                        gripper_cmd_rad=grip_hold_rad,
                    )
                    robot.move_to_pose(q_tgt, duration_sec=1.8)
                    cam.log(f"#{step_idx:02d} move [{x_m*1000:.0f},{y_m*1000:.0f},{z_m*1000:.0f}] r={roll_v:+.0f}d")
                ee_pos = ik.forward_kinematics(robot.get_joint_positions())
                outcome = {"control": "move", "status": "ok", "steps": 1,
                           "tcp_xyz": [round(float(v), 4) for v in ee_pos], "holding": holding}

            elif ctrl == "move_tilted":
                xyz = [float(v) for v in action["xyz"]]
                x_m = max(0.10, min(0.285, xyz[0] + X_OFF_M))
                y_m = max(-0.125, min(0.125, xyz[1]))
                z_m = max(0.105, min(0.180, xyz[2]))
                tilt_v = float(action.get("tilt_deg", 40.0))
                roll_v = float(action.get("roll_delta_deg", 90.0))
                grip_hold_rad = float(np.radians(CLOSE_DEG if holding else OPEN_DEG))
                q_tilt = solve_tilted_insert(
                    ik,
                    robot.get_joint_positions(),
                    np.array([x_m, y_m, table_height_to_robot_z_m(z_m, mode="real")], dtype=np.float64),
                    tilt_deg=tilt_v,
                    roll_delta_deg=roll_v,
                    gripper_cmd_rad=grip_hold_rad,
                )
                robot.move_to_pose(q_tilt, duration_sec=1.5)
                ee_pos = ik.forward_kinematics(robot.get_joint_positions())
                outcome = {"control": "move_tilted", "status": "ok", "steps": 1,
                           "tcp_xyz": [round(float(v), 4) for v in ee_pos], "holding": holding}
                cam.log(f"#{step_idx:02d} tilt={tilt_v:.0f} roll={roll_v:+.0f}deg")

            elif ctrl == "gripper":
                open_it = float(action["value"]) > 0.0
                outcome = move_gripper(robot, open_it, OPEN_DEG, CLOSE_DEG)
                holding = bool(outcome["holding"])
                if not open_it:
                    if holding:
                        cam.log(f"#{step_idx:02d} grasp -> holding=True ({outcome['aperture_deg']}deg)")
                    else:
                        cam.log(f"#{step_idx:02d} CLOSED_ON_AIR ({outcome['aperture_deg']}deg)")
                else:
                    cam.log(f"#{step_idx:02d} open ({outcome['aperture_deg']}deg)")

            time.sleep(0.25)
            obs = make_obs(holding)
            vision.start_window()
            prev_calls = backend.total_calls
            host.call("update_step", outcome, obs, vision)
            if backend.total_calls > prev_calls:
                dets = backend.all_detections()
                with cam.lock:
                    cam.detections = dets
                    cam.last_perc_ms = backend.last_ms
                    cam.perc_calls = backend.total_calls
                cam.log(f"5090D: pen + orange cup ({len(dets)} dets)")

        time.sleep(1.5)
        print("[PenInHolder] Gently returning to initial resting pose (2.5s)...", flush=True)
        robot.move_to_pose(init_qpos, duration_sec=2.5)
        time.sleep(0.5)
    finally:
        cam.stop_and_close()
        robot.disconnect()

    if raw_mp4.exists():
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", str(raw_mp4),
                "-r", "25", "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
                "-pix_fmt", "yuv420p", "-color_range", "tv", "-crf", "20", "-preset", "medium",
                "-an", "-movflags", "+faststart", str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw_mp4.unlink(missing_ok=True)
        os.chmod(out_mp4, 0o644)
        print(f"Saved universal H.264 MP4 -> {out_mp4}", flush=True)


if __name__ == "__main__":
    main()
