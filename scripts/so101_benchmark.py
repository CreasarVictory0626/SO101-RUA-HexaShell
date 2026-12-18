#!/usr/bin/env python3
"""Official X-Harness Benchmark & Episode Adapter for SO-101 (MuJoCo Sim + Custom Flat-Sensor Gripper).

Registers `so101_sim` into Google's `x_harness` benchmark registry with:
  - Standard X-Harness ActionContract (`move`, `gripper`, `done`)
  - Real MuJoCo rigid-body physics & custom flat-sensor gripper meshes (fast-sim mode for evolution,
    true 1x real-time mode for wall-clock benchmarking/recording)
  - Real ArUco camera homography + parallax projection exposed as registered `vision.pixel_to_robot_xy` tool
  - Pluggable perception backend: 5090D Grounding DINO + SAM 2.1 (`PerceptionClient`) or `ColorPerception`
  - Strict train / test seed split (`SplitGuard`), continuous task progress for `SelectionGate`,
    and mid-approach perturbation seeds to evolve genuine closed-loop retry behavior.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any

SO101_ROOT = Path("/home/zhuqs/GeminiRobotics-SO101")
if str(SO101_ROOT) not in sys.path:
    sys.path.insert(0, str(SO101_ROOT))

import numpy as np

import x_harness as xh
from x_harness.benchmarks import STATUS_VERIFIED, ActionContract
from x_harness.tools.perception import PerceptionClient

from agent.motion import plan_approach_segments, run_segments
from robot.cartesian_ik import CartesianIK
from robot.constants import GRIPPER_CLOSE_DEG, GRIPPER_OPEN_DEG, JOINT_LIMITS, PRESET_POSES
from robot.grasp import classify_grasp
from robot.registry import set_active_robot
from robot.settings import get_settings, table_height_to_robot_z_m
from simulation.sim_robot import SO101Robot, SETTLE_TIMEOUT_S
from vision.calibrator import get_ready_calibrator

# ---------------------------------------------------------------------------
# Benchmark specification, seeds, and action contract
# ---------------------------------------------------------------------------
TARGET_PLACE_XYZ = (0.34, -0.02, 0.025)
SUCCESS_RADIUS_M = 0.06

TASKS = {
    "pick_red_cube_left": {
        "robot": "so101",
        "horizon": 20,
        "instruction": (
            "Pick up the red cube from the tabletop and place it on the left side of the workspace "
            "at obs['target_place_xyz'], then open the gripper and finish."
        ),
    }
}

# Strict train/test split enforced by x_harness.core.split_guard.SplitGuard
# Seed 1005 (train) and Seed 3 (test) inject a mid-approach cube shift to force genuine closed-loop retry.
# Seed 0 (test) is the exact default MuJoCo scene cube pose [0.24, 0.00] used in the Full-online API benchmark.
TRAIN_SEEDS = (1001, 1002, 1003, 1004, 1005)
TEST_SEEDS = (0, 1, 2, 3)

SEED_LAYOUTS: dict[int, dict[str, Any]] = {
    # Training seeds (all distinct from default [0.24, 0.00])
    1001: {"cube_xy": (0.21, -0.07), "perturb_dxy": None},
    1002: {"cube_xy": (0.25, +0.06), "perturb_dxy": None},
    1003: {"cube_xy": (0.16, +0.07), "perturb_dxy": None},
    1004: {"cube_xy": (0.17, -0.08), "perturb_dxy": None},
    1005: {"cube_xy": (0.23, -0.03), "perturb_dxy": (-0.045, +0.055)},
    # Unseen held-out test seeds
    0: {"cube_xy": (0.24, 0.00), "perturb_dxy": None},
    1: {"cube_xy": (0.20, +0.08), "perturb_dxy": None},
    2: {"cube_xy": (0.26, -0.07), "perturb_dxy": None},
    3: {"cube_xy": (0.22, +0.04), "perturb_dxy": (-0.040, -0.055)},
}

CONTROLS = {"so101": ("move", "gripper", "done")}
BOUNDS = ((0.08, 0.42), (-0.22, 0.16), (0.0, 0.22))
CONTRACT = ActionContract(CONTROLS, BOUNDS)

SPEC = xh.BenchmarkSpec(
    name="so101_sim",
    display_name="SO-101 Desktop Arm (MuJoCo + Custom Flat-Sensor Gripper)",
    robot="SO-101 6-DOF arm with flat-sensor parallel gripper",
    engine="MuJoCo (GeminiRobotics-SO101)",
    cameras=("workspace",),
    depth="none (RGB + ArUco tabletop calibration)",
    controls=CONTROLS["so101"],
    train_seeds=TRAIN_SEEDS,
    test_seeds=TEST_SEEDS,
    shipped_tasks=len(TASKS),
    paper_tasks=0,
    status=STATUS_VERIFIED,
    example_tasks=("pick_red_cube_left",),
    notes="SO-101 primitives-only benchmark with ArUco parallax projection and physical gripper feedback.",
)

DESCRIBE = """SO-101 6-DOF desktop robot arm with a top-down parallel jaw gripper over a tabletop mat.

Observations (`obs`):
- `obs["cameras"]["workspace"]["rgb"]`: uint8 (480, 640, 3) RGB image from the fixed oblique workspace camera.
- `obs["tcp"]`: {"xyz": [x, y, z], "aperture_deg": float, "holding": bool} in robot base coordinates (metres).
- `obs["target_place_xyz"]`: [x, y, z] metres on the left side of the table where the cube should be placed.
- `obs["controls"]`: ["move", "gripper", "done"].
- `obs["remaining_steps"]`: remaining action budget (max 20 actions).

Perception & Geometry Tools (`vision`):
- `vision.detect(rgb, ["red cube"])` -> list of detections sorted best-first, each a dict with
  `centroid`: [row, col] (float pixels), `box`: [r0, c0, r1, c1], `score`, `label`.
  Note: This camera is RGB-only (`depth` is None), so do not call `vision.get_scene_graph`.
- `vision.pixel_to_robot_xy(row, col, height_m=0.024)` -> [x, y] metres in the robot base frame, projecting
  pixel `(row, col)` onto the horizontal plane `height_m` above the table (a 30mm cube's visual centroid is at ~0.024 m).

Actions (`get_action()` must return one of):
- `{"control": "move", "xyz": [x, y, z]}`: moves the top-down grasp site to [x, y, z] metres via motion primitives.
  Workspace bounds: x in [0.08, 0.42], y in [-0.22, 0.16], z in [0.0, 0.22].
  Height reference: z=0.00 is tabletop grasp contact height for a 30mm cube; z=0.06..0.10 clears objects and camera view;
  z=0.025 is a gentle placement height.
- `{"control": "gripper", "value": 1.0}` opens jaws; `{"control": "gripper", "value": -1.0}` closes jaws.
  Closing returns physical jaw telemetry in `outcome`: `holding` (bool), `closed_on_air` (bool), `aperture_deg` (float).
- `{"control": "done"}`: ends the episode and evaluates whether the red cube rests within 0.06 m of `target_place_xyz`
  with the gripper open."""


# ---------------------------------------------------------------------------
# Registered X-Harness Tool: ArUco pixel -> robot XY (removes oblique parallax)
# ---------------------------------------------------------------------------
_ACTIVE_CALIBRATOR: Any = None


def set_active_calibrator(calib: Any) -> None:
    global _ACTIVE_CALIBRATOR
    _ACTIVE_CALIBRATOR = calib


def _get_calibrator() -> Any:
    global _ACTIVE_CALIBRATOR
    if _ACTIVE_CALIBRATOR is None:
        cwd = os.getcwd()
        try:
            os.chdir(SO101_ROOT)
            _ACTIVE_CALIBRATOR = get_ready_calibrator("sim")
        finally:
            os.chdir(cwd)
    return _ACTIVE_CALIBRATOR


@xh.register_tool(category="geometry")
def pixel_to_robot_xy(row, col, height_m=0.024):
    """Convert a camera pixel (row, col) at tabletop height `height_m` (metres, default 0.024 for a 30mm cube)
    into robot base [x, y] metres using the calibrated ArUco camera geometry (removing oblique parallax)."""
    calib = _get_calibrator()
    geom = calib.geometry_snapshot()
    if geom is not None and geom.camera is not None:
        x_mm, y_mm = geom.pixel_to_plane_mm(float(col), float(row), float(height_m) * 1000.0)
        return [round(float(x_mm) / 1000.0, 4), round(float(y_mm) / 1000.0, 4)]
    pt_norm = [float(row) / 480.0 * 1000.0, float(col) / 640.0 * 1000.0]
    xyz = calib.gemini_to_robot_xyz(pt_norm, img_shape=(480, 640), z_m=float(height_m))
    return [round(float(xyz[0]), 4), round(float(xyz[1]), 4)]


# ---------------------------------------------------------------------------
# Fast / Real-time MuJoCo SO-101 Robot
# ---------------------------------------------------------------------------
class FastSO101Robot(SO101Robot):
    """SO101Robot executing identical MuJoCo physics & convergence with optional wall-clock sleep."""

    def __init__(self, realtime: bool = False, xml_path: str | Path | None = None) -> None:
        super().__init__(xml_path=xml_path)
        self.realtime = bool(realtime)

    def move_to_pose(
        self,
        target_qpos: np.ndarray,
        duration_sec: float = 1.0,
        dt: float = 0.002,
        cancel_epoch: int | None = None,
    ) -> None:
        if self.realtime:
            return super().move_to_pose(
                target_qpos, duration_sec=duration_sec, dt=dt, cancel_epoch=cancel_epoch
            )
        target_qpos = np.asarray(target_qpos, dtype=np.float64)
        with self._sim_lock:
            self._commanded_qpos = target_qpos.copy()
        start_qpos = self.get_joint_positions()
        num_steps = max(1, int(duration_sec / dt))
        sim_steps = max(1, int(round(dt / self.model.opt.timestep)))

        for step_idx in range(1, num_steps + 1):
            t = step_idx / num_steps
            alpha = 0.5 * (1.0 - np.cos(np.pi * t))
            interp_qpos = (1.0 - alpha) * start_qpos + alpha * target_qpos
            self._command_ctrl(interp_qpos)
            self.step(sim_steps)

        self._command_ctrl(target_qpos)
        max_settle_steps = int(SETTLE_TIMEOUT_S / dt)
        for _ in range(max_settle_steps):
            if self._arm_converged(target_qpos):
                break
            self.step(sim_steps)

    def get_cube_xyz(self) -> np.ndarray:
        with self._sim_lock:
            j_id = self.model.joint("target_joint").id
            qadr = self.model.jnt_qposadr[j_id]
            return self.data.qpos[qadr : qadr + 3].copy()

    def set_cube_xy(self, x: float, y: float, z: float = 0.015) -> np.ndarray:
        import mujoco

        with self._sim_lock:
            j_id = self.model.joint("target_joint").id
            qadr = self.model.jnt_qposadr[j_id]
            vadr = self.model.jnt_dofadr[j_id]
            pos = np.array([float(x), float(y), float(z)], dtype=np.float64)
            self.data.qpos[qadr : qadr + 3] = pos
            self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self.step(20)
            return pos


# ---------------------------------------------------------------------------
# X-Harness Episode & Benchmark
# ---------------------------------------------------------------------------
class SO101Episode(xh.Episode):
    def __init__(
        self,
        task: str,
        seed: int,
        robot: FastSO101Robot,
        ik_solver: CartesianIK,
        calib: Any,
        *,
        travel_duration_sec: float = 1.5,
        rgb_provider=None,
    ) -> None:
        self.task = task
        self.seed = int(seed)
        self.robot = robot
        self.ik = ik_solver
        self.calib = calib
        self.travel_duration_sec = float(travel_duration_sec)
        self.rgb_provider = rgb_provider
        self.instruction = TASKS[task]["instruction"]
        self.budget = TASKS[task]["horizon"]

        self.steps = 0
        self.success = False
        self.done_called = False
        self._holding = False
        self._near_cube = False
        self._ever_grasped = False
        self._ever_lifted = False
        self._perturbed = False
        self._action_log: list[dict[str, Any]] = []

        # Reset arm and place cube deterministically for this seed
        self.robot.reset("HOME")
        layout = SEED_LAYOUTS.get(self.seed)
        if layout is None:
            rng = np.random.default_rng(self.seed)
            for _ in range(100):
                cx = float(rng.uniform(0.15, 0.26))
                cy = float(rng.uniform(-0.09, 0.09))
                if math.hypot(cx - 0.181, cy - 0.0) >= 0.065:
                    break
            self._perturb_dxy = None
        else:
            cx, cy = layout["cube_xy"]
            self._perturb_dxy = layout["perturb_dxy"]

        self._init_cube_xyz = self.robot.set_cube_xy(cx, cy, 0.015)
        self._init_dist = math.hypot(
            self._init_cube_xyz[0] - TARGET_PLACE_XYZ[0],
            self._init_cube_xyz[1] - TARGET_PLACE_XYZ[1],
        )

    @property
    def over(self) -> bool:
        return self.done_called or self.steps >= self.budget

    def _render_rgb(self) -> np.ndarray:
        if self.rgb_provider is not None:
            return self.rgb_provider()
        return self.robot.render_rgb_frame(width=640, height=480)

    def _camera_matrices(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        geom = self.calib.geometry_snapshot()
        if geom is None or geom.camera is None:
            return None, None
        K = np.asarray(geom.camera.K, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.asarray(geom.camera.R, dtype=np.float64)
        T[:3, 3] = np.asarray(geom.camera.t, dtype=np.float64) / 1000.0
        return K, T

    def observe(self) -> dict[str, Any]:
        rgb = self._render_rgb()
        K, T_w2c = self._camera_matrices()
        ee_pos, _ = self.robot.get_end_effector_pose()
        reading = self.robot.read_gripper_state()
        aperture = float(reading["aperture_deg"])
        return {
            "cameras": {
                "workspace": {
                    "rgb": rgb,
                    "depth": None,
                    "K": K,
                    "T_w2c": T_w2c,
                }
            },
            "tcp": {
                "xyz": [round(float(v), 4) for v in ee_pos],
                "aperture_deg": round(aperture, 1),
                "holding": bool(self._holding),
            },
            "target_place_xyz": list(TARGET_PLACE_XYZ),
            "controls": list(CONTROLS["so101"]),
            "remaining_steps": max(0, self.budget - self.steps),
            "env_step": self.steps,
        }

    def _check_success(self) -> bool:
        cube = self.robot.get_cube_xyz()
        dist = math.hypot(cube[0] - TARGET_PLACE_XYZ[0], cube[1] - TARGET_PLACE_XYZ[1])
        reading = self.robot.read_gripper_state()
        aperture = float(reading["aperture_deg"])
        released = (not self._holding) and (aperture > -5.0)
        on_table = cube[2] < 0.04
        return bool(on_table and released and dist <= SUCCESS_RADIUS_M)

    def _clamp_joints_rad(self, q_deg: list[float]) -> np.ndarray:
        names = list(JOINT_LIMITS.keys())
        out = []
        for i, val in enumerate(q_deg):
            lo, hi = JOINT_LIMITS[names[i]]
            out.append(max(lo, min(hi, float(val))))
        return np.radians(out)

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        act = CONTRACT.validate(action, "so101")
        ctrl = act["control"]
        start_step = self.steps

        if ctrl == "move":
            xyz = np.asarray(act["xyz"], dtype=np.float64)
            # Trigger mid-approach perturbation on designated perturbation seeds on first low descent
            if self._perturb_dxy is not None and not self._perturbed and xyz[2] <= 0.02:
                cube_now = self.robot.get_cube_xyz()
                nx = float(np.clip(cube_now[0] + self._perturb_dxy[0], 0.13, 0.28))
                ny = float(np.clip(cube_now[1] + self._perturb_dxy[1], -0.10, 0.10))
                self.robot.set_cube_xy(nx, ny, 0.015)
                self._perturbed = True

            robot_z = table_height_to_robot_z_m(float(xyz[2]), "sim")
            target_xyz = np.array([float(xyz[0]), float(xyz[1]), float(robot_z)], dtype=np.float64)
            segs = plan_approach_segments(
                ik=self.ik,
                current_qpos_rad=self.robot.get_joint_positions(),
                target_xyz_m=target_xyz,
                travel_duration_sec=self.travel_duration_sec,
                mode="sim",
            )
            run_segments(self.robot, segs)
            self.steps += 1

            ee_pos, _ = self.robot.get_end_effector_pose()
            cube_pos = self.robot.get_cube_xyz()
            if math.hypot(ee_pos[0] - cube_pos[0], ee_pos[1] - cube_pos[1]) < 0.045:
                self._near_cube = True
            if self._holding:
                grasp_chk = classify_grasp(self.robot.read_gripper_state(), get_settings())
                if grasp_chk["grasped"] is False:
                    self._holding = False
                elif cube_pos[2] > 0.035:
                    self._ever_lifted = True

            reading = self.robot.read_gripper_state()
            outcome = {
                "control": "move",
                "status": "ok",
                "steps": 1,
                "tcp_xyz": [round(float(v), 4) for v in ee_pos],
                "holding": bool(self._holding),
                "aperture_deg": round(float(reading["aperture_deg"]), 1),
                "success": False,
            }

        elif ctrl == "gripper":
            val = float(act["value"])
            q_deg = [float(v) for v in np.degrees(self.robot.get_joint_positions())]
            opening = val > 0.0
            q_deg[5] = float(GRIPPER_OPEN_DEG if opening else GRIPPER_CLOSE_DEG)
            self.robot.move_to_pose(self._clamp_joints_rad(q_deg), duration_sec=0.5)
            self.robot.step(30)
            self.steps += 1

            reading = self.robot.read_gripper_state()
            aperture = float(reading["aperture_deg"])
            ee_pos, _ = self.robot.get_end_effector_pose()
            if opening:
                self._holding = False
                closed_on_air = False
                state_str = "open"
            else:
                grasp = classify_grasp(reading, get_settings())
                self._holding = bool(grasp["grasped"])
                closed_on_air = not self._holding
                if self._holding:
                    self._ever_grasped = True
                state_str = "closed"

            outcome = {
                "control": "gripper",
                "status": "ok",
                "steps": 1,
                "gripper_state": state_str,
                "holding": bool(self._holding),
                "closed_on_air": bool(closed_on_air),
                "aperture_deg": round(aperture, 1),
                "tcp_xyz": [round(float(v), 4) for v in ee_pos],
                "success": False,
            }

        else:  # done
            self.robot.step(40)
            self.done_called = True
            self.success = self._check_success()
            ee_pos, _ = self.robot.get_end_effector_pose()
            outcome = {
                "control": "done",
                "status": "done",
                "steps": 0,
                "tcp_xyz": [round(float(v), 4) for v in ee_pos],
                "holding": bool(self._holding),
                "success": bool(self.success),
            }

        self._action_log.append({"start_step": start_step, "action": act, "outcome": outcome})
        return outcome

    def diagnostics(self) -> dict[str, Any]:
        super().diagnostics()
        cube = self.robot.get_cube_xyz()
        dist = math.hypot(cube[0] - TARGET_PLACE_XYZ[0], cube[1] - TARGET_PLACE_XYZ[1])
        prog = 0.0
        if self._near_cube:
            prog += 0.20
        if self._ever_grasped:
            prog += 0.25
        if self._ever_lifted:
            prog += 0.20
        if self._init_dist > 1e-6:
            prog += 0.25 * max(0.0, min(1.0, (self._init_dist - dist) / self._init_dist))
        if self.success:
            prog = 1.0
        return {
            "success": bool(self.success),
            "progress": round(min(1.0, prog), 3),
            "cube_xyz": [round(float(v), 4) for v in cube],
            "target_xyz": list(TARGET_PLACE_XYZ),
            "dist_to_target_m": round(dist, 4),
            "ever_grasped": self._ever_grasped,
            "ever_lifted": self._ever_lifted,
            "perturbed": self._perturbed,
            "actions": self._action_log,
        }


class SO101Benchmark(xh.Benchmark):
    spec = SPEC

    def __init__(
        self,
        *,
        perception_url: str | None = None,
        realtime: bool = False,
        travel_duration_sec: float = 1.5,
        allow_test: bool = False,
        test_log: str | None = None,
    ) -> None:
        super().__init__(allow_test=allow_test, test_log=test_log)
        self.perception_url = perception_url
        self.realtime = bool(realtime)
        self.travel_duration_sec = float(travel_duration_sec)

        cwd = os.getcwd()
        try:
            os.chdir(SO101_ROOT)
            self.robot = FastSO101Robot(realtime=self.realtime)
            set_active_robot(self.robot)
            self.calib = get_ready_calibrator("sim")
            set_active_calibrator(self.calib)
            self.ik = CartesianIK()
        finally:
            os.chdir(cwd)

    def tasks(self) -> list[str]:
        return list(TASKS)

    def task_instruction(self, task: str) -> str:
        return TASKS[task]["instruction"]

    def describe(self, task: str | None = None) -> str:
        return DESCRIBE

    def make_vision(self, task: str | None = None) -> xh.Vision:
        if self.perception_url:
            backend = PerceptionClient(self.perception_url, timeout=60.0, check=False)
        else:
            backend = xh.ColorPerception()
        return xh.Vision(backend=backend)

    def _episode(self, task: str, seed: int, **kw: Any) -> SO101Episode:
        return SO101Episode(
            task=task,
            seed=seed,
            robot=self.robot,
            ik_solver=self.ik,
            calib=self.calib,
            travel_duration_sec=kw.get("travel_duration_sec", self.travel_duration_sec),
            rgb_provider=kw.get("rgb_provider"),
        )

    def close(self) -> None:
        self.robot.close()


xh.register_benchmark("so101_sim", SO101Benchmark)
