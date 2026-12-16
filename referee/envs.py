"""LIBERO environment wrapper: seeded episodes, RGB frames, exact success flags.

LIBERO gives us what real robots can't cheaply: perfect ground truth at zero marginal cost.
That exactness is what makes the calibration corpus trustworthy at v0.

Integration ported from the official OpenVLA eval harness:
  openvla/openvla: experiments/robot/libero/{libero_utils.py, run_libero_eval.py}
Ported, not reinvented (Implementation Plan step 1.1) — every quirk below is theirs, kept
on purpose so our numbers replicate their published protocol.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

# Headless rendering on the GPU box: MuJoCo renders offscreen via EGL on the NVIDIA driver.
# Backend default is EGL (GPU rendering); override with MUJOCO_GL=osmesa for CPU rendering.
# PYOPENGL_PLATFORM must always MATCH MUJOCO_GL — a mismatched pair breaks the import.
_gl_backend = os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["PYOPENGL_PLATFORM"] = _gl_backend
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")  # pin EGL device (probe can segfault)

# Per-suite step caps from the reference eval (run_libero_eval.py): longest training demo
# + margin. Much cheaper than a flat 500 when a policy is flailing (failed episodes run
# to the cap by definition).
SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
# Reference: "Do nothing for the first few timesteps because the simulator drops objects
# and we need to wait for them to fall."
SETTLE_STEPS = 10
NOOP_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


@dataclass
class StepResult:
    obs: dict[str, Any]
    done: bool
    success: bool
    frame: np.ndarray          # HxWx3 uint8, the judge's-eye view


class LiberoEnv:
    """Thin wrapper over LIBERO's OffScreenRenderEnv.

    Success comes from the env's done flag (LIBERO signals done exactly on task success;
    the step cap is enforced by the harness, not the env). Frames come from
    obs[image_key], rotated 180° — LIBERO's agentview renders upside down and the
    reference pipeline flips it (libero_utils.get_libero_image).
    Same camera + resolution across ALL policies (Protocol §3: no per-policy env drift).
    """

    def __init__(self, suite: str, task_id: int, image_key: str = "agentview_image",
                 image_size: int = 256, max_steps: int = 500):
        self.suite_name = suite
        self.task_id = task_id
        self.image_key = image_key
        self.image_size = image_size
        self.max_steps = max_steps
        self._env = None
        self._init_states = None
        self.task_instruction: str = ""

    def make(self) -> None:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()[self.suite_name]()
        task = suite.get_task(self.task_id)
        self.task_instruction = task.language
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=self.image_size,
            camera_widths=self.image_size,
        )
        # Reference seeds the env ONCE with 0: "seed seems to affect object positions even
        # when using fixed initial state" (libero_utils.get_libero_env). Episode-to-episode
        # variation comes from the suite's canonical init states, not the RNG.
        self._env.seed(0)
        # LIBERO's init-state files are legacy pickles (numpy arrays); torch>=2.6 defaults to
        # weights_only=True and refuses them. We cloned LIBERO ourselves — trusted source —
        # so temporarily allow full unpickling for THIS call only.
        import torch
        _orig_load = torch.load
        torch.load = lambda *a, **k: _orig_load(*a, **{**k, "weights_only": False})
        try:
            self._init_states = suite.get_task_init_states(self.task_id)
        finally:
            torch.load = _orig_load
        # Apply the suite-specific cap; never raise above the configured max.
        self.max_steps = min(self.max_steps, SUITE_MAX_STEPS.get(self.suite_name, self.max_steps))

    def reset(self, seed: int) -> dict[str, Any]:
        # Protocol §2.2: seeds fixed up front. The harness builds seed = base + task_id*1000 + k,
        # so (seed % 1000) recovers episode index k -> deterministic init-state selection,
        # matching the reference protocol (init_states[episode_idx]).
        k = seed % 1000
        self._env.reset()
        obs = self._env.set_init_state(self._init_states[k % len(self._init_states)])
        for _ in range(SETTLE_STEPS):
            obs, _, _, _ = self._env.step(NOOP_ACTION)
        return obs

    def step(self, action: np.ndarray) -> StepResult:
        obs, reward, done, info = self._env.step(np.asarray(action, dtype=np.float64).tolist())
        # LIBERO's done fires on success (the reference counts done as success and breaks).
        success = bool(done)
        frame = np.ascontiguousarray(obs[self.image_key][::-1, ::-1])  # rotate 180°
        return StepResult(obs=obs, done=bool(done), success=success, frame=frame)

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
