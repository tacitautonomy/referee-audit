"""Collect phase: run policy x task x seeds -> videos + action traces + EpisodeRecords.

Design rules:
  - Seeds are fixed up front from config (Protocol §2.2). No reruns of 'unlucky' seeds.
  - Every episode is saved, including crashes (excluded=True + reason). Zero silent exclusions.
  - Videos are the judge input AND the audit trail; never downsample below judge requirements.
"""
from __future__ import annotations

import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

from referee.envs import LiberoEnv
from referee.policies import PolicyAdapter
from referee.schema import EpisodeRecord


def run_episode(policy: PolicyAdapter, env: LiberoEnv, seed: int,
                video_dir: Path, fps: float = 20.0) -> EpisodeRecord:
    rec = EpisodeRecord.new(
        policy_id=policy.policy_id, checkpoint=policy.checkpoint, env="libero",
        suite=env.suite_name, task_id=env.task_id,
        task_instruction=env.task_instruction, seed=seed,
    )
    frames: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    try:
        obs = env.reset(seed=seed)
        policy.reset(env.task_instruction)
        success = False
        for _ in range(env.max_steps):
            a = policy.act(obs)
            actions.append(np.asarray(a, dtype=np.float32))
            sr = env.step(a)
            frames.append(sr.frame)
            obs = sr.obs
            if sr.done or sr.success:
                success = sr.success
                break
        rec.success = bool(success)
    except Exception as e:  # crashes are data, not embarrassment (Protocol §2.6)
        rec.excluded = True
        rec.exclusion_reason = f"{type(e).__name__}: {e}"
        rec.success = False

    rec.n_steps = len(frames)
    rec.fps = fps
    video_dir.mkdir(parents=True, exist_ok=True)
    if frames:
        vp = video_dir / f"{rec.episode_id}.mp4"
        imageio.mimwrite(vp, frames, fps=fps, quality=8)
        rec.video_path = str(vp)
        ap = video_dir / f"{rec.episode_id}_actions.npz"
        np.savez_compressed(ap, actions=np.stack(actions) if actions else np.zeros((0,)))
        rec.actions_path = str(ap)
    return rec


def collect_grid(policy: PolicyAdapter, suite: str, task_ids: list[int], episodes_per_task: int,
                 seed_base: int, video_dir: Path, image_key: str, max_steps: int,
                 fps: float) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    for task_id in task_ids:
        env = LiberoEnv(suite, task_id, image_key=image_key, max_steps=max_steps)
        env.make()
        for k in tqdm(range(episodes_per_task), desc=f"{policy.policy_id}/{suite}/task{task_id}"):
            seed = seed_base + task_id * 1000 + k   # deterministic, disjoint, reproducible
            records.append(run_episode(policy, env, seed, video_dir, fps=fps))
        env.close()
    n_ok = sum(1 for r in records if not r.excluded)
    n_succ = sum(1 for r in records if r.success and not r.excluded)
    print(f"[collect] {policy.policy_id}/{suite}: {n_ok} episodes, success={n_succ}/{n_ok}, "
          f"excluded={len(records)-n_ok} (t={time.strftime('%H:%M')})")
    return records
