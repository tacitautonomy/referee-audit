"""Policy adapters. A policy is a black box: obs -> action. We evaluate; we never train.

Two adapters cover the sprint registry:
  - OpenVLAAdapter: moojink/openvla-7b-oft-finetuned-libero-* checkpoints
  - LeRobotAdapter: lerobot/pi05_libero_finetuned, smolvla
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class PolicyAdapter(ABC):
    """Uniform interface. Adapters own their preprocessing quirks; the harness stays clean."""

    def __init__(self, policy_id: str, checkpoint: str, device: str = "cuda"):
        self.policy_id = policy_id
        self.checkpoint = checkpoint
        self.device = device

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def reset(self, task_instruction: str) -> None:
        """Called at episode start with the language instruction."""

    @abstractmethod
    def act(self, obs: dict[str, Any]) -> np.ndarray:
        """obs: env-native dict (must contain the RGB key). Returns the env-native action vector."""


def _resize_like_training(img: np.ndarray, size: int = 224) -> np.ndarray:
    """JPEG round-trip + lanczos3 resize, matching the RLDS training pipeline exactly.

    Ported from openvla libero_utils.resize_image. The JPEG encode/decode is intentional:
    it reproduces the compression artifacts the model saw during training. Do NOT swap
    for PIL resize — silent distribution shift tanks success rates.
    """
    import tensorflow as tf  # tensorflow-cpu; deferred heavy import

    img = tf.image.encode_jpeg(img)
    img = tf.io.decode_image(img, expand_animations=False, dtype=tf.uint8)
    img = tf.image.resize(img, (size, size), method="lanczos3", antialias=True)
    img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
    return img.numpy()


def _center_crop_and_resize(img: np.ndarray, crop_scale: float = 0.9) -> np.ndarray:
    """Center-crop to crop_scale*area then resize back to 224 (openvla_utils.crop_and_resize).

    Required because the LIBERO-finetuned checkpoints were trained WITH random-crop
    augmentation; eval must center-crop to stay in distribution (reference sets
    center_crop=True for these checkpoints).
    """
    import tensorflow as tf

    t = tf.image.convert_image_dtype(tf.convert_to_tensor(img), tf.float32)
    t = tf.expand_dims(t, axis=0)
    new_side = tf.clip_by_value(tf.sqrt(crop_scale), 0, 1)
    off = (1 - new_side) / 2
    box = tf.reshape(tf.stack([off, off, off + new_side, off + new_side]), (1, 4))
    t = tf.image.crop_and_resize(t, box, tf.range(1), (224, 224))[0]
    t = tf.image.convert_image_dtype(tf.clip_by_value(t, 0, 1), tf.uint8, saturate=True)
    return t.numpy()


class OpenVLAAdapter(PolicyAdapter):
    """OpenVLA LIBERO-finetuned checkpoints (openvla/openvla-7b-finetuned-libero-*).

    Ported from openvla/openvla experiments/robot/{openvla_utils.py, robot_utils.py}:
    prompt template, predict_action, unnorm_key resolution (incl. the _no_noops fallback),
    center-crop preprocessing, and the two gripper-action transforms.
    """

    def load(self) -> None:
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor  # deferred heavy import

        self.processor = AutoProcessor.from_pretrained(self.checkpoint, trust_remote_code=True)
        # Reference uses flash_attention_2; we omit it (not installed) — slower, same outputs.
        # attn_implementation="eager": OpenVLA's remote code predates transformers' sdpa
        # dispatch checks (_supports_sdpa) and crashes on them; eager skips the check.
        self.model = AutoModelForVision2Seq.from_pretrained(
            self.checkpoint, torch_dtype=torch.bfloat16, attn_implementation="eager",
            low_cpu_mem_usage=True, trust_remote_code=True,
        ).to(self.device)
        self._instruction = ""
        self._unnorm_key = self._resolve_unnorm_key()

    def _resolve_unnorm_key(self) -> str:
        """Reference logic: unnorm_key = suite name; fall back to '<suite>_no_noops'."""
        stats = getattr(self.model, "norm_stats", {}) or {}
        name = self.checkpoint.replace("-", "_")
        matches = [k for k in stats if k in name]
        if matches:
            key = max(matches, key=len)
            return f"{key}_no_noops" if f"{key}_no_noops" in stats else key
        raise KeyError(
            f"No unnorm_key for checkpoint '{self.checkpoint}'. Available: {list(stats)}"
        )

    def reset(self, task_instruction: str) -> None:
        self._instruction = task_instruction

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        import torch
        from PIL import Image

        # Same preprocessing chain as the reference eval:
        # rotate 180 -> JPEG round-trip lanczos resize to 224 -> center crop 0.9 -> PIL RGB
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        img = _resize_like_training(img, 224)
        img = _center_crop_and_resize(img, crop_scale=0.9)
        image = Image.fromarray(img).convert("RGB")

        prompt = f"In: What action should the robot take to {self._instruction.lower()}?\nOut:"
        inputs = self.processor(prompt, image).to(self.device, dtype=torch.bfloat16)

        # OpenVLA expects Llama's empty token (id 29871) as the final prompt token ("actions
        # start now"). If the tokenizer didn't add it, the model's predict_action() appends it
        # to input_ids but NOT to attention_mask -> shape mismatch: hard crash on transformers
        # 4.40.1, silently corrupted actions on 4.5x. Append to BOTH ourselves so their
        # internal fixup never fires. (Matches training-time inputs; see predict_action() in
        # the checkpoint's modeling_prismatic.py — the mask-extension gap is visible there.)
        if inputs["input_ids"][0, -1].item() != 29871:
            ids = inputs["input_ids"]
            inputs["input_ids"] = torch.cat(
                [ids, torch.tensor([[29871]], dtype=ids.dtype, device=ids.device)], dim=1
            )
            if "attention_mask" in inputs:
                am = inputs["attention_mask"]
                inputs["attention_mask"] = torch.cat([am, torch.ones_like(am[:, :1])], dim=1)

        with torch.no_grad():
            action = self.model.predict_action(**inputs, unnorm_key=self._unnorm_key, do_sample=False)

        action = np.asarray(action, dtype=np.float64)
        # normalize_gripper_action(binarize=True): [0,1] -> {-1,+1}
        action[..., -1] = np.sign(2.0 * (action[..., -1]) - 1.0)
        # invert_gripper_action: RLDS convention (1=open) -> LIBERO convention (-1=open)
        action[..., -1] = action[..., -1] * -1.0
        return action


class LeRobotAdapter(PolicyAdapter):
    """pi0.5 / SmolVLA through LeRobot's policy API.

    # INTEGRATION (Day 1): lerobot exposes make_policy / PreTrainedPolicy.from_pretrained and a
    # documented LIBERO eval path (huggingface.co/docs/lerobot/libero). Prefer reusing
    # lerobot-eval's obs formatting; sanity-check action space convention vs LIBERO.
    """

    def load(self) -> None:
        from lerobot.policies.factory import make_policy  # deferred; API name per installed version
        self.policy = None  # INTEGRATION: from_pretrained(self.checkpoint) then .to(self.device).eval()
        raise NotImplementedError("Wire on GPU box — Day 1. See class docstring.")

    def reset(self, task_instruction: str) -> None:
        self._instruction = task_instruction

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        raise NotImplementedError


_REGISTRY = {"openvla": OpenVLAAdapter, "lerobot": LeRobotAdapter}


def make_adapter(adapter: str, policy_id: str, checkpoint: str, device: str = "cuda") -> PolicyAdapter:
    if adapter not in _REGISTRY:
        raise KeyError(f"Unknown adapter '{adapter}'. Known: {list(_REGISTRY)}")
    a = _REGISTRY[adapter](policy_id, checkpoint, device)
    a.load()
    return a
