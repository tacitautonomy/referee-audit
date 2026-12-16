"""VLM Judge — the obvious baseline: a vision-language model watches frames and grades success.

Score polarity: returns FAILURE probability (Protocol/base.py convention).
Prompt is versioned (config.prompt_version) — prompts are part of the protocol, not vibes.
"""
from __future__ import annotations

import re
import time

import numpy as np

from referee.judges.base import Judge, load_video_frames
from referee.schema import EpisodeRecord, JudgeScore

PROMPT_V1 = (
    "You are evaluating a robot manipulation episode.\n"
    "Task instruction: \"{instruction}\"\n"
    "You are shown {n} frames sampled uniformly from the episode, in order.\n"
    "Did the robot successfully complete the task by the final frame?\n"
    "Answer in exactly this format:\nVERDICT: YES or NO\nCONFIDENCE: <0-100>"
)

# v2 (Jul 16): one-word answer + LOGIT readout. Verbalized confidence proved degenerate
# (model echoed "CONFIDENCE: 30" regardless of input). p(success) now comes from the
# model's probability mass on YES vs NO tokens at the first generated position.
PROMPT_V2 = (
    "You are evaluating a robot manipulation episode.\n"
    "Task instruction: \"{instruction}\"\n"
    "You are shown {n} frames sampled uniformly from the episode, in order.\n"
    "Did the robot successfully complete the task by the final frame?\n"
    "Answer with exactly one word: YES or NO."
)


class VLMJudge(Judge):
    name = "vlm"

    def load(self) -> None:
        """Qwen3-VL (or any Qwen-VL family checkpoint) via native transformers >=4.57.
        The classic text+images processor pattern below works across the family, so the
        Qwen2.5-VL ablation is a pure config swap."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        ckpt = self.config["model"]
        self.processor = AutoProcessor.from_pretrained(ckpt)
        self.model = AutoModelForImageTextToText.from_pretrained(
            ckpt, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        ).to(self.device).eval()
        self.torch = torch
        # Token ids for the logit readout (casing/leading-space variants, deduped).
        tok = self.processor.tokenizer
        def first_ids(words):
            ids = []
            for w in words:
                enc = tok.encode(w, add_special_tokens=False)
                if enc:
                    ids.append(enc[0])
            return sorted(set(ids))
        self._yes_ids = first_ids(["YES", " YES", "Yes", " Yes", "yes"])
        self._no_ids = first_ids(["NO", " NO", "No", " No", "no"])

    def score_episode(self, rec: EpisodeRecord) -> JudgeScore:
        t0 = time.time()
        n = int(self.config.get("n_frames", 8))
        frames = load_video_frames(rec.video_path)
        idx = np.linspace(0, len(frames) - 1, n).astype(int)
        sampled = frames[idx]
        if self.config.get("prompt_version", "v2") == "v1":
            prompt = PROMPT_V1.format(instruction=rec.task_instruction, n=n)
            p_success = self._parse(self._ask(sampled, prompt))
        else:
            prompt = PROMPT_V2.format(instruction=rec.task_instruction, n=n)
            p_success = self._p_success_logits(sampled, prompt)
        wall = time.time() - t0
        return self._finalize(score=1.0 - p_success,     # unified polarity: higher = failure
                              features={"p_success": p_success, "n_frames": float(n)},
                              per_step=None, gpu_s=wall, wall_s=wall)

    @staticmethod
    def _parse(raw: str) -> float:
        verdict = 1.0 if re.search(r"VERDICT:\s*YES", raw, re.I) else 0.0
        m = re.search(r"CONFIDENCE:\s*(\d+)", raw)
        conf = min(100, max(0, int(m.group(1)))) / 100.0 if m else 0.5
        return verdict * conf + (1 - verdict) * (1 - conf)   # p(success)

    def _inputs(self, frames: np.ndarray, prompt: str):
        from PIL import Image

        pil = [Image.fromarray(f) for f in frames]
        messages = [{"role": "user",
                     "content": [{"type": "image"} for _ in pil] + [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.processor(text=[text], images=pil, return_tensors="pt").to(self.device)

    def _ask(self, frames: np.ndarray, prompt: str) -> str:
        inputs = self._inputs(frames, prompt)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=24, do_sample=False)
        return self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def _p_success_logits(self, frames: np.ndarray, prompt: str) -> float:
        """p(success) = model's probability mass on YES vs NO at the first answer token."""
        torch = self.torch
        inputs = self._inputs(frames, prompt)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                      output_scores=True, return_dict_in_generate=True)
        logits = out.scores[0][0].float()
        yes = torch.logsumexp(logits[self._yes_ids], dim=0)
        no = torch.logsumexp(logits[self._no_ids], dim=0)
        return float(torch.softmax(torch.stack([yes, no]), dim=0)[0])
