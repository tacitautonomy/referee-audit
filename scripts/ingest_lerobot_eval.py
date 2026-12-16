"""Ingest lerobot-eval output (videos + eval_info.json) into the referee corpus.

APPENDS to the existing corpus (load -> extend -> save). Never clobbers. Idempotent-ish:
skips episodes whose video_path is already present.

Usage (box, referee-venv):
  python scripts/ingest_lerobot_eval.py --output_dir /home/referee/lerobot_eval/pi05_full \
      --policy_id pi05_libero --checkpoint lerobot/pi05_libero_finetuned
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import yaml

from referee.schema import EpisodeRecord, load_corpus, save_corpus, corpus_path

ap = argparse.ArgumentParser()
ap.add_argument("--output_dir", required=True)
ap.add_argument("--policy_id", required=True)
ap.add_argument("--checkpoint", required=True)
args = ap.parse_args()

cfg = yaml.safe_load(open("configs/experiment.yaml"))
cpath = corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts")
df = load_corpus(cpath)
known_videos = set(df["video_path"].astype(str))
records: list[EpisodeRecord] = []

info = json.load(open(Path(args.output_dir) / "eval_info.json"))
per_task = info.get("per_task") or info.get("per_task_metrics") or []
if not per_task:
    raise SystemExit(f"eval_info.json structure unexpected; top-level keys: {list(info)}")

# task instruction lookup via LIBERO's registry (same source our env wrapper uses)
from libero.libero import benchmark
suites_cache = {}
def instruction(suite, task_id):
    if suite not in suites_cache:
        suites_cache[suite] = benchmark.get_benchmark_dict()[suite]()
    return suites_cache[suite].get_task(task_id).language

n_new, n_skip = 0, 0
for entry in per_task:
    suite, task_id = entry["task_group"], int(entry["task_id"])
    m = entry["metrics"]
    for succ, vp in zip(m["successes"], m["video_paths"]):
        if vp in known_videos:
            n_skip += 1
            continue
        reader = imageio.get_reader(vp)
        meta = reader.get_meta_data()
        n_frames = reader.count_frames()
        reader.close()
        rec = EpisodeRecord.new(
            policy_id=args.policy_id, checkpoint=f"{args.checkpoint} (runner=lerobot-eval)",
            env="libero", suite=suite, task_id=task_id,
            task_instruction=instruction(suite, task_id),
            seed=-1,  # runner-managed seeding; documented protocol deviation
        )
        rec.success = bool(succ)
        rec.n_steps = int(n_frames)
        rec.fps = float(meta.get("fps", 80.0))
        rec.video_path = vp
        records.append(rec)
        n_new += 1

all_records = records  # appended below via dataframe concat in save path
import pandas as pd, dataclasses
new_rows = []
for r in records:
    d = dataclasses.asdict(r)
    d["judge_scores"] = d["judge_scores"] or {}
    new_rows.append(d)
new_df = pd.DataFrame(new_rows)
merged = pd.concat([df, new_df], ignore_index=True)
merged["judge_scores"] = merged["judge_scores"].apply(
    lambda v: json.dumps(v) if not isinstance(v, str) else v)
merged.to_parquet(cpath, index=False) if cpath.suffix != ".jsonl" else \
    merged.to_json(cpath, orient="records", lines=True)

print(f"[ingest] +{n_new} episodes ({n_skip} already present) -> {cpath} ({len(merged)} total)")
print(f"[ingest] policy={args.policy_id} | success rate of ingested: "
      f"{sum(r.success for r in records)}/{n_new}")
print("Next: nohup score --judge lss, then --judge vlm (they skip nothing — rescoring old rows "
      "is wasteful but harmless; or filter later). Then analyze: ranking table will populate.")
