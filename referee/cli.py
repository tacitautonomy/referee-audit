"""REFEREE CLI: collect | score | analyze | export. One config file governs everything.

    python -m referee collect --config configs/experiment.yaml [--policy ID] [--suite S] [--tasks N] [--episodes N]
    python -m referee score   --config configs/experiment.yaml --judge lss|vlm|generative
    python -m referee analyze --config configs/experiment.yaml [--gate1]
    python -m referee export  --config configs/experiment.yaml --out site/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from referee import analysis
from referee.schema import EpisodeRecord, JudgeScore, corpus_path, load_corpus, save_corpus


def _cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def cmd_collect(args) -> None:
    cfg = _cfg(args.config)
    from referee.policies import make_adapter
    from referee.rollout import collect_grid

    env_cfg = cfg["env"]
    records: list[EpisodeRecord] = []
    for pid, pcfg in cfg["policies"].items():
        if args.policy and pid != args.policy:
            continue
        suites = [args.suite] if args.suite else env_cfg["suites"]
        for suite in suites:
            ckpt = pcfg.get("checkpoints", {}).get(suite) or pcfg.get("checkpoint")
            if not ckpt:
                print(f"[skip] {pid}/{suite}: no checkpoint configured")
                continue
            adapter = make_adapter(pcfg["adapter"], pid, ckpt)
            n_tasks = args.tasks or env_cfg["tasks_per_suite"]
            n_eps = args.episodes or env_cfg["episodes_per_task"]
            records += collect_grid(
                adapter, suite, list(range(n_tasks)), n_eps,
                seed_base=cfg["seed_base"], video_dir=Path(cfg["video_dir"]),
                image_key=env_cfg["image_key"], max_steps=env_cfg["max_steps"],
                fps=env_cfg["fps"],
            )
            # Checkpoint after EVERY suite: an overnight crash must never cost finished episodes.
            out = save_corpus(records, cfg["output_dir"], name=f"{cfg['run_name']}_rollouts")
            print(f"[collect] checkpoint saved: {out} ({len(records)} episodes so far)", flush=True)
    out = save_corpus(records, cfg["output_dir"], name=f"{cfg['run_name']}_rollouts")
    print(f"[collect] corpus -> {out} ({len(records)} episodes)")


def cmd_score(args) -> None:
    cfg = _cfg(args.config)
    cpath = corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts")
    df = load_corpus(cpath)

    if args.judge == "lss":
        from referee.judges.latent_surprise import LatentSurpriseJudge as J
    elif args.judge == "vlm":
        from referee.judges.vlm_judge import VLMJudge as J
    elif args.judge == "generative":
        if not cfg["judges"]["generative"].get("enabled", False):
            raise SystemExit("[gate2] generative judge disabled in config. Enable only per Playbook Gate 2.")
        from referee.judges.generative import GenerativeJudge as J
    else:
        raise SystemExit(f"unknown judge {args.judge}")

    print(f"[score:{args.judge}] corpus loaded: {len(df)} rows. Loading judge model "
          f"(~1-2 min; silent if download bars are suppressed under nohup)...", flush=True)
    judge = J(cfg["judges"][args.judge]); judge.load()
    print(f"[score:{args.judge}] judge loaded. Scoring begins.", flush=True)
    from tqdm import tqdm
    scored = 0
    for i, row in tqdm(df.iterrows(), total=len(df), desc=f"score:{args.judge}",
                       mininterval=5, file=__import__("sys").stderr):
        if row["excluded"] or not row["video_path"]:
            continue
        if args.judge in row["judge_scores"] and not args.rescore:
            continue  # already scored by this judge; --rescore to force
        rec = EpisodeRecord(**{k: row[k] for k in row.index if k in EpisodeRecord.__dataclass_fields__})
        js: JudgeScore = judge.score_episode(rec)
        row["judge_scores"][js.judge] = js.__dict__
        df.at[i, "judge_scores"] = row["judge_scores"]
        scored += 1
        if scored % 100 == 0:  # checkpoint: crash-safe + allows peeking at partial results
            snap = df.copy()
            snap["judge_scores"] = snap["judge_scores"].apply(json.dumps)
            snap.to_parquet(cpath, index=False) if cpath.suffix != ".jsonl" else \
                snap.to_json(cpath, orient="records", lines=True)
            print(f"[score:{args.judge}] checkpoint: {scored} scored", flush=True)
    df["judge_scores"] = df["judge_scores"].apply(json.dumps)
    if cpath.suffix == ".jsonl":
        df.to_json(cpath, orient="records", lines=True)
    else:
        df.to_parquet(cpath, index=False)
    print(f"[score:{args.judge}] scored {scored} episodes -> {cpath}")


def cmd_analyze(args) -> None:
    cfg = _cfg(args.config)
    df = load_corpus(corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts"))
    if args.gate1:
        analysis.gate1(df, cfg["analysis"]["gate1_auroc_threshold"])
        return
    print("\n== AUROC (failure prediction) ==")
    for judge in ("lss", "vlm", "generative"):
        try:
            print(f"-- {judge}"); print(analysis.auroc(df, judge, by="suite").to_string(index=False))
        except Exception:
            pass
    print("\n== Early warning (lss) =="); print(analysis.early_warning(df).to_string(index=False))
    print("\n== Policy ranking (Spearman vs ground truth) ==")
    for judge in ("lss", "vlm"):
        print(f"-- {judge}"); print(analysis.policy_ranking(df, judge).to_string(index=False))
    print("\n== Cost ledger ==")
    print(analysis.cost_ledger(df, cfg["analysis"]["gpu_dollar_per_hour"]).to_string(index=False))
    print("\n== Calibration table (lss) ==")
    print(analysis.calibration_table(df, "lss", cfg["analysis"]["calibration_bins"]).to_string(index=False))


def cmd_export(args) -> None:
    cfg = _cfg(args.config)
    df = load_corpus(corpus_path(cfg["output_dir"], f"{cfg['run_name']}_rollouts"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = df[~df["excluded"]]
    board = d.groupby(["policy_id", "suite"]).agg(
        n=("success", "size"), success_rate=("success", "mean")).reset_index()
    # replication delta: measured vs self-reported (config external anchors / published_success)
    pub = {(pid, s): v for pid, p in cfg["policies"].items()
           for s, v in (p.get("published_success") or {}).items() if v is not None}
    board["published"] = board.apply(lambda r: pub.get((r["policy_id"], r["suite"])), axis=1)
    board["replication_delta"] = board["published"] - board["success_rate"]
    board.to_json(out / "leaderboard.json", orient="records", indent=2)
    with open(out / "leaderboard.md", "w") as f:
        f.write("# REFEREE Leaderboard (v0)\n\nProtocol v0.1 · higher replication_delta = bigger gap "
                "between self-reported and measured.\n\n")
        f.write(board.to_markdown(index=False))
    print(f"[export] -> {out}/leaderboard.json, leaderboard.md")


def main() -> None:
    ap = argparse.ArgumentParser(prog="referee")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("collect", cmd_collect), ("score", cmd_score),
                     ("analyze", cmd_analyze), ("export", cmd_export)):
        s = sub.add_parser(name)
        s.add_argument("--config", required=True)
        if name == "collect":
            s.add_argument("--policy"); s.add_argument("--suite")
            s.add_argument("--tasks", type=int); s.add_argument("--episodes", type=int)
        if name == "score":
            s.add_argument("--judge", required=True, choices=["lss", "vlm", "generative"])
            s.add_argument("--rescore", action="store_true",
                           help="re-score episodes that already have this judge's score")
        if name == "analyze":
            s.add_argument("--gate1", action="store_true")
        if name == "export":
            s.add_argument("--out", default="site/")
        s.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
