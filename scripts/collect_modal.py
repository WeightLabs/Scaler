"""Parallel Modal & local rollout collector for WeightSpaceGym SFT and Iterative Offline GRPO."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from weightspacegym.export import export_offline_grpo_jsonl, export_sft_jsonl
from weightspacegym.registry import list_families, make_task
from weightspacegym.rollout import SYSTEM_PROMPT, run_rollout_group
from weightspacegym.types import EpisodeResult, Scorecard


def _git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def select_curriculum_tasks(
    raw_jsonl_path: Path,
    *,
    low: float = 0.15,
    high: float = 0.85,
    bump_difficulty: bool = False,
) -> list[tuple[str, int, int]]:
    """Select informative-band tasks (low < mean_reward < high) for subsequent Offline GRPO rounds."""
    tasks: list[tuple[str, int, int]] = []
    seen: set[tuple[str, int, int]] = set()
    for line in raw_jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        episodes = row.get("episodes") or []
        if not episodes:
            continue
        mean_r = sum(float(e.get("reward", 0.0)) for e in episodes) / len(episodes)
        if low < mean_r < high:
            fam = str(row.get("family") or episodes[0]["family"])
            seed = int(row.get("seed") if "seed" in row else episodes[0]["seed"])
            diff = int(row.get("difficulty") if "difficulty" in row else episodes[0]["difficulty"])
            if bump_difficulty:
                diff = min(5, diff + 1)
            key = (fam, seed, diff)
            if key not in seen:
                seen.add(key)
                tasks.append(key)
    return tasks


def _row_to_episodes(raw_row: dict[str, Any]) -> tuple[list[dict[str, str]], list[EpisodeResult]]:
    prompt_msgs = list(raw_row["prompt"])
    fallback_prompt = next((str(m.get("content", "")) for m in prompt_msgs if m.get("role") == "user"), "")
    eps: list[EpisodeResult] = []
    for e in raw_row["episodes"]:
        sc_d = e["scorecard"]
        sc = Scorecard(
            triage=float(sc_d["triage"]),
            localization=float(sc_d["localization"]),
            efficacy=float(sc_d["efficacy"]),
            specificity=float(sc_d["specificity"]),
            wss=float(sc_d["wss"]),
            details=dict(sc_d.get("details") or {}),
        )
        eps.append(
            EpisodeResult(
                task_id=str(e["task_id"]),
                family=str(e["family"]),
                seed=int(e["seed"]),
                difficulty=int(e["difficulty"]),
                messages=list(e["messages"]),
                scorecard=sc,
                exec_ok=bool(e["exec_ok"]),
                format_ok=bool(e["format_ok"]),
                reward=float(e["reward"]),
                process_score=e.get("process_score"),
                prompt_text=str(e.get("prompt_text") or fallback_prompt),
            )
        )
    return prompt_msgs, eps


def _load_existing_raw(raw_out: Path) -> tuple[set[tuple[str, int, int]], list[dict[str, Any]]]:
    if not raw_out.exists():
        return set(), []
    done: set[tuple[str, int, int]] = set()
    rows: list[dict[str, Any]] = []
    for line in raw_out.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(row)
        eps = row.get("episodes") or []
        if eps:
            fam = str(row.get("family") or eps[0]["family"])
            seed = int(row.get("seed") if "seed" in row else eps[0]["seed"])
            diff = int(row.get("difficulty") if "difficulty" in row else eps[0]["difficulty"])
            done.add((fam, seed, diff))
    return done, rows


async def _collect_local(
    tasks: list[tuple[str, int, int]],
    *,
    model: str,
    base_url: str,
    api_key: str,
    group_size: int,
    raw_out: Path,
    concurrency: int = 6,
    gym_commit: str = "unknown",
) -> list[dict[str, Any]]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    sem = asyncio.Semaphore(max(1, concurrency))
    lock = asyncio.Lock()
    rows: list[dict[str, Any]] = []

    with raw_out.open("a", encoding="utf-8") as fh:
        async def _worker(fam: str, seed: int, diff: int) -> dict[str, Any] | None:
            try:
                async with sem:
                    prompt_msgs, episodes = await run_rollout_group(
                        client,
                        model,
                        fam,
                        seed=seed,
                        difficulty=diff,
                        group_size=group_size,
                    )
            except Exception as exc:
                print(f"Warning: skipping failed rollout group ({fam}, seed={seed}, d={diff}): {exc}", flush=True)
                return None
            row = {
                "family": fam,
                "seed": seed,
                "difficulty": diff,
                "teacher_model": model,
                "gym_commit": gym_commit,
                "prompt": prompt_msgs,
                "episodes": [ep.to_dict() for ep in episodes],
            }
            async with lock:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                rows.append(row)
            return row

        await asyncio.gather(*[_worker(fam, seed, diff) for fam, seed, diff in tasks])
    return rows


def _collect_modal(
    tasks: list[tuple[str, int, int]],
    *,
    model: str,
    base_url: str,
    api_key_env: str,
    api_key_value: str,
    group_size: int,
    raw_out: Path,
    gym_commit: str = "unknown",
) -> list[dict[str, Any]]:
    import modal
    import modal_app

    secret = modal.Secret.from_dict({api_key_env: api_key_value})
    remote_fn = modal_app.rollout_group_remote.with_options(secrets=[secret])
    calls = [
        (model, base_url, api_key_env, fam, seed, diff, group_size)
        for fam, seed, diff in tasks
    ]
    rows: list[dict[str, Any]] = []
    with modal_app.app.run(), raw_out.open("a", encoding="utf-8") as fh:
        for (fam, seed, diff), res in zip(tasks, remote_fn.starmap(calls, return_exceptions=True)):
            if isinstance(res, BaseException):
                print(f"Warning: skipping failed Modal rollout ({fam}, seed={seed}, d={diff}): {res}", flush=True)
                continue
            row = {
                "family": fam,
                "seed": seed,
                "difficulty": diff,
                "teacher_model": model,
                "gym_commit": gym_commit,
                "prompt": res["prompt"],
                "episodes": res["episodes"],
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Collect WeightSpaceGym SFT or Offline GRPO trajectories via Modal or locally.")
    ap.add_argument("--mode", choices=("sft", "grpo"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"))
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--families", nargs="+", default=["all"])
    ap.add_argument("--seeds-per-family", type=int, default=20)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--difficulties", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--raw-out", type=Path, required=True)
    ap.add_argument("--export-out", type=Path, required=True)
    ap.add_argument("--min-wss", type=float, default=0.85)
    ap.add_argument("--curriculum-from", type=Path, default=None)
    ap.add_argument("--bump-difficulty", action="store_true")
    ap.add_argument("--local", action="store_true", help="Run locally instead of dispatching to Modal.")
    ap.add_argument("--concurrency", type=int, default=6, help="Max concurrent task groups in --local mode.")

    args = ap.parse_args(argv)
    api_key = os.environ[args.api_key_env]
    args.raw_out.parent.mkdir(parents=True, exist_ok=True)

    if args.curriculum_from is not None:
        all_tasks = select_curriculum_tasks(args.curriculum_from, bump_difficulty=args.bump_difficulty)
    else:
        selected = list_families() if args.families == ["all"] else args.families
        all_tasks = [
            (fam, args.seed_offset + i, diff)
            for fam in selected
            for diff in args.difficulties
            for i in range(args.seeds_per_family)
        ]

    done, existing_rows = _load_existing_raw(args.raw_out)
    pending = [t for t in all_tasks if t not in done]
    print(f"Total tasks: {len(all_tasks)}, already collected: {len(done)}, pending: {len(pending)}")

    gym_commit = _git_short_commit()
    new_rows: list[dict[str, Any]] = []
    if pending:
        if args.local:
            new_rows = asyncio.run(
                _collect_local(
                    pending,
                    model=args.model,
                    base_url=args.base_url,
                    api_key=api_key,
                    group_size=args.group_size,
                    raw_out=args.raw_out,
                    concurrency=args.concurrency,
                    gym_commit=gym_commit,
                )
            )
        else:
            new_rows = _collect_modal(
                pending,
                model=args.model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                api_key_value=api_key,
                group_size=args.group_size,
                raw_out=args.raw_out,
                gym_commit=gym_commit,
            )

    all_rows = existing_rows + new_rows
    grouped = [_row_to_episodes(r) for r in all_rows]
    if args.mode == "sft":
        flat = [ep for _, eps in grouped for ep in eps]
        stats = export_sft_jsonl(
            flat,
            args.export_out,
            system_prompt=SYSTEM_PROMPT,
            min_wss=args.min_wss,
            provenance={"teacher_model": args.model, "gym_commit": gym_commit},
        )
    else:
        stats = export_offline_grpo_jsonl(grouped, args.export_out, drop_zero_std=True)
    print(f"Exported ({args.mode}) -> {args.export_out}: {json.dumps(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
