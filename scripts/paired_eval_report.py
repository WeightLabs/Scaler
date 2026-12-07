# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
"""Task-paired statistical comparison between two WeightSpaceGym evaluation JSONL logs."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from weightspacegym import make_task

_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120,
    17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _t_crit(df: int) -> float:
    return 0.0 if df <= 0 else _T_CRIT_95.get(df, 1.96)


def _load_by_task(path: Path) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(r)
    return by_task, rows


def paired_summary(baseline_path: Path, candidate_path: Path, *, seed: int = 42, n_boot: int = 10000) -> dict[str, Any]:
    base_map, base_rows = _load_by_task(baseline_path)
    cand_map, cand_rows = _load_by_task(candidate_path)
    shared = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not shared:
        raise ValueError("No shared task_ids between baseline and candidate JSONL files")

    diffs: list[float] = []
    base_means: list[float] = []
    cand_means: list[float] = []
    by_fam: dict[str, list[float]] = defaultdict(list)
    by_sub: dict[str, list[float]] = defaultdict(list)

    for tid in shared:
        br = base_map[tid]
        cr = cand_map[tid]
        bm = sum(float(r["scorecard"]["wss"]) for r in br) / len(br)
        cm = sum(float(r["scorecard"]["wss"]) for r in cr) / len(cr)
        d = cm - bm
        base_means.append(bm)
        cand_means.append(cm)
        diffs.append(d)
        fam = str(cr[0]["family"])
        by_fam[fam].append(d)
        _, oracle = make_task(fam, seed=int(cr[0]["seed"]), difficulty=int(cr[0]["difficulty"]))
        by_sub[oracle.subtask].append(d)

    n = len(diffs)
    arr = np.asarray(diffs, dtype=np.float64)
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    hw_t = float(_t_crit(n - 1) * sd_d / math.sqrt(n)) if n > 1 else 0.0
    ci_t = [round(mean_d - hw_t, 4), round(mean_d + hw_t, 4)]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    ci_boot = [round(float(np.quantile(boot_means, 0.025)), 4), round(float(np.quantile(boot_means, 0.975)), 4)]

    def _row_stats(rows: list[dict[str, Any]], t_means: list[float]) -> dict[str, Any]:
        solved = sum(1 for r in rows if float(r["scorecard"]["wss"]) >= 0.85)
        tm = float(np.mean(t_means))
        tsd = float(np.std(t_means, ddof=1)) if len(t_means) > 1 else 0.0
        thw = float(_t_crit(len(t_means) - 1) * tsd / math.sqrt(len(t_means))) if len(t_means) > 1 else 0.0
        return {
            "episodes": len(rows),
            "unique_tasks": len(t_means),
            "solved_085": solved,
            "solve_rate": round(solved / max(1, len(rows)), 4),
            "mean_wss": round(tm, 4),
            "ci95_t": [max(0.0, round(tm - thw, 4)), min(1.0, round(tm + thw, 4))],
        }

    def _group_stats(grouped: dict[str, list[float]]) -> dict[str, Any]:
        out = {}
        for k, vals in sorted(grouped.items()):
            nk = len(vals)
            mk = float(np.mean(vals))
            sdk = float(np.std(vals, ddof=1)) if nk > 1 else 0.0
            hwk = float(_t_crit(nk - 1) * sdk / math.sqrt(nk)) if nk > 1 else 0.0
            out[k] = {"n_tasks": nk, "mean_diff": round(mk, 4), "ci95_t": [round(mk - hwk, 4), round(mk + hwk, 4)]}
        return out

    shared_set = set(shared)
    shared_base_rows = [r for r in base_rows if str(r["task_id"]) in shared_set]
    shared_cand_rows = [r for r in cand_rows if str(r["task_id"]) in shared_set]

    return {
        "shared_tasks": n,
        "baseline": _row_stats(shared_base_rows, base_means),
        "candidate": _row_stats(shared_cand_rows, cand_means),
        "paired_diff": {
            "mean": round(mean_d, 4),
            "std": round(sd_d, 4),
            "ci95_t": ci_t,
            "ci95_bootstrap": ci_boot,
            "excludes_zero": bool((ci_t[0] > 0.0 or ci_t[1] < 0.0) and (ci_boot[0] > 0.0 or ci_boot[1] < 0.0)),
        },
        "per_family_diff": _group_stats(by_fam),
        "per_subtask_diff": _group_stats(by_sub),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compute task-paired Student-t and bootstrap comparison of two eval JSONLs.")
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    print(json.dumps(paired_summary(args.baseline, args.candidate, seed=args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
