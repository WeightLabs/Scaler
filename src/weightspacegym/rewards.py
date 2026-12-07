"""Composite dense RL reward with an optional process score."""

from __future__ import annotations

import math

from .types import Scorecard


def compute_reward(
    scorecard: Scorecard,
    exec_ok: bool,
    format_ok: bool,
    process_score: float | None = None,
) -> float:
    """Compute dense scalar RL reward in [0, 1] without paying free points for non-solutions.

    Requires `wss > 0.05` before granting execution/formatting credit so failing or noop
    runs yield `0.0`.
    """
    raw_wss = float(scorecard.wss) if scorecard.wss is not None else 0.0
    wss = float(max(0.0, min(1.0, raw_wss))) if math.isfinite(raw_wss) else 0.0
    if wss <= 0.05:
        return 0.0
    exec_fmt = 0.5 * float(bool(exec_ok)) + 0.5 * float(bool(format_ok))
    if process_score is not None:
        raw_proc = float(process_score)
        proc = float(max(0.0, min(1.0, raw_proc))) if math.isfinite(raw_proc) else 0.0
        return round(0.80 * wss + 0.10 * exec_fmt + 0.10 * proc, 6)
    return round(0.90 * wss + 0.10 * exec_fmt, 6)

