"""Text-only SFT and Offline GRPO dataset exporters."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

from .types import EpisodeResult

_PATH_REDACT_RE = re.compile(r"(/Users/[^/\s\"']+|/home/[^/\s\"']+|/private/tmp/[^/\s\"']+)")


def _redact_paths(text: str) -> str:
    return _PATH_REDACT_RE.sub("<workspace>", text)


def _sanitize_text_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Ensure every message has plain string role + content and no host user paths."""
    cleaned: list[dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content)
        cleaned.append({"role": role, "content": _redact_paths(content)})
    return cleaned


def _has_turn_errors(msgs: list[dict[str, str]]) -> bool:
    for m in msgs:
        role = m.get("role")
        txt = m.get("content", "")
        if role == "assistant" and not txt.strip():
            return True
        if role == "user" and (
            "[exec_ok=False" in txt
            or "No <python>" in txt
            or "No ```python block found" in txt
            or "hit the output token limit" in txt
        ):
            return True
    return False


def _uses_legacy_python_tags(msgs: list[dict[str, str]]) -> bool:
    for m in msgs:
        if m.get("role") == "assistant":
            txt = m.get("content", "")
            if ("<python>" in txt or "</python>" in txt) and "```" not in txt:
                return True
    return False


def export_sft_jsonl(
    episodes: Iterable[EpisodeResult],
    out_path: Path,
    *,
    system_prompt: str | None = None,
    min_wss: float = 0.85,
    require_clean_turns: bool = True,
    max_per_task: int = 2,
    reject_legacy_tags: bool = True,
    reasoning_effort: str | None = "none",
    provenance: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Write text-only SFT JSONL keeping verified high-WSS trajectories with task prompt included."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    skipped = 0
    per_task_counts: dict[str, int] = {}
    uses_fenced_prompt = bool(system_prompt and "```python" in system_prompt)
    with out_path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            if not ep.exec_ok or not ep.format_ok or ep.scorecard.wss < min_wss:
                skipped += 1
                continue
            if max_per_task > 0 and per_task_counts.get(ep.task_id, 0) >= max_per_task:
                skipped += 1
                continue
            msgs = _sanitize_text_messages(ep.messages)
            if require_clean_turns and _has_turn_errors(msgs):
                skipped += 1
                continue
            if reject_legacy_tags and uses_fenced_prompt and _uses_legacy_python_tags(msgs):
                skipped += 1
                continue
            # Ensure task prompt user turn is always present before the first assistant turn
            if not msgs or msgs[0]["role"] != "user":
                if not ep.prompt_text.strip():
                    skipped += 1
                    continue
                msgs = [{"role": "user", "content": _redact_paths(ep.prompt_text)}, *msgs]
            if system_prompt:
                msgs = [{"role": "system", "content": system_prompt}, *msgs]
            row: dict[str, Any] = {
                "task_id": ep.task_id,
                "family": ep.family,
                "wss": ep.scorecard.wss,
                "messages": msgs,
            }
            if reasoning_effort is not None:
                row["reasoning_effort"] = reasoning_effort
            if provenance:
                row["provenance"] = dict(provenance)
            fh.write(json.dumps(row) + "\n")
            per_task_counts[ep.task_id] = per_task_counts.get(ep.task_id, 0) + 1
            kept += 1
    return {"written": kept, "skipped": skipped}


def export_offline_grpo_jsonl(
    grouped_episodes: Iterable[tuple[list[dict[str, str]], list[EpisodeResult]]],
    out_path: Path,
    *,
    drop_zero_std: bool = True,
    min_group_size: int = 2,
    assistant_only: bool = True,
) -> dict[str, int]:
    """Write Offline GRPO JSONL (`prompt`, `completions`, `rewards`).

    Because the Offline GRPO trainer tokenizes all roles inside `completions` without masking user
    turns, `assistant_only=True` restricts completions strictly to assistant-turn text so
    sandbox stdout/stderr is never trained on as policy output.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    dropped_zero_std = 0
    dropped_small = 0
    dropped_multiturn = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for prompt_msgs, group in grouped_episodes:
            filtered = list(group)
            if assistant_only:
                single_turn = []
                for ep in filtered:
                    asst_only = [m for m in _sanitize_text_messages(ep.messages) if m["role"] == "assistant"]
                    # Keep episodes whose outcome came from turn-1 assistant output (no intermediate sandbox user obs)
                    has_user_obs = any(m.get("role") == "user" for m in ep.messages[:-1])
                    if not has_user_obs and asst_only:
                        single_turn.append((ep, [asst_only[0]]))
                    elif len(ep.messages) == 2 and ep.messages[0].get("role") == "assistant" and ep.messages[1].get("role") == "user":
                        # 1-turn execution ending in final observation
                        single_turn.append((ep, [asst_only[0]]))
                if len(single_turn) < min_group_size:
                    dropped_multiturn += 1
                    continue
                filtered = [ep for ep, _ in single_turn]
                completions = [comp for _, comp in single_turn]
            else:
                if len(filtered) < min_group_size:
                    dropped_small += 1
                    continue
                completions = [_sanitize_text_messages(ep.messages) for ep in filtered]

            rewards = [float(ep.reward) for ep in filtered]
            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            if drop_zero_std and math.sqrt(var_r) < 1e-6:
                dropped_zero_std += 1
                continue

            prompt = _sanitize_text_messages(prompt_msgs)
            fh.write(
                json.dumps(
                    {
                        "prompt": prompt,
                        "completions": completions,
                        "rewards": rewards,
                        "task_id": filtered[0].task_id,
                        "family": filtered[0].family,
                    }
                )
                + "\n"
            )
            written += 1

    return {
        "written": written,
        "dropped_zero_std": dropped_zero_std,
        "dropped_small_group": dropped_small,
        "dropped_multiturn_for_assistant_only": dropped_multiturn,
    }
