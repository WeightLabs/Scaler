"""Multi-turn rollout collector using OpenAI-compatible inference + isolated WeightSpaceGym sandboxes."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from .registry import grade_submission, make_task
from .rewards import compute_reward
from .sandbox import EpisodeSandbox
from .types import EpisodeResult, Regime, Submission

def make_system_prompt(max_turns: int = 5) -> str:
    """Return the system prompt aligned to `max_turns` execution turns."""
    return (
        "You are a Weight-Space Programming engineer working in an isolated workspace with Python stdlib and NumPy installed (`scipy` and `torch` are NOT installed). "
        f"You have up to {int(max_turns)} turns (15s timeout per execution). Each turn, reply with one fenced ```python code block (if you include multiple blocks, ONLY the first fenced ```python block runs; each block runs in a fresh stateless Python subprocess, so always re-import `numpy`/`json` and reload files in every block; only files on disk persist between turns):\n"
        "1. First inspect all `.npz` and `.json` files in the workspace to print exact keys, shapes, and schema before assuming tensor layout (linear layers use `(out_features, in_features)` layout so `y = x @ W.T + b`).\n"
        "2. Compute exact gauge-invariant diagnostics, singular-value spectra, or closed-form algebraic updates in pure NumPy (avoid blind heuristic edits).\n"
        "3. Before finishing, run a self-verification check on local probe/clean data (clean classification accuracy with `argmax(logits, axis=-1) == y`, MSE, rank, or spectral radius) and inspect saved array shapes.\n"
        "4. Save repaired/edited arrays to `edited_weights.npz` whenever edits/outputs are required, and write `submission.json` (`verdict`, `localized_layer`, `localized_indices`, `metrics`) using the exact `verdict` string requested in the prompt.\n"
        'You will see stdout/stderr after each execution. Once `submission.json` is written and verified cleanly, reply with `{"type": "finish"}` (with no code block).'
    )


SYSTEM_PROMPT = make_system_prompt(5)

_PY_BLOCK_RE = re.compile(r"<python>\s*(.*?)\s*</python>", re.DOTALL | re.IGNORECASE)
_FENCED_PY_RE = re.compile(r"```(?:python3?|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCED_BARE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_FENCED_OPEN_RE = re.compile(r"```(?:python3?|py)\s*\n", re.IGNORECASE)


def is_finish_reply(text: str, *, whole: bool = True) -> bool:
    """Return True if a non-truncated non-code reply signals completion (`{\"type\": \"finish\"}` or terminal `DONE`)."""
    if not whole or "```" in text or "<python>" in text.lower():
        return False
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        depth = 0
        for j in range(start, len(text)):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : j + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict) and obj.get("type") == "finish":
                        return True
                    break
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.upper() in ("DONE", "DONE."):
        return True
    last_line = next((ln.strip().upper() for ln in reversed(stripped.splitlines()) if ln.strip()), "")
    return last_line in ("DONE", "DONE.")


def extract_python_block(text: str, *, whole: bool = True) -> str | None:
    m_fenced = _FENCED_PY_RE.search(text)
    if m_fenced:
        return m_fenced.group(1)
    m_tag = _PY_BLOCK_RE.search(text)
    if m_tag:
        return m_tag.group(1)
    m_bare = _FENCED_BARE_RE.search(text)
    if m_bare:
        cand = m_bare.group(1)
        if any(tok in cand for tok in ("import ", "np.", "numpy", "json", "print(", "=")):
            return cand
    if whole:
        m_open = _FENCED_OPEN_RE.search(text)
        if m_open:
            return text[m_open.end() :].strip()
    return None


async def run_single_episode(
    client: Any,
    model: str,
    family: str,
    seed: int,
    difficulty: int = 2,
    regime: Regime = "open",
    *,
    max_turns: int = 5,
    max_tokens: int = 2048,
    temperature: float = 0.7,
    teacher_style_suffix: str | None = None,
) -> EpisodeResult:
    spec, oracle = make_task(family, seed=seed, difficulty=difficulty, regime=regime)
    sys_prompt = make_system_prompt(max_turns)
    prompt_msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": spec.prompt},
    ]
    api_sys_prompt = f"{sys_prompt}\n\n{teacher_style_suffix}" if teacher_style_suffix else sys_prompt
    convo = list(prompt_msgs)
    completion_msgs: list[dict[str, str]] = []
    last_exec_ok = False

    with EpisodeSandbox(spec) as sb:
        for _ in range(max_turns):
            model_name = model.split("/")[-1]
            api_messages = [{"role": "system", "content": api_sys_prompt}, *convo[1:]]
            if model_name.startswith(("o1", "o3", "o4", "gpt-5")):
                resp = await client.chat.completions.create(
                    model=model,
                    messages=api_messages,
                    reasoning_effort="low",
                    max_completion_tokens=16384,
                )
            else:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=api_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            assistant_text = resp.choices[0].message.content or ""
            finish_reason = getattr(resp.choices[0], "finish_reason", None)
            msg_a = {"role": "assistant", "content": assistant_text}
            convo.append(msg_a)
            completion_msgs.append(msg_a)

            whole_reply = finish_reason != "length"
            code = extract_python_block(assistant_text, whole=whole_reply)
            if code is None:
                if is_finish_reply(assistant_text, whole=whole_reply) or (whole_reply and sb.finalize()[1]):
                    break
                if finish_reason == "length":
                    obs = (
                        "Your previous reply hit the output token limit before closing the Python code block. "
                        "Emit a concise, self-contained ```python block."
                    )
                else:
                    obs = (
                        'No ```python block found. Reply with a fenced ```python block to inspect files '
                        'and write submission.json, or {"type": "finish"} once verified.'
                    )
            else:
                res = sb.run_code(code)
                last_exec_ok = res.exec_ok
                obs = (
                    f"[exec_ok={res.exec_ok} format_ok={res.format_ok} wall_ms={res.wall_ms}]\n"
                    f"STDOUT:\n{res.stdout or '(empty)'}\nSTDERR:\n{res.stderr or '(empty)'}"
                )
            msg_u = {"role": "user", "content": obs}
            convo.append(msg_u)
            completion_msgs.append(msg_u)

        sub, format_ok = sb.finalize()

    sc = grade_submission(oracle, sub if sub is not None else Submission())
    proc = None
    reward = compute_reward(sc, exec_ok=last_exec_ok, format_ok=format_ok, process_score=proc)
    return EpisodeResult(
        task_id=spec.task_id,
        family=family,
        seed=seed,
        difficulty=difficulty,
        messages=completion_msgs,
        scorecard=sc,
        exec_ok=last_exec_ok,
        format_ok=format_ok,
        reward=reward,
        process_score=proc,
        prompt_text=spec.prompt,
    )


async def run_rollout_group(
    client: Any,
    model: str,
    family: str,
    seed: int,
    difficulty: int = 2,
    group_size: int = 8,
    *,
    max_turns: int = 5,
    max_tokens: int = 2048,
    temperature: float = 0.8,
    teacher_style_suffix: str | None = None,
) -> tuple[list[dict[str, str]], list[EpisodeResult]]:
    spec, _ = make_task(family, seed=seed, difficulty=difficulty)
    prompt_msgs = [
        {"role": "system", "content": make_system_prompt(max_turns)},
        {"role": "user", "content": spec.prompt},
    ]
    episodes = await asyncio.gather(
        *[
            run_single_episode(
                client,
                model,
                family,
                seed,
                difficulty,
                max_turns=max_turns,
                max_tokens=max_tokens,
                temperature=temperature,
                teacher_style_suffix=teacher_style_suffix,
            )
            for _ in range(group_size)
        ]
    )
    return prompt_msgs, list(episodes)
