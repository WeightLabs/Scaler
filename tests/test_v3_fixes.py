"""Regression tests for V3.2 paired stats filtering, parameterized turn prompts, and finish attribution."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from weightspacegym.rollout import SYSTEM_PROMPT, make_system_prompt


def _load_script(name: str, rel_path: str):
    script_path = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_paired_summary_filters_rows_to_shared_tasks(tmp_path: Path) -> None:
    paired_mod = _load_script("wsg_paired_report_test", "scripts/paired_eval_report.py")

    def row(fam: str, seed: int, wss: float) -> dict:
        return {
            "task_id": f"{fam}_{seed}_d1_open",
            "family": fam,
            "seed": seed,
            "difficulty": 1,
            "scorecard": {"wss": wss},
        }

    # Baseline has 2 shared tasks (0, 1) plus 2 unshared tasks (2, 3) that must not enter baseline stats.
    base_rows = [
        row("closed_form_edit", 0, 1.0),
        row("closed_form_edit", 1, 0.0),
        row("closed_form_edit", 2, 0.0),
        row("closed_form_edit", 3, 0.0),
    ]
    cand_rows = [
        row("closed_form_edit", 0, 1.0),
        row("closed_form_edit", 1, 1.0),
    ]
    base_p = tmp_path / "base.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    base_p.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    cand_p.write_text("\n".join(json.dumps(r) for r in cand_rows) + "\n", encoding="utf-8")

    summary = paired_mod.paired_summary(base_p, cand_p)
    assert summary["shared_tasks"] == 2
    assert summary["baseline"]["episodes"] == 2
    assert summary["baseline"]["unique_tasks"] == 2
    assert summary["baseline"]["solved_085"] == 1
    assert summary["baseline"]["solve_rate"] == 0.5
    assert summary["baseline"]["mean_wss"] == 0.5
    assert summary["candidate"]["episodes"] == 2
    assert summary["candidate"]["solved_085"] == 2
    assert summary["paired_diff"]["mean"] == 0.5


def test_make_system_prompt_and_microbatch_finish_events() -> None:
    assert make_system_prompt(5) == SYSTEM_PROMPT
    assert "up to 10 turns" in make_system_prompt(10)

    eval_mod = _load_script("wsg_eval_inkling_test", "scripts/eval_inkling_hf.py")
    assert len(eval_mod._code_sha256()) == 16

    dummy_base = SimpleNamespace(model="dummy", complete_batch=lambda prompts, **kw: [])
    client = eval_mod.MicroBatchedClient(dummy_base, max_turns=2, break_repeat_loops=True)
    try:
        r_loop = client.complete(
            "",
            [
                {"role": "user", "content": "Solve task X"},
                {"role": "assistant", "content": "print(1)"},
                {"role": "user", "content": "err"},
                {"role": "assistant", "content": "print(1)"},
            ],
        )
        assert r_loop.text == '{"type": "finish"}'
        r_cap = client.complete(
            "",
            [
                {"role": "user", "content": "Solve task Y"},
                {"role": "assistant", "content": "step 1"},
                {"role": "user", "content": "ok"},
                {"role": "assistant", "content": "step 2"},
                {"role": "user", "content": "ok"},
            ],
        )
        assert r_cap.text == '{"type": "finish"}'
    finally:
        client.close()

    # For r_cap len(assistant_msgs)==2 triggers turn_cap first; r_loop also had len==2 so check loop separately.
    dummy_base2 = SimpleNamespace(model="dummy", complete_batch=lambda prompts, **kw: [])
    client2 = eval_mod.MicroBatchedClient(dummy_base2, max_turns=40, break_repeat_loops=True)
    try:
        client2.complete(
            "",
            [
                {"role": "user", "content": "Solve task Z"},
                {"role": "assistant", "content": "same reply"},
                {"role": "user", "content": "err"},
                {"role": "assistant", "content": "same reply"},
            ],
        )
    finally:
        client2.close()
    assert client.finish_events[0]["source"] == "turn_cap"
    assert client2.finish_events == [
        {"source": "loop_breaker", "turns": 2, "first_user_prefix": "Solve task Z"}
    ]
