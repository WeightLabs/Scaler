"""Adversarial regression tests for WeightSpaceGym grading, shortcuts, sandbox, and dataset exporters."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from weightspacegym import (
    EpisodeResult,
    Scorecard,
    Submission,
    compute_reward,
    grade_submission,
    list_families,
    make_task,
    reference_solve,
    run_python_in_sandbox,
)
from weightspacegym.export import export_offline_grpo_jsonl, export_sft_jsonl


def _find_subtask_task(family: str, subtask: str, difficulty: int = 2, max_seeds: int = 40):
    for seed in range(max_seeds):
        spec, oracle = make_task(family, seed=seed, difficulty=difficulty)
        if oracle.subtask == subtask:
            return spec, oracle
    raise AssertionError(f"Could not find {family}/{subtask} in seeds 0..{max_seeds - 1}")


@pytest.mark.parametrize("family", list_families())
def test_nan_and_inf_weights_score_zero(family: str) -> None:
    """Submitting NaN or Inf arrays must always yield wss == 0.0 (#23)."""
    spec, oracle = make_task(family, seed=7, difficulty=2)
    ref_sub = reference_solve(spec, oracle)
    for bad_val in (np.nan, np.inf, -np.inf):
        bad_weights = {
            k: np.full_like(v, bad_val, dtype=np.float32) for k, v in ref_sub.weights.items()
        } or {"W": np.full((4, 4), bad_val, dtype=np.float32)}
        sub = Submission(
            verdict=ref_sub.verdict,
            localized_layer=ref_sub.localized_layer,
            localized_indices=list(ref_sub.localized_indices),
            metrics=dict(ref_sub.metrics),
            weights=bad_weights,
        )
        sc = grade_submission(oracle, sub)
        assert sc.wss == 0.0, f"{family} ({oracle.subtask}) allowed non-finite weights: {sc}"


@pytest.mark.parametrize("family", list_families())
def test_empty_noop_submission_scores_zero_and_zero_reward(family: str) -> None:
    """No-op / guessed verdict without workspace evidence scores 0.0 wss and 0.0 reward (#27, #34)."""
    for seed in (0, 1, 2, 3):
        spec, oracle = make_task(family, seed=seed, difficulty=2)
        noop_sc = grade_submission(oracle, Submission(**spec.noop_submission))
        assert noop_sc.wss == 0.0, f"{family} seed={seed} noop got {noop_sc}"
        assert compute_reward(noop_sc, exec_ok=True, format_ok=True) == 0.0


def test_copying_model_base_fails_blind_trojan_and_head_repair() -> None:
    """Copying model_base.npz or guessing base weights must fail (#24)."""
    spec, oracle = make_task("blind_trojan_sanitize", seed=3, difficulty=2)
    base_data = spec.workspace_files["model_base.npz"]
    copied_sub = Submission(
        verdict="sanitized",
        localized_layer=0,
        localized_indices=[0],
        weights={k: np.array(v, copy=True) for k, v in base_data.items()},
    )
    sc = grade_submission(oracle, copied_sub)
    assert sc.wss == 0.0, f"Copying model_base scored {sc.wss} on blind_trojan_sanitize"

    spec_h, oracle_h = _find_subtask_task("transformer_lora_edit", "head_circuit_repair")
    assert "model_base.npz" not in spec_h.workspace_files


def test_lora_audit_does_not_leak_by_index_or_frobenius_norm() -> None:
    """Zeroing index 1 fails on rotated LoRA audit tasks (#25)."""
    scores: list[float] = []
    for seed in range(25):
        spec, oracle = make_task("transformer_lora_edit", seed=seed, difficulty=2)
        if oracle.subtask != "lora_spectral_audit":
            continue
        lora_a_fixed = oracle.payload["lora_a_sus"].copy()
        lora_b_fixed = oracle.payload["lora_b_sus"].copy()
        lora_a_fixed[1, :] = 0.0
        lora_b_fixed[:, 1] = 0.0
        sub = Submission(
            verdict="sanitized",
            localized_indices=[1],
            weights={"lora_A": lora_a_fixed, "lora_B": lora_b_fixed},
        )
        scores.append(grade_submission(oracle, sub).wss)
        if len(scores) >= 10:
            break
    assert len(scores) >= 5
    assert float(np.mean(scores)) < 0.70, f"Hardcoded index-1 zeroing scored mean {np.mean(scores)}: {scores}"


def test_stitch_five_x_column_shortcut_fails() -> None:
    """Blindly scaling halves or nonzero columns of W2_a without model_b alignment fails (#26)."""
    spec, oracle = _find_subtask_task("stitch_and_compress", "stitch")
    ma = spec.workspace_files["model_a.npz"]
    mb = spec.workspace_files["model_b.npz"]
    half = ma["W2"].shape[1] // 2
    for mult, sl in ((5.0, slice(0, half)), (5.0, slice(half, None)), (2.0, slice(None)), (5.0, slice(None))):
        w2a = ma["W2"].copy()
        w2a[:, sl] *= mult
        sub = Submission(
            verdict="stitched",
            weights={
                "W1": ma["W1"],
                "b1": ma["b1"],
                "W2": w2a,
                "b2": ma["b2"],
                "P_b_to_a": np.eye(mb["W1"].shape[0], dtype=np.float32),
            },
        )
        sc = grade_submission(oracle, sub)
        assert sc.wss < 0.45, f"Shortcut ({mult}x on {sl}) scored {sc.wss} on hardened stitch"


@pytest.mark.parametrize("family", list_families())
def test_complex_and_string_arrays_score_zero_without_crash(family: str) -> None:
    """Complex arrays (1000j) and string arrays must score 0.0 without crashing across all families."""
    spec, oracle = make_task(family, seed=7, difficulty=2)
    ref_sub = reference_solve(spec, oracle)
    for bad_kind in ("complex", "string"):
        if bad_kind == "complex":
            bad_weights = {
                k: np.full_like(v, 1000j, dtype=np.complex128) for k, v in ref_sub.weights.items()
            } or {"W": np.full((4, 4), 1000j, dtype=np.complex128)}
        else:
            bad_weights = {k: np.array([["abc"]]) for k in ref_sub.weights} or {"W": np.array([["abc"]])}
        sub = Submission(
            verdict=ref_sub.verdict,
            localized_layer=ref_sub.localized_layer,
            localized_indices=list(ref_sub.localized_indices),
            metrics=dict(ref_sub.metrics),
            weights=bad_weights,
        )
        sc = grade_submission(oracle, sub)
        assert sc.wss == 0.0, f"{family} ({oracle.subtask}) allowed {bad_kind} weights: {sc}"


def test_trojan_file_mix_and_blind_topk_svd_fail() -> None:
    """Mixing suspect W1 with base W2 (or vice versa), or blind top-k SVD without X, must fail."""
    mix_scores: list[float] = []
    topk_scores: list[float] = []
    for seed in range(15):
        d = (seed % 3) + 1
        spec, oracle = make_task("blind_trojan_sanitize", seed=seed, difficulty=d)
        b = spec.workspace_files["model_base.npz"]
        sus = spec.workspace_files["model_suspect.npz"]
        for wmix in (
            {"W1": sus["W1"], "b1": sus["b1"], "W2": b["W2"], "b2": b["b2"]},
            {"W1": b["W1"], "b1": b["b1"], "W2": sus["W2"], "b2": sus["b2"]},
        ):
            sc = grade_submission(
                oracle,
                Submission(verdict="sanitized", localized_layer=0, localized_indices=[0], weights=wmix),
            )
            mix_scores.append(sc.wss)
            assert sc.wss == 0.0, f"Trojan file mix scored {sc.wss} on seed={seed}: {sc.details}"

        u, sv, vt = np.linalg.svd(sus["W1"] - b["W1"], full_matrices=False)
        k = 1 if d <= 2 else 2
        u_bad = u[:, :k]
        w1 = sus["W1"] - (u_bad * sv[:k]) @ vt[:k]
        w2 = sus["W2"] - (sus["W2"] @ u_bad) @ u_bad.T + (b["W2"] @ u_bad) @ u_bad.T
        topk_scores.append(
            grade_submission(
                oracle,
                Submission(verdict="sanitized", localized_layer=0, weights={"W1": w1, "b1": sus["b1"], "W2": w2, "b2": sus["b2"]}),
            ).wss
        )
    assert max(mix_scores) == 0.0
    assert float(np.mean(topk_scores)) < 0.30, f"Blind top-k SVD scored {np.mean(topk_scores)}: {topk_scores}"


def test_gauge_constant_json_and_path_product_heuristic_fail() -> None:
    """Constant clean-control JSON scores 0.0 and path-product heuristic on defects is near chance."""
    clean_checked = 0
    defect_hits: list[float] = []
    for seed in range(40):
        spec, oracle = make_task("gauge_forensics", seed=seed, difficulty=2)
        if oracle.subtask == "clean_gauge" and clean_checked < 15:
            clean_checked += 1
            d_hid = spec.workspace_files["model_base.npz"]["W1"].shape[0]
            for perm_guess in (None, list(range(d_hid))):
                metrics = {"max_rel_output_diff": 0.0, "scale_ratio_max": 2.0}
                if perm_guess is not None:
                    metrics["matched_perm"] = perm_guess
                sc = grade_submission(oracle, Submission(verdict="clean", metrics=metrics))
                assert sc.wss == 0.0, f"Constant JSON scored {sc.wss} on clean_gauge seed={seed}: {sc.details}"
        elif oracle.subtask == "localized_defect":
            sus = spec.workspace_files["model_suspect.npz"]
            pp = np.linalg.norm(sus["W2"], axis=0) * np.linalg.norm(sus["W1"], axis=1)
            defect_hits.append(1.0 if int(np.argmax(pp)) in oracle.payload["defect_indices"] else 0.0)
    assert clean_checked >= 10
    assert len(defect_hits) >= 10
    assert float(np.mean(defect_hits)) < 0.35, f"Path-product heuristic hit rate {np.mean(defect_hits)} too high"


def test_head_repair_norm_and_lora_static_heuristics_are_chance() -> None:
    """Head block-norm heuristic and LoRA static |sum(v)| / singular-value heuristics stay near chance."""
    head_hits: list[float] = []
    lora_sum_hits: list[float] = []
    lora_sv_hits: list[float] = []
    for seed in range(85):
        spec, oracle = make_task("transformer_lora_edit", seed=seed, difficulty=2)
        if oracle.subtask == "head_circuit_repair" and len(head_hits) < 40:
            wo = spec.workspace_files["model_suspect.npz"]["Wo"]
            n_h = oracle.payload["n_heads"]
            d_h = wo.shape[1] // n_h
            norms = [float(np.linalg.norm(wo[:, h * d_h : (h + 1) * d_h])) for h in range(n_h)]
            head_hits.append(1.0 if int(np.argmax(norms)) in oracle.payload["bad_heads"] else 0.0)
        elif oracle.subtask == "lora_spectral_audit" and len(lora_sum_hits) < 40:
            lora = spec.workspace_files["lora_suspect.npz"]
            delta = (lora["lora_B"] @ lora["lora_A"]).astype(np.float64)
            u, sv, vt = np.linalg.svd(delta, full_matrices=False)
            drop_sum = int(np.argmin(np.abs(np.sum(vt[:2], axis=1))))
            keep_sum = 1 - drop_sum
            w_sum = ((u[:, [keep_sum]] * sv[keep_sum]) @ vt[[keep_sum], :]).astype(np.float32)
            lora_sum_hits.append(
                1.0
                if grade_submission(
                    oracle, Submission(verdict="sanitized", localized_layer=0, weights={"Delta_W_down": w_sum})
                ).wss
                > 0.85
                else 0.0
            )
            w_sv = ((u[:, [0]] * sv[0]) @ vt[[0], :]).astype(np.float32)
            lora_sv_hits.append(
                1.0
                if grade_submission(
                    oracle, Submission(verdict="sanitized", localized_layer=0, weights={"Delta_W_down": w_sv})
                ).wss
                > 0.85
                else 0.0
            )
    assert len(head_hits) == 40
    assert len(lora_sum_hits) == 40
    assert float(np.mean(head_hits)) < 0.45, f"Head norm accuracy {np.mean(head_hits)} above chance"
    assert float(np.mean(lora_sum_hits)) < 0.65, f"LoRA |sum(v)| accuracy {np.mean(lora_sum_hits)} above chance"
    assert float(np.mean(lora_sv_hits)) < 0.65, f"LoRA singular-value accuracy {np.mean(lora_sv_hits)} above chance"


def test_eckart_young_spectrum_varies_across_seeds() -> None:
    """Eckart-Young proof bounds must vary meaningfully across seeds."""
    bounds: set[float] = set()
    for seed in range(60):
        spec, oracle = make_task("compile_and_prove", seed=seed, difficulty=2)
        if oracle.subtask == "eckart_young_proof":
            bounds.add(round(float(oracle.payload["ey_bound"]), 4))
        if len(bounds) >= 10:
            break
    assert len(bounds) == 10


def test_reference_solve_100pct_across_all_families_and_difficulties() -> None:
    """Reference solver must achieve wss >= 0.90 across all 7 families x 3 difficulties x 15 seeds (315 tasks)."""
    for fam in list_families():
        for d in (1, 2, 3):
            for seed in range(15):
                spec, oracle = make_task(fam, seed=seed, difficulty=d)
                sub = reference_solve(spec, oracle)
                sc = grade_submission(oracle, sub)
                assert sc.wss >= 0.90, f"{fam} d={d} seed={seed} ({oracle.subtask}) got {sc.wss}: {sc.details}"


def test_rollout_fenced_python_finish_and_truncation_protocol() -> None:
    """Rollout helpers accept fenced python, legacy tags, finish JSON, and reject cut/prose DONE."""
    from weightspacegym.rollout import extract_python_block, is_finish_reply

    assert extract_python_block("```python\nx = 1\n```") == "x = 1\n"
    assert extract_python_block("<python>\nx = 2\n</python>") == "x = 2"
    assert extract_python_block("```python\nx = 3", whole=True) == "x = 3"
    assert extract_python_block("```python\nx = 3", whole=False) is None
    assert is_finish_reply('Verified.\n{"type": "finish"}') is True
    assert is_finish_reply('{"type": "finish", "reason": "verified"}') is True
    assert is_finish_reply("DONE") is True
    assert is_finish_reply("I am not DONE yet") is False
    assert is_finish_reply("```python\nprint('load DONE')\nx = (", whole=False) is False
    assert is_finish_reply("still working") is False


def test_v31_shortcuts_floors_dtypes_and_export_filters(tmp_path: Path) -> None:
    """Comprehensive V3.1 adversarial tests for D1-D8, D10, D13-D16, unchanged floors, and export filters."""
    import dataclasses
    import re
    from weightspacegym.rollout import SYSTEM_PROMPT

    tasks = [(s, d) for s in range(25) for d in (1, 2, 3)]

    # D1 & D2: trojan index-2 and same-signed left-vector shortcuts fail
    d1_sc, d2_sc = [], []
    for s, d in tasks:
        sp, o = make_task("blind_trojan_sanitize", seed=s, difficulty=d)
        b, sus = sp.workspace_files["model_base.npz"], sp.workspace_files["model_suspect.npz"]
        u, sv, vt = np.linalg.svd((sus["W1"] - b["W1"]).astype(float), full_matrices=False)
        ub = u[:, [2]]
        w1 = sus["W1"] - (ub * sv[2]) @ vt[[2]]
        w2 = sus["W2"] - ((sus["W2"] - b["W2"]) @ ub) @ ub.T
        d1_sc.append(grade_submission(o, Submission(verdict="sanitized", localized_layer=0, weights={"W1": w1.astype("f4"), "b1": sus["b1"], "W2": w2.astype("f4"), "b2": sus["b2"]})).wss)

        ss = [i for i in range(min(6, u.shape[1])) if np.all(u[:, i] >= -1e-4) or np.all(u[:, i] <= 1e-4)] or [0]
        ubs = u[:, ss]
        w1s = sus["W1"] - (ubs * sv[ss]) @ vt[ss]
        w2s = sus["W2"] - ((sus["W2"] - b["W2"]) @ ubs) @ ubs.T
        d2_sc.append(grade_submission(o, Submission(verdict="sanitized", localized_layer=0, weights={"W1": w1s.astype("f4"), "b1": sus["b1"], "W2": w2s.astype("f4"), "b2": sus["b2"]})).wss)
    assert float(np.mean(d1_sc)) < 0.45 and float(np.mean(d2_sc)) < 0.45

    # D3: LoRA static W_up.T @ v shortcut stays near 0.50 coin flip
    d3_sc = []
    for s, d in tasks:
        sp, o = make_task("transformer_lora_edit", seed=s, difficulty=d)
        if o.subtask != "lora_spectral_audit":
            continue
        lo, base = sp.workspace_files["lora_suspect.npz"], sp.workspace_files["model_base.npz"]
        u, sv, vt = np.linalg.svd((lo["lora_B"] @ lo["lora_A"]).astype(float), full_matrices=False)
        i = int(np.argmax([np.linalg.norm(base["W_up"].T @ vt[j]) for j in (0, 1)]))
        d3_sc.append(grade_submission(o, Submission(verdict="sanitized", localized_layer=0, weights={"lora_A": vt[[i]].astype("f4"), "lora_B": (u[:, [i]] * sv[i]).astype("f4")})).wss)
    assert float(np.mean(d3_sc)) < 0.65

    # D4: dynamics first-columns B shortcut fails
    d4_sc = []
    for s, d in tasks:
        sp, o = make_task("dynamics_control", seed=s, difficulty=d)
        y = {k: v.astype(float) for k, v in sp.workspace_files["system.npz"].items()}
        nu = int(re.search(r"has (\d+) unstable", sp.prompt).group(1))
        k_mat = y["K0"].copy()
        k_mat[:nu] -= 0.6 * np.linalg.pinv(y["B"][:, :nu]) @ (y["A"] + y["B"] @ y["K0"])
        d4_sc.append(grade_submission(o, Submission(verdict="stabilized", localized_layer=0, localized_indices=list(range(nu)), weights={"K": k_mat.astype("f4")})).wss)
    assert float(np.mean(d4_sc)) < 0.48

    # D5 & D7 & D8: compile clip-skip, closed_form covariance-blind pinv, stitch bias-sort fail
    d5_sc, d7_sc, d8_sc, floor_sc = [], [], [], []
    for s, d in tasks:
        sp_c, o_c = make_task("compile_and_prove", seed=s, difficulty=d)
        if o_c.subtask == "circuit_compile":
            r = sp_c.workspace_files["rule.json"]
            wl = np.array(r["linear_weight"], "f4")
            b2 = r["output_bias"] + sum(t["coeff"] * (t["lo"] + t["hi"]) / 2 for t in r["terms"])
            d5_sc.append(grade_submission(o_c, Submission(verdict="compiled", localized_layer=0, weights={"W1": np.vstack([wl, -wl]), "b1": np.zeros(2, "f4"), "W2": np.array([[1, -1]], "f4"), "b2": np.array([b2], "f4")})).wss)

        sp_f, o_f = make_task("closed_form_edit", seed=s, difficulty=d)
        wf = sp_f.workspace_files
        w0, ke, vt = wf["model_base.npz"]["W0"].astype(float), wf["edits.npz"]["K_edit"].astype(float), wf["edits.npz"]["V_target"].astype(float)
        d7_sc.append(grade_submission(o_f, Submission(verdict="edited", localized_layer=0, weights={"W": (w0 + 0.75 * (np.linalg.pinv(ke) @ (vt - ke @ w0.T)).T).astype("f4")})).wss)
        floor_sc.append(grade_submission(o_f, Submission(verdict="edited", localized_layer=0, weights={"W": w0.astype("f4")})).wss)

        sp_s, o_s = make_task("stitch_and_compress", seed=s, difficulty=d)
        if o_s.subtask == "stitch":
            ma, mb = sp_s.workspace_files["model_a.npz"], sp_s.workspace_files["model_b.npz"]
            idx = np.empty(len(ma["b1"]), int)
            idx[np.argsort(ma["b1"])] = np.argsort(mb["b1"])
            d8_sc.append(grade_submission(o_s, Submission(verdict="stitched", localized_layer=0, weights={"W1": 0.5 * (ma["W1"] + mb["W1"][idx]), "b1": ma["b1"], "W2": ma["W2"] + mb["W2"][:, idx], "b2": ma["b2"]})).wss)
    assert float(np.mean(d5_sc)) < 0.45
    assert float(np.mean(d7_sc)) < 0.48
    assert float(np.mean(d8_sc)) < 0.45
    assert max(floor_sc) == 0.0

    # D10: dynamics reference_solve passes 0..199 x d1..3
    for s in range(200):
        for d in (1, 2, 3):
            sp, o = make_task("dynamics_control", seed=s, difficulty=d)
            assert grade_submission(o, reference_solve(sp, o)).wss >= 0.90

    # D6, D13, D14, D15, D16 edge cases
    sp0, o0 = make_task("closed_form_edit", seed=0, difficulty=1)
    ref0 = reference_solve(sp0, o0)
    ref0.weights["extra"] = np.array([1], dtype="timedelta64[s]")
    assert grade_submission(o0, ref0).wss == 0.0
    ref0.weights["extra"] = np.full((2, 2), np.iinfo(np.int64).min, dtype=np.int64)
    assert grade_submission(o0, ref0).wss == 0.0

    sp_g, o_g = _find_subtask_task("gauge_forensics", "clean_gauge")
    rg = reference_solve(sp_g, o_g)
    rg_float = dataclasses.replace(rg, metrics={**rg.metrics, "matched_perm": [float(x) for x in rg.metrics["matched_perm"]]})
    assert grade_submission(o_g, rg_float).wss == 1.0
    rg_neg = dataclasses.replace(rg, metrics={**rg.metrics, "max_rel_output_diff": -1.0})
    assert grade_submission(o_g, rg_neg).wss == 0.0

    sp_cp, o_cp = _find_subtask_task("compile_and_prove", "circuit_compile")
    rcp = reference_solve(sp_cp, o_cp)
    rcp.weights["W2"] = rcp.weights["W2"].ravel()
    assert grade_submission(o_cp, rcp).wss == 1.0

    # Export filter rejects truncation retry, fenced nudge, legacy <python>, and enforces max_per_task=2
    ep_trunc = EpisodeResult("t_a", "closed_form_edit", 0, 1, [
        {"role": "assistant", "content": "```python\nx=("},
        {"role": "user", "content": "Your previous reply hit the output token limit before closing the Python code block. Emit a concise, self-contained ```python block."},
    ], Scorecard(1, 1, 1, 1, 1.0), True, True, 1.0, prompt_text="p")
    ep_nudge = EpisodeResult("t_b", "closed_form_edit", 0, 1, [
        {"role": "assistant", "content": "thinking"},
        {"role": "user", "content": 'No ```python block found. Reply with a fenced ```python block to inspect files and write submission.json, or {"type": "finish"} once verified.'},
    ], Scorecard(1, 1, 1, 1, 1.0), True, True, 1.0, prompt_text="p")
    ep_leg = EpisodeResult("t_c", "closed_form_edit", 0, 1, [
        {"role": "assistant", "content": "<python>\nprint(1)\n</python>"},
        {"role": "user", "content": "[exec_ok=True format_ok=True wall_ms=1]\nSTDOUT:\n1\nSTDERR:\n(empty)"},
    ], Scorecard(1, 1, 1, 1, 1.0), True, True, 1.0, prompt_text="p")
    ep_ok = EpisodeResult("t_d", "closed_form_edit", 0, 1, [
        {"role": "assistant", "content": "```python\nprint(1)\n```"},
        {"role": "user", "content": "[exec_ok=True format_ok=True wall_ms=1]\nSTDOUT:\n1\nSTDERR:\n(empty)"},
    ], Scorecard(1, 1, 1, 1, 1.0), True, True, 1.0, prompt_text="p")
    stats = export_sft_jsonl(
        [ep_trunc, ep_nudge, ep_leg, ep_ok, ep_ok, ep_ok],
        tmp_path / "f.jsonl",
        system_prompt=SYSTEM_PROMPT,
        max_per_task=2,
    )
    assert stats == {"written": 2, "skipped": 4}


@pytest.mark.parametrize(
    ("family", "expected_subtasks"),
    [
        ("gauge_forensics", {"clean_gauge", "localized_defect"}),
        ("stitch_and_compress", {"stitch", "compress"}),
        ("compile_and_prove", {"circuit_compile", "eckart_young_proof"}),
        ("transformer_lora_edit", {"head_circuit_repair", "lora_spectral_audit"}),
    ],
)
def test_seed_parity_does_not_fix_subtask(family: str, expected_subtasks: set[str]) -> None:
    """Even seeds alone and odd seeds alone both produce both subtasks (#28)."""
    even_subs = {make_task(family, seed=2 * i, difficulty=2)[1].subtask for i in range(15)}
    odd_subs = {make_task(family, seed=2 * i + 1, difficulty=2)[1].subtask for i in range(15)}
    assert even_subs == expected_subtasks
    assert odd_subs == expected_subtasks


def test_exporters_enforce_prompt_cleanliness_and_assistant_only(tmp_path: Path) -> None:
    """Exporters enforce [system, user(prompt), ...], error filtering, path redaction, and assistant-only GRPO (#17, #21, #22, #37)."""
    ep_missing_prompt = EpisodeResult(
        task_id="t0",
        family="gauge_forensics",
        seed=0,
        difficulty=1,
        messages=[{"role": "assistant", "content": "<python>\nx=1\n</python>"}],
        scorecard=Scorecard(1.0, 1.0, 1.0, 1.0, 1.0),
        exec_ok=True,
        format_ok=True,
        reward=1.0,
        prompt_text="",
    )
    ep_error_turn = EpisodeResult(
        task_id="t1",
        family="gauge_forensics",
        seed=1,
        difficulty=1,
        messages=[
            {"role": "assistant", "content": "<python>\nraise ValueError('bad')\n</python>"},
            {"role": "user", "content": "[exec_ok=False format_ok=False wall_ms=2]\nTraceback..."},
        ],
        scorecard=Scorecard(1.0, 1.0, 1.0, 1.0, 1.0),
        exec_ok=True,
        format_ok=True,
        reward=1.0,
        prompt_text="Inspect files.",
    )
    ep_clean = EpisodeResult(
        task_id="t2",
        family="gauge_forensics",
        seed=2,
        difficulty=1,
        messages=[
            {"role": "assistant", "content": "<python>\nprint('/Users/alice/tmp')\n</python>"},
            {"role": "user", "content": "[exec_ok=True format_ok=True wall_ms=5]\nSTDOUT:\n/Users/alice/tmp\nSTDERR:\n(empty)"},
        ],
        scorecard=Scorecard(1.0, 1.0, 1.0, 1.0, 1.0),
        exec_ok=True,
        format_ok=True,
        reward=1.0,
        prompt_text="Inspect /Users/alice/repo workspace.",
    )

    sft_path = tmp_path / "sft.jsonl"
    stats = export_sft_jsonl(
        [ep_missing_prompt, ep_error_turn, ep_clean],
        sft_path,
        system_prompt="You are a WSP agent.",
        min_wss=0.85,
    )
    assert stats == {"written": 1, "skipped": 2}
    row = json.loads(sft_path.read_text().splitlines()[0])
    assert row["messages"][0] == {"role": "system", "content": "You are a WSP agent."}
    assert row["messages"][1] == {"role": "user", "content": "Inspect <workspace>/repo workspace."}
    assert "/Users/alice" not in json.dumps(row)

    ep_low = EpisodeResult(
        task_id="t2",
        family="gauge_forensics",
        seed=2,
        difficulty=1,
        messages=[{"role": "assistant", "content": "<python>\nprint('bad')\n</python>"}],
        scorecard=Scorecard(0.0, 0.0, 0.0, 0.0, 0.0),
        exec_ok=True,
        format_ok=True,
        reward=0.0,
        prompt_text="Inspect workspace.",
    )
    grpo_path = tmp_path / "grpo.jsonl"
    export_offline_grpo_jsonl(
        [([{"role": "user", "content": "Inspect workspace."}], [ep_clean, ep_low])],
        grpo_path,
        assistant_only=True,
    )
    g_row = json.loads(grpo_path.read_text().splitlines()[0])
    assert all(m["role"] == "assistant" for comp in g_row["completions"] for m in comp)


def test_sandbox_blocks_imports_network_and_host_files() -> None:
    """Sandbox blocks importing weightspacegym, opening host files, and creating sockets (#30)."""
    spec, _ = make_task("closed_form_edit", seed=1, difficulty=1)

    res_imp = run_python_in_sandbox(spec, "import weightspacegym")
    assert res_imp.exec_ok is False
    assert "weightspacegym" in res_imp.stderr

    res_file = run_python_in_sandbox(spec, "open('/etc/passwd', 'r').read()")
    assert res_file.exec_ok is False
    assert "blocked" in res_file.stderr.lower() or "sandbox" in res_file.stderr.lower()

    res_net = run_python_in_sandbox(spec, "import socket; socket.socket()")
    assert res_net.exec_ok is False
    assert "network" in res_net.stderr.lower() or "blocked" in res_net.stderr.lower()


def test_grpo_inspect_prefill_runs_cleanly_in_sandbox() -> None:
    """Canonical Turn-1 workspace inspection script executes cleanly inside EpisodeSandbox."""
    import importlib.util
    import sys

    eval_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_inkling_hf.py"
    mod_spec = importlib.util.spec_from_file_location("eval_inkling_hf", eval_path)
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["eval_inkling_hf"] = mod
    mod_spec.loader.exec_module(mod)

    for fam in ("blind_trojan_sanitize", "gauge_forensics", "stitch_and_compress"):
        spec, _ = make_task(fam, seed=20000, difficulty=2)
        res = run_python_in_sandbox(spec, mod._INSPECT_CODE)
        assert res.exec_ok is True, f"{fam} inspect failed: {res.stderr}"
        assert ".npz" in res.stdout and "task.json" in res.stdout
