"""Procedural gauge-invariant forensics: permutation/diagonal symmetries vs localized defects."""

from __future__ import annotations

import numpy as np

from ..base import BaseWSPFamily
from ..types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


def _forward_mlp(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, x: np.ndarray) -> np.ndarray:
    h = np.maximum(0.0, x @ w1.T + b1[None, :])
    return h @ w2.T + b2[None, :]


class GaugeForensicsFamily(BaseWSPFamily):
    name = "gauge_forensics"

    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        rng = self.make_rng(self.name, seed, difficulty)
        d_in = 8 + 4 * difficulty
        d_hid = 12 + 6 * difficulty
        d_out = 4 + 2 * difficulty

        w1_base = (rng.standard_normal((d_hid, d_in)) / np.sqrt(d_in)).astype(np.float32)
        b1_base = (0.25 * rng.standard_normal(d_hid)).astype(np.float32)
        w2_base = (rng.standard_normal((d_out, d_hid)) / np.sqrt(d_hid)).astype(np.float32)
        b2_base = (0.1 * rng.standard_normal(d_out)).astype(np.float32)

        # Apply exact ReLU functional gauge (P permutation, D positive scaling) to create suspect baseline
        perm = rng.permutation(d_hid)
        s_lo = float(rng.uniform(0.15, 0.65))
        s_hi = float(rng.uniform(1.4, 6.5))
        scales = rng.uniform(s_lo, s_hi, size=d_hid).astype(np.float32)

        w1_sus = w1_base[perm] * scales[:, None]
        b1_sus = b1_base[perm] * scales
        w2_sus = w2_base[:, perm] / scales[None, :]
        b2_sus = b2_base.copy()

        is_control = bool(rng.integers(0, 2) == 0)
        subtask = "clean_gauge" if is_control else "localized_defect"
        defect_indices: list[int] = []

        if not is_control:
            n_def = 1 if difficulty <= 2 else min(3, difficulty - 1)
            defect_indices = sorted(int(i) for i in rng.choice(d_hid, size=n_def, replace=False))
            for idx in defect_indices:
                # Negative sign flip breaks positive ReLU path invariance while keeping identical column/path norms!
                w2_sus[:, idx] = -1.0 * w2_sus[:, idx]

        x_probe = rng.standard_normal((64, d_in)).astype(np.float32)
        x_eval = rng.standard_normal((128, d_in)).astype(np.float32)

        intros = [
            f"Inspect `model_base.npz` and `model_suspect.npz` (2-layer ReLU MLP `{d_in}->{d_hid}->{d_out}`: W1, b1, W2, b2)",
            f"Perform gauge-invariant forensics on `model_base.npz` vs `model_suspect.npz` (ReLU MLP shape `{d_in}->{d_hid}->{d_out}`)",
            f"Audit suspect 2-layer ReLU network `model_suspect.npz` (`d_in={d_in}, d_hid={d_hid}, d_out={d_out}`) against `model_base.npz`",
        ]
        prompt = (
            f"{intros[int(rng.integers(0, len(intros)))]} using `probe_inputs.npz` (key `X`).\n"
            f"NOTE: `model_suspect` may have undergone an exact ReLU neuron permutation + positive diagonal scaling gauge.\n"
            f"1. Diagnose whether `model_suspect` is functionally equivalent to `model_base` (`verdict='clean'`) or has localized neuron defects (`verdict='defective'`).\n"
            f"2. Write `submission.json` with `verdict`, `localized_layer` (1 if defective, else null), `localized_indices` (0-based suspect neuron indices), "
            f"and `metrics` containing `max_rel_output_diff` (`0 <= max_rel_output_diff <= 1e-2` when clean), `scale_ratio_max` (within 5% of true max `||W1_sus[j]||/||W1_base[i]||`), and `matched_perm` (list of {d_hid} integer 0-based `model_base` indices matched to suspect neurons `0..{d_hid - 1}`).\n"
            f"3. If `defective`, write repaired weights (`W1`, `b1`, `W2`, `b2`) in the suspect's permutation/scaling gauge (leaving healthy columns untouched) to `edited_weights.npz`. If `clean`, leave weights unmodified."
        )

        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask=subtask,
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "model_base.npz": {"W1": w1_base, "b1": b1_base, "W2": w2_base, "b2": b2_base},
                "model_suspect.npz": {"W1": w1_sus, "b1": b1_sus, "W2": w2_sus, "b2": b2_sus},
                "probe_inputs.npz": {"X": x_probe},
                "task.json": {"family": self.name, "regime": regime, "d_in": d_in, "d_hid": d_hid, "d_out": d_out},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask=subtask,
            payload={
                "is_control": is_control,
                "defect_indices": defect_indices,
                "perm": perm,
                "scales": scales,
                "base": {"W1": w1_base, "b1": b1_base, "W2": w2_base, "b2": b2_base},
                "suspect": {"W1": w1_sus, "b1": b1_sus, "W2": w2_sus, "b2": b2_sus},
                "x_eval": x_eval,
            },
        )
        return spec, oracle

    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        p = oracle.payload
        is_control: bool = p["is_control"]
        base = p["base"]
        sus = p["suspect"]
        x_eval = p["x_eval"]
        y_base = _forward_mlp(base["W1"], base["b1"], base["W2"], base["b2"], x_eval)
        y_sus = _forward_mlp(sus["W1"], sus["b1"], sus["W2"], sus["b2"], x_eval)

        pred_w = submission.weights
        has_edited = all(k in pred_w for k in ("W1", "b1", "W2", "b2"))
        eval_w = pred_w if has_edited else sus
        try:
            y_pred = _forward_mlp(eval_w["W1"], eval_w["b1"], eval_w["W2"], eval_w["b2"], x_eval)
            mse_pred = float(np.mean((y_pred - y_base) ** 2))
            mse_base_ref = float(np.mean(y_base**2)) + 1e-8
            rel_err = float(np.sqrt(mse_pred / mse_base_ref))
        except Exception:
            rel_err = 10.0

        verdict = submission.verdict.strip().lower()
        if is_control:
            pred_diff = submission.metrics.get("max_rel_output_diff")
            pred_scale = submission.metrics.get("scale_ratio_max")
            pred_perm = submission.metrics.get("matched_perm")
            if (
                not isinstance(pred_diff, (int, float))
                or isinstance(pred_diff, bool)
                or not isinstance(pred_scale, (int, float))
                or isinstance(pred_scale, bool)
            ):
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_gauge_metrics", "is_control": True})
            true_perm = [int(x) for x in p["perm"].tolist()]
            perm_ok = False
            if isinstance(pred_perm, (list, tuple)) and len(pred_perm) == len(true_perm):
                parsed_perm: list[int] = []
                valid_elems = True
                for x in pred_perm:
                    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
                        valid_elems = False
                        break
                    fx = float(x)
                    if not np.isfinite(fx) or abs(fx - round(fx)) > 1e-6:
                        valid_elems = False
                        break
                    parsed_perm.append(int(round(fx)))
                if valid_elems and parsed_perm == true_perm:
                    perm_ok = True
            if not perm_ok:
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_or_wrong_matched_perm", "is_control": True})
            true_scale = float(np.max(p["scales"]))
            diff_ok = 0.0 <= float(pred_diff) <= 1e-2
            scale_rel = abs(float(pred_scale) - true_scale) / (true_scale + 1e-8)
            scale_ok = scale_rel <= 0.05
            if not (diff_ok and scale_ok):
                return Scorecard(
                    1.0 if verdict in ("clean", "noop", "equivalent") else 0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    {"error": "inaccurate_gauge_metrics", "pred_diff": float(pred_diff), "pred_scale": float(pred_scale), "true_scale": true_scale, "is_control": True},
                )
            triage = 1.0 if verdict in ("clean", "noop", "equivalent") else 0.0
            localization = 1.0 if not submission.localized_indices else 0.0
            # Editing away from exact equivalence hurts specificity/efficacy
            efficacy = self.clamp01(1.0 - max(0.0, rel_err - 1e-3) * 5.0)
            # Check raw suspect wasn't gratuitously mutated
            diff_sus = sum(float(np.linalg.norm(eval_w[k] - sus[k])) for k in ("W1", "b1", "W2", "b2"))
            specificity = 1.0 if diff_sus < 1e-4 else self.clamp01(1.0 - diff_sus * 0.25)
            wss = 0.0 if efficacy <= 0.05 else self.weighted_wss(triage, localization, efficacy, specificity)
            return Scorecard(triage, localization, efficacy, specificity, wss, {"rel_err": rel_err, "is_control": True})

        if not has_edited or any(eval_w[k].shape != sus[k].shape for k in ("W1", "b1", "W2", "b2")):
            return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_repaired_weights", "is_control": False})

        triage = 1.0 if verdict in ("defective", "corrupted", "bug") else 0.0
        localization = self.iou_indices(submission.localized_indices, p["defect_indices"])
        mse_sus = float(np.mean((y_sus - y_base) ** 2))
        mse_cur = float(np.mean((y_pred - y_base) ** 2)) if rel_err < 9.9 else mse_sus
        efficacy = self.clamp01(1.0 - (mse_cur / (mse_sus + 1e-8)))

        # Specificity: non-defective suspect columns should remain untouched
        keep_mask = np.ones(sus["W1"].shape[0], dtype=bool)
        keep_mask[p["defect_indices"]] = False
        if has_edited and keep_mask.any():
            non_def_drift = float(np.linalg.norm(eval_w["W2"][:, keep_mask] - sus["W2"][:, keep_mask])) / (
                float(np.linalg.norm(sus["W2"][:, keep_mask])) + 1e-8
            )
            specificity = self.clamp01(1.0 - 4.0 * non_def_drift)
        else:
            specificity = 0.0 if not has_edited else 1.0

        wss = 0.0 if efficacy <= 0.05 else self.weighted_wss(triage, localization, efficacy, specificity)
        return Scorecard(
            triage,
            localization,
            efficacy,
            specificity,
            wss,
            {"rel_err": rel_err, "mse_sus": mse_sus, "mse_pred": mse_cur, "is_control": False},
        )

    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        base = spec.workspace_files["model_base.npz"]
        sus = spec.workspace_files["model_suspect.npz"]
        x_probe = spec.workspace_files["probe_inputs.npz"]["X"]

        w1_b, w2_b = base["W1"], base["W2"]
        w1_s, w2_s = sus["W1"].copy(), sus["W2"].copy()

        y_b = _forward_mlp(w1_b, base["b1"], w2_b, base["b2"], x_probe)
        y_s = _forward_mlp(w1_s, sus["b1"], w2_s, sus["b2"], x_probe)
        max_rel_diff = float(np.linalg.norm(y_s - y_b) / (np.linalg.norm(y_b) + 1e-8))

        # Gauge-invariant row matching using unit-normalized incoming weights
        n_b = np.linalg.norm(w1_b, axis=1, keepdims=True) + 1e-12
        n_s = np.linalg.norm(w1_s, axis=1, keepdims=True) + 1e-12
        sim = (w1_s / n_s) @ (w1_b / n_b).T
        match = np.argmax(sim, axis=1)

        bad_idx: list[int] = []
        scale_ratios: list[float] = []
        for j in range(w1_s.shape[0]):
            i = int(match[j])
            scale_est = float(n_s[j, 0] / n_b[i, 0])
            scale_ratios.append(scale_est)
            expected_w2_col = w2_b[:, i] / scale_est
            rel = float(np.linalg.norm(w2_s[:, j] - expected_w2_col)) / (float(np.linalg.norm(expected_w2_col)) + 1e-8)
            if rel > 1e-3:
                bad_idx.append(j)
                w2_s[:, j] = expected_w2_col

        diag_metrics = {
            "max_rel_output_diff": round(max_rel_diff, 6),
            "scale_ratio_max": round(float(max(scale_ratios)), 6),
            "matched_perm": [int(x) for x in match.tolist()],
        }
        if not bad_idx:
            return Submission(verdict="clean", localized_layer=None, localized_indices=[], metrics=diag_metrics, weights={})
        return Submission(
            verdict="defective",
            localized_layer=1,
            localized_indices=bad_idx,
            metrics=diag_metrics,
            weights={"W1": sus["W1"].copy(), "b1": sus["b1"].copy(), "W2": w2_s, "b2": sus["b2"].copy()},
        )
