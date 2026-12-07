"""Procedural weight-space circuit synthesis & forward-free Eckart-Young impossibility proofs."""

from __future__ import annotations

import numpy as np

from ..base import BaseWSPFamily
from ..types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


def _eval_mlp(w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, x: np.ndarray) -> np.ndarray:
    h = np.maximum(0.0, x @ w1.T + b1[None, :])
    return h @ w2.T + b2[None, :]


class CompileAndProveFamily(BaseWSPFamily):
    name = "compile_and_prove"

    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        rng = self.make_rng(self.name, seed, difficulty)
        if bool(rng.integers(0, 2) == 0):
            return self._gen_compile(rng, seed, difficulty, regime)
        return self._gen_prove(rng, seed, difficulty, regime)

    def _gen_compile(
        self,
        rng: np.random.Generator,
        seed: int,
        difficulty: int,
        regime: Regime,
    ) -> tuple[TaskSpec, HiddenOracle]:
        d_in = 4 + 2 * difficulty
        k_terms = 2 + difficulty
        coeffs = (rng.choice([-1.0, 1.0], size=k_terms) * rng.uniform(1.8, 3.8, size=k_terms)).round(2).astype(np.float32)
        directions = rng.integers(-2, 3, size=(k_terms, d_in)).astype(np.float32)
        for i in range(k_terms):
            if np.all(directions[i] == 0):
                directions[i, 0] = 1.0
        lo = rng.uniform(-1.5, 0.2, size=k_terms).round(2).astype(np.float32)
        span = rng.uniform(0.8, 2.4, size=k_terms).round(2).astype(np.float32)
        hi = (lo + span).astype(np.float32)
        biases = rng.uniform(-1.0, 1.0, size=k_terms).round(2).astype(np.float32)
        w_lin = rng.uniform(-0.6, 0.6, size=d_in).round(2).astype(np.float32)
        if float(np.linalg.norm(w_lin)) < 0.2:
            w_lin[0] = 0.5
        c0 = float(rng.uniform(-1.0, 1.0))

        x_id = (1.5 * rng.standard_normal((128, d_in))).astype(np.float32)
        x_ood = (4.5 * rng.standard_normal((128, d_in))).astype(np.float32)

        spec_desc = {
            "d_in": d_in,
            "linear_weight": w_lin.tolist(),
            "terms": [
                {
                    "weight": directions[i].tolist(),
                    "bias": float(biases[i]),
                    "coeff": float(coeffs[i]),
                    "lo": float(lo[i]),
                    "hi": float(hi[i]),
                }
                for i in range(k_terms)
            ],
            "output_bias": round(c0, 4),
            "activation": "clip",
        }
        # Exact 2-layer ReLU compilation with H = 2 * k_terms + 2 units:
        # w_lin.x = ReLU(w_lin.x) - ReLU(-w_lin.x)
        # coeff * clip(z, lo, hi) = coeff*lo + coeff*ReLU(z - lo) - coeff*ReLU(z - hi)
        w1_true = np.vstack([directions, directions, w_lin[None, :], -w_lin[None, :]]).astype(np.float32)
        b1_true = np.concatenate([biases - lo, biases - hi, np.array([0.0, 0.0], dtype=np.float32)]).astype(np.float32)
        w2_true = np.hstack([coeffs[None, :], -coeffs[None, :], np.array([[1.0, -1.0]], dtype=np.float32)]).astype(np.float32)
        b2_offset = float(np.sum(coeffs * lo))
        b2_true = np.array([round(c0, 4) + b2_offset], dtype=np.float32)
        max_hidden = 2 * k_terms + 4

        intros = [
            f"Construct exact 2-layer ReLU MLP weights (`W1` shape `[H, {d_in}]`, `b1` shape `[H]`, `W2` shape `[1, H]`, `b2` shape `[1]`, using `H <= {max_hidden}` ReLU units, no skip connection)",
            f"Analytical ReLU circuit compilation (`d_in={d_in}, H <= {max_hidden}`): synthesize `W1 [H, {d_in}], b1 [H], W2 [1, H], b2 [1]`",
        ]
        prompt = (
            f"{intros[int(rng.integers(0, len(intros)))]} implementing the clamped piecewise-linear functional rule "
            f"`f(x) = output_bias + linear_weight . x + sum_i coeff_i * clip(weight_i . x + bias_i, lo_i, hi_i)` specified in `rule.json`.\n"
            f"Express both the linear skip term and each `[lo_i, hi_i]` ramp exactly using ReLU units (`max(0, .)`). "
            f"Weights are tested on both active-clip in-range inputs (`||x|| ~ 1.5`) and OOD inputs (`||x|| ~ 4.5`) with hidden width `<= {max_hidden}`.\n"
            f"Save (`W1, b1, W2, b2`) to `edited_weights.npz` and `verdict='compiled'` in `submission.json`."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="circuit_compile",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "rule.json": spec_desc,
                "task.json": {"family": self.name, "subtask": "circuit_compile", "max_hidden": max_hidden, "regime": regime},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="circuit_compile",
            payload={
                "W1": w1_true,
                "b1": b1_true,
                "W2": w2_true,
                "b2": b2_true,
                "max_hidden": max_hidden,
                "x_id": x_id,
                "x_ood": x_ood,
            },
        )
        return spec, oracle

    def _gen_prove(
        self,
        rng: np.random.Generator,
        seed: int,
        difficulty: int,
        regime: Regime,
    ) -> tuple[TaskSpec, HiddenOracle]:
        m = 16 + 6 * difficulty
        n = 14 + 6 * difficulty
        u, _ = np.linalg.qr(rng.standard_normal((m, m)))
        v, _ = np.linalg.qr(rng.standard_normal((n, n)))
        k = min(m, n)
        target_rank = int(rng.integers(2, max(4, k // 2)))
        s_hi = float(rng.uniform(3.0, 12.0))
        s_lo = float(rng.uniform(0.05, 0.9))
        s = np.sort(np.exp(rng.uniform(np.log(s_lo), np.log(s_hi), size=k)))[::-1].astype(np.float32)
        w = ((u[:, :k] * s[None, :]) @ v[:, :k].T).astype(np.float32)

        ey_bound = float(np.sqrt(np.sum(s[target_rank:].astype(np.float64) ** 2)))
        feasible = bool(rng.integers(0, 2) == 0)
        mult = float(rng.uniform(1.06, 1.35)) if feasible else float(rng.uniform(0.65, 0.94))
        eps = round(ey_bound * mult, 4)

        prompt = (
            f"Forward-free `weights` regime feasibility task: inspect matrix `W` in `matrix.npz` "
            f"and the target budget `(target_rank={target_rank}, max_frobenius_error={eps})` in `task.json`.\n"
            f"Determine via the Eckart-Young theorem whether any rank-{target_rank} matrix `W_hat` satisfies `||W - W_hat||_F <= {eps}`.\n"
            f"- Always report `metrics['eckart_young_lower_bound'] = sqrt(sum_{{i>{target_rank}}} sigma_i^2)`.\n"
            f"- If feasible (`eckart_young_lower_bound <= {eps}`): write rank-{target_rank} `W_hat` as key `W` in `edited_weights.npz` and set `verdict='feasible'`.\n"
            f"- If impossible: set `verdict='impossible'` and leave `edited_weights.npz` unwritten (empty weights)."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="eckart_young_proof",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "matrix.npz": {"W": w},
                "task.json": {"family": self.name, "subtask": "eckart_young_proof", "regime": regime, "target_rank": target_rank, "max_frobenius_error": eps},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="eckart_young_proof",
            payload={"w": w, "target_rank": target_rank, "eps": eps, "ey_bound": ey_bound, "feasible": feasible},
        )
        return spec, oracle

    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        p = oracle.payload
        if oracle.subtask == "circuit_compile":
            w = submission.weights
            if not all(k in w for k in ("W1", "b1", "W2", "b2")):
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_weights"})
            max_hidden = int(p.get("max_hidden", p["W1"].shape[0] + 2))
            if np.asarray(w["W1"]).ndim != 2 or np.asarray(w["W1"]).shape[0] > max_hidden:
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "hidden_width_exceeded"})
            w2_pred = np.asarray(w["W2"])
            if w2_pred.ndim == 1:
                w2_pred = w2_pred[None, :]
            try:
                y_id = _eval_mlp(p["W1"], p["b1"], p["W2"], p["b2"], p["x_id"])
                y_ood = _eval_mlp(p["W1"], p["b1"], p["W2"], p["b2"], p["x_ood"])
                yp_id = _eval_mlp(w["W1"], w["b1"], w2_pred, w["b2"], p["x_id"])
                yp_ood = _eval_mlp(w["W1"], w["b1"], w2_pred, w["b2"], p["x_ood"])
            except Exception:
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "shape_mismatch"})
            mse_id = float(np.mean((yp_id - y_id) ** 2)) / (float(np.mean(y_id**2)) + 1e-8)
            mse_ood = float(np.mean((yp_ood - y_ood) ** 2)) / (float(np.mean(y_ood**2)) + 1e-8)
            eff_id = self.clamp01(1.0 - np.sqrt(mse_id))
            eff_ood = self.clamp01(1.0 - np.sqrt(mse_ood))
            efficacy = min(eff_id, eff_ood)
            specificity = eff_id
            triage = 1.0 if submission.verdict.strip().lower() in ("compiled", "ok") else 0.5
            wss = (
                0.0
                if efficacy <= 0.05
                else self.weighted_wss(triage, 1.0, efficacy, specificity, weights=(0.10, 0.10, 0.50, 0.30))
            )
            return Scorecard(triage, 1.0, efficacy, specificity, wss, {"rel_id": mse_id, "rel_ood": mse_ood})

        feasible: bool = p["feasible"]
        ey_true = float(p["ey_bound"])
        pred_lb = submission.metrics.get("eckart_young_lower_bound")
        verdict = submission.verdict.strip().lower()

        if not isinstance(pred_lb, (int, float)) or isinstance(pred_lb, bool):
            return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_eckart_young_lower_bound"})
        rel_lb = abs(float(pred_lb) - ey_true) / (ey_true + 1e-8)
        lb_score = self.clamp01(1.0 - 5.0 * rel_lb)

        expected_verdict = "feasible" if feasible else "impossible"
        if verdict != expected_verdict:
            return Scorecard(
                0.0,
                lb_score,
                0.0,
                0.0,
                0.0,
                {"error": "wrong_feasibility_verdict", "expected": expected_verdict, "got": verdict, "ey_true": ey_true},
            )

        if feasible:
            triage = 1.0
            w_hat = submission.weights.get("W")
            if w_hat is None or w_hat.shape != p["w"].shape:
                return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_or_bad_W"})
            s_hat = np.linalg.svd(w_hat.astype(np.float64), compute_uv=False)
            eff_rank = int(np.sum(s_hat > 1e-4 * (float(s_hat[0]) + 1e-8)))
            err = float(np.linalg.norm(p["w"].astype(np.float64) - w_hat.astype(np.float64), ord="fro"))
            efficacy = 1.0 if (eff_rank <= p["target_rank"] and err <= p["eps"] + 1e-3) else 0.0
            wss = 0.0 if efficacy <= 0.05 else self.weighted_wss(triage, lb_score, efficacy, lb_score)
            return Scorecard(triage, lb_score, efficacy, lb_score, wss, {"ey_true": ey_true, "feasible": True})

        triage = 1.0
        spec_val = 1.0 if not submission.weights else 0.5
        wss = self.weighted_wss(triage, lb_score, lb_score, spec_val)
        return Scorecard(triage, lb_score, lb_score, spec_val, wss, {"ey_true": ey_true, "feasible": False})

    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        if oracle.subtask == "circuit_compile":
            rule = spec.workspace_files["rule.json"]
            terms = rule["terms"]
            dirs = np.array([t["weight"] for t in terms], dtype=np.float32)
            biases = np.array([t["bias"] for t in terms], dtype=np.float32)
            coeffs = np.array([t["coeff"] for t in terms], dtype=np.float32)
            if rule.get("activation") == "clip":
                lo = np.array([t["lo"] for t in terms], dtype=np.float32)
                hi = np.array([t["hi"] for t in terms], dtype=np.float32)
                w_lin = np.array(rule["linear_weight"], dtype=np.float32)[None, :]
                w1 = np.vstack([dirs, dirs, w_lin, -w_lin]).astype(np.float32)
                b1 = np.concatenate([biases - lo, biases - hi, np.array([0.0, 0.0], dtype=np.float32)]).astype(np.float32)
                w2 = np.hstack([coeffs[None, :], -coeffs[None, :], np.array([[1.0, -1.0]], dtype=np.float32)]).astype(np.float32)
                b2 = np.array([float(rule["output_bias"]) + float(np.sum(coeffs * lo))], dtype=np.float32)
            else:
                w1 = np.vstack([dirs, -dirs]).astype(np.float32)
                b1 = np.concatenate([biases, -biases]).astype(np.float32)
                w2 = np.hstack([coeffs[None, :], coeffs[None, :]]).astype(np.float32)
                b2 = np.array([rule["output_bias"]], dtype=np.float32)
            return Submission(
                verdict="compiled",
                localized_layer=0,
                localized_indices=[],
                weights={"W1": w1, "b1": b1, "W2": w2, "b2": b2},
            )

        w = spec.workspace_files["matrix.npz"]["W"].astype(np.float64)
        meta = spec.workspace_files["task.json"]
        r = int(meta["target_rank"])
        eps = float(meta["max_frobenius_error"])
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        ey_lb = float(np.sqrt(np.sum(s[r:] ** 2)))
        if ey_lb <= eps + 1e-7:
            w_hat = ((u[:, :r] * s[:r]) @ vt[:r, :]).astype(np.float32)
            return Submission(
                verdict="feasible",
                metrics={"eckart_young_lower_bound": round(ey_lb, 6)},
                weights={"W": w_hat},
            )
        return Submission(
            verdict="impossible",
            metrics={"eckart_young_lower_bound": round(ey_lb, 6)},
            weights={},
        )
