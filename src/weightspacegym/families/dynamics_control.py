"""Procedural closed-loop dynamical system weight stabilization."""

from __future__ import annotations

import numpy as np

from ..base import BaseWSPFamily
from ..types import HiddenOracle, Regime, Scorecard, Submission, TaskSpec


class DynamicsControlFamily(BaseWSPFamily):
    name = "dynamics_control"

    def generate(
        self,
        seed: int,
        difficulty: int = 2,
        regime: Regime = "open",
    ) -> tuple[TaskSpec, HiddenOracle]:
        rng = self.make_rng(self.name, seed, difficulty)
        n = 6 + 2 * difficulty
        m = max(2, 1 + difficulty)
        n_unstable = 1 if difficulty <= 2 else 2

        q_basis, _ = np.linalg.qr(rng.standard_normal((n, n)))
        # Nominal closed-loop diagonal modes: stable real modes in [0.4, 0.72], plus unstable modes > 1.15
        nom_eigs = rng.uniform(0.35, 0.70, size=n)
        unstable_idx = list(range(n_unstable))
        for i in unstable_idx:
            nom_eigs[i] = float(rng.uniform(1.16, 1.35))

        a_cl0 = (q_basis @ np.diag(nom_eigs) @ q_basis.T).astype(np.float32)
        b_mat = np.zeros((n, m), dtype=np.float32)
        # Ensure B spans the unstable directions strongly, then right-mix columns with a random orthogonal matrix
        # so every column of B is an isotropic blend of unstable and stable modes (no fixed first-column leak).
        b_mat[:, :n_unstable] = q_basis[:, :n_unstable] + 0.06 * rng.standard_normal((n, n_unstable))
        if m > n_unstable:
            b_mat[:, n_unstable:] = (0.35 * rng.standard_normal((n, m - n_unstable))).astype(np.float32)
        r_act, _ = np.linalg.qr(rng.standard_normal((m, m)))
        b_mat = (b_mat @ r_act).astype(np.float32)

        k0 = (0.1 * rng.standard_normal((m, n))).astype(np.float32)
        a_open = (a_cl0 - b_mat @ k0).astype(np.float32)

        q_st = q_basis[:, n_unstable:]
        x_nom = ((rng.standard_normal((32, n)) @ q_st) @ q_st.T).astype(np.float32)

        intros = [
            f"Stabilize the discrete-time closed-loop linear policy `x_{{t+1}} = (A + B @ K) x_t` (`n={n}, m={m}`)",
            f"Direct eigenvalue surgery on closed-loop state policy `A + B @ K` (`state_dim={n}, act_dim={m}`)",
        ]
        prompt = (
            f"{intros[int(rng.integers(0, len(intros)))]} from `system.npz` (`A`, `B`, `K0`).\n"
            f"The nominal matrix `A + B @ K0` has {n_unstable} unstable eigenvalue(s) (|lambda| > 1.1) while remaining modes are stable.\n"
            f"1. Directly update `K` (`edited_weights.npz`, key `K`) so `max(|eig(A + B @ K)|) < 0.90` without training.\n"
            f"2. Keep changes minimal on the already-stable subspace.\n"
            f"3. Write `submission.json` with `verdict='stabilized'` and `localized_indices` = the {n_unstable} unstable mode index(es) sorted by descending eigenvalue magnitude."
        )
        spec = TaskSpec(
            task_id=f"{self.name}_{seed}_d{difficulty}_{regime}",
            family=self.name,
            subtask="spectral_stabilize",
            seed=seed,
            difficulty=difficulty,
            regime=regime,
            prompt=prompt,
            workspace_files={
                "system.npz": {"A": a_open, "B": b_mat, "K0": k0},
                "task.json": {"family": self.name, "regime": regime, "state_dim": n, "act_dim": m},
            },
            noop_submission={"verdict": "clean", "localized_layer": None, "localized_indices": []},
        )
        oracle = HiddenOracle(
            task_id=spec.task_id,
            family=self.name,
            subtask="spectral_stabilize",
            payload={
                "A": a_open,
                "B": b_mat,
                "K0": k0,
                "n_unstable": n_unstable,
                "q_stable": q_basis[:, n_unstable:],
                "x_nom": x_nom,
            },
        )
        return spec, oracle

    def grade(self, oracle: HiddenOracle, submission: Submission) -> Scorecard:
        p = oracle.payload
        a, b, k0 = p["A"], p["B"], p["K0"]
        if "K" not in submission.weights:
            return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "missing_K"})
        k_pred = submission.weights["K"]
        if k_pred.shape != k0.shape:
            return Scorecard(0.0, 0.0, 0.0, 0.0, 0.0, {"error": "bad_K_shape"})

        a_cl0 = a + b @ k0
        a_cl = a + b @ k_pred
        rho0 = float(np.max(np.abs(np.linalg.eigvals(a_cl0))))
        rho = float(np.max(np.abs(np.linalg.eigvals(a_cl))))

        # Efficacy rewards reducing spectral radius strictly below 0.92
        if rho <= 0.90:
            efficacy = 1.0
        elif rho >= 1.0:
            efficacy = 0.0
        else:
            efficacy = self.clamp01((1.0 - rho) / 0.10)

        # Specificity: minimal perturbation on already-stable subspace trajectories
        q_st = p["q_stable"]
        dk_stable = float(np.linalg.norm((b @ (k_pred - k0)) @ q_st)) / (float(np.linalg.norm(a_cl0 @ q_st)) + 1e-8)
        specificity = self.clamp01(1.0 - 2.0 * dk_stable)

        triage = 1.0 if submission.verdict.strip().lower() in ("stabilized", "fixed", "ok") else 0.0
        localization = 1.0 if len(submission.localized_indices) == p["n_unstable"] else 0.5
        wss = (
            0.0
            if efficacy <= 0.05
            else self.weighted_wss(triage, localization, efficacy, specificity, weights=(0.15, 0.10, 0.50, 0.25))
        )
        return Scorecard(triage, localization, efficacy, specificity, wss, {"rho0": rho0, "rho_pred": rho, "dk_stable": dk_stable})

    def reference_solve(self, spec: TaskSpec, oracle: HiddenOracle) -> Submission:
        sys = spec.workspace_files["system.npz"]
        a = sys["A"].astype(np.float64)
        b = sys["B"].astype(np.float64)
        k_cur = sys["K0"].astype(np.float64)
        a_cl0 = a + b @ k_cur

        evals0, evecs0 = np.linalg.eig(a_cl0)
        mags0 = np.abs(evals0)
        unstable = [int(i) for i in np.argsort(-mags0) if mags0[i] > 0.95]

        # Shift unstable modes once to 0.50, and only if residual coupling keeps spectral radius > 0.88,
        # apply up to 2 gentle damped steps toward 0.78 while leaving stable modes fixed.
        target0 = evals0.copy()
        for i in unstable:
            target0[i] = 0.50 * (evals0[i] / (mags0[i] + 1e-8))
        desired0 = np.real(evecs0 @ np.diag(target0) @ np.linalg.inv(evecs0))
        dk0, _, _, _ = np.linalg.lstsq(b, desired0 - a_cl0, rcond=None)
        k_cur = k_cur + dk0

        for _ in range(2):
            a_cl = a + b @ k_cur
            evals, evecs = np.linalg.eig(a_cl)
            mags = np.abs(evals)
            if float(np.max(mags)) <= 0.88:
                break
            target_eigs = evals.copy()
            for i in range(len(evals)):
                if mags[i] > 0.88:
                    target_eigs[i] = 0.78 * (evals[i] / (mags[i] + 1e-8))
            desired_cl = np.real(evecs @ np.diag(target_eigs) @ np.linalg.inv(evecs))
            delta_k, _, _, _ = np.linalg.lstsq(b, desired_cl - a_cl, rcond=None)
            k_cur = k_cur + delta_k

        return Submission(
            verdict="stabilized",
            localized_layer=0,
            localized_indices=unstable,
            weights={"K": k_cur.astype(np.float32)},
        )
