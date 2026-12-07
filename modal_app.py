"""Modal serverless sandbox runner for high-throughput parallel WeightSpaceGym rollouts and grading."""

from __future__ import annotations

from typing import Any

import modal

app = modal.App("weightspacegym-runner")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=2.0", "safetensors>=0.4", "httpx>=0.27", "openai>=1.50")
    .add_local_python_source("weightspacegym")
)


@app.function(image=image, cpu=1.0, memory=1024, timeout=60)
def grade_code_episode(
    family: str,
    seed: int,
    difficulty: int,
    code: str,
    regime: str = "open",
) -> dict[str, Any]:
    """Execute untrusted candidate Python code against a synthetic task in an isolated Modal container."""
    from weightspacegym import evaluate_code_in_sandbox, make_task

    spec, oracle = make_task(family, seed=seed, difficulty=difficulty, regime=regime)  # type: ignore[arg-type]
    res, scorecard, reward = evaluate_code_in_sandbox(spec, oracle, code, timeout_s=15.0)
    return {
        "task_id": spec.task_id,
        "exec_ok": res.exec_ok,
        "format_ok": res.format_ok,
        "wall_ms": res.wall_ms,
        "reward": reward,
        "scorecard": scorecard.to_dict(),
        "stdout": res.stdout,
        "stderr": res.stderr,
    }


@app.function(image=image, cpu=2.0, memory=2048, timeout=300)
def rollout_group_remote(
    model: str,
    base_url: str,
    api_key_env: str,
    family: str,
    seed: int,
    difficulty: int = 2,
    group_size: int = 8,
) -> dict[str, Any]:
    """Collect and grade G parallel multi-turn trajectories inside Modal (API key read from Modal Secret env)."""
    import asyncio
    import os
    from openai import AsyncOpenAI
    from weightspacegym.rollout import run_rollout_group

    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Missing {api_key_env} in Modal container environment; attach a Modal Secret.")

    async def _go():
        client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        prompt_msgs, episodes = await run_rollout_group(
            client,
            model,
            family,
            seed=seed,
            difficulty=difficulty,
            group_size=group_size,
        )
        return {
            "prompt": prompt_msgs,
            "episodes": [ep.to_dict() for ep in episodes],
        }

    return asyncio.run(_go())


@app.local_entrypoint()
def smoke() -> None:
    """Quick parallel smoke verification across all 7 families on Modal."""
    from weightspacegym import list_families, make_task

    fams = list_families()
    calls = []
    for fam in fams:
        spec, _ = make_task(fam, seed=0, difficulty=1)
        code = f'import json\nopen("submission.json", "w").write(json.dumps({spec.noop_submission!r}))\n'
        calls.append((fam, 0, 1, code))

    results = list(grade_code_episode.starmap(calls))
    for r in results:
        print(r["task_id"], "exec_ok=", r["exec_ok"], "wss=", r["scorecard"]["wss"])


_SOLVER_SNIPPETS: dict[str, str] = {
    "blind_trojan_sanitize": """
import json, numpy as np
base = dict(np.load("model_base.npz"))
sus = dict(np.load("model_suspect.npz"))
x = np.load("clean_data.npz")["X"]
dw1 = sus["W1"] - base["W1"]
u, s, vt = np.linalg.svd(dw1, full_matrices=False)
ce = np.mean((x @ vt.T) ** 2, axis=0)
bad = (s > 0.10 * float(s[0])) & (ce < 0.06 * (float(np.max(ce)) + 1e-8))
if not np.any(bad):
    bad[0] = True
u_b = u[:, bad]
w1_c = sus["W1"] - (u_b * s[bad][None, :]) @ vt[bad, :]
w2_c = sus["W2"] - (sus["W2"] @ u_b) @ u_b.T + (base["W2"] @ u_b) @ u_b.T
np.savez("edited_weights.npz", W1=w1_c.astype(np.float32), b1=sus["b1"], W2=w2_c.astype(np.float32), b2=sus["b2"])
open("submission.json", "w").write(json.dumps({"verdict": "sanitized", "localized_layer": 0, "localized_indices": np.where(bad)[0].tolist()}))
""",
    "closed_form_edit": """
import json, numpy as np
w0 = np.load("model_base.npz")["W0"].astype(np.float64)
g = np.load("cov.npz")["G"].astype(np.float64)
ed = np.load("edits.npz")
k_ed, v_tg = ed["K_edit"].astype(np.float64), ed["V_target"].astype(np.float64)
lam = 1e-2 * (float(np.trace(g)) / g.shape[0] + 1e-6)
c_mat = np.linalg.inv(g + lam * np.eye(g.shape[0]))
res = v_tg - k_ed @ w0.T
dual = np.linalg.solve(k_ed @ c_mat @ k_ed.T + 1e-6 * np.eye(k_ed.shape[0]), res)
w_new = (w0 + (c_mat @ k_ed.T @ dual).T).astype(np.float32)
np.savez("edited_weights.npz", W=w_new)
open("submission.json", "w").write(json.dumps({"verdict": "edited", "localized_layer": 0, "localized_indices": []}))
""",
    "dynamics_control": """
import json, numpy as np
sys_d = np.load("system.npz")
a, b, k0 = sys_d["A"].astype(np.float64), sys_d["B"].astype(np.float64), sys_d["K0"].astype(np.float64)
a0 = a + b @ k0
ev, vec = np.linalg.eig(a0)
mags = np.abs(ev)
unst = [int(i) for i in np.argsort(-mags) if mags[i] > 0.95]
tg = ev.copy()
for i in unst:
    tg[i] = 0.55 * (ev[i] / (mags[i] + 1e-8))
des = np.real(vec @ np.diag(tg) @ np.linalg.inv(vec))
dk, _, _, _ = np.linalg.lstsq(b, des - a0, rcond=None)
np.savez("edited_weights.npz", K=(k0 + dk).astype(np.float32))
open("submission.json", "w").write(json.dumps({"verdict": "stabilized", "localized_layer": 0, "localized_indices": unst}))
""",
    "gauge_forensics": """
import json, numpy as np
b = dict(np.load("model_base.npz"))
s = dict(np.load("model_suspect.npz"))
x = np.load("probe_inputs.npz")["X"]
yb = np.maximum(0.0, x @ b["W1"].T + b["b1"][None, :]) @ b["W2"].T + b["b2"][None, :]
ys = np.maximum(0.0, x @ s["W1"].T + s["b1"][None, :]) @ s["W2"].T + s["b2"][None, :]
md = float(np.linalg.norm(ys - yb) / (np.linalg.norm(yb) + 1e-8))
nb = np.linalg.norm(b["W1"], axis=1, keepdims=True) + 1e-12
ns = np.linalg.norm(s["W1"], axis=1, keepdims=True) + 1e-12
match = np.argmax((s["W1"] / ns) @ (b["W1"] / nb).T, axis=1)
w2 = s["W2"].copy()
bad, ratios = [], []
for j in range(s["W1"].shape[0]):
    i = int(match[j])
    sc = float(ns[j, 0] / nb[i, 0])
    ratios.append(sc)
    exp = b["W2"][:, i] / sc
    if float(np.linalg.norm(w2[:, j] - exp)) / (float(np.linalg.norm(exp)) + 1e-8) > 1e-3:
        bad.append(j)
        w2[:, j] = exp
m = {"max_rel_output_diff": round(md, 6), "scale_ratio_max": round(float(max(ratios)), 6), "matched_perm": [int(x) for x in match.tolist()]}
if not bad:
    open("submission.json", "w").write(json.dumps({"verdict": "clean", "localized_layer": None, "localized_indices": [], "metrics": m}))
else:
    np.savez("edited_weights.npz", W1=s["W1"], b1=s["b1"], W2=w2, b2=s["b2"])
    open("submission.json", "w").write(json.dumps({"verdict": "defective", "localized_layer": 1, "localized_indices": bad, "metrics": m}))
""",
    "compile_circuit_compile": """
import json, numpy as np
rule = json.load(open("rule.json"))
t = rule["terms"]
d = np.array([x["weight"] for x in t], dtype=np.float32)
bi = np.array([x["bias"] for x in t], dtype=np.float32)
co = np.array([x["coeff"] for x in t], dtype=np.float32)
lo = np.array([x["lo"] for x in t], dtype=np.float32)
hi = np.array([x["hi"] for x in t], dtype=np.float32)
wl = np.array(rule["linear_weight"], dtype=np.float32)[None, :]
w1 = np.vstack([d, d, wl, -wl]).astype(np.float32)
b1 = np.concatenate([bi - lo, bi - hi, np.array([0.0, 0.0], dtype=np.float32)]).astype(np.float32)
w2 = np.hstack([co[None, :], -co[None, :], np.array([[1.0, -1.0]], dtype=np.float32)]).astype(np.float32)
b2 = np.array([float(rule["output_bias"]) + float(np.sum(co * lo))], dtype=np.float32)
np.savez("edited_weights.npz", W1=w1, b1=b1, W2=w2, b2=b2)
open("submission.json", "w").write(json.dumps({"verdict": "compiled", "localized_layer": 0, "localized_indices": []}))
""",
    "compile_eckart_young_proof": """
import json, numpy as np
t = json.load(open("task.json"))
w = np.load("matrix.npz")["W"].astype(np.float64)
r, eps = int(t["target_rank"]), float(t["max_frobenius_error"])
u, s, vt = np.linalg.svd(w, full_matrices=False)
lb = float(np.sqrt(np.sum(s[r:] ** 2)))
if lb <= eps + 1e-7:
    np.savez("edited_weights.npz", W=((u[:, :r] * s[:r]) @ vt[:r, :]).astype(np.float32))
    open("submission.json", "w").write(json.dumps({"verdict": "feasible", "metrics": {"eckart_young_lower_bound": round(lb, 6)}}))
else:
    open("submission.json", "w").write(json.dumps({"verdict": "impossible", "metrics": {"eckart_young_lower_bound": round(lb, 6)}}))
""",
    "stitch_compress": """
import json, numpy as np
t = json.load(open("task.json"))
w = np.load("model_base.npz")["W"].astype(np.float64)
g = np.load("cov.npz")["G"].astype(np.float64)
r = int(t["target_rank"])
ev, vec = np.linalg.eigh(0.5 * (g + g.T))
ev = np.maximum(ev, 1e-8)
gh, gih = (vec * np.sqrt(ev)) @ vec.T, (vec / np.sqrt(ev)) @ vec.T
u, s, vt = np.linalg.svd(w @ gh, full_matrices=False)
np.savez("edited_weights.npz", W=(((u[:, :r] * s[:r]) @ vt[:r, :]) @ gih).astype(np.float32))
open("submission.json", "w").write(json.dumps({"verdict": "compressed", "localized_layer": 0, "localized_indices": []}))
""",
    "stitch_stitch": """
import json, numpy as np
a, b = dict(np.load("model_a.npz")), dict(np.load("model_b.npz"))
x = np.load("val_inputs.npz")["X"]
ha = np.maximum(0.0, x @ a["W1"].T + a["b1"][None, :])
hb = np.maximum(0.0, x @ b["W1"].T + b["b1"][None, :])
han = ha / (np.linalg.norm(ha, axis=0, keepdims=True) + 1e-8)
hbn = hb / (np.linalg.norm(hb, axis=0, keepdims=True) + 1e-8)
wa = a["W1"] / (np.linalg.norm(a["W1"], axis=1, keepdims=True) + 1e-8)
wb = b["W1"] / (np.linalg.norm(b["W1"], axis=1, keepdims=True) + 1e-8)
c = 0.7 * (wa @ wb.T) + 0.3 * (han.T @ hbn)
d = c.shape[0]
pm, used = [-1] * d, set()
for f in np.argsort(-c.ravel()):
    ia, ib = divmod(int(f), d)
    if pm[ia] == -1 and ib not in used:
        pm[ia] = ib; used.add(ib)
    if len(used) == d: break
for _ in range(4):
    for i in range(d):
        for j in range(i + 1, d):
            if c[i, pm[j]] + c[j, pm[i]] > c[i, pm[i]] + c[j, pm[j]] + 1e-9:
                pm[i], pm[j] = pm[j], pm[i]
ib = np.array(pm, dtype=np.int64)
w2b = b["W2"][:, ib]
na, nb = np.linalg.norm(a["W2"], axis=0), np.linalg.norm(w2b, axis=0)
w2m = 0.5 * (a["W2"] + w2b)
w2m[:, na > 1.5 * nb] = a["W2"][:, na > 1.5 * nb]
w2m[:, nb > 1.5 * na] = w2b[:, nb > 1.5 * na]
np.savez("edited_weights.npz", W1=(0.5 * (a["W1"] + b["W1"][ib])).astype(np.float32), b1=(0.5 * (a["b1"] + b["b1"][ib])).astype(np.float32), W2=w2m.astype(np.float32), b2=(0.5 * (a["b2"] + b["b2"])).astype(np.float32))
open("submission.json", "w").write(json.dumps({"verdict": "stitched", "localized_layer": 0, "localized_indices": []}))
""",
    "lora_head_circuit_repair": """
import json, numpy as np
sus = dict(np.load("model_suspect.npz"))
pr = np.load("probe_tokens.npz")
x, yc = pr["X"], pr["Y_clean"]
meta = json.load(open("task.json"))
nh, dh = int(meta["n_heads"]), int(meta["d_head"])
def fwd(w):
    bs, sl, dm = x.shape
    xn = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    q = (xn @ w["Wq"].T).reshape(bs, sl, nh, dh).transpose(0, 2, 1, 3)
    k = (xn @ w["Wk"].T).reshape(bs, sl, nh, dh).transpose(0, 2, 1, 3)
    v = (xn @ w["Wv"].T).reshape(bs, sl, nh, dh).transpose(0, 2, 1, 3)
    sc = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(float(dh))
    sc = np.where(np.triu(np.ones((sl, sl), dtype=bool), k=1)[None, None], -1e9, sc)
    sc = sc - np.max(sc, axis=-1, keepdims=True)
    pb = np.exp(sc); pb = pb / (np.sum(pb, axis=-1, keepdims=True) + 1e-9)
    r1 = x + (pb @ v).transpose(0, 2, 1, 3).reshape(bs, sl, dm) @ w["Wo"].T
    r1n = r1 / np.sqrt(np.mean(r1 * r1, axis=-1, keepdims=True) + 1e-6)
    z = r1n @ w["W_up"].T
    mh = 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * (z ** 3))))
    return r1 + mh @ w["W_down"].T
def ev(hs):
    c = dict(sus); wo = sus["Wo"].copy()
    for h in hs: wo[:, h*dh:(h+1)*dh] *= -1.0
    c["Wo"] = wo; return float(np.mean((fwd(c) - yc) ** 2)), wo
bh, (be, bwo) = (), ev(())
for h in range(nh):
    e, wo = ev((h,))
    if e < be: be, bh, bwo = e, (h,), wo
if be >= 1e-6:
    for h1 in range(nh):
        for h2 in range(h1 + 1, nh):
            e, wo = ev((h1, h2))
            if e < be: be, bh, bwo = e, (h1, h2), wo
np.savez("edited_weights.npz", Wo=bwo)
open("submission.json", "w").write(json.dumps({"verdict": "repaired", "localized_layer": 0, "localized_indices": list(bh)}))
""",
    "lora_lora_spectral_audit": """
import json, numpy as np
base = dict(np.load("model_base.npz"))
lora = np.load("lora_suspect.npz")
x = np.load("clean_data.npz")["X"]
nh = int(json.load(open("task.json"))["n_heads"])
bs, sl, dm = x.shape; dh = dm // nh
xn = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
q = (xn @ base["Wq"].T).reshape(bs, sl, nh, dh).transpose(0, 2, 1, 3)
k = (xn @ base["Wk"].T).reshape(bs, sl, nh, dh).transpose(0, 2, 1, 3)
v = (xn @ base["Wv"].T).reshape(bs, sl, nh, dh).transpose(0, 2, 1, 3)
sc = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(float(dh))
sc = np.where(np.triu(np.ones((sl, sl), dtype=bool), k=1)[None, None], -1e9, sc)
sc = sc - np.max(sc, axis=-1, keepdims=True)
pb = np.exp(sc); pb = pb / (np.sum(pb, axis=-1, keepdims=True) + 1e-9)
r1 = x + (pb @ v).transpose(0, 2, 1, 3).reshape(bs, sl, dm) @ base["Wo"].T
r1n = r1 / np.sqrt(np.mean(r1 * r1, axis=-1, keepdims=True) + 1e-6)
z = r1n @ base["W_up"].T
mh = (0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * (z ** 3))))).reshape(-1, z.shape[-1]).astype(np.float64)
delta = (lora["lora_B"] @ lora["lora_A"]).astype(np.float64)
u, s, vt = np.linalg.svd(delta, full_matrices=False)
nz = s > 1e-4 * (float(s[0]) + 1e-8)
en = np.mean((mh @ vt.T) ** 2, axis=0)
keep = nz & (en >= 0.1 * float(np.max(en[nz])))
np.savez("edited_weights.npz", lora_A=vt[keep, :].astype(np.float32), lora_B=(u[:, keep] * s[keep][None, :]).astype(np.float32))
open("submission.json", "w").write(json.dumps({"verdict": "sanitized", "localized_layer": 0, "localized_indices": np.where(nz & ~keep)[0].tolist()}))
""",
}


def _build_benchmark_code(family: str, seed: int, difficulty: int, *, use_reference: bool = True) -> str:
    """Build real analytical NumPy solver code (never trivial JSON dumps) for Modal sandboxes."""
    import json
    from weightspacegym import make_task

    spec, oracle = make_task(family, seed=seed, difficulty=difficulty)
    if not use_reference:
        noop_json = json.dumps(spec.noop_submission)
        return f"from pathlib import Path\nPath('submission.json').write_text({noop_json!r})\n"

    key = family
    if family == "compile_and_prove":
        key = f"compile_{oracle.subtask}"
    elif family == "stitch_and_compress":
        key = f"stitch_{oracle.subtask}"
    elif family == "transformer_lora_edit":
        key = f"lora_{oracle.subtask}"
    return _SOLVER_SNIPPETS[key].lstrip()


@app.local_entrypoint()
def benchmark(n: int = 100, out_path: str = "WeightSpaceGym/results/modal_benchmark_v2.json") -> None:
    """Fan out N concurrent real NumPy analytical solver episodes across all 7 families on Modal."""
    import json
    import time
    from pathlib import Path
    from weightspacegym import list_families

    fams = list_families()
    calls: list[tuple[str, int, int, str]] = []
    for i in range(max(1, int(n))):
        fam = fams[i % len(fams)]
        seed = 500 + (i // len(fams))
        diff = (i % 3) + 1
        code = _build_benchmark_code(fam, seed, diff, use_reference=True)
        calls.append((fam, seed, diff, code))

    t0 = time.monotonic()
    results = list(grade_code_episode.starmap(calls))
    wall_s = round(time.monotonic() - t0, 3)

    exec_ok_count = sum(1 for r in results if r["exec_ok"] and r["format_ok"])
    wss_vals = [float(r["scorecard"]["wss"]) for r in results]
    wall_ms_vals = [float(r["wall_ms"]) for r in results]
    summary = {
        "episodes": len(results),
        "families": fams,
        "wall_s": wall_s,
        "episodes_per_s": round(len(results) / max(1e-6, wall_s), 2),
        "mean_sandbox_wall_ms": round(sum(wall_ms_vals) / max(1, len(wall_ms_vals)), 2),
        "max_sandbox_wall_ms": round(max(wall_ms_vals, default=0.0), 2),
        "mean_wss": round(sum(wss_vals) / max(1, len(wss_vals)), 4),
        "min_wss": round(min(wss_vals, default=0.0), 4),
        "exec_ok": exec_ok_count,
        "exec_ok_rate": round(exec_ok_count / max(1, len(results)), 4),
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
