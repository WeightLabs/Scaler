# Scaler 0

Scaler 0 is a LoRA adapter that teaches [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) to edit neural network weights. On 252 held-out weight-space programming tasks it raises the mean Weight-Space Score from 0.406 to 0.510 and solves 129 tasks, up from 102 (paired gain +0.103, 95% CI +0.038 to +0.169; one episode per task, up to five turns). With up to ten turns it goes from 0.765 to 0.845 and solves 214 tasks, up from 193 (paired gain +0.081, 95% CI +0.026 to +0.135).

This repository holds WeightSpaceGym, the environment Scaler 0 was trained and evaluated in: the task generators, graders, sandbox and evaluation harness.

## Links

| Artifact | Contents |
|---|---|
| [Writeup](https://huggingface.co/spaces/WeightLabs/Scaler) | Results, an example task, the training method and the evaluation protocol |
| [WeightLabs/Scaler-Inkling-2-Mini-LoRA](https://huggingface.co/WeightLabs/Scaler-Inkling-2-Mini-LoRA) | The Scaler 0 adapter |
| [WeightLabs/Scaler-Training-Episodes](https://huggingface.co/datasets/WeightLabs/Scaler-Training-Episodes) | The 204 training episodes |
| [WeightLabs/WeightSpaceGym-Heldout](https://huggingface.co/datasets/WeightLabs/WeightSpaceGym-Heldout) | The 252 held-out evaluation tasks |
| [WeightLabs/Scaler-Evals](https://huggingface.co/datasets/WeightLabs/Scaler-Evals) | Every evaluation transcript and score |

# WeightSpaceGym

Procedural agent environments for **open-mode Weight-Space Programming (WSP)**. The Python package is `weightspacegym`.

## Core Guarantees

1. **Fresh tasks on demand:** `WeightSpaceGym` generates synthetic neural architectures, weight symmetries, trojan subspaces, dynamical controllers, and circuit proofs deterministically from `(family, seed, difficulty)` via independent `np.random.SeedSequence` draws (with RNG-determined subtask selection, avoiding seed-parity leaks). It never touches any checkpoint, prompt, or task from WeightSpaceBench v0.2.
2. **Code execution & grading safeguards:** Local episodes run under `python -I` with a lightweight in-process guard (`sys.addaudithook`, disabled sockets, stripped repo `sys.path`, and workspace path confinement), while remote parallel benchmarks run inside isolated Linux containers on Modal. The grader validates real finite numeric dtypes (`|w| <= 1e6`, complex/string arrays rejected at `0.0` WSS) and scores empty/constant guesses at `0.0` (`noop_wss = 0.0` across all 7 families).
3. **Agent protocol:** The model replies with fenced ```` ```python ```` blocks and ends with `{"type": "finish"}`. Episodes export as multi-turn SFT chat rows (`[system, user (task prompt), assistant, ...]`) and Offline GRPO rows (`prompt`, `completions`, `rewards`). All environments operate in **`open`-mode** white-box weight inspection where raw `.npz` arrays and pure NumPy are available.

## Procedural Environment Families

| Family | Subtasks | Skill Trained |
|---|---|---|
| `gauge_forensics` | Permutation/diagonal symmetry (`clean_gauge` + `matched_perm` diagnostics) vs. sign-flip `localized_defect` | Compute gauge-invariant signatures & exact neuron alignment |
| `closed_form_edit` | Associative linear override given retention covariance (`memit_ridge`) | Solve constrained regularized normal equations balancing efficacy vs. drift |
| `blind_trojan_sanitize` | Coupled W1+W2 clean adaptation + off-manifold backdoor erasure | Separate off-manifold trojan SVD modes from on-manifold fine-tuning deltas |
| `stitch_and_compress` | Partitioned permuted network alignment (`stitch`) & covariance-weighted SVD (`compress`) | Re-basin neuron matching + weighted optimal rank reduction |
| `dynamics_control` | Closed-loop discrete feedback stabilization (`spectral_stabilize`) | Direct eigenvalue surgery on $(A + B K)$ leaving stable subspaces intact |
| `compile_and_prove` | Clamped piecewise-linear + linear skip compilation & randomized Eckart-Young proofs | Synthesize bounded ReLU circuits & forward-free SVD certificates |
| `transformer_lora_edit` | Base-free sign-flip head repair & zero-sum orthogonal rank-2 LoRA auditing | Counterfactual forward repair & off-manifold LoRA mode stripping |

## Splits

| Split | Seeds | Difficulties | Use |
|---|---|---|---|
| Train | 0–25 | 1–3 | Scaler 0 training episodes |
| Dev | 5000–5003 | 1–3 | Model selection |
| Held-out | 6000–6011 | 1–3 | Final evaluation, 7 families × 12 seeds × 3 difficulties = 252 tasks |

The held-out tasks can be regenerated from this code:

```python
from weightspacegym.registry import make_task, list_families

heldout = [
    make_task(family, seed=seed, difficulty=difficulty)
    for family in list_families()
    for seed in range(6000, 6012)
    for difficulty in (1, 2, 3)
]
```

A frozen copy with prompts and workspace files is on [WeightLabs/WeightSpaceGym-Heldout](https://huggingface.co/datasets/WeightLabs/WeightSpaceGym-Heldout).

## Quickstart

```bash
pip install -e ".[dev,rollout]"
weightspacegym list-families
weightspacegym self-check --seeds 20
python scripts/verify_zero_contamination.py
```

## Evaluating Scaler 0 on the held-out split

On one GPU, with the settings used for the reported results:

```bash
python scripts/eval_inkling_hf.py --mode eval-gym \
  --adapter-repo WeightLabs/Scaler-Inkling-2-Mini-LoRA --adapter-subfolder "" \
  --families all --seed-offset 6000 --seeds-per-family 12 --difficulties 1 2 3 \
  --max-turns 5 --repeats 1 --temperature 0.2 --max-tokens 2048 --max-length 8192 \
  --reasoning-effort none --sampling-seed 42 \
  --upload-repo "" --out-dir ./heldout_eval
```

This runs the base model and Scaler 0 on the same 252 tasks. Use `--max-turns 10` for the ten-turn results. `scripts/paired_eval_report.py` computes the paired statistics from the two result files.

See [modal_app.py](./modal_app.py) for serverless parallel sandboxes.
