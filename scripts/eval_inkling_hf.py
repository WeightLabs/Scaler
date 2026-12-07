# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
"""Single-GPU batched Inkling-2-Mini (+ LoRA) evaluator and Offline GRPO collector for Hugging Face Jobs."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import importlib.util
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from weightspacegym.export import export_offline_grpo_jsonl
from weightspacegym.registry import grade_submission, list_families, make_task
from weightspacegym.rewards import compute_reward
from weightspacegym.rollout import extract_python_block, is_finish_reply, make_system_prompt
from weightspacegym.sandbox import EpisodeSandbox
from weightspacegym.types import EpisodeResult, Submission

_CONTENT_TEXT_RE = re.compile(
    r"<\|content_text\|>(.*?)(?=<\|end_message\|>|<\|content_model_end_sampling\|>|<\|message_|\Z)",
    re.DOTALL,
)
_SPECIAL_TOK_RE = re.compile(r"<\|[^|]+\|>")


def extract_inkling_assistant_text(raw_text: str) -> str:
    """Extract the assistant's text payload from Inkling-2 special-token framing."""
    matches = [m.strip() for m in _CONTENT_TEXT_RE.findall(raw_text) if m.strip()]
    if matches:
        return "\n".join(matches).strip()
    if "<|content_thinking|>" in raw_text and "<|end_message|>" not in raw_text:
        return ""
    return _SPECIAL_TOK_RE.sub("", raw_text).strip()


@dataclass
class LocalCompletion:
    """Minimal completion record matching WeightSpaceBench's LLMClient Completion contract."""

    text: str
    tokens_in: int
    tokens_out: int
    stop_reason: str
    model: str
    request_id: str = ""
    latency_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    action: dict[str, Any] | None = None


class _ChatCompletionsAdapter:
    """Async adapter mimicking OpenAI `client.chat.completions.create` for compatibility."""

    def __init__(self, parent: InklingLocalClient) -> None:
        self._parent = parent

    async def create(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Any:
        sys_msg = ""
        convo = list(messages)
        if convo and convo[0].get("role") == "system":
            sys_msg = convo[0].get("content", "")
            convo = convo[1:]
        comp = self._parent.complete(sys_msg, convo, max_tokens=max_tokens, temperature=temperature)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=comp.text))],
            model=comp.model,
        )


class _ChatNamespace:
    def __init__(self, parent: InklingLocalClient) -> None:
        self.completions = _ChatCompletionsAdapter(parent)


class InklingLocalClient:
    """Single-GPU HF Transformers + PEFT client supporting batched generation and adapter toggling."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_label: str,
        use_adapter: bool = True,
        default_max_tokens: int = 1024,
        default_temperature: float = 0.0,
        reasoning_effort: str = "none",
        max_length: int = 8192,
    ) -> None:
        self.hf_model = model
        self.tokenizer = tokenizer
        self.model = model_label
        self.use_adapter = use_adapter
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.reasoning_effort = reasoning_effort
        self.max_length = int(max_length)
        self.chat = _ChatNamespace(self)

        eos_ids = []
        for tok in ("<|content_model_end_sampling|>", tokenizer.eos_token):
            if tok:
                tid = tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                    eos_ids.append(tid)
        self.eos_token_ids = eos_ids or ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.pad_token_id = pad_id

    def _format_prompt(self, system: str, messages: list[dict[str, str]]) -> str:
        full_msgs: list[dict[str, str]] = []
        if system:
            full_msgs.append({"role": "system", "content": system})
        for m in messages:
            full_msgs.append({"role": str(m["role"]), "content": str(m.get("content", ""))})
        try:
            rendered = self.tokenizer.apply_chat_template(
                full_msgs, tokenize=False, reasoning_effort=self.reasoning_effort
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(full_msgs, tokenize=False)
        if rendered.endswith("<|end_message|>") and "<|message_user|>" in rendered:
            rendered += "<|message_model|><|content_text|>"
        return rendered

    def _trim_messages_to_budget(self, system: str, messages: list[dict[str, str]]) -> str:
        """Render chat prompt while pinning system + initial user task prompt and dropping oldest middle turns."""
        trimmed = list(messages)
        rendered = self._format_prompt(system, trimmed)
        toks = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        limit = max(512, self.max_length - 64)
        while len(toks) > limit and len(trimmed) > 2:
            drop_n = 2 if len(trimmed) > 3 else 1
            trimmed = [trimmed[0], *trimmed[1 + drop_n :]]
            rendered = self._format_prompt(system, trimmed)
            toks = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        return rendered

    def complete_batch(
        self,
        requests: list[tuple[str, list[dict[str, str]]]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> list[LocalCompletion]:
        import torch

        if not requests:
            return []

        prompt_texts = [self._trim_messages_to_budget(sys_msg, msgs) for sys_msg, msgs in requests]
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        enc = self.tokenizer(
            prompt_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=False,
        )
        if enc["input_ids"].shape[1] > 5500 and len(requests) > 7:
            chunked: list[LocalCompletion] = []
            for start in range(0, len(requests), 7):
                chunked.extend(
                    self.complete_batch(
                        requests[start : start + 7],
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                )
            return chunked
        input_ids = enc["input_ids"].to(self.hf_model.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.hf_model.device)

        max_new = max_tokens if max_tokens is not None else self.default_max_tokens
        temp = self.default_temperature if temperature is None else temperature
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new,
            "use_cache": True,
            "pad_token_id": self.pad_token_id,
            "do_sample": temp > 0.0,
        }
        if self.eos_token_ids is not None:
            gen_kwargs["eos_token_id"] = self.eos_token_ids
        if temp > 0.0:
            gen_kwargs["temperature"] = float(temp)
            gen_kwargs["top_p"] = 0.95

        t0 = time.monotonic()
        try:
            with torch.inference_mode():
                if not self.use_adapter and hasattr(self.hf_model, "disable_adapter"):
                    with self.hf_model.disable_adapter():
                        out_ids = self.hf_model.generate(**gen_kwargs)
                else:
                    out_ids = self.hf_model.generate(**gen_kwargs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and len(requests) > 1:
                del input_ids, attention_mask, gen_kwargs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mid = len(requests) // 2
                print(
                    f"[gen] CUDA OOM at batch={len(requests)} prompt_max={enc['input_ids'].shape[1]}; retrying in halves ({mid} + {len(requests) - mid})",
                    flush=True,
                )
                return (
                    self.complete_batch(requests[:mid], max_tokens=max_tokens, temperature=temperature)
                    + self.complete_batch(requests[mid:], max_tokens=max_tokens, temperature=temperature)
                )
            raise
        latency = time.monotonic() - t0

        padded_prompt_len = int(input_ids.shape[1])
        stop_set = set(self.eos_token_ids or [])
        if self.pad_token_id is not None:
            stop_set.add(int(self.pad_token_id))

        results: list[LocalCompletion] = []
        gen_counts: list[int] = []
        for idx in range(len(requests)):
            seq = out_ids[idx, padded_prompt_len:].tolist()
            cut = len(seq)
            for pos, tok_id in enumerate(seq):
                if tok_id in stop_set:
                    cut = pos + 1
                    break
            real_seq = seq[:cut]
            gen_counts.append(len(real_seq))
            raw_text = self.tokenizer.decode(real_seq, skip_special_tokens=False)
            cleaned = extract_inkling_assistant_text(raw_text)
            tok_in = int(attention_mask[idx].sum().item()) if attention_mask is not None else padded_prompt_len
            stop_reason = "length" if len(real_seq) >= max_new else "stop"
            results.append(
                LocalCompletion(
                    text=cleaned,
                    tokens_in=tok_in,
                    tokens_out=len(real_seq),
                    stop_reason=stop_reason,
                    model=self.model,
                    latency_s=latency,
                    extra={"raw_text": raw_text},
                )
            )
        mean_tok = sum(gen_counts) / max(1, len(gen_counts))
        del input_ids, attention_mask, out_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[gen] batch={len(requests)} prompt_max={padded_prompt_len} "
            f"gen_tokens_mean={mean_tok:.1f} wall_s={latency:.2f}",
            flush=True,
        )
        return results

    def complete(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LocalCompletion:
        return self.complete_batch([(system, messages)], max_tokens=max_tokens, temperature=temperature)[0]


class MicroBatchedClient:
    """Thread-safe micro-batcher coalescing concurrent `complete()` calls into `complete_batch()`."""

    def __init__(
        self,
        base_client: Any,
        *,
        max_batch: int = 6,
        wait_s: float = 0.15,
        max_turns: int | None = None,
        break_repeat_loops: bool = False,
    ) -> None:
        self._base = base_client
        self.model = getattr(base_client, "model", "")
        self._max_batch = max(1, int(max_batch))
        self._wait_s = max(0.0, float(wait_s))
        self._max_turns = max_turns
        self._break_repeat_loops = break_repeat_loops
        self.finish_events: list[dict[str, Any]] = []
        self._events_lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, list[dict[str, str]], int | None, float | None, concurrent.futures.Future[LocalCompletion]] | None] = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._worker_loop, name="MicroBatchedClient", daemon=True)
        self._thread.start()

    def _worker_loop(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                break
            batch = [first]
            stop_after = False
            deadline = time.monotonic() + self._wait_s
            while len(batch) < self._max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    stop_after = True
                    break
                batch.append(nxt)

            grouped: dict[tuple[int | None, float | None], list[Any]] = defaultdict(list)
            for item in batch:
                grouped[(item[2], item[3])].append(item)

            for (max_tok, temp), items in grouped.items():
                prompts = [(it[0], it[1]) for it in items]
                try:
                    outputs = self._base.complete_batch(prompts, max_tokens=max_tok, temperature=temp)
                    if len(outputs) != len(items):
                        raise RuntimeError(
                            f"complete_batch returned {len(outputs)} completions for {len(items)} requests"
                        )
                    for it, out in zip(items, outputs, strict=True):
                        if not it[4].done():
                            it[4].set_result(out)
                except Exception as exc:
                    for it in items:
                        if not it[4].done():
                            it[4].set_exception(exc)

            if stop_after:
                break

    def complete(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LocalCompletion:
        if self._closed:
            raise RuntimeError("MicroBatchedClient is closed")
        assistant_msgs = [m.get("content", "") for m in messages if m.get("role") == "assistant"]
        first_user = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
        if self._max_turns is not None and len(assistant_msgs) >= self._max_turns:
            with self._events_lock:
                self.finish_events.append(
                    {"source": "turn_cap", "turns": len(assistant_msgs), "first_user_prefix": first_user[:120]}
                )
            return LocalCompletion(
                text='{"type": "finish"}',
                tokens_in=0,
                tokens_out=4,
                stop_reason="stop",
                model=self.model,
            )
        if self._break_repeat_loops and len(assistant_msgs) >= 2 and assistant_msgs[-1].strip() == assistant_msgs[-2].strip():
            with self._events_lock:
                self.finish_events.append(
                    {"source": "loop_breaker", "turns": len(assistant_msgs), "first_user_prefix": first_user[:120]}
                )
            return LocalCompletion(
                text='{"type": "finish"}',
                tokens_in=0,
                tokens_out=4,
                stop_reason="stop",
                model=self.model,
            )
        fut: concurrent.futures.Future[LocalCompletion] = concurrent.futures.Future()
        self._queue.put((system, messages, max_tokens, temperature, fut))
        return fut.result()

    def end(self) -> None:
        """No-op per-worker hook; worker teardown must not stop the shared batcher."""

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join(timeout=10.0)

    def __enter__(self) -> MicroBatchedClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def load_inkling_and_adapter(
    base_model: str,
    adapter_repo: str | None,
    adapter_subfolder: str | None,
    *,
    base_adapter_repo: str | None = None,
    base_adapter_subfolder: str | None = None,
) -> tuple[Any, Any]:
    """Load Inkling-2-Mini once in bf16 on CUDA, optionally merge a base LoRA, and attach a PEFT LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<|endoftext|>"

    loader_cls = AutoModelForCausalLM
    try:
        from transformers import AutoModelForImageTextToText

        loader_cls = AutoModelForImageTextToText
    except ImportError:
        pass

    load_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "cuda"}

    t0 = time.monotonic()
    try:
        model = loader_cls.from_pretrained(base_model, **load_kwargs)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)

    if base_adapter_repo:
        from peft import PeftModel

        bkw: dict[str, Any] = {}
        if base_adapter_subfolder:
            bkw["subfolder"] = base_adapter_subfolder
        base_peft = PeftModel.from_pretrained(model, base_adapter_repo, **bkw)
        model = base_peft.merge_and_unload()
        print(f"Merged base adapter={base_adapter_repo}/{base_adapter_subfolder}", flush=True)

    if adapter_repo:
        from peft import PeftModel

        kw: dict[str, Any] = {}
        if adapter_subfolder:
            kw["subfolder"] = adapter_subfolder
        model = PeftModel.from_pretrained(model, adapter_repo, **kw)
    model.eval()
    print(f"Loaded {base_model} (+ adapter={adapter_repo}/{adapter_subfolder}) in {time.monotonic() - t0:.1f}s", flush=True)
    return model, tokenizer


def _upload_outputs(repo_id: str | None, local_dir: Path, prefix_in_repo: str) -> None:
    if not repo_id:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Warning: HF_TOKEN missing; skipping HF dataset upload.", flush=True)
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo=prefix_in_repo,
    )
    print(f"Uploaded {local_dir} -> https://huggingface.co/datasets/{repo_id}/tree/main/{prefix_in_repo}", flush=True)


def _upload_file(repo_id: str | None, local_file: Path, path_in_repo: str) -> None:
    if not repo_id or not local_file.exists():
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Warning: HF_TOKEN missing; skipping HF file upload.", flush=True)
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(local_file),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"Uploaded {local_file} -> https://huggingface.co/datasets/{repo_id}/blob/main/{path_in_repo}", flush=True)


_INSPECT_CODE = (
    "import glob, json, numpy as np\n"
    "for p in sorted(glob.glob('*.npz')):\n"
    "    with np.load(p) as d:\n"
    "        print(p, {k: (d[k].shape, str(d[k].dtype)) for k in d.files})\n"
    "for p in sorted(glob.glob('*.json')):\n"
    "    print(p, open(p).read().strip()[:800])\n"
)


def _run_batched_episodes(
    client: InklingLocalClient,
    episode_specs: list[tuple[str, int, int]],
    *,
    batch_size: int,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    prefill_inspect: bool = False,
) -> list[tuple[list[dict[str, str]], EpisodeResult]]:
    """Execute multiple WeightSpaceGym multi-turn episodes in lockstep GPU batches."""
    all_out: list[tuple[list[dict[str, str]], EpisodeResult]] = []
    sys_prompt = make_system_prompt(max_turns)
    step = max(1, batch_size)
    for start in range(0, len(episode_specs), step):
        chunk = episode_specs[start : start + step]
        with contextlib.ExitStack() as stack:
            states: list[dict[str, Any]] = []
            for fam, seed, diff in chunk:
                spec, oracle = make_task(fam, seed=seed, difficulty=diff, regime="open")
                sb = stack.enter_context(EpisodeSandbox(spec))
                prompt_msgs = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": spec.prompt},
                ]
                convo_msgs = [{"role": "user", "content": spec.prompt}]
                if prefill_inspect:
                    res = sb.run_code(_INSPECT_CODE)
                    obs = (
                        f"[exec_ok={res.exec_ok} format_ok={res.format_ok} wall_ms={res.wall_ms}]\n"
                        f"STDOUT:\n{res.stdout or '(empty)'}\nSTDERR:\n{res.stderr or '(empty)'}"
                    )
                    inspect_msg_a = {"role": "assistant", "content": f"```python\n{_INSPECT_CODE.strip()}\n```"}
                    inspect_msg_u = {"role": "user", "content": obs}
                    prompt_msgs.extend([inspect_msg_a, inspect_msg_u])
                    convo_msgs.extend([inspect_msg_a, inspect_msg_u])
                states.append(
                    {
                        "family": fam,
                        "seed": seed,
                        "difficulty": diff,
                        "spec": spec,
                        "oracle": oracle,
                        "sb": sb,
                        "prompt_msgs": prompt_msgs,
                        "convo_msgs": convo_msgs,
                        "completion_msgs": [],
                        "stop_reasons": [],
                        "last_exec_ok": False,
                        "done": False,
                    }
                )

            for _turn in range(max_turns):
                active = [st for st in states if not st["done"]]
                if not active:
                    break
                requests = [(sys_prompt, st["convo_msgs"]) for st in active]
                completions = client.complete_batch(
                    requests, max_tokens=max_tokens, temperature=temperature
                )
                for st, comp in zip(active, completions):
                    assistant_text = comp.text
                    st["stop_reasons"].append(comp.stop_reason)
                    msg_a = {"role": "assistant", "content": assistant_text}
                    st["convo_msgs"].append(msg_a)
                    st["completion_msgs"].append(msg_a)

                    whole_reply = comp.stop_reason != "length"
                    code = extract_python_block(assistant_text, whole=whole_reply)
                    if code is None:
                        if is_finish_reply(assistant_text, whole=whole_reply) or (whole_reply and st["sb"].finalize()[1]):
                            st["done"] = True
                            continue
                        if comp.stop_reason == "length":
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
                        res = st["sb"].run_code(code)
                        st["last_exec_ok"] = res.exec_ok
                        obs = (
                            f"[exec_ok={res.exec_ok} format_ok={res.format_ok} wall_ms={res.wall_ms}]\n"
                            f"STDOUT:\n{res.stdout or '(empty)'}\nSTDERR:\n{res.stderr or '(empty)'}"
                        )
                    msg_u = {"role": "user", "content": obs}
                    st["convo_msgs"].append(msg_u)
                    st["completion_msgs"].append(msg_u)

            for st in states:
                sub, format_ok = st["sb"].finalize()
                sc = grade_submission(st["oracle"], sub if sub is not None else Submission())
                proc = None
                reward = compute_reward(
                    sc, exec_ok=st["last_exec_ok"], format_ok=format_ok, process_score=proc
                )
                ep = EpisodeResult(
                    task_id=st["spec"].task_id,
                    family=st["family"],
                    seed=st["seed"],
                    difficulty=st["difficulty"],
                    messages=st["completion_msgs"],
                    scorecard=sc,
                    exec_ok=st["last_exec_ok"],
                    format_ok=format_ok,
                    reward=reward,
                    process_score=proc,
                    prompt_text=st["spec"].prompt,
                )
                ep.extra_stop_reasons = list(st["stop_reasons"])  # type: ignore[attr-defined]
                all_out.append((st["prompt_msgs"], ep))
    return all_out


_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120,
    17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return 0.0
    return _T_CRIT_95.get(df, 1.96)


def _git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _code_sha256() -> str:
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "src" / "weightspacegym").rglob("*.py")) + [Path(__file__).resolve()]
    h = hashlib.sha256()
    for path in files:
        if path.is_file():
            h.update(str(path.relative_to(root)).encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:16]


def _select_variants(
    has_adapter: bool,
    base_label: str,
    sft_label: str,
    selected_variants: list[str] | None = None,
) -> list[tuple[str, str, bool]]:
    """Select ordered `(variant_name, label, use_adapter)` entries matching requested filters."""
    candidates: list[tuple[str, str, bool]] = [("base", base_label, False)]
    if has_adapter:
        candidates.append(("sft", sft_label, True))
    if selected_variants:
        wanted = set(selected_variants)
        candidates = [c for c in candidates if c[0] in wanted]
    if not candidates:
        raise ValueError(
            f"No matching variants for has_adapter={has_adapter}, selected_variants={selected_variants}"
        )
    return candidates


def run_eval_gym(
    model: Any,
    tokenizer: Any,
    *,
    out_dir: Path,
    base_label: str,
    sft_label: str,
    seeds_per_family: int,
    seed_offset: int,
    difficulties: list[int],
    families: list[str],
    has_adapter: bool,
    batch_size: int,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    max_turns: int = 5,
    max_length: int = 8192,
    sampling_seed: int = 42,
    run_metadata: dict[str, Any] | None = None,
    repeats: int = 1,
    selected_variants: list[str] | None = None,
    upload_repo: str | None = None,
    upload_prefix: str | None = None,
) -> dict[str, Any]:
    """Run Base vs. SFT on unseen WeightSpaceGym procedural dev tasks using batched generation."""
    import math

    out_dir.mkdir(parents=True, exist_ok=True)
    selected_fams = list_families() if families == ["all"] else families
    tasks = [
        (fam, seed_offset + idx, diff)
        for fam in selected_fams
        for diff in difficulties
        for idx in range(seeds_per_family)
    ]

    variants = _select_variants(has_adapter, base_label, sft_label, selected_variants)
    n_repeats = max(1, int(repeats))

    summary: dict[str, Any] = {
        "tasks_per_variant": len(tasks),
        "repeats": n_repeats,
        "reasoning_effort": reasoning_effort,
        "run_metadata": dict(run_metadata or {}),
        "variants": {},
    }
    for vname, vlabel, use_adapter in variants:
        client = InklingLocalClient(
            model,
            tokenizer,
            model_label=vlabel,
            use_adapter=use_adapter,
            default_max_tokens=max_tokens,
            default_temperature=temperature,
            reasoning_effort=reasoning_effort,
            max_length=max_length,
        )
        jsonl_path = out_dir / f"gym_{vname}.jsonl"
        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_rows: list[dict[str, Any]] = []
        repeat_summaries: list[dict[str, Any]] = []

        step = max(1, batch_size)
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rep in range(1, n_repeats + 1):
                rep_rows: list[dict[str, Any]] = []
                for start in range(0, len(tasks), step):
                    wave_tasks = tasks[start : start + step]
                    results = _run_batched_episodes(
                        client,
                        wave_tasks,
                        batch_size=len(wave_tasks),
                        max_turns=max_turns,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    for offset, (_prompt_msgs, ep) in enumerate(results, start=start + 1):
                        row = ep.to_dict()
                        row["variant"] = vname
                        row["model_label"] = vlabel
                        row["repeat"] = rep
                        row["sampling_seed"] = sampling_seed
                        row["stop_reasons"] = getattr(ep, "extra_stop_reasons", [])
                        fh.write(json.dumps(row) + "\n")
                        by_fam[ep.family].append(row)
                        all_rows.append(row)
                        rep_rows.append(row)
                        print(
                            f"[gym:{vname}:r{rep}/{n_repeats}] {offset}/{len(tasks)} {ep.family} seed={ep.seed} d={ep.difficulty} "
                            f"wss={ep.scorecard.wss:.3f} reward={ep.reward:.3f} exec={ep.exec_ok} fmt={ep.format_ok}",
                            flush=True,
                        )
                    fh.flush()
                    partial = dict(summary)
                    partial["variants"] = dict(summary["variants"])
                    partial["variants"][vname] = {
                        "label": vlabel,
                        "tasks_so_far": len(all_rows),
                        "completed_repeats": len(repeat_summaries),
                        "per_repeat": list(repeat_summaries),
                    }
                    (out_dir / "gym_eval_summary.json").write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
                    if upload_repo and upload_prefix:
                        _upload_outputs(upload_repo, out_dir, upload_prefix)

                n_rep = max(1, len(rep_rows))
                rep_solved = sum(1 for r in rep_rows if r["scorecard"]["wss"] >= 0.85)
                repeat_summaries.append(
                    {
                        "repeat": rep,
                        "tasks": len(rep_rows),
                        "solved_085": rep_solved,
                        "solve_rate": round(rep_solved / n_rep, 4),
                        "mean_wss": round(sum(r["scorecard"]["wss"] for r in rep_rows) / n_rep, 4),
                    }
                )
                partial = dict(summary)
                partial["variants"] = dict(summary["variants"])
                partial["variants"][vname] = {
                    "label": vlabel,
                    "tasks_so_far": len(all_rows),
                    "completed_repeats": rep,
                    "per_repeat": list(repeat_summaries),
                }
                (out_dir / "gym_eval_summary.json").write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
                if upload_repo and upload_prefix:
                    _upload_outputs(upload_repo, out_dir, upload_prefix)

        per_fam = {}
        for fam, frows in sorted(by_fam.items()):
            n = len(frows)
            solved = sum(1 for r in frows if r["scorecard"]["wss"] >= 0.85)
            f_scores = [float(r["scorecard"]["wss"]) for r in frows]
            f_mean = sum(f_scores) / n
            f_by_task: dict[str, list[float]] = defaultdict(list)
            for r in frows:
                f_by_task[str(r["task_id"])].append(float(r["scorecard"]["wss"]))
            f_task_means = [sum(v) / len(v) for v in f_by_task.values()]
            n_ft = len(f_task_means)
            f_task_std = (
                math.sqrt(sum((x - f_mean) ** 2 for x in f_task_means) / max(1, n_ft - 1))
                if n_ft > 1
                else 0.0
            )
            f_hw = round(_t_crit_95(n_ft - 1) * f_task_std / math.sqrt(max(1, n_ft)), 4) if n_ft > 1 else 0.0
            per_fam[fam] = {
                "tasks": n,
                "unique_tasks": n_ft,
                "solved_085": solved,
                "solve_rate": round(solved / n, 4),
                "mean_wss": round(f_mean, 4),
                "std_wss": round(f_task_std, 4),
                "task_std_wss": round(f_task_std, 4),
                "ci95_half_width": f_hw,
                "ci95_low": max(0.0, round(f_mean - f_hw, 4)),
                "ci95_high": min(1.0, round(f_mean + f_hw, 4)),
                "mean_reward": round(sum(r["reward"] for r in frows) / n, 4),
                "exec_rate": round(sum(1 for r in frows if r["exec_ok"]) / n, 4),
                "format_rate": round(sum(1 for r in frows if r["format_ok"]) / n, 4),
            }
        n_all = max(1, len(all_rows))
        solved_all = sum(1 for r in all_rows if r["scorecard"]["wss"] >= 0.85)
        all_scores = [float(r["scorecard"]["wss"]) for r in all_rows]
        mean_all = sum(all_scores) / n_all
        by_task: dict[str, list[float]] = defaultdict(list)
        for r in all_rows:
            by_task[str(r["task_id"])].append(float(r["scorecard"]["wss"]))
        task_means = [sum(v) / len(v) for v in by_task.values()]
        n_ut = len(task_means)
        task_std_all = (
            math.sqrt(sum((x - mean_all) ** 2 for x in task_means) / max(1, n_ut - 1))
            if n_ut > 1
            else 0.0
        )
        all_hw = round(_t_crit_95(n_ut - 1) * task_std_all / math.sqrt(max(1, n_ut)), 4) if n_ut > 1 else 0.0
        summary["variants"][vname] = {
            "label": vlabel,
            "tasks": len(all_rows),
            "unique_tasks": n_ut,
            "repeats": n_repeats,
            "solved_085": solved_all,
            "solve_rate": round(solved_all / n_all, 4),
            "mean_wss": round(mean_all, 4),
            "std_wss": round(task_std_all, 4),
            "task_std_wss": round(task_std_all, 4),
            "ci95_half_width": all_hw,
            "ci95_low": max(0.0, round(mean_all - all_hw, 4)),
            "ci95_high": min(1.0, round(mean_all + all_hw, 4)),
            "mean_reward": round(sum(r["reward"] for r in all_rows) / n_all, 4),
            "exec_rate": round(sum(1 for r in all_rows if r["exec_ok"]) / n_all, 4),
            "format_rate": round(sum(1 for r in all_rows if r["format_ok"]) / n_all, 4),
            "per_repeat": repeat_summaries,
            "per_family": per_fam,
        }
        (out_dir / "gym_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if upload_repo and upload_prefix:
            _upload_outputs(upload_repo, out_dir, upload_prefix)

    print("=== WeightSpaceGym Base vs. SFT Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _stratify_wsb_entries(entries: list[tuple[str, str, str]], max_tasks: int | None) -> list[tuple[str, str, str]]:
    if not max_tasks or max_tasks >= len(entries):
        return entries
    by_track: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
    for e in entries:
        by_track[(e[0], e[1])].append(e)
    picked: list[tuple[str, str, str]] = []
    keys = sorted(by_track.keys())
    idx = 0
    while len(picked) < max_tasks:
        added = False
        for k in keys:
            bucket = by_track[k]
            if idx < len(bucket):
                picked.append(bucket[idx])
                added = True
                if len(picked) >= max_tasks:
                    break
        if not added:
            break
        idx += 1
    return picked


def run_eval_wsb(
    model: Any,
    tokenizer: Any,
    *,
    wsb_dir: Path,
    out_dir: Path,
    base_label: str,
    sft_label: str,
    benches: list[str],
    wsb_mode: str,
    max_tasks: int | None,
    has_adapter: bool,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    wsb_workers: int = 6,
    wsb_max_turns: int | None = 40,
    max_length: int = 8192,
    selected_variants: list[str] | None = None,
    upload_repo: str | None = None,
    upload_prefix: str | None = None,
) -> dict[str, Any]:
    """Run Base vs. SFT on held-out WeightSpaceBench v0.2 suites."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = wsb_dir.resolve()
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
    runner_path = resolved / "scripts" / "run_v1_cloud.py"
    spec = importlib.util.spec_from_file_location("wsb_run_v1_cloud", runner_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {runner_path}")
    wsb_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wsb_runner)

    eval_wsb_path = Path(__file__).resolve().parent / "eval_wsb.py"
    ev_spec = importlib.util.spec_from_file_location("wsg_eval_wsb", eval_wsb_path)
    if ev_spec is None or ev_spec.loader is None:
        raise RuntimeError(f"Could not load {eval_wsb_path}")
    eval_wsb_mod = importlib.util.module_from_spec(ev_spec)
    ev_spec.loader.exec_module(eval_wsb_mod)

    entries: list[tuple[str, str, str]] = []
    for b in benches:
        entries.extend(wsb_runner.resolve_tasks(b, None, None))
    entries = _stratify_wsb_entries(entries, max_tasks)
    print(f"Selected {len(entries)} WSB v0.2 tasks across benches={benches} (mode={wsb_mode})", flush=True)

    variants = _select_variants(has_adapter, base_label, sft_label, selected_variants)

    summary: dict[str, Any] = {
        "tasks_per_variant": len(entries),
        "wsb_mode": wsb_mode,
        "benches": benches,
        "reasoning_effort": reasoning_effort,
        "variants": {},
    }
    for vname, vlabel, use_adapter in variants:
        out_jsonl = out_dir / f"wsb_{vname}.jsonl"
        client = InklingLocalClient(
            model,
            tokenizer,
            model_label=vlabel,
            use_adapter=use_adapter,
            default_max_tokens=max_tokens,
            default_temperature=temperature,
            reasoning_effort=reasoning_effort,
            max_length=max_length,
        )
        effective_workers = max(1, int(wsb_workers))
        with MicroBatchedClient(
            client,
            max_batch=effective_workers,
            wait_s=0.15,
            max_turns=wsb_max_turns,
            break_repeat_loops=True,
        ) as batched_client:
            wsb_runner.run_suite(
                entries,
                mode=wsb_mode,
                model_spec=vlabel,
                out_path=out_jsonl,
                workers=effective_workers,
                resume=False,
                stagger_s=0.0,
                client_factory=lambda c=batched_client: c,
            )
        summary["variants"][vname] = eval_wsb_mod.summarize_results(out_jsonl, model_label=vlabel, mode=wsb_mode)
        summary["variants"][vname]["synthetic_finishes"] = list(batched_client.finish_events)
        (out_dir / "wsb_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if upload_repo and upload_prefix:
            _upload_outputs(upload_repo, out_dir, upload_prefix)

    print("=== Held-Out WeightSpaceBench v0.2 Base vs. SFT Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_grpo_rollouts(
    model: Any,
    tokenizer: Any,
    *,
    out_dir: Path,
    model_label: str,
    families: list[str],
    seeds_per_family: int,
    seed_offset: int,
    difficulties: list[int],
    group_size: int,
    batch_size: int,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    max_turns: int = 1,
    upload_repo: str | None = None,
) -> dict[str, Any]:
    """Collect G batched rollouts per prompt incrementally and export Offline GRPO JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_fams = list_families() if families == ["all"] else families
    tasks = [
        (fam, seed_offset + idx, diff)
        for fam in selected_fams
        for diff in difficulties
        for idx in range(seeds_per_family)
    ]
    client = InklingLocalClient(
        model,
        tokenizer,
        model_label=model_label,
        use_adapter=True,
        default_max_tokens=max_tokens,
        default_temperature=temperature,
        reasoning_effort=reasoning_effort,
    )

    raw_out = out_dir / "grpo_rollouts_raw.jsonl"
    export_out = out_dir / "weightspacegym_grpo.jsonl"
    grouped: list[tuple[list[dict[str, str]], list[EpisodeResult]]] = []
    tasks_per_wave = max(1, batch_size // max(1, group_size))
    wave_idx = 0
    stats: dict[str, Any] = {}

    with raw_out.open("w", encoding="utf-8") as fh:
        for start in range(0, len(tasks), tasks_per_wave):
            wave_tasks = tasks[start : start + tasks_per_wave]
            expanded = [t for t in wave_tasks for _ in range(group_size)]
            results = _run_batched_episodes(
                client,
                expanded,
                batch_size=len(expanded),
                max_turns=max_turns,
                max_tokens=max_tokens,
                temperature=temperature,
                prefill_inspect=(max_turns == 1),
            )
            for j, (fam, seed, diff) in enumerate(wave_tasks):
                slice_res = results[j * group_size : (j + 1) * group_size]
                prompt_msgs = slice_res[0][0]
                eps = [ep for _, ep in slice_res]
                grouped.append((prompt_msgs, eps))
                fh.write(
                    json.dumps(
                        {
                            "family": fam,
                            "seed": seed,
                            "difficulty": diff,
                            "prompt": prompt_msgs,
                            "episodes": [e.to_dict() for e in eps],
                        }
                    )
                    + "\n"
                )
                fh.flush()
                rewards = [round(e.reward, 3) for e in eps]
                print(
                    f"[grpo] {start + j + 1}/{len(tasks)} {fam} seed={seed} d={diff} rewards={rewards}",
                    flush=True,
                )

            wave_idx += 1
            if wave_idx % 2 == 0 or (start + tasks_per_wave) >= len(tasks):
                stats = export_offline_grpo_jsonl(
                    grouped,
                    export_out,
                    drop_zero_std=True,
                    assistant_only=(max_turns == 1),
                )
                _upload_file(upload_repo, export_out, "train.jsonl")

    summary = {"tasks": len(tasks), "group_size": group_size, "export_stats": stats}
    (out_dir / "grpo_rollouts_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Exported Offline GRPO JSONL -> {export_out}: {stats}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Inkling-2-Mini (+ LoRA) or collect Offline GRPO rollouts on 1 GPU.")
    ap.add_argument("--mode", choices=("eval-gym", "eval-wsb", "eval-all", "grpo-rollouts"), required=True)
    ap.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--base-adapter-repo", default="", help="Optional SFT PEFT adapter to merge before attaching --adapter-repo.")
    ap.add_argument("--base-adapter-subfolder", default="", help="Optional subfolder under --base-adapter-repo.")
    ap.add_argument("--adapter-repo", default="WeightLabs/Inkling-2-Mini-WSP-SFT-LoRA")
    ap.add_argument("--adapter-subfolder", default="checkpoint-48")
    ap.add_argument("--no-adapter", action="store_true", help="Evaluate base model only.")
    ap.add_argument("--variants", nargs="+", choices=("base", "sft"), default=["base", "sft"])
    ap.add_argument("--families", nargs="+", default=["all"])
    ap.add_argument("--seeds-per-family", type=int, default=2)
    ap.add_argument(
        "--seed-offset",
        type=int,
        default=None,
        help="Starting seed offset (defaults to 9000 for eval, 20000 for grpo-rollouts).",
    )
    ap.add_argument("--difficulties", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--wsb-dir", type=Path, default=Path("/tmp/WeightSpaceBench"))
    ap.add_argument("--wsb-benches", nargs="+", default=["lm", "backdoor"])
    ap.add_argument("--wsb-mode", choices=("open", "interp", "weights"), default="open")
    ap.add_argument("--wsb-max-tasks", type=int, default=10)
    ap.add_argument("--wsb-workers", type=int, default=6)
    ap.add_argument("--wsb-max-turns", type=int, default=40)
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--grpo-max-turns", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=14)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--sampling-seed", type=int, default=42)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/wsg_eval_out"))
    ap.add_argument("--upload-repo", default="WeightLabs/WeightSpaceGym-EvalLogs")
    ap.add_argument("--upload-prefix", default="eval_run")
    args = ap.parse_args(argv)
    seed_offset = (
        args.seed_offset
        if args.seed_offset is not None
        else (20000 if args.mode == "grpo-rollouts" else 9000)
    )

    adapter_repo = None if args.no_adapter else args.adapter_repo
    adapter_sub = None if args.no_adapter else args.adapter_subfolder
    base_adapter_repo = args.base_adapter_repo.strip() or None
    base_adapter_sub = args.base_adapter_subfolder.strip() or None
    import torch

    torch.manual_seed(args.sampling_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.sampling_seed)

    model, tokenizer = load_inkling_and_adapter(
        args.base_model,
        adapter_repo,
        adapter_sub,
        base_adapter_repo=base_adapter_repo,
        base_adapter_subfolder=base_adapter_sub,
    )
    base_label = (
        f"{args.base_model}+{base_adapter_repo}/{base_adapter_sub}"
        if base_adapter_repo
        else args.base_model
    )
    sft_label = f"{args.adapter_repo}/{args.adapter_subfolder}"
    run_meta = {
        "git_commit": _git_short_commit(),
        "code_sha256": _code_sha256(),
        "base_model": args.base_model,
        "base_adapter_repo": base_adapter_repo,
        "base_adapter_subfolder": base_adapter_sub,
        "adapter_repo": adapter_repo,
        "adapter_subfolder": adapter_sub,
        "seeds_per_family": args.seeds_per_family,
        "seed_offset": seed_offset,
        "difficulties": list(args.difficulties),
        "max_turns": args.max_turns,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_length": args.max_length,
        "sampling_seed": args.sampling_seed,
    }

    if args.mode in ("eval-gym", "eval-all"):
        run_eval_gym(
            model,
            tokenizer,
            out_dir=args.out_dir,
            base_label=base_label,
            sft_label=sft_label,
            seeds_per_family=args.seeds_per_family,
            seed_offset=seed_offset,
            difficulties=args.difficulties,
            families=args.families,
            has_adapter=adapter_repo is not None,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            max_turns=args.max_turns,
            max_length=args.max_length,
            sampling_seed=args.sampling_seed,
            run_metadata=run_meta,
            repeats=args.repeats,
            selected_variants=args.variants,
            upload_repo=args.upload_repo,
            upload_prefix=args.upload_prefix,
        )

    if args.mode in ("eval-wsb", "eval-all"):
        run_eval_wsb(
            model,
            tokenizer,
            wsb_dir=args.wsb_dir,
            out_dir=args.out_dir,
            base_label=base_label,
            sft_label=sft_label,
            benches=args.wsb_benches,
            wsb_mode=args.wsb_mode,
            max_tasks=args.wsb_max_tasks,
            has_adapter=adapter_repo is not None,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            wsb_workers=args.wsb_workers,
            wsb_max_turns=args.wsb_max_turns,
            max_length=args.max_length,
            selected_variants=args.variants,
            upload_repo=args.upload_repo,
            upload_prefix=args.upload_prefix,
        )

    if args.mode == "grpo-rollouts":
        temp = args.temperature if args.temperature > 0.0 else 0.8
        run_grpo_rollouts(
            model,
            tokenizer,
            out_dir=args.out_dir,
            model_label=sft_label,
            families=args.families,
            seeds_per_family=args.seeds_per_family,
            seed_offset=seed_offset,
            difficulties=args.difficulties,
            group_size=args.group_size,
            batch_size=args.batch_size,
            temperature=temp,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            max_turns=args.grpo_max_turns,
            upload_repo=args.upload_repo,
        )
        if args.upload_repo and args.upload_prefix:
            _upload_outputs(args.upload_repo, args.out_dir, args.upload_prefix)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
