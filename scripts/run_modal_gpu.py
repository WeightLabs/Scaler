# Copyright 2026 WeightLabs. Licensed under the Apache License, Version 2.0.
"""Launch training or evaluation commands on a Modal H200 GPU sandbox."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

import modal


def _resolve_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    cached = Path.home() / ".cache" / "huggingface" / "token"
    if cached.exists():
        tok = cached.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError("HF_TOKEN not found in environment or ~/.cache/huggingface/token")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run a shell command on a Modal H200 container.")
    ap.add_argument("--app-name", default="weightspacegym-gpu")
    ap.add_argument("--gpu", default="H200")
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--image", required=True, help="CUDA container image with PyTorch, transformers and peft.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--command", help="Inline bash command to run inside the sandbox.")
    group.add_argument("--script-file", type=Path, help="Local bash script file to run inside the sandbox.")
    args = ap.parse_args(argv)

    script = args.command if args.command is not None else args.script_file.read_text(encoding="utf-8")
    hf_token = _resolve_hf_token()

    app = modal.App.lookup(args.app_name, create_if_missing=True)
    image = modal.Image.from_registry(args.image)
    secret = modal.Secret.from_dict({"HF_TOKEN": hf_token})

    sb = modal.Sandbox.create(
        "bash",
        "-lc",
        script,
        app=app,
        image=image,
        gpu=args.gpu,
        timeout=args.timeout,
        secrets=[secret],
    )

    def _terminate_handler(signum: int, _frame: object) -> None:
        print(f"\nSignal {signum} received; terminating Modal sandbox {sb.object_id}...", file=sys.stderr, flush=True)
        try:
            sb.terminate()
        except Exception:
            pass
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate_handler)
    signal.signal(signal.SIGINT, _terminate_handler)

    print(f"Modal sandbox started: {sb.object_id} (gpu={args.gpu}, timeout={args.timeout}s)", flush=True)
    for line in sb.stdout:
        print(line, end="", flush=True)
    sb.wait(raise_on_termination=False)
    err = sb.stderr.read()
    if err:
        print(err, file=sys.stderr, flush=True)
    print(f"Modal sandbox {sb.object_id} exited with code {sb.returncode}", flush=True)
    return int(sb.returncode or 0)


if __name__ == "__main__":
    raise SystemExit(main())
