"""Isolated Python execution sandbox for WeightSpaceGym rollouts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .base import BaseWSPFamily
from .types import Submission, TaskSpec


@dataclass
class SandboxRunResult:
    submission: Submission | None
    exec_ok: bool
    format_ok: bool
    stdout: str
    stderr: str
    wall_ms: float


def materialize_workspace(spec: TaskSpec, workdir: Path) -> None:
    """Write ONLY agent-visible TaskSpec files into workdir (never HiddenOracle)."""
    for filename, payload in spec.workspace_files.items():
        dest = workdir / filename
        if filename.endswith(".npz"):
            np.savez(dest, **{k: np.asarray(v) for k, v in payload.items()})
        elif filename.endswith(".json"):
            dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            dest.write_text(str(payload), encoding="utf-8")


def read_submission_from_dir(workdir: Path) -> tuple[Submission | None, bool]:
    """Parse submission.json and optional edited_weights.npz from a sandbox directory."""
    sub_path = workdir / "submission.json"
    if not sub_path.exists():
        return None, False
    try:
        raw = json.loads(sub_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None, False
    except Exception:
        return None, False

    weights: dict[str, np.ndarray] = {}
    w_path = workdir / "edited_weights.npz"
    if w_path.exists():
        try:
            with np.load(w_path, allow_pickle=False) as z:
                for k in z.files:
                    weights[k] = np.array(z[k])
        except Exception:
            return None, False

    try:
        return BaseWSPFamily.submission_from_dict(raw, weights=weights), True
    except Exception:
        return None, False


class EpisodeSandbox:
    """Persistent temporary workspace allowing multi-turn tool calls on one TaskSpec."""

    def __init__(self, spec: TaskSpec, timeout_s: float = 15.0) -> None:
        self.spec = spec
        self.timeout_s = timeout_s
        self._tmp = tempfile.TemporaryDirectory(prefix="weightspacegym_")
        self.workdir = Path(self._tmp.name)
        materialize_workspace(spec, self.workdir)

    def run_code(self, code: str) -> SandboxRunResult:
        user_script = self.workdir / "_agent_code.py"
        user_script.write_text(code, encoding="utf-8")
        runner = self.workdir / "_agent_runner.py"
        runner.write_text(
            """import os, pathlib, socket, sys

_WORKDIR = pathlib.Path(os.getcwd()).resolve()
_ALLOWED_PREFIXES = tuple(
    p for p in {
        str(_WORKDIR),
        str(pathlib.Path(sys.prefix).resolve()),
        str(pathlib.Path(sys.base_prefix).resolve()),
        "/usr/lib",
        "/usr/local",
        "/Library/Frameworks",
        "/opt/homebrew",
    }
    if p
)
# Strip any non-workdir repo paths (such as weightspacegym) from sys.path
sys.path[:] = [
    p for p in sys.path
    if not p or str(pathlib.Path(p).resolve()).startswith(
        (str(pathlib.Path(sys.prefix).resolve()), str(pathlib.Path(sys.base_prefix).resolve()))
    )
]
sys.path.insert(0, str(_WORKDIR))

def _blocked(*args, **kwargs):
    raise PermissionError("Network/subprocess access is disabled inside WeightSpaceGym sandbox")

socket.socket = _blocked
socket.create_connection = _blocked

def _audit(event, args):
    if event == "open" and args:
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            try:
                rp = str(pathlib.Path(os.fsdecode(path)).resolve())
            except Exception:
                return
            if not rp.startswith(_ALLOWED_PREFIXES) and rp not in ("/dev/null", "/dev/urandom"):
                raise PermissionError(f"Sandbox denied file access outside workspace: {rp}")
    elif event in ("os.system", "subprocess.Popen"):
        raise PermissionError(f"Sandbox denied process execution: {event}")
    elif event == "import" and args and str(args[0]).split(".")[0] == "weightspacegym":
        raise PermissionError("Sandbox denied importing verifier package weightspacegym")

sys.addaudithook(_audit)
_src = pathlib.Path("_agent_code.py").read_text(encoding="utf-8")
exec(compile(_src, "_agent_code.py", "exec"), {"__name__": "__main__", "__file__": "_agent_code.py"})
""",
            encoding="utf-8",
        )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HOME": str(self.workdir),
            "PYTHONNOUSERSITE": "1",
        }
        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner)],
                cwd=str(self.workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            exec_ok = proc.returncode == 0
            stdout = proc.stdout[:8000]
            stderr = proc.stderr[:4000]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exec_ok = False
            stdout = (exc.stdout or "")[:8000] if isinstance(exc.stdout, str) else ""
            stderr = f"Sandbox timeout ({self.timeout_s}s) exceeded."
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sub, format_ok = read_submission_from_dir(self.workdir)
        return SandboxRunResult(
            submission=sub,
            exec_ok=exec_ok and not timed_out,
            format_ok=format_ok,
            stdout=stdout,
            stderr=stderr,
            wall_ms=wall_ms,
        )

    def finalize(self) -> tuple[Submission | None, bool]:
        return read_submission_from_dir(self.workdir)

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "EpisodeSandbox":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def run_python_in_sandbox(spec: TaskSpec, code: str, timeout_s: float = 15.0) -> SandboxRunResult:
    """Single-shot isolated sandbox evaluation for a TaskSpec."""
    with EpisodeSandbox(spec, timeout_s=timeout_s) as sb:
        return sb.run_code(code)
