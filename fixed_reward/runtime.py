from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import zipfile

import numpy as np
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]


def setup(cfg):
    threads = int(cfg.torch_threads)
    if threads < 1:
        raise ValueError("torch_threads must be positive.")
    torch.set_num_threads(threads)
    # Inter-op parallelism is useful for environment/data work, while keeping it
    # below the 32 vCPU count avoids oversubscription with MuJoCo workers.
    interop = int(getattr(cfg, "torch_interop_threads", 2))
    if interop > 0:
        try:
            torch.set_num_interop_threads(interop)
        except RuntimeError:
            # PyTorch only permits setting this before its first parallel op.
            pass
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    if cfg.device == "auto":
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(cfg.device).startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but this PyTorch build has no available CUDA device.")
    if str(cfg.device).startswith("cuda"):
        # Safe speedups for Ampere and newer GPUs, including RTX 5090. These do
        # not change tensor dtypes or the experiment's numerical objective.
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if not 0 < cfg.gamma < 1:
        raise ValueError("The discounted MuJoCo experiment requires 0 < gamma < 1.")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def atomic_torch_save(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@contextmanager
def preserve_rng():
    py_state, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng():
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def create_run(cfg, spec, **details):
    output = Path(cfg.output_dir).resolve()
    if (output / "manifest.json").exists():
        raise FileExistsError(f"Run already exists: {output}. Choose a new output_dir, including for resume.")
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    source_hash = hashlib.sha256()
    excluded = {".git", ".venv", ".venv-copt", "runs", "outputs", "__pycache__", ".pytest_cache"}
    source_paths = []
    # Prune before traversal: rglob would still enumerate entire virtualenvs and
    # replay/output trees for every short pretraining job before rejecting them.
    for directory, subdirs, names in os.walk(ROOT):
        subdirs[:] = [name for name in subdirs if name not in excluded
                      and Path(directory) / name != output]
        for name in names:
            path = Path(directory) / name
            if path.suffix in (".py", ".yaml", ".toml", ".ini") or name.startswith("requirements"):
                source_paths.append(path)
    with zipfile.ZipFile(output / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as snapshot:
        for path in sorted(source_paths):
            relative = path.relative_to(ROOT)
            if any(p in excluded for p in relative.parts) or output in path.parents:
                continue
            if path.is_file() and (path.suffix in (".py", ".yaml", ".toml", ".ini")
                                   or path.name.startswith("requirements")):
                data = path.read_bytes()
                source_hash.update(relative.as_posix().encode() + data)
                snapshot.writestr(relative.as_posix(), data)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    manifest = {"status": "started", "started_utc": datetime.now(timezone.utc).isoformat(),
                "command": sys.argv, "python": sys.version, "executable": sys.executable,
                "platform": platform.platform(), "upstream_commit": revision.stdout.strip(),
                "source_sha256": source_hash.hexdigest(), "env_spec": spec,
                "packages": {name: version(name) for name in
                             ("torch", "numpy", "gymnasium", "mujoco", "stable-baselines3", "hydra-core")},
                "seed": int(cfg.seed), "device": str(cfg.device), **details}
    write_json(output / "manifest.json", manifest)
    return output, manifest


def finish_run(output, manifest, **details):
    manifest.update(status="completed", completed_utc=datetime.now(timezone.utc).isoformat(), **details)
    write_json(output / "manifest.json", manifest)
