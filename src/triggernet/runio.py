"""What a run leaves on disk: checkpoints, scores and its provenance.

Not a runnable script -- imported only.

`triggernet train --save-dir DIR` writes

    DIR/seed<N>.pt          the best-epoch weights of each seed, with the run's
                            arguments and the training split's standardiser
    DIR/results.json        every split's baselines, per-seed scores and the
                            per-region table, as printed
    DIR/windows.csv         one row per scored (split, region, origin): events,
                            the three baselines' log-likelihoods and each seed's
    DIR/provenance.json     argv, arguments, commit, versions, catalogue hash;
                            written last, so its presence marks a finished run

`load_run` reads a directory back into the arguments, the standardiser and the
models, so `export` forecasts with exactly what was scored.
"""
import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from triggernet.model import TriggerNet


def sha256(path) -> str:
    """Hash of a file's contents.

    Args:
        path: The file.

    Returns:
        Hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str:
    """The checked-out commit, with "+dirty" when the tree has changes.

    Returns:
        The commit hash, or "unknown" outside a repository.
    """
    here = Path(__file__).resolve().parent
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=here, capture_output=True, text=True,
                               check=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def versions() -> dict:
    """Interpreter and library versions, and the GPU when there is one.

    Returns:
        Dict of names to version strings.
    """
    import pandas
    import scipy
    v = {"python": platform.python_version(), "numpy": np.__version__,
         "torch": torch.__version__, "pandas": pandas.__version__,
         "scipy": scipy.__version__, "host": platform.node()}
    if torch.cuda.is_available():
        v["gpu"] = torch.cuda.get_device_name(0)
    return v


def save_seed(save_dir: Path, seed: int, model, stats, args, info: dict):
    """Writes one seed's best-epoch weights.

    Args:
        save_dir: The run directory.
        seed: The seed.
        model: The trained `TriggerNet`, holding its best-epoch weights.
        stats: The training split's (mu, sd).
        args: The parsed arguments of the run.
        info: Training facts to keep beside the weights (best epoch and loss).
    """
    mu, sd = stats
    tmp = save_dir / f"seed{seed}.pt.tmp"
    torch.save({"seed": seed, "model": model.state_dict(), "args": vars(args),
                "stats": {"mu": np.asarray(mu), "sd": np.asarray(sd)}, **info}, tmp)
    tmp.replace(save_dir / f"seed{seed}.pt")


def write_json(path: Path, obj):
    """Writes JSON through a temporary name.

    Args:
        path: Destination.
        obj: JSON-serialisable object.
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def write_provenance(save_dir: Path, args, started: str, extra: dict):
    """Writes the run's provenance record, last, marking the run finished.

    Args:
        save_dir: The run directory.
        args: The parsed arguments of the run.
        started: UTC start time, ISO format.
        extra: Further facts (sample counts, regions used).
    """
    write_json(save_dir / "provenance.json", {
        "tool": "triggernet train", "argv": sys.argv, "args": vars(args),
        "commit": git_commit(), "versions": versions(),
        "catalog": {"path": str(args.catalog_path),
                    "resolved": str(Path(args.catalog_path).resolve()),
                    "sha256": sha256(args.catalog_path)},
        "started_utc": started,
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        **extra})


def load_run(run_dir: Path, device):
    """Reads a finished run back.

    Args:
        run_dir: A directory written by `triggernet train --save-dir`.
        device: Torch device for the models.

    Returns:
        Tuple of (args namespace, stats (mu, sd), list of (seed, model)).

    Raises:
        SystemExit: If the run has no provenance record (unfinished) or no
            checkpoints.
    """
    if not (run_dir / "provenance.json").exists():
        sys.exit(f"[ERROR] {run_dir} has no provenance.json; the run did not finish.")
    paths = sorted(run_dir.glob("seed*.pt"))
    if not paths:
        sys.exit(f"[ERROR] {run_dir} holds no seed*.pt checkpoints.")
    models, args, stats = [], None, None
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        args = argparse.Namespace(**ck["args"])
        stats = (ck["stats"]["mu"].astype(np.float32), ck["stats"]["sd"].astype(np.float32))
        m = TriggerNet(width=args.width, depth=args.depth, dropout=args.dropout)
        m.load_state_dict(ck["model"])
        models.append((ck["seed"], m.to(device).eval()))
    return args, stats, models
