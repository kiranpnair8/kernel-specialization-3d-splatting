"""Read-only checks and restricted loading for Room pilot recovery."""

import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path


class IncompleteTraining(ValueError):
    """The run lacks a complete training record."""


def archive_partial_attempt(root, beta, reason, *, allow_beta1=False):
    if beta not in ((1, 2, 4) if allow_beta1 else (2, 4)):
        raise ValueError("Only beta=2 and beta=4 partial attempts can be archived by default")
    run = root / f"beta{beta}"
    archive_root = root / "partial_attempts"
    if run.is_symlink() or not run.is_dir() or archive_root.is_symlink():
        raise ValueError(f"Unsafe partial archive path: {run}")
    if (run / "summary.json").exists():
        raise ValueError(f"Refusing to archive a run with an evaluation summary: {run}")
    archive_root.mkdir(exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=f"beta{beta}-", dir=archive_root))
    archived = attempt / run.name
    run.rename(archived)
    (attempt / "archive.json").write_text(json.dumps(dict(
        archived_at=datetime.now(timezone.utc).isoformat(), original=str(run), beta=beta, reason=str(reason),
    ), indent=2) + "\n", encoding="utf-8")
    return archived


def numpy_metadata_globals(np):
    """Callable-only registrations for the two on-disk NumPy scalar names."""
    dtypes = (np.dtype("float32"), np.dtype("float64"))

    def scalar_decoder(module):
        def scalar(dtype, payload):
            if (type(dtype) not in tuple(type(d) for d in dtypes) or dtype.kind != "f"
                    or dtype.itemsize not in (4, 8) or type(payload) is not bytes
                    or len(payload) != dtype.itemsize):
                raise ValueError("Expected one float32 or float64 NumPy checkpoint scalar")
            return np.frombuffer(payload, dtype=dtype, count=1)[0]

        # PyTorch 2.5 derives the pickle lookup key from these callable
        # attributes. Explicit (callable, path) entries require PyTorch 2.6.
        scalar.__module__ = module
        scalar.__name__ = scalar.__qualname__ = "scalar"
        return scalar

    return [np.dtype, *(type(dtype) for dtype in dtypes),
            *(scalar_decoder(module) for module in ("numpy.core.multiarray", "numpy._core.multiarray"))]


def restricted_load(path, **kwargs):
    import numpy as np
    import torch

    with torch.serialization.safe_globals(numpy_metadata_globals(np)):
        return torch.load(path, weights_only=True, **kwargs)


def trusted_file(root, relative):
    """Reject missing paths, empty files, and symlinks in the artifact path."""
    candidate = root / relative
    for part in (candidate, *candidate.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError(f"Symlink in pilot artifact path: {part}")
    if not candidate.is_file() or not candidate.stat().st_size:
        raise ValueError(f"Missing or empty artifact: {candidate}")
    return candidate


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate_checkpoint_layout(saved, saved_iteration, iteration, degree, extent):
    if (type(saved_iteration) is not int or saved_iteration != iteration
            or not isinstance(saved, tuple) or len(saved) != 12
            or saved[0] != min(degree, iteration // 1000)
            or not math.isfinite(saved[-1]) or saved[-1] != extent):
        raise ValueError(f"Unexpected checkpoint metadata at iteration {iteration}")
    suffixes = ((3,), (1, 3), ((degree + 1)**2 - 1, 3), (3,), (4,), (1,), (), (1,), (1,))
    count = len(saved[1])
    if count <= 0 or any(tuple(tensor.shape) != (count, *shape)
                         for tensor, shape in zip(saved[1:10], suffixes)):
        raise ValueError(f"Unexpected checkpoint tensor shape at iteration {iteration}")
    return count


def completed_training(run, plan, iterations, milestones, interval):
    expected = [record["camera"] for record in plan]
    required = ["training.jsonl", "camera_order.json", "topology.json",
                "opacity_diagnostics.jsonl", *(f"chkpnt{i}.pth" for i in milestones)]
    missing = [name for name in required if not (run / name).is_file() or not (run / name).stat().st_size]
    if missing:
        raise IncompleteTraining(f"{run}: missing completion evidence: {', '.join(missing)}")
    evidence = {name: trusted_file(run, name) for name in required}
    actual = json.loads(evidence["camera_order.json"].read_text(encoding="utf-8"))
    if actual == expected[:len(actual)] and len(actual) < len(expected):
        raise IncompleteTraining(f"{run}: observed camera sequence ends after {len(actual)} draws")
    if actual != expected:
        raise ValueError(f"{run}: incomplete or mismatched observed camera sequence")
    observed = rows(evidence["training.jsonl"])
    schedule = [1, *range(interval, iterations + 1, interval)]
    sampled = [row["iteration"] for row in observed]
    if sampled == schedule[:len(sampled)] and len(sampled) < len(schedule):
        raise IncompleteTraining(f"{run}: training telemetry ends before the last sample")
    if sampled != schedule:
        raise ValueError(f"{run}: mismatched training telemetry")
    if any(row["finite"] is not True or row["camera"] != expected[row["iteration"] - 1]
           or not all(math.isfinite(row[key]) for key in ("loss", "l1", "dssim"))
           or row["primitives"] <= 0 for row in observed):
        raise ValueError(f"{run}: inconsistent or nonfinite training telemetry")
    topology = json.loads(evidence["topology.json"].read_text(encoding="utf-8"))
    events, resets = topology["events"], topology["opacity_resets"]
    if [row["iteration"] for row in events] != list(range(600, iterations + 1, 100)) or any(
        row["size_based"] or row["after"] != row["before"] + row["counts"]["cloned"]
        + row["counts"]["split_children"] - row["counts"]["split_parents"] - row["counts"]["pruned"]
        or row["after"] <= 0 for row in events
    ) or [row["iteration"] for row in resets] != list(range(3000, iterations + 1, 3000)):
        raise ValueError(f"{run}: inconsistent topology or reset record")
    opacity = rows(evidence["opacity_diagnostics.jsonl"])
    opacity = [row for row in opacity if row["phase"] != "restored_checkpoint"]
    if iterations == 3000 and not any(
        row["iteration"] == iterations and row["phase"] == "after_opacity_reset" for row in opacity
    ):
        raise ValueError(f"{run}: missing final post-reset opacity record")
    if any(row["exact_zero"] or row["out_of_range"] or row["gradient_finite"] is False
           or any(row[key]["nan"] or row[key]["inf"] for key in ("raw_logits", "activated"))
           or not all(row["opacity_adam_finite"].values()) for row in opacity):
        raise ValueError(f"{run}: unsafe opacity evidence")
    upper = [row for row in opacity if row["exact_one"]]
    counts = {row["iteration"]: row["primitives"] for row in observed}
    counts.update({row["iteration"]: row["after"] for row in events})
    return dict(events=events, resets=resets, milestone_counts={i: counts[i] for i in milestones},
                sampled_peak_allocated_bytes=max(row["peak_allocated_bytes"] for row in observed),
                opacity=dict(sampled_rows=len(opacity), rows_with_upper_saturation=len(upper),
                             first_upper_iteration=min((r["iteration"] for r in upper), default=None),
                             max_exact_one=max((r["exact_one"] for r in upper), default=0),
                             max_one_fraction=max((r["one_fraction"] for r in upper), default=0.)))
