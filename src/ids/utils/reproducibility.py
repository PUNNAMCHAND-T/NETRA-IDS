"""Reproducibility helper and experiment logger for NETRA-IDS.

Ensures every experiment adheres to AGENTS.md Rules H1, H11, and H12:
- Deterministic seeding across Python, NumPy, and PyTorch.
- Git commit tracking via pure Python git ref inspection (zero subprocess calls).
- SHA-256 dataset and artifact hashing.
- Append-only recording into docs/EXPERIMENTS.md.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seed across all libraries for deterministic execution.

    Args:
        seed: The integer seed to apply. Default is 42.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Ensure deterministic CuDNN behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit_hash(short: bool = True, repo_root: str | Path = ".") -> str:
    """Retrieve the current Git commit hash via pure-Python inspection of .git refs.

    Avoids subprocess invocation entirely for security and performance.

    Args:
        short: If True, returns short 7-character hash; otherwise full 40-character hash.
        repo_root: Path to the root of the git repository.

    Returns:
        The commit hash string, or 'unknown' if not in a git repo.
    """
    root = Path(repo_root).resolve()
    git_dir = root / ".git"

    # If repo_root is inside a subfolder or worktree, walk up to find .git
    curr = root
    while not git_dir.exists() and curr != curr.parent:
        curr = curr.parent
        git_dir = curr / ".git"

    if not git_dir.exists():
        return "unknown"

    try:
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return "unknown"

        head_content = head_file.read_text(encoding="utf-8").strip()

        # Case 1: Detached HEAD (raw commit hash)
        if not head_content.startswith("ref: "):
            commit_hash = head_content
        else:
            # Case 2: Reference pointer (e.g. ref: refs/heads/master)
            ref_rel_path = head_content[5:].strip()
            ref_file = git_dir / ref_rel_path

            if ref_file.is_file():
                commit_hash = ref_file.read_text(encoding="utf-8").strip()
            else:
                # Check packed-refs if ref is packed
                packed_file = git_dir / "packed-refs"
                commit_hash = "unknown"
                if packed_file.is_file():
                    for line in packed_file.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if line and not line.startswith(("#", "^")):
                            parts = line.split(maxsplit=1)
                            if len(parts) == 2 and parts[1] == ref_rel_path:
                                commit_hash = parts[0]
                                break

        if commit_hash == "unknown" or not commit_hash:
            return "unknown"

        return commit_hash[:7] if short else commit_hash

    except OSError:
        return "unknown"


def compute_file_sha256(filepath: str | Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 cryptographic hash of a file.

    Args:
        filepath: Path to the target file.
        chunk_size: Block size for reading large files safely without memory spikes.

    Returns:
        Hexadecimal SHA-256 digest string.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for hash calculation: {path}")

    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


class ExperimentLogger:
    """Append-only experiment ledger manager for docs/EXPERIMENTS.md."""

    def __init__(self, ledger_path: str | Path = "docs/EXPERIMENTS.md") -> None:
        """Initialize logger with path to the markdown experiment ledger.

        Args:
            ledger_path: Relative or absolute path to EXPERIMENTS.md.
        """
        self.ledger_path = Path(ledger_path)
        if not self.ledger_path.exists():
            raise FileNotFoundError(f"Experiment ledger not found at {self.ledger_path}")

    def get_next_exp_id(self) -> str:
        """Parse the ledger and determine the next sequential experiment ID (e.g. E-001)."""
        content = self.ledger_path.read_text(encoding="utf-8")
        exp_ids = re.findall(r"\|\s*(E-\d{3,})\s*\|", content)
        if not exp_ids:
            return "E-001"

        highest_num = 0
        for eid in exp_ids:
            num = int(eid.split("-")[1])
            if num > highest_num:
                highest_num = num

        return f"E-{highest_num + 1:03d}"

    def log(
        self,
        task: str,
        dataset: str,
        model: str,
        explainer: str,
        seed: int,
        config_path: str,
        key_metrics: dict[str, Any] | str,
        artifact_path: str,
        notes: str,
        dataset_hash: str | None = None,
        exp_id: str | None = None,
    ) -> str:
        """Append an experiment run to docs/EXPERIMENTS.md.

        Args:
            task: Task ID (e.g. 'T0.4').
            dataset: Dataset name (e.g. 'dummy', 'NSL-KDD').
            model: Model name/type (e.g. 'RF', 'XGBoost', 'DNN').
            explainer: Explainer name (e.g. 'SHAP', 'LIME', 'none').
            seed: RNG seed used for the experiment.
            config_path: Path to the YAML configuration file used.
            key_metrics: Formatted metric string or dictionary of raw metric values.
            artifact_path: Relative path to saved artifacts directory or file.
            notes: Short description or context for this run.
            dataset_hash: Optional SHA-256 hash string of the dataset.
            exp_id: Optional explicit ID; if None, automatically allocated.

        Returns:
            The experiment ID assigned to this run.
        """
        if exp_id is None:
            exp_id = self.get_next_exp_id()

        date_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
        git_hash = get_git_commit_hash(short=True)

        dataset_entry = f"{dataset} ({dataset_hash[:8]})" if dataset_hash else dataset

        # Format key metrics
        if isinstance(key_metrics, dict):
            metrics_entry = "; ".join(f"{k}={v}" for k, v in key_metrics.items())
        else:
            metrics_entry = str(key_metrics)

        new_row = (
            f"| {exp_id} | {date_str} | {git_hash} | {task} | {dataset_entry} | "
            f"{model} | {explainer} | {seed} | {config_path} | "
            f"{metrics_entry} | {artifact_path} | {notes} |"
        )

        content = self.ledger_path.read_text(encoding="utf-8")

        # Insert row directly before the '## Paper' section, or at the end
        if "## Paper" in content:
            parts = content.split("## Paper", 1)
            # Find the last table row in the first part
            table_part = parts[0].rstrip()
            updated_content = f"{table_part}\n{new_row}\n\n## Paper{parts[1]}"
        else:
            updated_content = f"{content.rstrip()}\n{new_row}\n"

        self.ledger_path.write_text(updated_content, encoding="utf-8")
        return exp_id
