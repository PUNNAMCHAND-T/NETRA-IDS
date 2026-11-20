#!/usr/bin/env python3
"""Run a dummy experiment to verify reproducibility and experiment logging.

Fulfills T0.4 "Done when" criteria:
"Done when: a dummy run adds a correct row."
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from ids.utils.reproducibility import (
    ExperimentLogger,
    compute_file_sha256,
    set_seed,
)
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score


def main() -> int:
    print("=== Running T0.4 Dummy Experiment ===")
    config_path = Path("configs/dummy.yaml")
    if not config_path.exists():
        print(f"Error: configuration file {config_path} not found.")
        return 1

    # 1. Deterministic seeding
    seed = 42
    set_seed(seed)
    print(f"[1] Applied deterministic seed: {seed}")

    # 2. Synthetic dataset creation
    rng = np.random.default_rng(seed)
    x_data = rng.standard_normal((100, 10))
    y_data = rng.integers(0, 2, size=100)

    # Save dummy dataset to artifacts for hashing
    artifact_dir = Path("artifacts/dummy")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    dummy_data_file = artifact_dir / "dummy_data.npz"
    np.savez(dummy_data_file, X=x_data, y=y_data)
    data_hash = compute_file_sha256(dummy_data_file)
    print(f"[2] Created dummy dataset: SHA256={data_hash[:16]}...")

    # 3. Model training & prediction
    model = DummyClassifier(strategy="most_frequent")
    model.fit(x_data, y_data)
    y_pred = model.predict(x_data)

    acc = float(accuracy_score(y_data, y_pred))
    f1 = float(f1_score(y_data, y_pred, average="macro", zero_division=0))
    metrics = {"accuracy": round(acc, 4), "f1_macro": round(f1, 4)}
    print(f"[3] Model trained: metrics={metrics}")

    # Save metrics artifact
    metrics_file = artifact_dir / "metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 4. Log to docs/EXPERIMENTS.md
    logger = ExperimentLogger(ledger_path="docs/EXPERIMENTS.md")
    exp_id = logger.log(
        task="T0.4",
        dataset="dummy_synthetic",
        model="DummyClassifier",
        explainer="none",
        seed=seed,
        config_path="configs/dummy.yaml",
        key_metrics=metrics,
        artifact_path="artifacts/dummy/",
        notes="T0.4 verification smoke run",
        dataset_hash=data_hash,
    )
    print(f"[4] Experiment logged to docs/EXPERIMENTS.md with Exp ID: {exp_id}")

    # 5. Verification
    ledger_content = Path("docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    assert f"| {exp_id} |" in ledger_content, f"Failed to find {exp_id} in docs/EXPERIMENTS.md"
    print(f"[5] Verified: {exp_id} is correctly recorded in docs/EXPERIMENTS.md.")
    print("=== T0.4 Dummy Experiment SUCCESS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
