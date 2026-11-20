"""Linear Support Vector Machine (LinearSVM) models and safe .npz serialization.

Implements LinearSVC for tabular intrusion detection per PROJECT_SPEC §5 and TASKS T1.5.
Guarantees:
- Safe .npz serialization (saving coef_, intercept_, classes_; zero pickle/joblib usage).
- Decision-function evaluation for non-probability explanation metrics (PROJECT_SPEC §7).
- SHA-256 cryptographic registration and tampering detection (SECURITY.md §4).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from ids.utils.reproducibility import compute_file_sha256
from sklearn.svm import LinearSVC  # type: ignore[import-untyped]


class LinearSVMModel:
    """Wrapper and reconstructor for Linear SVM without pickle dependencies.

    Stores coef_, intercept_, and classes_ in compressed numpy format (.npz).
    Reconstructs exact inference and decision-function scoring at runtime.
    """

    def __init__(
        self,
        coef: np.ndarray,
        intercept: np.ndarray,
        classes: np.ndarray,
        multi_class: str = "ovr",
    ) -> None:
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.intercept_ = np.asarray(intercept, dtype=np.float64)
        self.classes_ = np.asarray(classes)
        self.multi_class = multi_class
        self.n_features_in_ = self.coef_.shape[1]

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        """Compute decision function scores: X @ coef_.T + intercept_."""
        x_mat = np.asarray(x, dtype=np.float64)
        scores = x_mat @ self.coef_.T + self.intercept_
        if scores.shape[1] == 1:
            return scores.ravel()
        return scores

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class labels using decision function scores."""
        scores = self.decision_function(x)
        if len(self.classes_) == 2 and (scores.ndim == 1 or scores.shape[1] == 1):
            scores_flat = scores.ravel()
            return np.asarray(np.where(scores_flat > 0, self.classes_[1], self.classes_[0]))
        indices = np.argmax(scores, axis=1)
        return np.asarray(self.classes_[indices])

    def save(self, filepath: Path | str, manifest_path: Path | str | None = None) -> str:
        """Save model parameters to compressed .npz archive and update manifest SHA-256."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            coef=self.coef_,
            intercept=self.intercept_,
            classes=self.classes_,
            multi_class=np.array(self.multi_class),
        )
        sha256 = compute_file_sha256(path)

        if manifest_path is not None:
            manifest_p = Path(manifest_path)
            manifest: dict[str, str] = {}
            if manifest_p.exists():
                try:
                    with manifest_p.open("r", encoding="utf-8") as f:
                        manifest = json.load(f)
                except Exception:
                    manifest = {}
            manifest[path.name] = str(sha256)
            with manifest_p.open("w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

        return str(sha256)

    @classmethod
    def load(
        cls,
        filepath: Path | str,
        expected_sha256: str | None = None,
        manifest_path: Path | str | None = None,
    ) -> LinearSVMModel:
        """Load parameters from verified .npz file (Rule H16 & SECURITY §4)."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        actual_sha = compute_file_sha256(path)
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {path.name}! Expected: {expected_sha256}, Got: {actual_sha}"
            )

        if manifest_path is not None:
            manifest_p = Path(manifest_path)
            if manifest_p.exists():
                with manifest_p.open("r", encoding="utf-8") as f:
                    manifest = json.load(f)
                sub_key = f"{path.parent.name}/{path.name}"
                recorded_sha = manifest.get(sub_key) or manifest.get(path.name)
                if recorded_sha and actual_sha != recorded_sha:
                    raise ValueError(
                        f"Manifest SHA-256 mismatch for {path.name}! "
                        f"Recorded: {recorded_sha}, Got: {actual_sha}"
                    )

        with np.load(path, allow_pickle=False) as data:
            coef = data["coef"]
            intercept = data["intercept"]
            classes = data["classes"]
            multi_class = str(data["multi_class"]) if "multi_class" in data else "ovr"

        return cls(coef=coef, intercept=intercept, classes=classes, multi_class=multi_class)

    @classmethod
    def from_sklearn(cls, clf: LinearSVC) -> LinearSVMModel:
        """Construct LinearSVMModel from a fitted scikit-learn LinearSVC."""
        return cls(
            coef=clf.coef_,
            intercept=clf.intercept_,
            classes=clf.classes_,
            multi_class=getattr(clf, "multi_class", "ovr"),
        )


class SVMOneVsAllEnsemble:
    """Ensemble of binary Linear SVM models for One-vs-All classification."""

    def __init__(self, class_names: list[str], models: dict[str, LinearSVMModel]) -> None:
        self.class_names = class_names
        self.models = models

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        """Compute decision function scores for each class binary classifier."""
        scores_list = []
        for name in self.class_names:
            sub = self.models[name]
            scores = sub.decision_function(x)
            scores_list.append(scores)
        return np.column_stack(scores_list)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class with highest decision function score."""
        scores = self.decision_function(x)
        return np.asarray(np.argmax(scores, axis=1))

    def save(self, dirpath: Path | str, manifest_path: Path | str | None = None) -> dict[str, str]:
        """Save each binary model to .npz in dirpath and update manifest."""
        out_dir = Path(dirpath)
        out_dir.mkdir(parents=True, exist_ok=True)
        hashes: dict[str, str] = {}
        for name, submodel in self.models.items():
            filename = f"svm_ova_{name}.npz"
            filepath = out_dir / filename
            sha = submodel.save(filepath, manifest_path=manifest_path)
            hashes[filename] = sha
        return hashes

    @classmethod
    def load(
        cls,
        dirpath: Path | str,
        class_names: list[str],
        manifest_path: Path | str | None = None,
    ) -> SVMOneVsAllEnsemble:
        """Load ensemble from directory of verified .npz files."""
        in_dir = Path(dirpath)
        models: dict[str, LinearSVMModel] = {}
        for name in class_names:
            filepath = in_dir / f"svm_ova_{name}.npz"
            models[name] = LinearSVMModel.load(filepath, manifest_path=manifest_path)
        return cls(class_names=class_names, models=models)


def train_svm_ovr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    c: float = 1.0,
    max_iter: int = 2000,
    seed: int = 42,
) -> LinearSVMModel:
    """Train multiclass LinearSVC using standard one-vs-rest (OvR)."""
    clf = LinearSVC(
        penalty="l2",
        loss="squared_hinge",
        dual=False,
        C=c,
        multi_class="ovr",
        class_weight="balanced",
        random_state=seed,
        max_iter=max_iter,
    )
    clf.fit(x_train, y_train)
    return LinearSVMModel.from_sklearn(clf)


def train_svm_crammer_singer(
    x_train: np.ndarray,
    y_train: np.ndarray,
    c: float = 1.0,
    max_iter: int = 2000,
    seed: int = 42,
    timeout_seconds: float = 600.0,
) -> tuple[LinearSVMModel | None, bool, float]:
    """Train multiclass LinearSVC using Crammer-Singer formulation with timeout.

    Returns:
        (model, converged_in_time, elapsed_seconds)
    """
    start_t = time.time()
    clf = LinearSVC(
        penalty="l2",
        loss="squared_hinge",
        dual=True,
        C=c,
        multi_class="crammer_singer",
        class_weight="balanced",
        random_state=seed,
        max_iter=max_iter,
    )
    try:
        clf.fit(x_train, y_train)
        elapsed = time.time() - start_t
        if elapsed > timeout_seconds:
            return None, False, elapsed
        return LinearSVMModel.from_sklearn(clf), True, elapsed
    except Exception as e:
        elapsed = time.time() - start_t
        print(f"Crammer-Singer training failed/exceeded limit ({elapsed:.1f}s): {e}")
        return None, False, elapsed


def train_svm_ova(
    x_train: np.ndarray,
    y_train_ova: dict[str, np.ndarray],
    class_names: list[str],
    c: float = 1.0,
    max_iter: int = 2000,
    seed: int = 42,
) -> SVMOneVsAllEnsemble:
    """Train 5 independent binary LinearSVC models for One-vs-All classification."""
    models: dict[str, LinearSVMModel] = {}
    for name in class_names:
        y_binary = y_train_ova[name]
        clf = LinearSVC(
            penalty="l2",
            loss="squared_hinge",
            dual=False,
            C=c,
            class_weight="balanced",
            random_state=seed,
            max_iter=max_iter,
        )
        clf.fit(x_train, y_binary)
        models[name] = LinearSVMModel.from_sklearn(clf)

    return SVMOneVsAllEnsemble(class_names=class_names, models=models)
