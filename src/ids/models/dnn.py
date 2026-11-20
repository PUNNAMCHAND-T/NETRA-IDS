"""PyTorch Deep Neural Network (MLP) baseline for NETRA-IDS.

Provides both multiclass and one-vs-all interfaces matching PROJECT_SPEC §5.
Enforces:
- AGENTS.md Rule H11 & H12 (Fixed seeds, CuDNN determinism, weighted loss).
- SECURITY.md §4 (State dict serialization with SHA-256 manifest verification).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from ids.utils.reproducibility import compute_file_sha256, set_seed
from torch.utils.data import DataLoader, TensorDataset


class PyTorchMLP(nn.Module):
    """Multi-layer Perceptron with BatchNorm, ReLU, and Dropout."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        layers: list[nn.Module] = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.network(x)
        return out


class DNNClassifier:
    """Wrapper around PyTorchMLP providing scikit-learn compatible fit/predict/predict_proba."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 25,
        early_stopping_patience: int = 5,
        device: str | None = None,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims or [128, 64, 32]
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.seed = seed

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        set_seed(self.seed)
        self.model = PyTorchMLP(
            input_dim=self.input_dim,
            num_classes=self.num_classes,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        class_weights: torch.Tensor | None = None,
    ) -> DNNClassifier:
        """Train MLP using mini-batch gradient descent with class weighting.

        If x_val and y_val are provided, early stopping monitors validation loss;
        otherwise it monitors training loss.
        """
        set_seed(self.seed)
        self.model.train()

        x_tensor = torch.tensor(x_train, dtype=torch.float32)
        y_tensor = torch.tensor(y_train, dtype=torch.long)
        dataset = TensorDataset(x_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        if class_weights is not None:
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
        else:
            criterion = nn.CrossEntropyLoss()

        val_loader: DataLoader | None = None
        val_count = 0
        if x_val is not None and y_val is not None:
            val_dataset = TensorDataset(
                torch.tensor(x_val, dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.long),
            )
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
            val_count = len(val_dataset)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        best_loss = float("inf")
        patience_counter = 0
        best_state = None

        for _ in range(self.epochs):
            self.model.train()
            total_train_loss = 0.0
            for batch_x, batch_y in dataloader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item() * len(batch_x)

            if val_loader is not None and val_count > 0:
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for v_x, v_y in val_loader:
                        v_x, v_y = v_x.to(self.device), v_y.to(self.device)
                        v_logits = self.model(v_x)
                        v_loss = criterion(v_logits, v_y)
                        val_loss += v_loss.item() * len(v_x)
                monitor_loss = val_loss / val_count
            else:
                monitor_loss = total_train_loss / len(dataset)

            if monitor_loss < best_loss - 1e-4:
                best_loss = monitor_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        self.model.eval()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax probability distribution over classes."""
        self.model.eval()
        x_tensor = torch.tensor(x, dtype=torch.float32)
        dataset = TensorDataset(x_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        probs_list = []
        with torch.no_grad():
            for (batch_x,) in dataloader:
                batch_x = batch_x.to(self.device)
                logits = self.model(batch_x)
                if self.num_classes == 1:
                    sig = torch.sigmoid(logits.squeeze(-1)).unsqueeze(-1)
                    probs = torch.cat([1.0 - sig, sig], dim=-1)
                else:
                    probs = torch.softmax(logits, dim=1)
                probs_list.append(probs.cpu().numpy())

        return np.vstack(probs_list)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class with highest probability."""
        probs = self.predict_proba(x)
        return np.asarray(np.argmax(probs, axis=1), dtype=np.int64)

    def save(self, filepath: Path | str, manifest_path: Path | str | None = None) -> str:
        """Save PyTorch state dict and register SHA-256 in manifest."""
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "input_dim": self.input_dim,
                "num_classes": self.num_classes,
                "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
                "state_dict": self.model.state_dict(),
            },
            p,
        )
        sha256 = str(compute_file_sha256(p))

        if manifest_path is not None:
            manifest_p = Path(manifest_path)
            manifest: dict[str, str] = {}
            if manifest_p.exists():
                try:
                    with manifest_p.open("r", encoding="utf-8") as f:
                        manifest = json.load(f)
                except Exception:
                    manifest = {}
            manifest[p.name] = sha256
            with manifest_p.open("w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
        return sha256

    @classmethod
    def load(
        cls,
        filepath: Path | str,
        manifest_path: Path | str | None = None,
        device: str | None = None,
    ) -> DNNClassifier:
        """Load PyTorch DNN safely with SHA-256 manifest verification."""
        p = Path(filepath)
        if not p.exists():
            raise FileNotFoundError(f"Model file not found: {p}")

        actual_sha = compute_file_sha256(p)
        if manifest_path is not None:
            manifest_p = Path(manifest_path)
            if manifest_p.exists():
                with manifest_p.open("r", encoding="utf-8") as f:
                    manifest = json.load(f)
                sub_key = f"{p.parent.name}/{p.name}"
                expected_sha = manifest.get(sub_key) or manifest.get(p.name)
                if expected_sha and actual_sha != expected_sha:
                    msg = f"Manifest SHA-256 mismatch for {p.name}!"
                    raise ValueError(msg)

        checkpoint = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            input_dim = checkpoint["input_dim"]
            num_classes = checkpoint["num_classes"]
            hidden_dims = checkpoint.get("hidden_dims", (128, 64, 32))
            dropout = checkpoint.get("dropout", 0.2)
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
            input_dim = int(state_dict["network.0.weight"].shape[1])
            num_classes = int(state_dict["network.12.weight"].shape[0])
            hidden_dims = (
                int(state_dict["network.0.weight"].shape[0]),
                int(state_dict["network.4.weight"].shape[0]),
                int(state_dict["network.8.weight"].shape[0]),
            )
            dropout = 0.2

        inst = cls(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout=dropout,
            device=device,
        )
        inst.model.load_state_dict(state_dict)
        inst.model.eval()
        return inst


def train_dnn_multiclass(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    hidden_dims: list[int] | None = None,
    dropout: float = 0.2,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    epochs: int = 25,
    early_stopping_patience: int = 5,
    seed: int = 42,
) -> DNNClassifier:
    """Train multiclass PyTorch DNN with balanced class weighting.

    If x_val and y_val are provided, early stopping evaluates validation loss.
    """
    input_dim = x_train.shape[1]
    num_classes = len(np.unique(y_train))

    # Compute class weights inversely proportional to frequencies
    classes, counts = np.unique(y_train, return_counts=True)
    total_samples = len(y_train)
    weights = total_samples / (len(classes) * counts.astype(np.float32))
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32)

    clf = DNNClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        dropout=dropout,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        batch_size=batch_size,
        epochs=epochs,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
    )
    clf.fit(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        class_weights=class_weights_tensor,
    )
    return clf


def train_dnn_ova(
    x_train: np.ndarray,
    y_train_ova: dict[str, np.ndarray],
    class_names: list[str],
    x_val: np.ndarray | None = None,
    y_val_ova: dict[str, np.ndarray] | None = None,
    hidden_dims: list[int] | None = None,
    dropout: float = 0.2,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    epochs: int = 25,
    early_stopping_patience: int = 5,
    seed: int = 42,
) -> Any:
    """Train 5 binary PyTorch DNN models for one-vs-all classification.

    If x_val and y_val_ova are provided, early stopping evaluates validation loss.
    """
    from ids.models.tree_models import OneVsAllEnsemble

    input_dim = x_train.shape[1]
    models: dict[str, Any] = {}

    for cls_name in class_names:
        y_binary = y_train_ova[cls_name]
        y_val_binary = y_val_ova[cls_name] if y_val_ova is not None else None
        pos_count = int(np.sum(y_binary == 1))
        neg_count = int(np.sum(y_binary == 0))
        total = len(y_binary)
        w0 = total / (2.0 * neg_count) if neg_count > 0 else 1.0
        w1 = total / (2.0 * pos_count) if pos_count > 0 else 1.0
        weights_tensor = torch.tensor([w0, w1], dtype=torch.float32)

        clf = DNNClassifier(
            input_dim=input_dim,
            num_classes=2,
            hidden_dims=hidden_dims,
            dropout=dropout,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            early_stopping_patience=early_stopping_patience,
            seed=seed,
        )
        clf.fit(
            x_train=x_train,
            y_train=y_binary,
            x_val=x_val,
            y_val=y_val_binary,
            class_weights=weights_tensor,
        )
        models[cls_name] = clf

    return OneVsAllEnsemble(class_names=class_names, models=models)
