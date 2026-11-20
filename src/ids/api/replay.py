"""Dataset traffic replay worker for live dashboard monitoring and evaluation.

Replays network flows from benchmark datasets at configurable streaming rates,
feeds them through the model prediction engine, and generates live security alerts
for detected intrusions per PROJECT_SPEC §10 and TASKS.md T6.5.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ids.api.dependencies import (
    AlertBuffer,
    ModelRegistry,
    determine_severity,
    get_alert_buffer,
    get_model_registry,
)
from ids.api.schemas import AlertItem, ReplayStatusResponse

logger = logging.getLogger("ids.api.replay")


class DatasetReplayWorker:
    """Simulates live network traffic ingestion by streaming dataset flows."""

    def __init__(
        self,
        dataset_path: Path | str | None = None,
        dataset_df: pd.DataFrame | None = None,
        model_name: str = "xgb_ova",
        rate_flows_per_sec: float = 10.0,
        max_flows: int | None = None,
        auto_explain: bool = False,
        model_registry: ModelRegistry | None = None,
        alert_buffer: AlertBuffer | None = None,
    ) -> None:
        self.model_name = model_name
        self.rate_flows_per_sec = rate_flows_per_sec
        self.max_flows = max_flows
        self.auto_explain = auto_explain

        self.model_registry = model_registry or get_model_registry()
        self.alert_buffer = alert_buffer or get_alert_buffer()

        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

        self._flows_streamed = 0
        self._attacks_detected = 0
        self._current_index = 0
        self._start_time: float | None = None
        self._last_error: str | None = None

        # Load or initialize dataset DataFrame
        self._df = self._load_dataset(dataset_path, dataset_df)

    def _load_dataset(
        self,
        path: Path | str | None,
        df: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Load 78-feature flows from DataFrame or Parquet split."""
        if df is not None:
            return df

        target_path = Path(path) if path is not None else Path("data/cic_ids2017/test_v3.parquet")
        if target_path.exists():
            try:
                prep = self.model_registry.get_preprocessor()
                available_cols: set[str] = set()
                try:
                    import pyarrow.parquet as pq

                    schema = pq.read_schema(target_path)
                    available_cols = set(schema.names)
                except Exception as pyarrow_err:
                    logger.debug("PyArrow schema inspection failed: %s", pyarrow_err)
                    try:
                        import fastparquet

                        pf = fastparquet.ParquetFile(str(target_path))
                        available_cols = set(pf.columns)
                    except Exception as fp_err:
                        logger.debug("Fastparquet inspection failed: %s", fp_err)

                load_cols = [
                    c for c in prep.feature_cols if not available_cols or c in available_cols
                ]
                if not available_cols or "label" in available_cols:
                    load_cols.append("label")

                selected_cols = load_cols if available_cols else None
                raw_df = pd.read_parquet(target_path, columns=selected_cols)
                # Interleave flows deterministically (fixed seed 42) so live replay reflects
                # a realistic mix of benign traffic and intrusions rather than monolithic blocks
                raw_df = raw_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
                logger.info(
                    "Replay worker loaded %d flows from %s (deterministically interleaved)",
                    len(raw_df),
                    target_path,
                )
                return raw_df
            except Exception as e:
                logger.warning(
                    "Failed to read Parquet from %s: %s; falling back to synthetic flows.",
                    target_path,
                    e,
                )

        # Fallback synthetic flows for testing environments where Parquet is absent
        prep = self.model_registry.get_preprocessor()
        synthetic_data = np.zeros((20, len(prep.feature_cols)), dtype=np.float32)
        return pd.DataFrame(synthetic_data, columns=prep.feature_cols)

    @property
    def is_running(self) -> bool:
        """Check if background worker thread is active."""
        return self._running

    def start(
        self,
        model: str | None = None,
        rate: float | None = None,
        max_flows: int | None = None,
        auto_explain: bool | None = None,
    ) -> None:
        """Start background traffic replay loop."""
        with self._lock:
            if self._running:
                raise RuntimeError("Traffic replay worker is already running.")

            if model is not None:
                self.model_name = model
            if rate is not None:
                self.rate_flows_per_sec = rate
            if max_flows is not None:
                self.max_flows = max_flows
            if auto_explain is not None:
                self.auto_explain = auto_explain

            self._running = True
            self._start_time = time.time()
            self._last_error = None

            self._thread = threading.Thread(
                target=self._run_loop,
                name="TrafficReplayWorkerThread",
                daemon=True,
            )
            self._thread.start()
            logger.info(
                "Started traffic replay worker on model '%s' at %.1f flows/s",
                self.model_name,
                self.rate_flows_per_sec,
            )

    def stop(self) -> None:
        """Halt background traffic replay loop."""
        with self._lock:
            if not self._running:
                return
            self._running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        logger.info(
            "Stopped traffic replay worker. Streamed: %d, Attacks: %d",
            self._flows_streamed,
            self._attacks_detected,
        )

    def step_once(self) -> tuple[dict[str, Any], AlertItem | None]:
        """Process a single network flow synchronously, returning prediction and any alert."""
        if len(self._df) == 0:
            raise ValueError("Replay dataset is empty.")

        prep = self.model_registry.get_preprocessor()
        with self._lock:
            idx = self._current_index
            self._current_index = (self._current_index + 1) % len(self._df)
            row = self._df.iloc[idx]
            # Since test_v3.parquet holds standardized features,
            # inverse-transform to recover true raw physical flow features:
            scaled_vec = row[prep.feature_cols].to_numpy(dtype=np.float32).reshape(1, -1)
            raw_vec = prep.scaler.inverse_transform(scaled_vec)[0]
            flow_features: list[float] = [float(x) for x in raw_vec]
            ground_truth: str | None = str(row["label"]) if "label" in row else None

        try:
            pred_class, pred_idx, confidence, probs, novelty, out_of_distribution = (
                self.model_registry.predict(
                    model_name=self.model_name,
                    raw_features=flow_features,
                )
            )
        except Exception as e:
            self._last_error = str(e)
            logger.error("Inference failed during replay flow %d: %s", idx, e)
            raise

        with self._lock:
            self._flows_streamed += 1

        marker: str | None = None
        if ground_truth is not None:
            if ground_truth == "BENIGN":
                marker = "false_positive" if pred_class != "BENIGN" else "correct"
            else:
                if pred_class == ground_truth:
                    marker = "correct"
                elif pred_class == "BENIGN":
                    marker = "missed"
                else:
                    marker = "wrong_class"

        alert_item: AlertItem | None = None
        now_iso = datetime.now(UTC).isoformat()
        if pred_class != "BENIGN":
            top_features = ["Destination Port", "Flow Duration", "Total Fwd Packets"]
            if self.auto_explain:
                try:
                    (
                        _,
                        _,
                        _,
                        _,
                        _,
                        exp_top,
                        _,
                        _,
                        _,
                    ) = self.model_registry.explain(
                        model_name=self.model_name,
                        explainer_type="shap",
                        raw_features=flow_features,
                        top_k=3,
                        target_class=pred_class,
                    )
                    top_features = [f.feature_name for f in exp_top]
                except Exception as ex:
                    logger.warning("Auto-explain failed for alert: %s", ex)

            alert_item = AlertItem(
                id=f"ALT-RPL-{uuid.uuid4().hex[:8].upper()}",
                timestamp=now_iso,
                attack_class=pred_class,
                confidence=confidence,
                severity=determine_severity(pred_class, confidence),
                model=self.model_name,
                top_features=top_features,
                flow_features=flow_features,
                ground_truth=ground_truth,
                marker=marker,
                novelty=novelty,
                out_of_distribution=out_of_distribution,
                summary=(
                    f"Live replay: {pred_class} detected by {self.model_name} "
                    f"with {confidence * 100:.1f}% confidence. "
                    f"Ground truth: {ground_truth or 'unknown'} ({marker or 'unlabeled'})."
                ),
            )
            self.alert_buffer.add_alert(alert_item)
            with self._lock:
                self._attacks_detected += 1
        elif ground_truth is not None and ground_truth != "BENIGN":
            # Track missed attack flow
            missed_item = AlertItem(
                id=f"ALT-MISSED-{uuid.uuid4().hex[:8].upper()}",
                timestamp=now_iso,
                attack_class=pred_class,
                confidence=confidence,
                severity="low",
                model=self.model_name,
                top_features=["Flow Duration", "Destination Port", "Total Fwd Packets"],
                flow_features=flow_features,
                ground_truth=ground_truth,
                marker="missed",
                novelty=novelty,
                out_of_distribution=out_of_distribution,
                summary=(
                    f"Missed attack: Ground truth {ground_truth} classified as BENIGN "
                    f"by {self.model_name} with {confidence * 100:.1f}% confidence."
                ),
            )
            self.alert_buffer.add_missed_attack(missed_item)

        pred_result = {
            "index": idx,
            "predicted_class": pred_class,
            "confidence": confidence,
            "probabilities": probs,
            "novelty": novelty,
            "out_of_distribution": out_of_distribution,
        }
        return pred_result, alert_item

    def _run_loop(self) -> None:
        """Background streaming worker loop."""
        while self._running:
            delay = 1.0 / max(0.1, self.rate_flows_per_sec)
            t_start = time.time()

            try:
                self.step_once()
            except Exception as e:
                self._last_error = str(e)
                logger.error("Replay worker loop encountered error: %s", e)
                break

            with self._lock:
                if self.max_flows is not None and self._flows_streamed >= self.max_flows:
                    self._running = False
                    break

            elapsed = time.time() - t_start
            sleep_time = max(0.001, delay - elapsed)
            time.sleep(sleep_time)

    def status(self) -> ReplayStatusResponse:
        """Get live replay status schema."""
        with self._lock:
            uptime = (time.time() - self._start_time) if self._start_time and self._running else 0.0
            return ReplayStatusResponse(
                is_running=self._running,
                flows_streamed=self._flows_streamed,
                attacks_detected=self._attacks_detected,
                rate_flows_per_sec=self.rate_flows_per_sec,
                model=self.model_name,
                uptime_seconds=round(uptime, 2),
                current_index=self._current_index,
                last_error=self._last_error,
            )
