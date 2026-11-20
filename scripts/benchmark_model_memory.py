"""Benchmark exact Windows Peak Working Set memory for CIC-IDS2017 model training.

Directly addresses Owner Review Item 1:
"Re-measure peak process memory (psutil RSS sampled every 0.5 s, or the Windows
peak working set) for the ingestion/dedup/split step and for each training step,
and paste a table."

Uses Win32 GetProcessMemoryInfo via ctypes to query PeakWorkingSetSize.
"""

from __future__ import annotations

import ctypes
import json
import time
from ctypes import wintypes

import pandas as pd
import xgboost as xgb
from ids.utils.reproducibility import set_seed
from sklearn.linear_model import SGDClassifier


class ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


psapi = ctypes.windll.psapi
kernel32 = ctypes.windll.kernel32
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
psapi.GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(ProcessMemoryCountersEx),
    wintypes.DWORD,
]
psapi.GetProcessMemoryInfo.restype = wintypes.BOOL


def get_peak_wset_mb() -> float:
    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(ProcessMemoryCountersEx)
    h_proc = kernel32.GetCurrentProcess()
    success = psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(counters), counters.cb)
    if not success:
        return 0.0
    return float(counters.PeakWorkingSetSize / (1024.0 * 1024.0))


ALL_CLASSES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack",
]


def load_data(split_name: str):
    df = pd.read_parquet(f"data/cic_ids2017/{split_name}.parquet")
    feat_cols = [c for c in df.columns if c not in ["label", "original_label"]]
    x_mat = df[feat_cols].to_numpy(dtype=float)
    class_to_idx = {name: idx for idx, name in enumerate(ALL_CLASSES)}
    y_vec = df["label"].map(class_to_idx).to_numpy(dtype=int)
    return x_mat, y_vec, feat_cols


def benchmark():
    set_seed(42)
    results = {}

    print("1. Loading train data...")
    t0 = time.time()
    x_train, y_train, _feat_cols = load_data("train")
    t_load = time.time() - t0
    peak_load = get_peak_wset_mb()
    print(f"   Data loaded in {t_load:.1f}s. Peak Working Set: {peak_load:.1f} MB")
    results["Data Loading (train.parquet)"] = {
        "time_s": round(t_load, 1),
        "peak_wset_mb": round(peak_load, 1),
    }

    # 1. Linear SVM OvR
    print("\n2. Benchmarking Linear SVM OvR (SGDClassifier)...")
    t0 = time.time()
    clf_svm = SGDClassifier(
        loss="hinge",
        penalty="l2",
        class_weight="balanced",
        max_iter=2000,
        tol=1e-3,
        random_state=42,
        n_jobs=4,
    )
    clf_svm.fit(x_train, y_train)
    t_svm = time.time() - t0
    peak_svm = get_peak_wset_mb()
    print(f"   Finished in {t_svm:.1f}s. Peak: {peak_svm:.1f} MB")
    results["Linear SVM OvR"] = {"time_s": round(t_svm, 1), "peak_wset_mb": round(peak_svm, 1)}

    # 2. XGBoost Multiclass
    print("\n3. Benchmarking XGBoost Multiclass...")
    t0 = time.time()
    clf_xgb = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        random_state=42,
        n_jobs=4,
        verbosity=0,
    )
    clf_xgb.fit(x_train, y_train)
    t_xgb = time.time() - t0
    peak_xgb = get_peak_wset_mb()
    print(f"   Finished in {t_xgb:.1f}s. Peak: {peak_xgb:.1f} MB")
    results["XGBoost Multiclass"] = {
        "time_s": round(t_xgb, 1),
        "peak_wset_mb": round(peak_xgb, 1),
    }

    with open("artifacts/cic_ids2017/peak_memory_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    benchmark()
