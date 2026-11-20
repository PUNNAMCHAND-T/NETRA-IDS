"""Data processing and feature alignment for CSE-CIC-IDS2018 (Task T2.4).

Provides:
- 1-to-1 bijective mapping between CSE-CIC-IDS2018 features and CIC-IDS2017 features.
- Canonical class mapping for the 10 shared attack/benign evaluation classes.
- Streaming chunk standardization and imputation using CIC-IDS2017 preprocessor.

Adheres strictly to:
- AGENTS.md Rules H1, H5, H11, H14, H16, H18.
- docs/PROJECT_SPEC.md §4 & docs/CSE_CIC_IDS2018_PLAN.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from ids.data.cic_ids2017 import CLASS_TO_INT, CICIDS2017Preprocessor

# 1-to-1 bijective mapping of all 78 numeric features from CSE-CIC-IDS2018 to CIC-IDS2017
MAPPING_2018_TO_2017: dict[str, str] = {
    # Port and Protocol
    "Dst Port": "Destination Port",
    "Protocol": "Protocol",
    # Timing and Duration
    "Flow Duration": "Flow Duration",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s",
    "Flow IAT Mean": "Flow IAT Mean",
    "Flow IAT Std": "Flow IAT Std",
    "Flow IAT Max": "Flow IAT Max",
    "Flow IAT Min": "Flow IAT Min",
    "Fwd IAT Tot": "Fwd IAT Total",
    "Fwd IAT Mean": "Fwd IAT Mean",
    "Fwd IAT Std": "Fwd IAT Std",
    "Fwd IAT Max": "Fwd IAT Max",
    "Fwd IAT Min": "Fwd IAT Min",
    "Bwd IAT Tot": "Bwd IAT Total",
    "Bwd IAT Mean": "Bwd IAT Mean",
    "Bwd IAT Std": "Bwd IAT Std",
    "Bwd IAT Max": "Bwd IAT Max",
    "Bwd IAT Min": "Bwd IAT Min",
    "Fwd Pkts/s": "Fwd Packets/s",
    "Bwd Pkts/s": "Bwd Packets/s",
    # Packet Counts and Lengths
    "Tot Fwd Pkts": "Total Fwd Packets",
    "Tot Bwd Pkts": "Total Backward Packets",
    "TotLen Fwd Pkts": "Total Length of Fwd Packets",
    "TotLen Bwd Pkts": "Total Length of Bwd Packets",
    "Fwd Pkt Len Max": "Fwd Packet Length Max",
    "Fwd Pkt Len Min": "Fwd Packet Length Min",
    "Fwd Pkt Len Mean": "Fwd Packet Length Mean",
    "Fwd Pkt Len Std": "Fwd Packet Length Std",
    "Bwd Pkt Len Max": "Bwd Packet Length Max",
    "Bwd Pkt Len Min": "Bwd Packet Length Min",
    "Bwd Pkt Len Mean": "Bwd Packet Length Mean",
    "Bwd Pkt Len Std": "Bwd Packet Length Std",
    "Pkt Len Min": "Min Packet Length",
    "Pkt Len Max": "Max Packet Length",
    "Pkt Len Mean": "Packet Length Mean",
    "Pkt Len Std": "Packet Length Std",
    "Pkt Len Var": "Packet Length Variance",
    # Header and Segment Sizes
    "Fwd Header Len": "Fwd Header Length",
    "Bwd Header Len": "Bwd Header Length",
    "Pkt Size Avg": "Average Packet Size",
    "Fwd Seg Size Avg": "Avg Fwd Segment Size",
    "Bwd Seg Size Avg": "Avg Bwd Segment Size",
    "Fwd Seg Size Min": "min_seg_size_forward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    # Flags and State
    "Fwd PSH Flags": "Fwd PSH Flags",
    "Bwd PSH Flags": "Bwd PSH Flags",
    "Fwd URG Flags": "Fwd URG Flags",
    "Bwd URG Flags": "Bwd URG Flags",
    "FIN Flag Cnt": "FIN Flag Count",
    "SYN Flag Cnt": "SYN Flag Count",
    "RST Flag Cnt": "RST Flag Count",
    "PSH Flag Cnt": "PSH Flag Count",
    "ACK Flag Cnt": "ACK Flag Count",
    "URG Flag Cnt": "URG Flag Count",
    "CWE Flag Count": "CWE Flag Count",
    "ECE Flag Cnt": "ECE Flag Count",
    "Down/Up Ratio": "Down/Up Ratio",
    "Init Fwd Win Byts": "Init_Win_bytes_forward",
    "Init Bwd Win Byts": "Init_Win_bytes_backward",
    # Bulk Rates
    "Fwd Byts/b Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Pkts/b Avg": "Fwd Avg Packets/Bulk",
    "Fwd Blk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Byts/b Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Pkts/b Avg": "Bwd Avg Packets/Bulk",
    "Bwd Blk Rate Avg": "Bwd Avg Bulk Rate",
    # Subflows
    "Subflow Fwd Pkts": "Subflow Fwd Packets",
    "Subflow Fwd Byts": "Subflow Fwd Bytes",
    "Subflow Bwd Pkts": "Subflow Bwd Packets",
    "Subflow Bwd Byts": "Subflow Bwd Bytes",
    # Active / Idle
    "Active Mean": "Active Mean",
    "Active Std": "Active Std",
    "Active Max": "Active Max",
    "Active Min": "Active Min",
    "Idle Mean": "Idle Mean",
    "Idle Std": "Idle Std",
    "Idle Max": "Idle Max",
    "Idle Min": "Idle Min",
}

# Raw label mapping to canonical CIC-IDS2017 attack and benign classes
LABEL_MAPPING_2018_TO_CANONICAL: dict[str, str] = {
    "Benign": "BENIGN",
    "FTP-BruteForce": "FTP-Patator",
    "SSH-Bruteforce": "SSH-Patator",
    "DoS attacks-Hulk": "DoS Hulk",
    "DoS attacks-GoldenEye": "DoS GoldenEye",
    "DoS attacks-Slowloris": "DoS slowloris",
    "DoS attacks-SlowHTTPTest": "DoS Slowhttptest",
    "DDoS attacks-LOIC-HTTP": "DDoS",
    "DDOS attack-LOIC-UDP": "DDoS",
    "DDOS attack-HOIC": "DDoS",
    "Bot": "Bot",
    "Brute Force -Web": "Web Attack",
    "Brute Force -XSS": "Web Attack",
    "SQL Injection": "Web Attack",
    "Infilteration": "Infiltration",
}

# Shared classes between CIC-IDS2017 and CSE-CIC-IDS2018 for macro metric evaluation
SHARED_10_CLASSES: list[str] = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "SSH-Patator",
    "Web Attack",
]

# Rare classes reported via raw counts rather than macro metrics
RARE_CLASSES_2018: list[str] = ["Infiltration"]

# 2017 classes not present in 2018 ML CSV ground-truth labels
EXCLUDED_CLASSES_2018: list[str] = ["Heartbleed", "PortScan"]


def standardize_2018_chunk(
    df_chunk: pd.DataFrame,
    preprocessor: CICIDS2017Preprocessor,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Clean, align features, and standardize a chunk of CSE-CIC-IDS2018 data.

    Args:
        df_chunk: Raw DataFrame chunk from CSE-CIC-IDS2018 CSV.
        preprocessor: Fitted CICIDS2017Preprocessor instance from CIC-IDS2017 train split.

    Returns:
        tuple of (X_scaled, y_true_int, y_canonical_labels):
            - X_scaled: float32 ndarray of standardized features matching 2017 feature order.
            - y_true_int: int64 ndarray of true class indices according to CLASS_TO_INT.
            - y_canonical_labels: list of canonical class names.
    """
    # 1. Filter embedded malformed header rows (where Label == 'Label')
    valid_mask = df_chunk["Label"] != "Label"
    clean_df = df_chunk[valid_mask].copy()
    if clean_df.empty:
        return np.empty((0, 78), dtype=np.float32), np.empty(0, dtype=np.int64), []

    # 2. Map and reorder feature columns strictly to match 2017 feature columns
    raw_2018_cols = list(MAPPING_2018_TO_2017.keys())
    mapped_df = clean_df[raw_2018_cols].rename(columns=MAPPING_2018_TO_2017)[
        preprocessor.feature_cols
    ]

    # 3. Handle inf / NaN numeric coercion
    for col in preprocessor.feature_cols:
        mapped_df[col] = pd.to_numeric(mapped_df[col], errors="coerce").astype(np.float32)
        mapped_df[col] = mapped_df[col].replace([np.inf, -np.inf], np.nan)

    # 4. Impute and scale using CIC-IDS2017 training fold parameters (Rule H11)
    x_scaled = preprocessor.transform(mapped_df)

    # 5. Map labels to canonical classes and integers
    raw_labels = clean_df["Label"].astype(str).values
    canonical_labels: list[str] = []
    y_int_list: list[int] = []

    for r_lbl in raw_labels:
        c_lbl = LABEL_MAPPING_2018_TO_CANONICAL.get(r_lbl)
        if c_lbl is None:
            raise ValueError(f"Unknown CSE-CIC-IDS2018 label encountered: '{r_lbl}'")
        canonical_labels.append(c_lbl)
        y_int_list.append(CLASS_TO_INT[c_lbl])

    y_true_int = np.array(y_int_list, dtype=np.int64)

    return x_scaled, y_true_int, canonical_labels
