# NETRA-IDS: Explainable, LLM-Assisted Network Intrusion Detection System

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.4-green.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.3.1-blue.svg)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.5.3-blue.svg)](https://www.typescriptlang.org)
[![Vite](https://img.shields.io/badge/Vite-5.4.2-purple.svg)](https://vitejs.dev)
[![TailwindCSS](https://img.shields.io/badge/TailwindCSS-3.4.1-teal.svg)](https://tailwindcss.com)
[![Verification](https://img.shields.io/badge/verification-7%2F7%20passed-brightgreen.svg)](#system-security--threat-model)
[![Release](https://img.shields.io/badge/release-v1.0.2-blue.svg)](#overview--engineering-architecture)

> **Explainable Machine Learning Intrusion Detection Framework**
> An end-to-end framework featuring quantitative explanation-quality benchmarking (fidelity, stability, consistency, sparsity), multi-dataset domain shift evaluation, offline adversarial robustness analysis, a grounded threat reporting layer, and an interactive real-time Security Operations Center (SOC) web interface.

---

## Table of Contents
1. [Overview & Engineering Architecture](#overview--engineering-architecture)
2. [System Architecture](#system-architecture)
3. [Analyst Dashboard Interface](#analyst-dashboard-interface)
4. [Quick Start (Local Deployment)](#quick-start-local-deployment)
5. [Reproducibility Pipeline](#reproducibility-pipeline)
6. [Dataset Acquisition & Ingestion](#dataset-acquisition--ingestion)
7. [Empirical Research Findings](#empirical-research-findings)
8. [System Security & Threat Model](#system-security--threat-model)
9. [Known Limitations & Boundary Semantics](#known-limitations--boundary-semantics)
10. [Ethical Use Statement](#ethical-use-statement)
11. [Academic Citations](#academic-citations)

---

## Overview & Engineering Architecture

Machine learning models deployed for network intrusion detection (NIDS) frequently operate as black boxes, suffering from false alarm rates, dataset shift vulnerabilities, and ungrounded alert triage. NETRA-IDS addresses these challenges through five core engineering capabilities:

1. **Literature Reproduction & Baseline Verification:** Reproduces foundational research on NSL-KDD, purging 654 duplicate instances across train/test splits to establish non-inflated baselines.
2. **Multi-Dataset Benchmarking:** Evaluates Random Forest, XGBoost, PyTorch MLP, and Linear SVM across 2.8M flows of CIC-IDS2017, and evaluates out-of-distribution generalization across 16.2M flows of CSE-CIC-IDS2018 under a strict 78-feature bijective mapping.
3. **Quantitative Explanation Quality:** Formulates and evaluates mathematical metrics for explanation fidelity (signed deletion and insertion AUC deltas against random baselines with 95% bootstrap confidence intervals), stability under input perturbation, cross-explainer consistency, and attribution sparsity.
4. **Grounded Threat Reporting:** Translates numeric TreeSHAP attributions into analyst narratives with strict input sandboxing (zero raw packet payload ingestion), JSON schema enforcement, and a post-generation regex validator to eliminate hallucinations.
5. **Real-Time Operations Dashboard:** Features a high-performance FastAPI service (Argon2id authentication, constant-time API token validation, startup SHA-256 weight verification) paired with a responsive dark-mode React SOC console.

---

## System Architecture

```mermaid
flowchart TD
    subgraph DataIngestion ["1. Data Ingestion & Guardrails"]
        D1["CIC-IDS2017 (2.8M Flows)"] --> P1["Leakage-Safe Preprocessor"]
        D2["CSE-CIC-IDS2018 (16.2M Flows)"] --> B1["78-Feature Bijection"] --> P1
        D3["NSL-KDD (KDDTest+)"] --> P0["Duplicate Purging (-654 Leaked)"]
        P1 --> SP["Train / Val / Test (test_v3) Splits"]
    end

    subgraph Models ["2. Detection Layer"]
        SP --> M1["XGBoost (Multiclass & OvA)"]
        SP --> M2["Random Forest (Multiclass & OvA)"]
        SP --> M3["PyTorch Deep Neural Network"]
        SP --> M4["Linear SVM (Decision Function)"]
    end

    subgraph Explainers ["3. Explainability & Quality Benchmarking"]
        M1 & M2 --> E1["TreeSHAP (Log-Odds & Probability)"]
        M3 --> E2["DeepExplainer / KernelSHAP"]
        M4 --> E3["LinearExplainer"]
        M1 & M2 & M3 & M4 --> E4["LIME (Additive Contributions)"]
        E1 & E2 & E3 & E4 --> Q1["Explanation Quality: Fidelity (AUC), Stability (Jaccard), Sparsity"]
    end

    subgraph SecurityGate ["4. Backend API & LLM Guardrails"]
        E1 --> LLM_IN["Allowlisted Numeric SHAP + Features Only (No Raw Payloads)"]
        LLM_IN --> LLM_GEN["LLM Provider (Gemini / Offline Template)"]
        LLM_GEN --> VAL["Syntactic & Grounding Validator"]
        VAL --> API["FastAPI Security Gateway (Rate Limit, Constant-Time Auth, CSP)"]
    end

    subgraph SOCDashboard ["5. React Analyst Dashboard"]
        API --> UI1["Live Alert Operations Feed"]
        API --> UI2["Explainability Studio (Local Waterfall & Narrative)"]
        API --> UI3["Model Observatory (Confusion Matrices & ROC)"]
        API --> UI4["System Integrity & Hash Ledger"]
    end
```

---

## Analyst Dashboard Interface

The web interface provides an operations console for security analysts, incident responders, and ML engineers. It connects directly to the FastAPI telemetry and explanation service.

### 1. Real-Time Alert Operations Feed
Live telemetry monitoring incoming flows, displaying intrusion alerts, class confidences, and stream playback controls:
![Real-Time Alert Feed](artifacts/screenshots/dashboard_alerts.png)

### 2. Explainability Studio (Local Waterfall Attribution)
Per-alert decomposition displaying exact TreeSHAP contributions, statistical z-scores, official feature definitions, and grounded threat summaries:
![Explainability Studio](artifacts/screenshots/dashboard_alert_detail.png)

### 3. Rapid Alert Inspection Drawer
Slide-over drawer providing quick triage details without navigating away from the operational live feed:
![Alert Inspection Drawer](artifacts/screenshots/dashboard_drawer.png)

### 4. Model Observatory & Benchmark Comparison
Comprehensive evaluation of all trained model families (XGBoost, Random Forest, PyTorch MLP, Linear SVM) across accuracy, macro F1, confusion matrices, and ROC curves:
![Model Observatory](artifacts/screenshots/dashboard_models.png)

### 5. Adversarial & Operational Limits Observatory
Evaluation of feature-space evasion sweeps, prediction-invariant explanation manipulation, and training label poisoning:
![Adversarial Robustness and Limits](artifacts/screenshots/dashboard_limits.png)

### 6. System Diagnostics & Cryptographic Integrity Ledger
Runtime process telemetry (PID, RSS memory working set across request lifecycle) and cryptographic SHA-256 model manifest verification:
![System Diagnostics and Integrity](artifacts/screenshots/dashboard_system.png)

---

---

## Quick Start (Local Deployment)

### Prerequisites
- **Operating System:** Windows 10/11, Linux (Ubuntu 22.04+), or macOS
- **Python:** 3.11.x (tested on 3.11.9)
- **Node.js:** v20.x or v24.x
- **Hardware:** Laptop CPU, 16 GB RAM recommended, 50 GB free disk space on data partition

### 1. Backend API Setup (PowerShell / Windows)
```powershell
# Navigate to repository root
cd E:\NETRA-IDS

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Verify dependency lockfile
pip install --no-deps -r requirements.lock

# Launch FastAPI Backend Gateway on localhost:8000
python -m uvicorn ids.api.app:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Analyst Dashboard Setup
```bash
# In a separate terminal, navigate to frontend directory
cd frontend

# Clean offline installation of frontend dependencies
npm ci

# Launch Vite development server on localhost:3000
npm run dev
```
Navigate to `http://localhost:3000` in your web browser. Default analyst credentials and viewer tokens are pre-configured in `.env.example`.

### 3. Running Automated Verification Suites
```powershell
# Execute full backend Pytest suite (134 unit, integration, and security tests)
python -m pytest tests/ -v

# Execute frontend Vitest suite (19 component and numbers contract tests)
cd frontend; npm test; cd ..

# Execute full 7-gate automated verification pipeline
powershell -ExecutionPolicy Bypass -File scripts/verify.ps1
```

---

## Reproducibility Pipeline

NETRA-IDS includes a tiered reproduction engine (`scripts/reproduce.ps1`, `scripts/reproduce.sh`, `Makefile`) enforcing strict determinism and time limits:

```powershell
# Quick tier: Verifies artifact hashes, regenerates report tables, runs tests (~50 seconds)
powershell -ExecutionPolicy Bypass -File scripts/reproduce.ps1 -Tier quick

# Inspect execution parameters and tolerances for all tiers without retraining
powershell -ExecutionPolicy Bypass -File scripts/reproduce.ps1 -DryRun -Tier all
```

### Execution Tiers & Tolerances
| Tier | Description | Target Files | Estimated Time | Determinism Tolerance |
|---|---|---|---|---|
| **quick** | Hash integrity, report table regeneration, full test suite | `artifacts/manifest.json`, `reports/` | ~50s | 100% byte-identical SHA-256 match |
| **models** | Retrain headline models (XGBoost, RF, DNN, SVM) | `artifacts/cic_ids2017/` | ~22 min | Macro F1 within seed std bounds (XGB: $\pm 0.0000$, RF: $\pm 0.0028$) |
| **explain** | Recompute SHAP and LIME attributions | `artifacts/cic_ids2017/explanations/` | ~18 min | SHAP additivity error $\le 10^{-4}$ |
| **robustness** | Evasion, explanation attack, label poisoning | `artifacts/adversarial/` | ~15 min | Evasion rate within $\pm 0.01$ under seed 42 |
| **cross-dataset**| Full 16.2M streaming evaluation on CSE-CIC-IDS2018 | `artifacts/cse_cic_ids2018_cross_evaluation.json` | ~25 min | 16,232,943 valid flows; Always-BENIGN: 83.07% |

---

## Dataset Acquisition & Ingestion

Per Rule H18, all experiments operate offline on public benchmark datasets. Datasets must be acquired directly from official University of New Brunswick (UNB) sources:

### 1. NSL-KDD
- **Official Portal:** [UNB Canadian Institute for Cybersecurity — NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html)
- **Target Files:** `KDDTrain+.txt` (125,973 rows), `KDDTest+.txt` (22,544 rows)
- **Local Storage:** `data/nsl_kdd/raw/`
- **Cleaning Protocol:** Purges 654 duplicate rows appearing in both train and test partitions to eliminate data leakage.

### 2. CIC-IDS2017
- **Official Portal:** [UNB Canadian Institute for Cybersecurity — CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
- **Target Files:** 8 raw CSV files (e.g. `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`)
- **Local Storage:** `data/cic_ids2017/raw/`
- **Cleaning Protocol:** Drops 2,886 rows with infinite/NaN features, purges 428,249 duplicate feature rows, removes 6 identifier columns (`Flow ID`, `Source IP`, `Destination IP`, `Timestamp`, `Source Port`, `External IP`), yielding `train.parquet` (1,687,015 flows), `val_v3.parquet` (374,891 flows), and `test_v3.parquet` (374,892 flows).
- **Split Protocol & Ordering Limitation:** The dataset was split into 70% train, 15% validation, and 15% test per class ordered by the parsed `Timestamp` column prior to any subsampling. However, the raw UNB CSV timestamps lack AM/PM indicators (e.g. `01:00:00` for `1:00 PM`), causing afternoon traffic (1:00 PM – 5:00 PM) to parse into early morning hours and creating non-monotonic backward timestamp jumps within capture days. Consequently, the partition is a timestamp-ordered split subject to a 12-hour AM/PM fold inversion, not a true calendar-chronological sequence.

### 3. CSE-CIC-IDS2018
- **Official Portal:** [AWS Registry of Open Data — CSE-CIC-IDS2018](https://registry.opendata.aws/cse-cic-ids2018/)
- **Target Files:** 10 raw CSV files (6,886,649,507 bytes = 6.41 GiB across AWS S3 buckets)
- **Local Storage:** `data/cse_cic_ids2018/raw/`
- **Feature Alignment:** Mapped 1-to-1 via strict 78-feature bijection (`MAPPING_2018_TO_2017`) aligning CICFlowMeter-V3 features to CIC-IDS2017. Evaluated across 16,232,943 clean flows (59 malformed duplicate headers dropped).

---

## Empirical Research Findings

All figures and tables are generated by scripts from saved artifacts (`scripts/generate_report_tables.py`).

### Master Benchmark Results & Always-BENIGN Baseline Comparison

The table below presents the master benchmark across all evaluated models, datasets, and trivial baselines (generated directly from saved artifacts by `scripts/generate_report_tables.py`, Table 2):

| Benchmark Dataset | Model / Method                  | Evaluation Set                    | Accuracy | Macro F1 | Benign Share (Baseline) | Key Finding / Evidence                                                             |
|-------------------|---------------------------------|-----------------------------------|----------|----------|-------------------------|------------------------------------------------------------------------------------|
| NSL-KDD           | Random Forest Multiclass        | Cleaned KDDTest+ (21,833)         | 73.10%   | 0.4892   | 44.48%                  | Reproduced trend; lower than paper (75.2%) due to 654 duplicate removals           |
| NSL-KDD           | Random Forest One-vs-All        | Cleaned KDDTest+ (21,833)         | 73.58%   | 0.4829   | 44.48%                  | R2L recall improved 1.80% -> 3.17%; U2R dropped due to 1:325 imbalance             |
| NSL-KDD           | XGBoost Multiclass              | Cleaned KDDTest+ (21,833)         | 76.30%   | 0.5394   | 44.48%                  | Paper reported ~76.8%; tight reproduction                                          |
| NSL-KDD           | XGBoost One-vs-All              | Cleaned KDDTest+ (21,833)         | 77.95%   | 0.5901   | 44.48%                  | R2L recall doubled (5.60% -> 12.23%), U2R recall nearly doubled (11.94% -> 22.39%) |
| CIC-IDS2017       | Always-BENIGN Baseline          | test_v3 (374,892 flows)           | 82.97%   | 0.0824   | 82.97%                  | Trivial baseline predicting BENIGN for all flows (0% attack recall)                |
| CIC-IDS2017       | XGBoost Multiclass (Served)     | test_v3 (374,892 flows)           | 96.48%   | 0.8136   | 82.97%                  | Primary served model; zero Bot detection (0/730 flows)                             |
| CIC-IDS2017       | XGBoost One-vs-All              | test_v3 (374,892 flows)           | 97.12%   | 0.8405   | 82.97%                  | Highest macro F1; paired bootstrap diff +0.0269 [0.0234, 0.0305] excludes 0        |
| CSE-CIC-IDS2018   | Always-BENIGN Baseline          | Full Streaming (16,232,943 flows) | 83.07%   | 0.0907   | 83.07%                  | Trivial baseline predicting BENIGN for all flows (0% attack recall)                |
| CSE-CIC-IDS2018   | XGBoost Multiclass (2017 Model) | Full Streaming (16,232,943 flows) | 83.18%   | 0.1990   | 83.07%                  | Severe domain shift: overall accuracy is within 0.11% of always-BENIGN baseline    |
| CSE-CIC-IDS2018   | XGBoost One-vs-All (2017 Model) | Full Streaming (16,232,943 flows) | 83.74%   | 0.2045   | 83.07%                  | Modest generalization gain; DDoS and Slowloris generalize, Bot/Infil collapse      |

### 1. Multi-Seed Headline Comparison (CIC-IDS2017 `test_v3`)
Evaluated across 5 random seeds (42, 43, 44, 45, 46) on 374,892 test flows:
- **XGBoost One-vs-All:** Macro F1 = $0.8405 \pm 0.0000$, Accuracy = $97.12\% \pm 0.00\%$, Benign FPR = $2.790\% \pm 0.000\%$. Paired bootstrap difference vs Multiclass: **$+0.0269$** (95% CI: `[+0.0234, +0.0305]`, excludes zero).
- **Random Forest One-vs-All:** Macro F1 = $0.8278 \pm 0.0028$, Accuracy = $96.35\% \pm 0.03\%$, Benign FPR = $3.386\% \pm 0.032\%$. Paired bootstrap difference vs Multiclass: **$+0.0091$** (95% CI: `[+0.0062, +0.0119]`, excludes zero).
- **Rare Attack Detection:** Heartbleed: 2 / 3 flows detected across all models; Infiltration: XGBoost One-vs-All detected 6 / 6 flows (100%), whereas Multiclass detected only 3 / 6 flows (50%).

### 2. Out-of-Distribution Domain Shift (CSE-CIC-IDS2018)
Streaming cross-dataset evaluation across all 16,232,943 flows revealed severe distribution collapse:
- **The Always-BENIGN Baseline:** The CSE-CIC-IDS2018 dataset is composed of 13,484,708 BENIGN flows ($83.07\%$). A trivial classifier predicting "Always BENIGN" achieves **83.07% accuracy** without detecting a single attack.
- **Model Collapse:** The served XGBoost Multiclass model achieved $83.18\%$ overall accuracy (only $0.11\%$ above the trivial baseline) and an out-of-distribution 10-class Macro F1 of **0.1990**.
- **Per-Class Generalization:** While DDoS ($99.98\%$ recall) and DoS Slowloris ($62.63\%$ recall) generalized effectively, 7 out of 9 shared attack classes completely collapsed to $0.00\%$ recall (DoS Hulk, DoS GoldenEye, DoS Slowhttptest, FTP-Patator, SSH-Patator, Bot, Infiltration) despite targeting identical destination ports (e.g. Port 21 for FTP, Port 22 for SSH). Kolmogorov-Smirnov statistical tests confirmed that 15 core timing and packet length features experienced massive domain shifts ($KS > 0.85$).

### 3. Adversarial Robustness & Explanation Manipulation (Phase 8)
- **Time Stretch Evasion:** Scaling flow duration and inter-arrival times by $\alpha = 2.0$ while preserving physical packet length invariants induced a $7.67\%$ evasion rate (flipped to BENIGN) and an average true-class probability drop of $10.53\%$.
- **Size Padding Evasion:** Scaling packet lengths by $\beta = 1.5$ caused a **$37.41\%$ evasion rate** on 6,883 correctly classified attack flows.
- **Relative Perturbation Bounds:** Under flow-relative percentage bounds evaluated on 200 attack flows with 95% bootstrap CIs, tight $\pm 5\%$ and $\pm 10\%$ perturbations restrict evasion to $0.50\%$. Expanding bounds to $\pm 25\%$ enables zeroth-order query optimization to reach **$44.50\%$ evasion** ($+37.00$ pts over the $7.50\%$ random noise baseline).
- **Explanation Fragility:** Under prediction-invariance constraints ($|\Delta P| \le 0.05$), minor feature perturbations swapped the Top-1 attributed feature in **$8.13\%$** of TreeSHAP explanations and **$22.11\%$** of LIME explanations.
- **Semantic Bypass of Syntactic Validators:** 100% of adversarially manipulated explanation alerts passed the LLM syntactic validator, demonstrating that purely syntactic checks fail to detect semantic indicator drift.
- **Training Label Poisoning:** Uniform 1% noise degrades validation Macro F1 by $-5.79$ points, while test accuracy artificially rises due to conservative BENIGN boundary shifting (collapsing minority DoS slowloris recall by $-15.61$ points).

---

## System Security & Threat Model

NETRA-IDS enforces comprehensive defense-in-depth controls across its API, ML model integrity, and LLM triage layers:

| Security Control | Implementation Details | Verification Evidence |
|---|---|---|
| **Cryptographic Weight Verification** | SHA-256 hash check of model weights against `artifacts/manifest.json` before loading | Server halts startup if model files are modified (`test_security_item_4`) |
| **Zero Raw Payloads to LLM** | Only numeric SHAP values and allowlisted feature tokens transmitted to LLM API | Verified by regex AST scanner in `tests/security/test_llm_security.py` |
| **API Authentication** | Constant-time `secrets.compare_digest` token validation and Argon2id password hashing | 0 timing oracle leakage; unauthorized requests return 401 |
| **Secure HTTP Headers** | Strict Content-Security-Policy (CSP), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff` | Verified in FastAPI middleware and Nginx reverse proxy configuration |
| **Offline Hardening** | Zero dynamic package downloads; pinned dependencies in `requirements.lock` | Clean `pip-audit` and `npm audit` (0 production vulnerabilities) |

---

## Known Limitations & Boundary Semantics

1. **Botnet Blind Spot:** The served XGBoost model detects 0 out of 730 Bot flows ($0.0\%$ recall) on CIC-IDS2017 `test_v3`. The model cannot be claimed as an all-attack detector.
2. **Cross-Dataset Generalization Failure:** Models trained on CIC-IDS2017 do not generalize to CSE-CIC-IDS2018 (Macro F1 drops from 0.81 to 0.20). Real-world SOC deployment requires continuous domain adaptation and retraining.
3. **Age of NSL-KDD:** NSL-KDD (derived from 1999 DARPA data) is an obsolete benchmark. Its inclusion serves strictly to reproduce the 2020 reference paper.
4. **Offline Feature-Space Adversarial Upper Bounds:** The bounded query evasion attack is an unconstrained feature-space mathematical upper bound; physical network traffic generation may not realize identical perturbations.
5. **Docker Host Absence:** Docker was not installed on the authoring workstation; all container definitions (`Dockerfile.api`, `Dockerfile.web`, `docker-compose.yml`) are fully specified but marked **UNTESTED** on this host.

---

## Ethical Use Statement

NETRA-IDS is developed strictly for defensive cybersecurity research, academic explanation-quality evaluation, and security operations center (SOC) triage assistance. All experimental evaluations were executed offline using anonymized public research datasets. No active network packet injection, vulnerability exploitation, unauthorized packet capturing, or real-world infrastructure scanning was conducted.

---

## Academic Citations

This project builds upon, reproduces, and extends the following published literature:

```bibtex
@article{wang2020explainable,
  title={An Explainable Machine Learning Framework for Intrusion Detection Systems},
  author={Wang, Maonan and Zheng, Kangfeng and Yang, Yanqing and Wang, Xiujuan},
  journal={IEEE Access},
  volume={8},
  pages={73127--73141},
  year={2020},
  publisher={IEEE},
  doi={10.1109/ACCESS.2020.2988359}
}

@inproceedings{tavallaee2009detailed,
  title={A detailed analysis of the KDD CUP 99 data set},
  author={Tavallaee, Mahbod and Bagheri, Ebrahim and Lu, Wei and Ghorbani, Ali A.},
  booktitle={Proceedings of the Second IEEE Symposium on Computational Intelligence for Security and Defence Applications (CISDA 2009)},
  pages={1--6},
  year={2009},
  address={Ottawa, ON, Canada},
  publisher={IEEE},
  doi={10.1109/CISDA.2009.5356528}
}

@inproceedings{sharafaldin2018toward,
  title={Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization},
  author={Sharafaldin, Iman and Lashkari, Arash Habibi and Ghorbani, Ali A.},
  booktitle={Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP 2018)},
  pages={108--116},
  year={2018},
  publisher={SciTePress},
  doi={10.5220/0006639801080116}
}

@misc{csecicids2018aws,
  title={CSE-CIC-IDS2018 on AWS Registry of Open Data},
  author={{Communications Security Establishment (CSE)} and {Canadian Institute for Cybersecurity (CIC)}},
  year={2018},
  howpublished={\url{https://registry.opendata.aws/cse-cic-ids2018/}}
}
```
