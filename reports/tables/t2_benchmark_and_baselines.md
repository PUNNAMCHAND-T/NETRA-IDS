# Table 2: Master Benchmark Results and Baseline Comparison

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
