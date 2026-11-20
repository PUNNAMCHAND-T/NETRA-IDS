# Table 7: Offline Training Label Poisoning Evaluation (Seeds 42-44)

| Poison Configuration               | Poison Rate                         | Overall Accuracy | Macro F1        | Target Attack Recall       | Target Recall Drop                           | Benign FPR | Top-10 TreeSHAP Shift (Jaccard) |
|------------------------------------|-------------------------------------|------------------|-----------------|----------------------------|----------------------------------------------|------------|---------------------------------|
| Clean Baseline                     | 0.0%                                | 96.48%           | 0.8136          | Hulk: 94.30%, Port: 99.49% | -                                            | 3.509%     | 1.0000                          |
| Uniform Random Noise               | 1.0% (share of all training flows)  | 97.27% ± 0.86%   | 0.8088 ± 0.0069 | -                          | -0.48 pts (Macro F1), -15.62 pts (Slowloris) | 2.537%     | -                               |
| Uniform Random Noise               | 5.0% (share of all training flows)  | 97.46% ± 1.34%   | 0.8114 ± 0.0114 | -                          | -0.22 pts (Macro F1), -16.14 pts (Slowloris) | 2.213%     | -                               |
| Targeted Hulk & PortScan -> BENIGN | 1.0% (share of target class flows)  | 96.50% ± 0.06%   | 0.8140 ± 0.0026 | Hulk: 93.75%, Port: 99.24% | Hulk: -0.55 pts, Port: -0.25 pts             | 3.418%     | -                               |
| Targeted Hulk & PortScan -> BENIGN | 5.0% (share of target class flows)  | 96.47% ± 0.05%   | 0.8171 ± 0.0007 | Hulk: 92.82%, Port: 99.24% | Hulk: -1.48 pts, Port: -0.26 pts             | 3.371%     | -                               |
| Targeted Hulk & PortScan -> BENIGN | 10.0% (share of target class flows) | 96.40% ± 0.13%   | 0.8167 ± 0.0004 | Hulk: 91.40%, Port: 99.15% | Hulk: -2.90 pts, Port: -0.34 pts             | 3.338%     | 0.5385                          |
