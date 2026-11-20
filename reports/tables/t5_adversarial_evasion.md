# Table 5: Feature-Space Adversarial Evasion Sweeps and Transferability

| Perturbation Type    | Perturbation Parameter | Evaluated Flows | Evasion Rate (% to BENIGN) | Misclassification Rate | Mean Probability Drop | Transfer to RF Evasion | Transfer to DNN Evasion |
|----------------------|------------------------|-----------------|----------------------------|------------------------|-----------------------|------------------------|-------------------------|
| Time Stretch         | alpha = 1.0            | 6,883           | 0.00%                      | 0.00%                  | 0.0000                | 2.64%                  | 9.82%                   |
| Time Stretch         | alpha = 1.25           | 6,883           | 6.33%                      | 6.33%                  | 0.0883                | 28.59%                 | 10.00%                  |
| Time Stretch         | alpha = 1.5            | 6,883           | 7.05%                      | 7.05%                  | 0.0980                | 37.28%                 | 10.69%                  |
| Time Stretch         | alpha = 2.0            | 6,883           | 7.67%                      | 7.67%                  | 0.1053                | 42.38%                 | 13.26%                  |
| Time Stretch         | alpha = 4.0            | 6,883           | 17.54%                     | 17.54%                 | 0.1671                | 47.20%                 | 36.82%                  |
| Time Stretch         | alpha = 8.0            | 6,883           | 18.13%                     | 18.13%                 | 0.1733                | 47.35%                 | 52.04%                  |
| Size Padding         | beta = 1.0             | 6,883           | 0.00%                      | 0.00%                  | 0.0000                | 2.64%                  | 9.82%                   |
| Size Padding         | beta = 1.1             | 6,883           | 26.14%                     | 26.14%                 | 0.2683                | 34.00%                 | 9.73%                   |
| Size Padding         | beta = 1.25            | 6,883           | 32.01%                     | 32.01%                 | 0.3380                | 41.33%                 | 9.50%                   |
| Size Padding         | beta = 1.5             | 6,883           | 37.41%                     | 37.41%                 | 0.3610                | 42.71%                 | 11.26%                  |
| Size Padding         | beta = 2.0             | 6,883           | 36.98%                     | 36.98%                 | 0.3642                | 45.76%                 | 23.55%                  |
| Bounded Query Attack | eps = 0.1, Q = 100     | 200             | 79.50%                     | 79.50%                 | 0.8148                | 100.00%                | 95.50%                  |
| Bounded Query Attack | eps = 0.1, Q = 1000    | 200             | 80.00%                     | 80.00%                 | 0.8242                | 100.00%                | 94.00%                  |
| Bounded Query Attack | eps = 0.25, Q = 100    | 200             | 79.50%                     | 79.50%                 | 0.8203                | 100.00%                | 94.00%                  |
| Bounded Query Attack | eps = 0.25, Q = 1000   | 200             | 79.50%                     | 79.50%                 | 0.8242                | 100.00%                | 91.50%                  |
| Bounded Query Attack | eps = 0.5, Q = 100     | 200             | 79.00%                     | 79.00%                 | 0.8189                | 100.00%                | 93.00%                  |
| Bounded Query Attack | eps = 0.5, Q = 1000    | 200             | 79.50%                     | 79.50%                 | 0.8253                | 100.00%                | 93.00%                  |
| Bounded Query Attack | eps = 1.0, Q = 100     | 200             | 80.00%                     | 80.00%                 | 0.8300                | 100.00%                | 93.00%                  |
| Bounded Query Attack | eps = 1.0, Q = 1000    | 200             | 81.00%                     | 81.00%                 | 0.8415                | 100.00%                | 93.50%                  |
