# Table 1: Multi-Seed Headline Comparison (5 Seeds: 42-46) on CIC-IDS2017 test_v3

| Model Family  | Architecture | Accuracy (mean ± std) | Macro F1 (11-class) | Benign FPR (mean ± std) | Benign False Alarms | Heartbleed Detected | Infiltration Detected | Paired Diff vs Multiclass (95% CI) |
|---------------|--------------|-----------------------|---------------------|-------------------------|---------------------|---------------------|-----------------------|------------------------------------|
| XGBoost       | Multiclass   | 96.48% ± 0.00%        | 0.8136 ± 0.0000     | 3.509% ± 0.000%         | 10913.0 ± 0.0       | 2.0 / 3             | 3.0 / 6               | -                                  |
| XGBoost       | One-vs-All   | 97.12% ± 0.00%        | 0.8405 ± 0.0000     | 2.790% ± 0.000%         | 8679.0 ± 0.0        | 2.0 / 3             | 6.0 / 6               | +0.0269 [0.0234, 0.0305]           |
| Random Forest | Multiclass   | 95.54% ± 0.05%        | 0.8186 ± 0.0053     | 4.321% ± 0.045%         | 13438.4 ± 141.1     | 2.0 / 3             | 4.0 / 6               | -                                  |
| Random Forest | One-vs-All   | 96.33% ± 0.05%        | 0.8278 ± 0.0028     | 3.397% ± 0.042%         | 10566.8 ± 129.3     | 2.0 / 3             | 4.0 / 6               | +0.0091 [0.0062, 0.0119]           |
