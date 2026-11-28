# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train acc % | Val acc % | Gap % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.0034 | 0.0165 | 2.527 | 84.78 | 84.15 | 0.63 | Yes | eligible_but_below_accuracy_tolerance |
| Decision Tree | 0.0054 | 0.0052 | 2.5204 | 89.64 | 86.68 | 2.96 | Yes | eligible_but_below_accuracy_tolerance |
| Random Forest | 0.3556 | 0.2503 | 38.8805 | 90.27 | 87.73 | 2.54 | Yes | champion |
| Gaussian NB | 0.0036 | 0.0051 | 2.505 | 86.26 | 85.82 | 0.44 | Yes | eligible_but_below_accuracy_tolerance |
| SVM | 0.0158 | 0.0474 | 2.5184 | 84.78 | 84.35 | 0.43 | Yes | eligible_but_below_accuracy_tolerance |

**Champion:** Random Forest
