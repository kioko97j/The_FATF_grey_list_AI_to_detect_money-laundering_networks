# Results: small_hi

All data is simulated. Thresholds were chosen on the validation period.

## Main comparison

| Model | Seeds | PR-AUC | F1 | Precision | Recall | Networks found | Account PR-AUC |
|---|---|---|---|---|---|---|---|
| Rules (any fires) | 1 | 0.024 | 0.092 | 0.055 | 0.281 | 0.808 | 0.072 |
| XGBoost (transaction only) | 5 | 0.251 ± 0.014 | 0.306 ± 0.015 | 0.296 ± 0.022 | 0.318 ± 0.016 | 0.862 ± 0.021 | 0.290 ± 0.020 |
| XGBoost + graph features | 5 | 0.638 ± 0.010 | 0.589 ± 0.011 | 0.617 ± 0.030 | 0.566 ± 0.026 | 0.900 ± 0.034 | 0.652 ± 0.009 |
| GIN | 1 | 0.466 | 0.512 | 0.526 | 0.499 | 0.769 | 0.470 |
| GAT | 1 | 0.210 | 0.265 | 0.219 | 0.335 | 0.731 | 0.244 |
| PNA | 1 | 0.373 | 0.414 | 0.383 | 0.450 | 0.769 | 0.385 |
| Multi-GNN | 1 | 0.637 | 0.628 | 0.751 | 0.540 | 0.808 | 0.647 |
| MuleGNN | 1 | 0.842 | 0.827 | 0.841 | 0.813 | 0.962 | 0.858 |
| MuleGNN-hybrid | 1 | 0.826 | 0.773 | 0.774 | 0.772 | 1.000 | 0.849 |

## Ablation

| Model | Seeds | PR-AUC | F1 | Precision | Recall | Networks found | Account PR-AUC |
|---|---|---|---|---|---|---|---|
| MuleGNN (full) | 1 | 0.842 | 0.827 | 0.841 | 0.813 | 0.962 | 0.858 |
| - reverse | 1 | 0.746 | 0.693 | 0.718 | 0.670 | 0.885 | 0.727 |
| - ego | 1 | 0.737 | 0.740 | 0.787 | 0.698 | 0.923 | 0.742 |
| - port | 1 | 0.782 | 0.737 | 0.788 | 0.693 | 0.923 | 0.781 |
| - edge_update | 1 | 0.798 | 0.776 | 0.785 | 0.767 | 0.885 | 0.822 |
| - node_types | 1 | 0.788 | 0.744 | 0.857 | 0.657 | 0.885 | 0.792 |
| - cross_inst | 1 | 0.822 | 0.793 | 0.814 | 0.772 | 0.962 | 0.814 |
| - temporal | 1 | 0.765 | 0.741 | 0.783 | 0.703 | 0.962 | 0.801 |
| - multitask | 1 | 0.832 | 0.809 | 0.816 | 0.803 | 1.000 | 0.832 |

## Federated learning

| Model | Seeds | PR-AUC | F1 | Precision | Recall | Networks found | Account PR-AUC |
|---|---|---|---|---|---|---|---|
| Local only | 1 | 0.645 | 0.654 | 0.713 | 0.604 | 0.885 | 0.671 |
| Federated (FedAvg) | 1 | 0.671 | 0.651 | 0.663 | 0.639 | 0.962 | 0.706 |
| Federated (FedProx) | 1 | 0.671 | 0.656 | 0.654 | 0.657 | 0.962 | 0.711 |
| FedAvg + DP (noise 0.0) | 1 | 0.672 | 0.663 | 0.662 | 0.665 | 0.923 | 0.740 |
| FedAvg + DP (noise 0.05) | 1 | 0.569 | 0.529 | 0.603 | 0.471 | 0.769 | 0.673 |
| FedAvg + DP (noise 0.2) | 1 | 0.022 | 0.066 | 0.044 | 0.133 | 0.308 | 0.065 |
| FedAvg + DP (noise 1.0) | 1 | 0.012 | 0.026 | 0.014 | 0.192 | 0.538 | 0.045 |
| Pooled data (upper bound) | 1 | 0.826 | 0.773 | 0.774 | 0.772 | 1.000 | 0.849 |

## Cases and explanations

```json
{
 "alerts": 390,
 "cases": 73,
 "cases_with_laundering": 23,
 "multi_alert_cases": 18,
 "mean_purity_multi": 0.7582124614069059,
 "mean_coverage_multi": 0.6797973615765955,
 "typology_match_accuracy_multi": 0.875,
 "grounded_share": 1.0,
 "explanations_scored": 21,
 "explanation": {
  "explainer": 0.5564,
  "random": 0.0888,
  "recent": 0.7005,
  "fid_plus": 0.2914,
  "fid_plus_random": 0.0137,
  "fid_minus": -0.0005
 },
 "llm": "",
 "llm_attempts": 0,
 "llm_passed": 0
}
```
