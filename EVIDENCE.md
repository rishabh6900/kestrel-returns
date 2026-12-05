# Model Performance Evidence

## Dataset

- Training rows: 10,504
- Test rows: 2,096
- Return rate in training data: 11.4%; this is an imbalanced classification problem.

## Why ROC-AUC, not Accuracy

Accuracy can be high simply by clearing every order: with only 11.4% returns, an all-clear classifier would score about 88.6% accuracy while catching no returns. ROC-AUC evaluates how well the model ranks returned orders above non-returned orders across possible operating thresholds.

## Cross-Validation Results (5-fold Stratified)

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.778 | 0.014 |
| F1 Score | 0.407 | 0.028 |
| Precision | 0.343 | 0.025 |
| Recall | 0.501 | 0.036 |

- Temporal holdout ROC-AUC (Apr–Jun 2026): 0.782

## Precision-Recall Analysis

PR-AUC: 0.376 (1.0 = perfect, 0.114 = random baseline)

| Threshold | Precision | Recall | F1    | Action |
|-----------|-----------|--------|-------|--------|
|      0.21 |     0.276 |  0.600 | 0.378 | High catch rate |
|      0.26 |     0.343 |  0.500 | 0.407 | High catch rate |
|      0.31 |     0.399 |  0.400 | 0.399 | Balanced |
|      0.38 |     0.460 |  0.300 | 0.363 | Conservative |
|      0.48 |     0.543 |  0.200 | 0.292 | Conservative |

**Operating point at threshold=0.40:** Precision=0.474, Recall=0.278, F1=0.351
**Recommended operating point (threshold=0.26):** Precision=0.343, Recall=0.501, F1=0.407

## Confusion Matrix (threshold = 0.26)

```
[[8151 1153]
 [599 601]]
```

True Positives (returns caught): 601 -> orders correctly flagged  
False Positives (wrongly flagged): 1153 -> good orders flagged  
True Negatives (correctly cleared): 8151 -> clean dispatches  
False Negatives (missed returns): 599 -> returns we did not catch

## What the Model Gets Wrong

1. First-time customers (2,996 orders, 8.9% return rate) have no purchase history, so the model has less signal than for repeat buyers (12.4% return rate).
2. COD orders (18.8% return rate vs 7.7% for UPI) and high-return categories like Robot Vacuums (19.5% vs 6.7% for Ceiling Fans) carry higher residual variance.
3. Shield members account for 22.2% of orders with an 18.6% return rate (vs 9.4% non-Shield), making aggressive holds risky for high-LTV retention.
4. Returns caused by events after dispatch (`pickup_scheduled_at`, `last_service_event_type`) are intentionally excluded; including them would leak the answer.

## Pipeline & Data Fixes Applied

- **Deduplication:** Removed 651 duplicate `partner_feed` `order_id` rows (`11,155 -> 10,504` unique orders).
- **Paise correction:** Divided `order_value_inr` by `100` for 700 October 2025 gateway-bug rows (median corrected to `₹4,156`).
- **Leakage prevention:** Computed `region_risk` and `product_category_risk` strictly out-of-fold during training (`apply_oof_risk_maps`), dropped leaky `days_since_last_return`, and normalized `delivery_pincode` (`zfill(6)`) and `payment_mode` (lowercase).
- **Imbalance & model tuning:** Benchmarked 8 algorithms (`LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `LogisticRegression`) plus top-3 ensembles; shallow regularized `LightGBM` (`max_depth=1, scale_pos_weight=1.622`) with threshold `0.26` raised CV AUC to `0.778`, Temporal AUC to `0.782`, PR-AUC to `0.376`, Recall to `50.1%`, Precision to `34.3%`, and F1 to `0.407`.

## Expected Score on Hidden Test Set

Expected AUC: 0.762  
Estimation method: temporal holdout ROC-AUC (0.782) minus 0.02 for distribution shift (5-fold CV mean=0.778).
