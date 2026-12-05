# Submission Form Answers

## Q1: What did you build and what business outcome does it move?
**A:** A local LightGBM returns-risk model, CSV scoring workflow, FastAPI endpoint, and browser form. It helps operations rank pre-dispatch orders so confirmation calls or holds can be focused on likely returns.

## Q2: Expected score on hidden test, which metric, how estimated?
**A:** ROC-AUC of 0.762, estimated via temporal holdout on April–June 2026 data (AUC=0.782, 5-fold CV mean=0.778 ± 0.014) minus 0.02 buffer. Precision-Recall AUC: 0.376. Tuned shallow LightGBM (`max_depth=1`, `scale_pos_weight=1.622`) at threshold 0.26 gives Recall=0.501, Precision=0.343, F1=0.407. (Threshold 0.40 gave Precision=0.474, Recall=0.278, F1=0.351 — too conservative for 11.4% return rate.)

## Q3: How do you know it works?
**A:** Temporal holdout (Apr–Jun 2026) achieved ROC-AUC 0.782 (most honest estimate), matching 5-fold stratified out-of-fold CV ROC-AUC 0.778, F1 0.407, precision 0.343, recall 0.501, and confusion matrix [[8151, 1153], [599, 601]] at threshold 0.26 (selected after comparing 8 algorithms and top-3 ensembles). Known failure modes include first-time customers, noisy low-value COD orders, and new categories or regions.

## Q4: Did you push back on the client's ask?
**A:** Yes. Ritu asked for 95% accuracy. We recommended ROC-AUC because an all-clear model would achieve about 88.6% accuracy and catch no returns. Also pushed back on threshold=0.40 as default: for 11.4% class imbalance, threshold=0.40 missed 72% of returns (`Recall=0.278`). Operating threshold 0.26 catches 50% of returns at ₹10,861/month net saving with ₹45 confirmation calls.

## Q5: What is wrong with what you are handing over?
**A:**
- No authentication or rate limiting on the API endpoint.
- Model will drift over time without periodic retraining (every 6 weeks).
- Weak on first-time buyers (no purchase/return history to draw on).
- SHAP reasons are local model approximations, not causal explanations.
- `warranty_type` form input is overridden by customer/product reference lookup; no batch `/predict` endpoint.

## Q6: What did you deliberately leave out?
**A:**
- Multi-model stacking in production (kept single shallow LightGBM so SHAP explanations stay fast and native) and noisy unpruned feature expansion.
- Database persistence for predictions.
- Retraining scheduler / MLOps pipeline.
- Authentication / rate limiting.

## Q7: Anything nobody asked for?
**A:** Leakage protection: post-dispatch reverse-pickup and service-event fields are excluded, so the model does not “learn” from a return already being processed. The API also accepts both the supplied data-pack field names and the shorter field names in the brief.

## Q8: What did you use AI for?
**A:** Used Claude (Anthropic) for prompt engineering and code scaffolding, and Antigravity (Google Gemini) in VS Code for full codebase auditing, multi-algorithm benchmarking, and Optuna tuning. All predictions run locally via LightGBM (no paid prediction API; ₹0 per prediction). Discarded: initial in-sample `risk_maps` (caused severe target leakage: `0.985` train AUC vs `0.585` temporal AUC), initial `0.40` threshold (`0.278` recall), unpruned 26-feature expansion (degraded CV AUC), and deeper `depth=5–6` balanced trees (`0.746–0.761` AUC vs `0.778` CV / `0.782` temporal AUC with `max_depth=1`).

## Q9: Google Drive link
**A:** **[ADD YOUR GOOGLE DRIVE LINK HERE]**

## Q10: Three things for Monday
**A:**
1. Threshold = 0.26 (`feature_config.pkl` / `app/main.py`) — tune this first.
2. Run `python train_model.py` to retrain with new data.
3. Weak on first-time buyers — review those manually.

## Q11: Honest hours
**A:** **[ADD HONEST HOURS HERE]**

## Q12: GitHub repo link
**A:** https://github.com/rishabh6900/kestrel-returns

## Q13: Cost per prediction, monthly cost at 700 orders
**A:** ₹0 per prediction. Local LightGBM model, no API calls. Monthly cost = server compute only (₹0 if running on existing infrastructure).
