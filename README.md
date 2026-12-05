# Kestrel Returns Risk Predictor

## What This Does

This project trains a local LightGBM model to score the likelihood that an order will be returned before it is dispatched. It produces a batch CSV and a small browser interface for checking one order at a time, with no paid API or external prediction service.

## Quick Start (clean machine)

```bash
# 1. Clone the repo
git clone https://github.com/rishabh6900/kestrel-returns.git
cd kestrel-returns

# 2. Create virtual environment
# Windows:
python -m venv .venv
# macOS/Linux:
python3 -m venv .venv

# Windows Command Prompt:
.venv\Scripts\activate.bat
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies (Python 3.10–3.12 required)
pip install -r requirements.txt

# 4. Place data files in the data/ folder:
#    data/train.csv
#    data/test_unlabelled.csv
#    data/customers.csv
#    data/products.csv
#    data/sample_submission.csv

# 5. Train the model (creates model.pkl and predictions.csv)
python train_model.py

# 6. Start the API service
uvicorn app.main:app --reload --port 8000

# 7. Open the UI
# http://localhost:8000
```

The supplied project also supports the original `../Docs` folder for convenience. For a clean deployment, place the files in `data/` as shown above.

## API Usage

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"order_id":"ORD-001","customer_id":"CUST-123","product_id":"KH-AF-01","order_value":3200,"payment_method":"cod","channel":"D2C","warranty_type":"standard","pin_code":"411001","order_date":"2026-10-15"}'
```

## No Paid API Key Required

All predictions use a local LightGBM model. Zero external API calls. Zero cost per prediction.

## Cost

One prediction: ₹0 (local model, no API calls)  
700 predictions/month: ₹0 + server compute only

## Files

| File | Purpose |
|---|---|
| `train_model.py` | Train model, validate, and generate `predictions.csv` |
| `app/main.py` | FastAPI service |
| `app/templates/index.html` | Web UI |
| `predictions.csv` | Test set predictions |
| `memo.md` | Business memo for Ritu |
| `EVIDENCE.md` | Model validation report |
| `ANSWERS.md` | Submission form answers |
| `requirements.txt` | Pinned Python dependencies |

## Three Things to Know on Monday

1. Active threshold is `0.26` (`optimal_threshold` in `app/feature_config.pkl`, set via `train_model.py`) — adjust for stricter or looser action.
2. Retrain every 6 weeks: run `python train_model.py` with fresh data.
3. The model has weak signal on first-time customers; review them manually.

## Safety and Data Notes

The model deliberately excludes `pickup_scheduled_at` and `last_service_event_type`: these can be created after a return has already begun and would leak the answer into a pre-dispatch prediction. The source data is customer operational data; do not publish it.

## Troubleshooting

**Windows curl JSON quoting:**  
Use double quotes escaped with backslashes in Windows Command Prompt:
```bat
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"order_id\":\"ORD-001\",\"product_id\":\"KH-AF-01\",\"order_value\":3200,\"payment_method\":\"cod\",\"pin_code\":\"411001\",\"order_date\":\"2026-10-15\"}"
```
Or in PowerShell:
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body '{"order_id":"ORD-001","product_id":"KH-AF-01","order_value":3200,"payment_method":"cod","pin_code":"411001","order_date":"2026-10-15"}'
```

**`503 Model not loaded` on `/predict`:**  
Run `python train_model.py` first so `app/model.pkl` and `app/feature_config.pkl` are created, then restart `uvicorn`.

**`FileNotFoundError` for CSV files:**  
Ensure `train.csv`, `test_unlabelled.csv`, `customers.csv`, `products.csv`, and `sample_submission.csv` are placed inside `data/` (or `../Docs/`).
