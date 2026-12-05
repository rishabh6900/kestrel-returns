"""FastAPI service for single-order Kestrel return-risk predictions."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager  # FIX: Import asynccontextmanager for lifespan
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware  # FIX: Import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response  # FIX: Import Response for 204 browser asset handlers
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator  # FIX: Import field_validator for input validation
from starlette.requests import Request

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from train_model import apply_risk_maps, build_base_features, load_csv  # noqa: E402

THRESHOLD = 0.26  # FIX: Aligned fallback threshold with tuned LightGBM optimal_threshold (0.26)
PLAIN_ENGLISH = {  # FIX: Expand plain-English labels to cover all model features
    # Customer features
    "customer_return_rate": "Customer's past return rate",
    "customer_order_count": "Customer's total past orders",
    "customer_prior_orders": "Customer's prior orders",
    "customer_prior_returns": "Customer's prior returns",
    "customer_lifetime_days": "How long customer has been with Kestrel",
    "is_new_customer": "First-time customer",
    "city": "Customer city",
    "state": "Customer state",
    # Order features
    "order_value_inr": "Order value (₹)",
    "discount_pct": "Discount applied",
    "qty": "Number of items ordered",
    "is_gift": "Gift order",
    "is_cod": "Cash on delivery payment",
    "payment_mode": "Payment method",
    # Product features
    "product_category_risk": "Product category return rate",
    "product_price": "Product list price",
    "sku": "Product SKU",
    "family": "Product family",
    "model_name": "Product model",
    "warranty_type": "Warranty type",
    "shield_member": "Kestrel Shield member",
    # Delivery features
    "region_risk": "Delivery region return rate",
    "promised_delivery_days": "Promised delivery time",
    "delivery_note_length": "Delivery note complexity",
    # Time features
    "is_festive_season": "Festive season order (Oct–Dec)",
    # Channel features
    "sales_channel": "Sales channel",
    "channel": "Order channel",
    "source": "Order source",
    "category_x_channel": "Product category and channel combination",
    # Computed
    "order_value_tier": "Order value tier",
    "customer_order_tier": "Customer loyalty tier",
}
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))
MODEL: Any | None = None
CONFIG: dict[str, Any] | None = None
CUSTOMERS_DF: pd.DataFrame | None = None  # FIX: Cache customers DataFrame at startup
PRODUCTS_DF: pd.DataFrame | None = None  # FIX: Cache products DataFrame at startup
SHAP_EXPLAINER: Any | None = None  # FIX: Cache SHAP TreeExplainer at startup


@asynccontextmanager
async def lifespan(app: FastAPI):  # FIX: Use modern lifespan instead of deprecated on_event
    """Load model and reference artifacts on startup."""
    load_model()
    yield


app = FastAPI(title="Kestrel Returns Risk Predictor", version="1.0.0", lifespan=lifespan)  # FIX: Attach lifespan to FastAPI app
app.add_middleware(  # FIX: Add CORS so UI on any port can call the API
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OrderRequest(BaseModel):
    """A pre-dispatch order request, accepting both documented and source-pack names."""

    order_id: str = Field(default="API-ORDER", examples=["ORD-001"])  # FIX: Make order_id optional with default
    customer_id: str = "UNKNOWN"
    product_id: str | None = None
    sku: str | None = None
    order_value: float | None = None
    order_value_inr: float | None = None
    payment_method: str | None = None
    payment_mode: str | None = None
    channel: str | None = None
    sales_channel: str | None = None
    warranty_type: str | None = None
    pin_code: str | None = None
    delivery_pincode: str | None = None
    order_date: str | None = None
    order_placed_at: str | None = None
    discount_pct: float = 0
    qty: int = 1
    promised_delivery_days: int = 5
    is_gift: str = "N"
    customer_prior_orders: int = 0
    customer_prior_returns: int = 0
    delivery_note: str = ""
    source: str = "crm"

    @field_validator("order_value_inr", "order_value", mode="before")  # FIX: Validate order_value is non-negative and finite
    @classmethod
    def validate_order_value(cls, v: Any) -> Any:
        if v is None or v == "":
            return None
        num = float(v)
        if num < 0 or not np.isfinite(num):
            raise ValueError("order_value must be a non-negative finite number")
        return num


def load_model() -> None:
    """Load local artifacts if they are present; leave service usable when absent."""
    global MODEL, CONFIG, CUSTOMERS_DF, PRODUCTS_DF, SHAP_EXPLAINER  # FIX: Track cached reference data and SHAP explainer
    model_path = APP_DIR / "model.pkl"
    config_path = APP_DIR / "feature_config.pkl"
    if not model_path.exists() or not config_path.exists():
        MODEL, CONFIG, CUSTOMERS_DF, PRODUCTS_DF, SHAP_EXPLAINER = None, None, None, None, None  # FIX: Reset cached artifacts when missing
        return
    try:
        MODEL = joblib.load(model_path)
        CONFIG = joblib.load(config_path)
    except Exception:
        MODEL, CONFIG, CUSTOMERS_DF, PRODUCTS_DF, SHAP_EXPLAINER = None, None, None, None, None  # FIX: Reset cached artifacts on load failure
        return

    try:  # FIX: Cache reference CSVs at startup instead of reading per request
        CUSTOMERS_DF = load_csv("customers.csv")
        PRODUCTS_DF = load_csv("products.csv")
        print("Reference data loaded at startup")
    except Exception as exc:
        print(f"WARNING: Could not load reference CSVs: {exc}")
        print("Predictions will use defaults for unknown customers/products")
        CUSTOMERS_DF = pd.DataFrame(columns=["customer_id", "city", "state", "signup_date", "shield_member"])
        PRODUCTS_DF = pd.DataFrame(columns=["sku", "family", "model_name", "list_price_inr", "warranty_months", "launch_date"])

    try:  # FIX: Cache SHAP TreeExplainer at startup instead of creating per request
        import shap
        SHAP_EXPLAINER = shap.TreeExplainer(MODEL.named_steps["model"])
        print("SHAP explainer cached at startup")
    except Exception as exc:
        print(f"WARNING: SHAP unavailable: {exc}")
        SHAP_EXPLAINER = None


def missing_model_response() -> JSONResponse:
    """Return the required friendly response when training artifacts do not exist."""
    return JSONResponse(
        status_code=503,
        content={"error": "Model not loaded", "message": "Run: python train_model.py to train the model first", "return_score": None},
    )


def request_frame(order: OrderRequest) -> pd.DataFrame:
    """Translate one API request into the feature builder's input schema."""
    order_dict = order.model_dump()
    alias_map = {  # FIX: Map brief aliases to canonical column names before DataFrame conversion
        "product_id": "sku",
        "order_value": "order_value_inr",
        "payment_method": "payment_mode",
        "pin_code": "delivery_pincode",
        "order_date": "order_placed_at",
    }
    for alias, canonical in alias_map.items():  # FIX: Copy alias only when canonical field is None
        if order_dict.get(alias) is not None and order_dict.get(canonical) is None:
            order_dict[canonical] = order_dict[alias]
    if order_dict.get("channel") and not order_dict.get("sales_channel"):
        ch = str(order_dict["channel"]).strip().lower()
        order_dict["sales_channel"] = "partner_outlet" if ch in ("outlet", "partner_outlet") else (ch if ch in ("app", "marketplace", "web") else "web")
    if order_dict.get("payment_mode"):  # FIX: Normalize payment_mode to lowercase for OrdinalEncoder
        order_dict["payment_mode"] = str(order_dict["payment_mode"]).lower().strip()
    if order_dict.get("delivery_pincode"):  # FIX: Normalize delivery_pincode to str zfill(6)
        order_dict["delivery_pincode"] = str(order_dict["delivery_pincode"]).strip().zfill(6)
    cleaned = {k: v for k, v in order_dict.items() if v is not None}  # FIX: Drop None keys so normalize_input_columns applies defaults cleanly
    return pd.DataFrame([cleaned])


def explain_prediction(features: pd.DataFrame) -> list[str]:
    """Return up to five understandable SHAP-style feature-attribution reasons."""
    assert MODEL is not None and CONFIG is not None
    transformed = MODEL.named_steps["prep"].transform(features[CONFIG["feature_columns"]])
    values: np.ndarray
    try:
        if SHAP_EXPLAINER is None:  # FIX: Use startup-cached SHAP_EXPLAINER
            raise RuntimeError("SHAP explainer unavailable")
        values = np.asarray(SHAP_EXPLAINER.shap_values(transformed))  # FIX: Reuse cached SHAP explainer
        if values.ndim == 3:
            values = values[-1]
        values = values[0]
    except Exception:
        # A transparent fallback when optional SHAP imports fail at serving time.
        values = np.asarray([CONFIG["shap_importance"].get(name, 0.0) for name in CONFIG["feature_columns"]])
    ordering = np.argsort(np.abs(values))[::-1][:5]
    reasons: list[str] = []
    for index in ordering:
        feature = CONFIG["feature_columns"][int(index)]
        label = PLAIN_ENGLISH.get(feature) or CONFIG.get("plain_english", {}).get(feature) or feature.replace("_", " ").capitalize()  # FIX: Prefer expanded PLAIN_ENGLISH labels
        direction = "+" if values[index] >= 0 else "-"
        reasons.append(f"{label} ({direction}{abs(float(values[index])):.2f})")
    return reasons


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    """Serve the single-page scoring interface."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/index.html", response_class=HTMLResponse, include_in_schema=False)
def index_html(request: Request) -> HTMLResponse:  # FIX: Serve UI on /index.html as well as / to prevent 404
    """Alias /index.html to the single-page scoring interface."""
    return index(request)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:  # FIX: Handle browser /favicon.ico requests without 404
    """Return empty 204 for automatic browser favicon probes."""
    return Response(status_code=204)


@app.get("/.well-known/appspecific/com.chrome.devtools.json", include_in_schema=False)
def chrome_devtools_probe() -> Response:  # FIX: Prevent Chrome DevTools probe 404 in uvicorn logs
    """Return empty 204 for automatic Chrome DevTools probes."""
    return Response(status_code=204)


@app.get("/health")
def health() -> dict[str, Any]:
    """Expose service and model-readiness state."""
    active_threshold = float(
        CONFIG.get("optimal_threshold", CONFIG.get("threshold", THRESHOLD))
        if CONFIG
        else THRESHOLD
    )
    return {  # FIX: Expanded /health diagnostics with SHAP, reference CSVs, threshold, and version
        "status": "ok",
        "model_loaded": MODEL is not None and CONFIG is not None,
        "shap_cached": SHAP_EXPLAINER is not None,
        "customers_loaded": CUSTOMERS_DF is not None and len(CUSTOMERS_DF) > 0,
        "products_loaded": PRODUCTS_DF is not None and len(PRODUCTS_DF) > 0,
        "threshold": active_threshold,
        "model_version": CONFIG.get("model_version", "unknown") if CONFIG else "unknown",
    }


@app.post("/predict", response_model=None)
def predict(order: OrderRequest) -> dict[str, Any] | JSONResponse:
    """Score one order and return an operations-ready recommendation and reasons."""
    if MODEL is None or CONFIG is None:
        return missing_model_response()
    try:
        customers = CUSTOMERS_DF if CUSTOMERS_DF is not None else pd.DataFrame(columns=["customer_id", "city", "state", "signup_date", "shield_member"])  # FIX: Use startup-cached CUSTOMERS_DF
        products = PRODUCTS_DF if PRODUCTS_DF is not None else pd.DataFrame(columns=["sku", "family", "model_name", "list_price_inr", "warranty_months", "launch_date"])  # FIX: Use startup-cached PRODUCTS_DF
        features = build_base_features(request_frame(order), customers, products)
        features = apply_risk_maps(features, CONFIG["risk_maps"])
        score = float(MODEL.predict_proba(features[CONFIG["feature_columns"]])[:, 1][0])
        active_threshold = float(CONFIG.get("optimal_threshold", CONFIG.get("threshold", THRESHOLD)))  # FIX: Use CONFIG optimal_threshold instead of hardcoded 0.40
        high_threshold = round(min(0.90, active_threshold + 0.15), 2)  # FIX: Scale HIGH risk cutoff above active_threshold
        if score >= high_threshold:
            risk_level, recommendation = "HIGH", "HOLD DISPATCH"
        elif score >= active_threshold:
            risk_level, recommendation = "MEDIUM", "REVIEW BEFORE DISPATCH"
        else:
            risk_level, recommendation = "LOW", "CLEAR FOR DISPATCH"
        return {
            "order_id": order.order_id, "return_score": round(score, 4), "risk_level": risk_level,
            "recommendation": recommendation, "reasons": explain_prediction(features),
            "threshold_used": active_threshold, "model_version": CONFIG.get("model_version", "lgbm_v1"),  # FIX: Return active_threshold from CONFIG
        }
    except Exception:
        return JSONResponse(
            status_code=422,
            content={  # FIX: Sanitized error response to avoid leaking filesystem paths
                "error": "Prediction failed",
                "message": "Prediction failed due to invalid or missing input. Check all required fields and try again.",
                "return_score": None,
            },
        )
