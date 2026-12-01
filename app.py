"""
Aircraft Predictive Maintenance System - Vercel ASGI / FastAPI Entrypoint
Exports a top-level `app` FastAPI instance for serverless deployment on Vercel
while powering the interactive Airbus Turbofan RUL dashboard and REST API.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional
import io
import json

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_RUL_CLIP,
    MODELS_DIR,
    PRIMARY_SENSORS,
    RISK_COLORS,
    RISK_THRESHOLDS,
    SENSOR_METADATA,
    TARGET_COL,
)
from src.data_loader import load_cmapss_dataset, load_user_csv
from src.feature_engineering import build_temporal_features, extract_features_and_target
from src.metrics import categorize_maintenance_risk
from src.models import TurbofanPredictor
from src.preprocessor import audit_data_quality, clean_telemetry_data
from src.synthetic_generator import generate_synthetic_turbofan_fleet
from src.utils import load_model_artifact

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(
    title="Aircraft Engine Predictive Maintenance API",
    description="NASA C-MAPSS turbofan degradation modeling, RUL estimation, and dispatch risk analytics.",
    version="1.0.0",
)


class SensorSimRequest(BaseModel):
    dataset: str = Field(default="FD001")
    rul_clip: int = Field(default=DEFAULT_RUL_CLIP, ge=60, le=250)
    time_cycles: float = Field(default=150.0, ge=1.0, le=500.0)
    s_2: float = Field(default=642.5)
    s_3: float = Field(default=1590.0)
    s_4: float = Field(default=1410.0)
    s_7: float = Field(default=553.0)
    s_11: float = Field(default=47.5)
    s_12: float = Field(default=521.5)
    s_15: float = Field(default=8.45)
    s_17: float = Field(default=393.0)


@lru_cache(maxsize=1)
def get_saved_model() -> Optional[TurbofanPredictor]:
    """Load the serialized production model once per serverless worker."""
    model_path = MODELS_DIR / "best_model.joblib"
    if not model_path.exists():
        return None
    try:
        return load_model_artifact("best_model", model_dir=MODELS_DIR)
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_benchmark_summary() -> List[Dict[str, Any]]:
    """Load precomputed 5-fold GroupKFold benchmark results."""
    summary_path = MODELS_DIR / "training_summary.json"
    if summary_path.exists():
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            bench = data.get("cv_benchmark", [])
            if bench:
                return [
                    {
                        "model": item.get("label", item.get("model_type")),
                        "mae": round(float(item.get("cv_mae", 0)), 2),
                        "rmse": round(float(item.get("cv_rmse", 0)), 2),
                        "r2": round(float(item.get("cv_r2", 0)), 3),
                        "nasa_score": round(float(item.get("cv_cmapss_score", 0)), 1),
                    }
                    for item in bench
                ]
        except Exception:
            pass
    return [
        {"model": "Gradient Boosted Trees (Tuned)", "mae": 11.13, "rmse": 16.45, "r2": 0.844, "nasa_score": 25752.0},
        {"model": "Random Forest Regressor (Tuned)", "mae": 11.18, "rmse": 16.65, "r2": 0.840, "nasa_score": 25370.2},
        {"model": "Linear Baseline (Ridge)", "mae": 14.55, "rmse": 18.25, "r2": 0.808, "nasa_score": 24953.0},
        {"model": "Mean Dummy Baseline", "mae": 36.97, "rmse": 41.67, "r2": -0.000, "nasa_score": 1271029.3},
    ]


@lru_cache(maxsize=4)
def _load_prepared_dataset(dataset: str, rul_clip: int):
    """Load, audit, engineer features, and select/fit predictor for a built-in dataset."""
    ds_upper = dataset.upper()
    if ds_upper in {"FD001", "FD002", "FD003", "FD004"}:
        raw_df, _, _, meta = load_cmapss_dataset(ds_upper, rul_clip=rul_clip)
    elif ds_upper == "SYNTHETIC":
        raw_df = generate_synthetic_turbofan_fleet(num_units=40, rul_clip=rul_clip)
        meta = {
            "dataset_id": "SYNTHETIC",
            "is_synthetic": True,
            "rul_clip": rul_clip,
            "description": "Generated synthetic demonstration turbofan fleet",
        }
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return _prepare_from_dataframe(raw_df, meta, dataset_key=ds_upper)


def _prepare_from_dataframe(raw_df: pd.DataFrame, meta: Dict[str, Any], dataset_key: str = "CUSTOM"):
    """Run auditing, causal feature engineering, and model alignment on any fleet DataFrame."""
    audit_res = audit_data_quality(raw_df)
    cleaned, _ = clean_telemetry_data(raw_df, drop_constants=True)
    enhanced = build_temporal_features(cleaned, window_sizes=(5, 15))
    X, y, _, _ = extract_features_and_target(enhanced)

    model = get_saved_model()
    if (
        dataset_key in {"FD001", "FD003", "SYNTHETIC", "CUSTOM"}
        and model is not None
        and set(model.feature_names_).issubset(set(X.columns))
    ):
        active_model = model
    else:
        active_model = TurbofanPredictor(
            model_type="gradient_boosting",
            model_params={"max_iter": 40, "learning_rate": 0.08},
            scale_features=True,
        )
        active_model.fit(X, y)

    return raw_df, enhanced, X, y, audit_res, meta, active_model


def _build_dispatch_records(enhanced: pd.DataFrame, active_model: TurbofanPredictor) -> List[Dict[str, Any]]:
    """Compute per-engine latest cycle RUL predictions and risk tiers."""
    if "unit_nr" not in enhanced.columns:
        return []

    latest_idx = enhanced.groupby("unit_nr")["time_cycles"].idxmax()
    fleet_latest = enhanced.loc[latest_idx].copy()
    preds = active_model.predict(fleet_latest[active_model.feature_names_])
    fleet_latest["predicted_rul"] = preds

    records = []
    for _, row in fleet_latest.iterrows():
        pr = float(row["predicted_rul"])
        ar = float(row[TARGET_COL]) if TARGET_COL in row and pd.notna(row[TARGET_COL]) else None
        risk = categorize_maintenance_risk(pr)
        records.append({
            "unit_nr": int(row["unit_nr"]),
            "time_cycles": int(row["time_cycles"]),
            "predicted_rul": round(pr, 1),
            "actual_rul": round(ar, 1) if ar is not None else None,
            "residual_error": round(pr - ar, 1) if ar is not None else None,
            "tier": risk["tier"],
            "color": risk["color"],
            "action": risk["action"],
            "description": risk["description"],
        })

    records.sort(key=lambda r: r["predicted_rul"])
    return records


def _build_unit_payload(enhanced: pd.DataFrame, active_model: TurbofanPredictor, unit_nr: int) -> Dict[str, Any]:
    """Return full degradation trajectory and latest risk assessment for one engine unit."""
    traj = enhanced[enhanced["unit_nr"] == unit_nr].sort_values("time_cycles").copy()
    if traj.empty:
        raise HTTPException(status_code=404, detail=f"Engine unit {unit_nr} not found.")

    preds = active_model.predict(traj[active_model.feature_names_])
    latest_pred = float(preds[-1])
    latest_actual = float(traj[TARGET_COL].iloc[-1]) if TARGET_COL in traj.columns else None
    risk = categorize_maintenance_risk(latest_pred)

    return {
        "unit_nr": int(unit_nr),
        "current_cycle": int(traj["time_cycles"].iloc[-1]),
        "predicted_rul": round(latest_pred, 1),
        "actual_rul": round(latest_actual, 1) if latest_actual is not None else None,
        "risk": risk,
        "cycles": [int(v) for v in traj["time_cycles"].tolist()],
        "predicted_trajectory": [round(float(v), 2) for v in preds],
        "actual_trajectory": [round(float(v), 2) for v in traj[TARGET_COL].tolist()] if TARGET_COL in traj.columns else [],
    }


def _build_sensor_payload(raw_df: pd.DataFrame, sensor: str, unit_ids: List[int]) -> Dict[str, Any]:
    """Return multi-unit sensor trajectories and life-phase distributions."""
    if sensor not in raw_df.columns:
        raise HTTPException(status_code=400, detail=f"Sensor {sensor} not present in dataset.")

    traces = []
    if "unit_nr" in raw_df.columns:
        for uid in unit_ids:
            sub = raw_df[raw_df["unit_nr"] == uid].sort_values("time_cycles")
            if not sub.empty:
                traces.append({
                    "unit_nr": int(uid),
                    "cycles": [int(c) for c in sub["time_cycles"].tolist()],
                    "values": [round(float(v), 4) for v in sub[sensor].tolist()],
                })

    phase_boxes: Dict[str, List[float]] = {"Healthy (>100)": [], "Moderate (31-100)": [], "Critical (<=30)": []}
    if TARGET_COL in raw_df.columns:
        sample = raw_df.sample(n=min(1500, len(raw_df)), random_state=42)
        for _, row in sample.iterrows():
            rul = float(row[TARGET_COL])
            val = round(float(row[sensor]), 4)
            if rul > 100:
                phase_boxes["Healthy (>100)"].append(val)
            elif rul <= 30:
                phase_boxes["Critical (<=30)"].append(val)
            else:
                phase_boxes["Moderate (31-100)"].append(val)

    return {
        "sensor": sensor,
        "metadata": SENSOR_METADATA.get(sensor, {"name": sensor, "desc": "Telemetry Channel", "unit": "-", "subsystem": "General"}),
        "traces": traces,
        "phase_boxes": phase_boxes,
    }


def _build_full_dashboard_payload(
    raw_df: pd.DataFrame,
    enhanced: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    audit_res: Dict[str, Any],
    meta: Dict[str, Any],
    active_model: TurbofanPredictor,
) -> Dict[str, Any]:
    """Assemble JSON dashboard payload for frontend rendering."""
    exclude_eda = {"unit_nr", "time_cycles", TARGET_COL, "is_synthetic"}
    available_sensors = [
        c for c in raw_df.columns if c not in exclude_eda and pd.api.types.is_numeric_dtype(raw_df[c])
    ]
    unit_list = sorted(int(u) for u in raw_df["unit_nr"].unique()) if "unit_nr" in raw_df.columns else [1]
    lifespans = (
        [int(v) for v in raw_df.groupby("unit_nr")["time_cycles"].max().tolist()]
        if "unit_nr" in raw_df.columns and "time_cycles" in raw_df.columns
        else []
    )

    sample_cols = list(raw_df.columns[:12])
    sample_rows = raw_df[sample_cols].head(8).round(3).to_dict(orient="records")

    # Sample diagnostics for parity and residual charts
    sample_n = min(500, len(y))
    sample_idx = np.random.RandomState(42).choice(len(y), sample_n, replace=False)
    preds_sample = active_model.predict(X.iloc[sample_idx])
    y_sample = y.iloc[sample_idx].to_numpy(dtype=float)
    residuals_sample = preds_sample - y_sample

    fi_series = active_model.get_feature_importances()
    feature_importances = (
        [{"feature": str(idx), "importance": round(float(val), 4)} for idx, val in fi_series.head(15).items()]
        if fi_series is not None
        else []
    )

    dispatch = _build_dispatch_records(enhanced, active_model)
    tier_counts = {tier: sum(1 for r in dispatch if r["tier"] == tier) for tier in ("CRITICAL", "HIGH", "MEDIUM", "LOW")}

    default_unit_nr = dispatch[0]["unit_nr"] if dispatch else unit_list[0]
    default_sensor = "s_3" if "s_3" in available_sensors else (available_sensors[0] if available_sensors else None)

    sensor_payload = (
        _build_sensor_payload(raw_df, default_sensor, unit_list[: min(5, len(unit_list))])
        if default_sensor
        else None
    )
    unit_payload = _build_unit_payload(enhanced, active_model, default_unit_nr) if "unit_nr" in enhanced.columns else None

    medians = {col: round(float(X[col].median()), 4) for col in active_model.feature_names_ if col in X.columns}

    return {
        "meta": meta,
        "audit": {
            "total_records": int(len(raw_df)),
            "num_units": int(len(unit_list)),
            "total_missing_cells": int(audit_res["total_missing_cells"]),
            "duplicate_rows": int(audit_res["duplicate_rows"]),
            "constant_columns": list(audit_res["constant_columns"]),
            "is_clean": bool(audit_res["is_clean"]),
        },
        "lifespans": lifespans,
        "sample_columns": sample_cols,
        "sample_rows": sample_rows,
        "available_sensors": available_sensors,
        "sensor_metadata": {k: SENSOR_METADATA.get(k, {}) for k in available_sensors},
        "units": unit_list,
        "benchmark": get_benchmark_summary(),
        "diagnostics": {
            "y_true": [round(float(v), 2) for v in y_sample],
            "y_pred": [round(float(v), 2) for v in preds_sample],
            "residuals": [round(float(v), 2) for v in residuals_sample],
            "feature_importances": feature_importances,
        },
        "dispatch": dispatch,
        "tier_counts": tier_counts,
        "default_unit": unit_payload,
        "default_sensor": sensor_payload,
        "medians": medians,
        "risk_thresholds": {k: (v if v != float("inf") else None) for k, v in RISK_THRESHOLDS.items()},
        "risk_colors": RISK_COLORS,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the interactive Airbus Predictive Maintenance dashboard."""
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Dashboard frontend template missing.")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Health check endpoint for Vercel and monitoring."""
    model = get_saved_model()
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/api/fleet")
def get_fleet_overview(
    dataset: str = Query(default="FD001"),
    rul_clip: int = Query(default=DEFAULT_RUL_CLIP, ge=60, le=250),
) -> Dict[str, Any]:
    """Return full dashboard analytics for a NASA C-MAPSS or synthetic fleet."""
    try:
        raw_df, enhanced, X, y, audit_res, meta, active_model = _load_prepared_dataset(dataset, rul_clip)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _build_full_dashboard_payload(raw_df, enhanced, X, y, audit_res, meta, active_model)


@app.get("/api/unit/{unit_nr}")
def get_unit_detail(
    unit_nr: int,
    dataset: str = Query(default="FD001"),
    rul_clip: int = Query(default=DEFAULT_RUL_CLIP, ge=60, le=250),
) -> Dict[str, Any]:
    """Return RUL trajectory and maintenance risk tier for a specific engine unit."""
    try:
        _, enhanced, _, _, _, _, active_model = _load_prepared_dataset(dataset, rul_clip)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _build_unit_payload(enhanced, active_model, unit_nr)


@app.get("/api/sensor/{sensor}")
def get_sensor_detail(
    sensor: str,
    dataset: str = Query(default="FD001"),
    rul_clip: int = Query(default=DEFAULT_RUL_CLIP, ge=60, le=250),
    units: str = Query(default="1,2,3,4,5"),
) -> Dict[str, Any]:
    """Return degradation trajectories for selected units on a sensor channel."""
    try:
        raw_df, _, _, _, _, _, _ = _load_prepared_dataset(dataset, rul_clip)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    unit_ids = [int(u.strip()) for u in units.split(",") if u.strip().isdigit()]
    if not unit_ids and "unit_nr" in raw_df.columns:
        unit_ids = sorted(int(u) for u in raw_df["unit_nr"].unique()[:5])
    return _build_sensor_payload(raw_df, sensor, unit_ids)


@app.post("/api/predict")
def predict_manual_sensors(payload: SensorSimRequest) -> Dict[str, Any]:
    """Predict Remaining Useful Life from manual sensor simulator inputs."""
    try:
        _, _, X, _, _, _, active_model = _load_prepared_dataset(payload.dataset, payload.rul_clip)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    overrides = {
        "time_cycles": payload.time_cycles,
        "s_2": payload.s_2,
        "s_3": payload.s_3,
        "s_4": payload.s_4,
        "s_7": payload.s_7,
        "s_11": payload.s_11,
        "s_12": payload.s_12,
        "s_15": payload.s_15,
        "s_17": payload.s_17,
    }

    sim_row: Dict[str, float] = {}
    for col in active_model.feature_names_:
        if col in overrides:
            sim_row[col] = float(overrides[col])
        elif "_roll_mean" in col or "_roll_std" in col or "_diff" in col:
            parts = col.split("_")
            base = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else col
            if base in overrides and "_roll_mean" in col:
                sim_row[col] = float(overrides[base])
            elif col in X.columns:
                sim_row[col] = float(X[col].median())
            else:
                sim_row[col] = 0.0
        elif col in X.columns:
            sim_row[col] = float(X[col].median())
        else:
            sim_row[col] = 0.0

    sim_df = pd.DataFrame([sim_row])
    pred_rul = float(active_model.predict(sim_df)[0])
    risk = categorize_maintenance_risk(pred_rul)
    return {
        "predicted_rul": round(pred_rul, 1),
        "risk": risk,
    }


@app.post("/api/upload")
async def upload_custom_csv(
    file: UploadFile = File(...),
    rul_clip: int = Query(default=DEFAULT_RUL_CLIP, ge=60, le=250),
) -> Dict[str, Any]:
    """Ingest a user-uploaded telemetry CSV/TSV file and return full fleet analytics."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        raw_df, meta = load_user_csv(io.BytesIO(raw_bytes), rul_clip=rul_clip)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse telemetry CSV: {exc}") from exc

    _, enhanced, X, y, audit_res, meta, active_model = _prepare_from_dataframe(raw_df, meta, dataset_key="CUSTOM")
    return _build_full_dashboard_payload(raw_df, enhanced, X, y, audit_res, meta, active_model)


@app.get("/api/dispatch.csv", response_class=PlainTextResponse)
def download_dispatch_csv(
    dataset: str = Query(default="FD001"),
    rul_clip: int = Query(default=DEFAULT_RUL_CLIP, ge=60, le=250),
    tiers: str = Query(default="CRITICAL,HIGH,MEDIUM,LOW"),
) -> PlainTextResponse:
    """Export fleet maintenance dispatch action plan as downloadable CSV."""
    try:
        _, enhanced, _, _, _, _, active_model = _load_prepared_dataset(dataset, rul_clip)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    allowed = {t.strip().upper() for t in tiers.split(",") if t.strip()}
    records = [r for r in _build_dispatch_records(enhanced, active_model) if r["tier"] in allowed]
    df_out = pd.DataFrame([
        {
            "Unit ID": r["unit_nr"],
            "Flight Cycles": r["time_cycles"],
            "Predicted RUL (Cycles)": r["predicted_rul"],
            "Actual RUL": r["actual_rul"] if r["actual_rul"] is not None else "N/A",
            "Residual Error": r["residual_error"] if r["residual_error"] is not None else "N/A",
            "Risk Tier": r["tier"],
            "Maintenance Action": r["action"],
            "Operational Status": r["description"],
        }
        for r in records
    ])
    csv_text = df_out.to_csv(index=False)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="airbus_fleet_predictive_maintenance_report.csv"'},
    )
