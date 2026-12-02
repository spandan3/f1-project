# backend/api.py
"""
FastAPI backend for F1 race predictions.
"""

import logging
import os
from datetime import date
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .ml.build_inference_rows import build_inference_from_cache
from .ml.fetch_data import fetch_single_race, get_available_races
from .ml.predict import DEFAULT_FE, META, MODEL, predict
from .ml.update import update_after_race

app = FastAPI(
    title="F1 Predictions API",
    description="Machine learning predictions for Formula 1 race outcomes",
    version="2.0.0",
)

logger = logging.getLogger("f1.api")

# Comma-separated list of allowed origins, e.g. "https://predict-f1.vercel.app".
# Defaults to "*" so local development works out of the box.
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    max_age=600,
)


def _optional_int(value) -> int | None:
    return int(value) if pd.notna(value) else None


@lru_cache(maxsize=1)
def _last_data_year() -> int:
    """Last season in the feature table (races after it need inference features)."""
    return int(pd.read_parquet(DEFAULT_FE, columns=["event_year"])["event_year"].max())


def format_predictions(df: pd.DataFrame) -> list[dict]:
    """Convert the prediction DataFrame into the JSON shape the frontend expects."""
    has_finish = "finish_pos" in df.columns
    rows = []
    for _, row in df.iterrows():
        finish = _optional_int(row["finish_pos"]) if has_finish else None
        rows.append(
            {
                "pred_pos": int(row["pred_rank"]),
                "driver": row["Driver"],
                "constructor": row["TeamName"],
                "grid_pos": _optional_int(row.get("grid_pos")) or 0,
                "pred_score": float(row["score"]),
                "actual_pos": finish,
                "finish_pos": finish,
            }
        )
    return rows


def format_metrics(metrics) -> dict | None:
    """Rename metric keys for the frontend (None when the race has no results yet)."""
    if not metrics:
        return None
    m = metrics[0] if isinstance(metrics, list) else metrics
    return {
        "ndcg_3": float(m.get("ndcg@3", 0)),
        "ndcg_10": float(m.get("ndcg@10", 0)),
        "top3_hit": float(m.get("top3_hit", 0)),
        "spearman_rho": float(m.get("spearman_rho", 0)),
    }


@app.get("/")
def root():
    """Health check endpoint."""
    return {"status": "ok", "service": "F1 Predictions API", "version": "2.0.0"}


@app.get("/predict")
def api_predict(
    year: int | None = Query(None, description="Filter by year (e.g., 2025)"),
    round: int | None = Query(None, description="Race round number (e.g., 1)"),
    race_id: str | None = Query(None, description="Exact race_id (e.g., 2025_Bahrain Grand Prix)"),
    fe_path: str | None = Query(None, description="Custom features parquet path"),
):
    """
    Generate race predictions.

    Returns predicted finishing order with metrics if actual results are available.
    Can filter by year+round or by race_id.
    """
    try:
        # If round is provided, look up the race name
        race_name = None
        if round is not None and year is not None:
            races = get_available_races(year)
            race_match = next((r for r in races if r.get("round") == round), None)
            if not race_match:
                raise HTTPException(status_code=404, detail=f"Race round {round} not found for year {year}")
            race_name = race_match["race_name"]
            race_id = f"{year}_{race_name}"
        elif race_id:
            # Extract race name from race_id
            parts = race_id.split("_", 1)
            if len(parts) == 2:
                year = int(parts[0])
                race_name = parts[1]

        # Check if race exists in features.parquet (completed race)
        # If not, and it's after the training data, try to build inference features from qualifying
        use_inference = False
        if year and race_name and DEFAULT_FE.exists() and year > _last_data_year():
            try:
                df_check = pd.read_parquet(DEFAULT_FE)
                race_id_check = f"{year}_{race_name}"
                if race_id_check not in df_check["race_id"].values:
                    # Race not in completed data, try to build inference features
                    try:
                        logger.info("Building inference features for %s %s", year, race_name)
                        inference_path = build_inference_from_cache(
                            event_year=year, event_name=race_name, n_hist_races=6, use_practice=False
                        )
                        fe_path = str(inference_path)
                        use_inference = True
                    except Exception as e:
                        # If inference build fails, try with regular features anyway
                        logger.warning("Could not build inference features: %s", e)
            except Exception:
                pass

        race_ids = [race_id] if race_id else None
        df, metrics = predict(
            race_ids=race_ids, year=year, fe_path=fe_path if use_inference else None, save_csv=False
        )

        # Extract race info from first row if available
        race_info = {}
        if len(df) > 0:
            race_info = {
                "year": int(df.iloc[0]["event_year"]),
                "round": round if round else None,
                "race_name": df.iloc[0]["event_name"],
            }
            # Try to get round from race list if not provided
            if not race_info["round"]:
                races = get_available_races(race_info["year"])
                race_match = next((r for r in races if r.get("race_name") == race_info["race_name"]), None)
                if race_match:
                    race_info["round"] = race_match.get("round")

        return {
            **race_info,
            "predictions": format_predictions(df),
            "metrics": format_metrics(metrics),
        }
    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError as e:
        # Handle missing columns gracefully (e.g., finish_pos for pre-race predictions)
        raise HTTPException(
            status_code=500, detail=f"Missing required column: {str(e)}. This may indicate incomplete data."
        )
    except Exception as e:
        logger.exception("Error in /predict")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/races/{year}")
def list_races(year: int):
    """List available races for a given year."""
    races = get_available_races(year)
    return races  # Return array directly for frontend compatibility


@app.post("/update")
def api_update(
    year: int = Query(..., description="Race year (e.g., 2026)"),
    race: str = Query(..., description="GP name (e.g., 'Bahrain Grand Prix')"),
    retrain: bool = Query(True, description="Whether to retrain the model"),
):
    """
    Update after a race completes.

    Fetches new race data, rebuilds features, and optionally retrains the model.
    """
    try:
        result = update_after_race(year, race, retrain=retrain)
        _last_data_year.cache_clear()
        if not result["ok"]:
            raise HTTPException(
                status_code=500, detail=f"Update failed at step '{result.get('step')}': {result.get('error')}"
            )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def upcoming_season_info(today: date | None = None) -> dict:
    """
    Work out which season the "Upcoming" page should show: the current year
    while it still has races left, otherwise the next one (whose calendar may
    not be published yet, in which case ``upcoming_races`` is empty).
    """
    today = today or date.today()
    for year in (today.year, today.year + 1):
        races = get_available_races(year)
        upcoming = [r for r in races if r.get("date") and r["date"][:10] >= today.isoformat()]
        if upcoming:
            return {"upcoming_season": year, "upcoming_races": len(upcoming)}
    return {"upcoming_season": today.year + 1, "upcoming_races": 0}


@app.get("/status")
def status():
    """Get current system status."""
    model_exists = MODEL.exists()
    meta_exists = META.exists()
    features_exist = DEFAULT_FE.exists()

    info = {
        "status": "ready" if (model_exists and meta_exists and features_exist) else "setup_required",
        "model_exists": model_exists and meta_exists,
        "features_exist": features_exist,
        "available_years": [],
    }

    info.update(upcoming_season_info())

    if features_exist:
        try:
            df = pd.read_parquet(DEFAULT_FE)
            available_years = sorted(df["event_year"].unique().tolist())
            info["available_years"] = [int(y) for y in available_years]
            info["data_years"] = f"{df['event_year'].min()}-{df['event_year'].max()}"
            info["first_year"] = int(df["event_year"].min())
            info["last_year"] = int(df["event_year"].max())
            info["total_races"] = int(df["race_id"].nunique())
            info["total_rows"] = int(len(df))
        except Exception:
            pass

    return info


@app.post("/prepare-race")
def prepare_race(
    year: int = Query(..., description="Race year (e.g., 2026)"),
    race: str = Query(..., description="GP name (e.g., 'Australian Grand Prix')"),
    build_features: bool = Query(True, description="Whether to build inference features after fetching"),
):
    """
    Prepare a race for prediction by fetching qualifying data and building features.

    This endpoint:
    1. Fetches qualifying (Q) and race (R) session data from FastF1
    2. Optionally builds inference features for pre-race prediction

    Use this before calling /predict for upcoming races.
    """
    try:
        # Step 1: Fetch data (only qualifying needed for pre-race predictions)
        logger.info("Fetching qualifying data for %s %s", year, race)
        # For pre-race predictions, we only need qualifying (Q), not race (R)
        # This only fetches the specific race's qualifying data, not other races
        fetch_result = fetch_single_race(year, race, require_race=False)

        if not fetch_result.get("ok"):
            error_msg = fetch_result.get("error", "Unknown error")
            # Provide more helpful error message
            if "not been loaded" in error_msg or "Session.load" in error_msg:
                error_msg = (
                    f"Qualifying data for {race} not available yet. "
                    f"This usually means: (1) Qualifying hasn't completed yet, "
                    f"(2) FastF1 hasn't received the data from F1 servers (wait 5-10 min), or "
                    f"(3) There's a network issue. "
                    f"Try again in a few minutes after qualifying completes."
                )
            raise HTTPException(status_code=500, detail=f"Failed to fetch qualifying data: {error_msg}")

        result = {
            "ok": True,
            "year": year,
            "race": race,
            "data_fetched": True,
            "laps_added": fetch_result.get("laps_added", 0),
            "results_added": fetch_result.get("results_added", 0),
            "weather_added": fetch_result.get("weather_added", 0),
        }

        # Step 2: Build inference features if requested
        if build_features:
            try:
                logger.info("Building inference features for %s %s", year, race)
                inference_path = build_inference_from_cache(
                    event_year=year, event_name=race, n_hist_races=6, use_practice=False
                )
                result["features_built"] = True
                result["features_path"] = str(inference_path)
            except Exception as e:
                result["features_built"] = False
                result["features_error"] = str(e)
                # Don't fail completely - data is fetched, features can be built later

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
def chat(
    question: str = Query(..., description="Natural language question about F1 data"),
    use_llm: bool = Query(True, description="Whether to use LLM fallback if rule-based fails"),
):
    """
    Chatbot endpoint: Answer questions about F1 data.

    Uses rule-based handlers for common queries, falls back to LLM (Ollama) for arbitrary questions.
    All queries are executed as read-only SQL against the local database.
    """
    try:
        from .chatbot import ask_question

        response = ask_question(question, use_llm=use_llm)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
