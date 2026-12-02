"""API tests. They use the bundled model, features and schedule files, with no network."""

import pytest
from fastapi.testclient import TestClient

from backend import api
from backend.ml import fetch_data


@pytest.fixture(autouse=True)
def offline_schedule(monkeypatch):
    def no_network(year):
        raise ConnectionError("offline")

    monkeypatch.setattr(fetch_data, "_schedule_from_fastf1", no_network)


@pytest.fixture
def client():
    return TestClient(api.app)


def test_status_reports_bundled_data(client):
    body = client.get("/status").json()
    assert body["status"] == "ready"
    assert 2024 in body["available_years"]


def test_races_fall_back_to_bundled_schedule(client):
    races = client.get("/races/2024").json()
    assert races[0] == {"round": 1, "race_name": "Bahrain Grand Prix", "date": races[0]["date"]}
    assert len(races) == 24


def test_predict_returns_a_full_grid_with_metrics(client):
    body = client.get("/predict", params={"year": 2024, "round": 1}).json()
    assert body["race_name"] == "Bahrain Grand Prix"
    preds = body["predictions"]
    assert len(preds) == 20
    assert [p["pred_pos"] for p in preds] == list(range(1, 21))
    assert all(p["actual_pos"] is not None for p in preds)
    assert 0 <= body["metrics"]["ndcg_3"] <= 1


def test_predict_unknown_round_is_404(client):
    assert client.get("/predict", params={"year": 2024, "round": 99}).status_code == 404


def test_upcoming_season_rolls_over_after_the_last_race():
    from datetime import date

    assert api.upcoming_season_info(date(2026, 6, 1))["upcoming_season"] == 2026
    # After the 2026 finale the next season is shown, even before its calendar exists.
    after_finale = api.upcoming_season_info(date(2026, 12, 20))
    assert after_finale["upcoming_season"] == 2027
