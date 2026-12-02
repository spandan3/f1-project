import numpy as np
import pandas as pd
import pytest

from backend.ml.predict import evaluate_group, ndcg_at_k, spearman_rho_from_ranks


def test_ndcg_is_one_for_a_perfect_ranking():
    rel = np.array([3.0, 2.0, 1.0])
    scores = np.array([0.9, 0.5, 0.1])
    assert ndcg_at_k(scores, rel, k=3) == pytest.approx(1.0)


def test_ndcg_drops_when_the_ranking_is_reversed():
    rel = np.array([3.0, 2.0, 1.0])
    assert ndcg_at_k(np.array([0.1, 0.5, 0.9]), rel, k=3) < 1.0


def test_ndcg_of_empty_input_is_zero():
    assert ndcg_at_k(np.array([]), np.array([]), k=3) == 0.0


def test_spearman_is_plus_and_minus_one_at_the_extremes():
    ranks = np.array([1, 2, 3, 4])
    assert spearman_rho_from_ranks(ranks, ranks) == pytest.approx(1.0)
    assert spearman_rho_from_ranks(ranks, ranks[::-1]) == pytest.approx(-1.0)


def test_evaluate_group_counts_podium_hits():
    g = pd.DataFrame(
        {
            "race_id": ["2024_Test GP"] * 4,
            "event_year": [2024] * 4,
            "event_name": ["Test GP"] * 4,
            "Driver": ["AAA", "BBB", "CCC", "DDD"],
            "score": [4.0, 3.0, 2.0, 1.0],
            "pred_rank": [1, 2, 3, 4],
            "finish_pos": [1, 2, 4, 3],
        }
    )
    m = evaluate_group(g)
    assert m["top3_hit"] == pytest.approx(2 / 3)
    assert 0 < m["ndcg@3"] < 1
