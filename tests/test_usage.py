"""Unit tests for UsageStats (run from repo root: pytest)."""

import pandas as pd
import pytest

from src.data.usage import UsageEntry, UsageStats


@pytest.fixture
def stats(tmp_path):
    path = tmp_path / "usage.csv"
    pd.DataFrame(
        [
            ("Alpha", 30.0, "OU", 9, "2025-09"),
            ("Beta", 10.0, "OU", 9, "2025-09"),
            ("Gamma", 20.0, "OU", 9, "2025-09"),
            ("Delta", 50.0, "UU", 9, "2025-09"),
        ],
        columns=["name", "usage_pct", "tier", "generation", "month"],
    ).to_csv(path, index=False)
    return UsageStats(path)


def test_get_usage_known_and_unknown(stats):
    assert stats.get_usage("Gamma") == 20.0
    assert stats.get_usage("Missingno") == 0.0


def test_get_top_k_sorted_and_tier_filtered(stats):
    top = stats.get_top_k(k=2, tier="OU")
    assert [e.name for e in top] == ["Alpha", "Gamma"]
    assert all(isinstance(e, UsageEntry) and e.tier == "OU" for e in top)
    assert top[0].usage_pct == 30.0 and top[0].generation == 9


def test_get_top_k_larger_than_tier_returns_all(stats):
    assert len(stats.get_top_k(k=99, tier="OU")) == 3


def test_get_top_k_unknown_tier_is_empty(stats):
    assert stats.get_top_k(tier="Ubers") == []


def test_get_all_names_sorted_by_usage(stats):
    assert stats.get_all_names("OU") == ["Alpha", "Gamma", "Beta"]
    assert stats.get_all_names("UU") == ["Delta"]


def test_default_path_loads_shipped_data():
    stats = UsageStats()
    names = stats.get_all_names("OU")
    assert names
    usages = [stats.get_usage(n) for n in names]
    assert usages == sorted(usages, reverse=True)
