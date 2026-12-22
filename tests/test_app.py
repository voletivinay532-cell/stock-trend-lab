"""Smoke test: the Streamlit app renders offline without raising."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app():
    """A fresh run per test: the app is stateful, so sharing one would leak sidebar choices."""

    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    return at


def test_app_runs_without_exceptions(app):
    assert not app.exception, [str(e.value) for e in app.exception]


def test_app_shows_metric_cards(app):
    labels = [metric.label for metric in app.metric]
    assert "Last close" in labels
    assert "RSI (14)" in labels
    assert "Trend (50 vs 200)" in labels


def test_app_has_all_five_tabs(app):
    assert len(app.tabs) == 5


def test_app_renders_charts_and_tables(app):
    assert len(app.dataframe) >= 3


def test_switching_strategy_keeps_the_app_alive(app):
    app.sidebar.selectbox[3].set_value("MACD with a trend filter").run()
    assert not app.exception, [str(e.value) for e in app.exception]
    assert any(m.label == "Sharpe" for m in app.metric)


def test_offline_source_choice_is_respected(app):
    app.sidebar.radio[0].set_value("Bundled sample (offline)").run()
    assert not app.exception, [str(e.value) for e in app.exception]
    assert any("bundled sample" in info.value.lower() for info in app.info)
