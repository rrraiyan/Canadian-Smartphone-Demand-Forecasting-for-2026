"""Smoke tests: the saved models load, every brand runs live inference
(no fallback to the simulation), and the Streamlit app renders without errors.

Run from the repo root:  pytest -q
"""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(REPO, "outputs")
APP = os.path.join(REPO, "streamlit_app.py")


@pytest.fixture(scope="module")
def engine_state():
    """Build the ForecastEngine the same way streamlit_app.py does."""
    sys.path.insert(0, OUTPUTS)
    from utils import load_app_state, FeatureEngineer, ForecastEngine

    core, models, config = load_app_state(
        os.path.join(OUTPUTS, "app_core_data.pkl"),
        os.path.join(OUTPUTS, "app_models.pkl"),
        os.path.join(OUTPUTS, "app_feature_config.pkl"),
    )
    engineer = FeatureEngineer(core["df_historical"], config["brands"])
    engine = ForecastEngine(
        models["production_models"],
        models["production_params"],
        core["model_selection"],
        core["df_historical"],
        engineer,
        core_data=core,
        production_scalers=models.get("production_scalers", {}),
    )
    return engine, config, core


def test_baseline_forecast_has_no_fallback(engine_state):
    engine, config, core = engine_state
    forecasts = engine.forecast_all_brands(core["df_future_baseline"])
    assert set(forecasts) == set(config["brands"])
    for brand, f in forecasts.items():
        assert not f.get("fallback"), f"{brand} fell back to simulation: {f.get('error')}"
        assert len(f["forecast"]) == len(core["df_future_baseline"])


def _assert_clean(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_app_baseline_and_custom_scenario():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    _assert_clean(at)

    at.sidebar.radio[0].set_value("Custom Scenario").run()
    _assert_clean(at)

    at.sidebar.slider[0].set_value(5.0).run()
    _assert_clean(at)
    assert any("Custom Scenario Active" in i.value for i in at.info)
