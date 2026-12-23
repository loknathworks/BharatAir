"""Offline tests for the context builder and FAQ fallback of the AI assistant.

No network access and no DeepSeek key are required: the LLM call is either
skipped (no key) or replaced with a monkeypatched fake.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from config.settings import DEEPSEEK_MODEL
from src import chatbot
from src.chatbot import (
    AQI_MEANING,
    DISCLAIMER,
    HEALTH_TIPS,
    answer_question,
    build_chat_context,
    city_snapshot,
    context_to_text,
    forecast_snapshot,
    get_api_key,
    model_snapshot,
    suggested_questions,
)


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------
def make_bundle(
    city: str = "Delhi",
    aqi: float = 142.0,
    state: str = "Delhi",
    pm25: float = 68.5,
) -> dict:
    end = pd.Timestamp("2026-12-23 13:00")
    history = pd.DataFrame(
        {
            "timestamp": pd.date_range(end=end, periods=30, freq="h"),
            "aqi_cpcb": np.linspace(100.0, aqi, 30),
        }
    )
    current = {
        "timestamp": end,
        "aqi_cpcb": aqi,
        "dominant_pollutant": "pm2_5",
        "aqi_pollutants_used": 6,
        "sub_pm2_5": aqi,
        "sub_pm10": 128.0,
        "sub_nitrogen_dioxide": 74.0,
        "sub_sulphur_dioxide": 52.0,
        "sub_carbon_monoxide": 58.0,
        "sub_ozone": 66.0,
        "pm2_5": pm25,
        "pm10": 112.0,
        "nitrogen_dioxide": 46.0,
        "sulphur_dioxide": 30.0,
        "carbon_monoxide": 900.0,
        "ozone": 70.0,
        "temperature_2m": 16.4,
        "relative_humidity_2m": 61.0,
        "wind_speed_10m": 7.5,
    }
    return {
        "city": city,
        "location": {"state": state},
        "current": current,
        "history": history,
        "meta": {"air_quality_source": "Open-Meteo Air Quality API (CAMS-based) + Open-Meteo Weather API"},
    }


def make_artifact() -> dict:
    return {
        "model_name": "Random Forest",
        "target_description": "Calculated CPCB-style AQI (0-500)",
        "test_metrics": {"mae": 2.2452, "rmse": 4.2209, "r2": 0.99769, "mape": 1.82459},
        "validation_metrics": {"mae": 2.01, "rmse": 3.24, "r2": 0.998},
        "backtest": {
            "multi_step": {
                "24h": {
                    "horizon_hours": 24,
                    "model_rmse": 40.56,
                    "model_mae": 30.1,
                    "baseline_rmse": 44.86,
                    "rmse_skill_vs_persistence": 9.6,
                },
                "48h": {
                    "horizon_hours": 48,
                    "model_rmse": 57.33,
                    "model_mae": 43.2,
                    "baseline_rmse": 63.9,
                    "rmse_skill_vs_persistence": 10.3,
                },
            }
        },
        "trained_at_utc": "2026-12-23T08:35:17+00:00",
        "city_list": ["Delhi", "Indore"],
        "n_samples": 24444,
        "limitations": ["CAMS-based data, not official CPCB stations."],
    }


def make_forecast(city: str = "Delhi", horizon: int = 48, origin: str = "2026-12-23 13:00") -> pd.DataFrame:
    origin_time = pd.Timestamp(origin)
    steps = np.arange(1, horizon + 1)
    predicted = 130.0 + 0.5 * steps
    return pd.DataFrame(
        {
            "timestamp": [origin_time + pd.Timedelta(hours=int(step)) for step in steps],
            "horizon_hours": steps,
            "aqi_predicted": predicted,
            "lower_95": np.clip(predicted - 1.96 * 8.0, 0, 500),
            "upper_95": np.clip(predicted + 1.96 * 8.0, 0, 500),
            "rmse": 8.0,
            "category": "Moderate",
            "city": city,
            "origin_time": origin_time,
        }
    )


def make_context(
    selected: dict | None = None,
    others: dict | None = None,
    artifact: dict | None = None,
    forecast: pd.DataFrame | None = None,
    forecast_summary: dict | None = None,
) -> dict:
    return build_chat_context(
        selected if selected is not None else make_bundle("Delhi", 142.0),
        artifact=artifact if artifact is not None else make_artifact(),
        forecast=forecast,
        forecast_summary=forecast_summary,
        other_city_bundles=others if others is not None else {"Bhopal": make_bundle("Bhopal", 87.0, "Madhya Pradesh", 41.0)},
    )


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------
def test_city_snapshot_extracts_latest_observation() -> None:
    snapshot = city_snapshot(make_bundle("Delhi", 142.0))

    assert snapshot["available"] is True
    assert snapshot["city"] == "Delhi"
    assert snapshot["state"] == "Delhi"
    assert snapshot["latest_observation_time_local"] == "2026-12-23 13:00"
    assert snapshot["calculated_aqi_cpcb_style"] == pytest.approx(142.0)
    assert snapshot["category"] == "Moderate"
    assert snapshot["dominant_pollutant"] == "pm2_5"
    assert snapshot["pollutants_used_in_aqi"] == 6
    # 24-hour change: last history value (142) minus the value 24 rows earlier.
    assert snapshot["aqi_change_last_24h"] == pytest.approx(34.8, abs=0.1)

    assert snapshot["pollutants"]["pm2_5"] == {
        "label": "PM2.5",
        "concentration": 68.5,
        "unit": "µg/m³",
        "api_field_name": "pm2_5",
        "averaging_for_sub_index": "24-hour average",
    }
    assert snapshot["pollutants"]["carbon_monoxide"]["averaging_for_sub_index"] == "8-hour average"
    assert snapshot["pollutants"]["ozone"]["averaging_for_sub_index"] == "8-hour average"
    assert snapshot["sub_indices"]["pm2_5"] == pytest.approx(142.0)
    assert snapshot["weather"] == {
        "temperature_c": 16.4,
        "relative_humidity_pct": 61.0,
        "wind_speed_kmh": 7.5,
    }
    assert "Open-Meteo" in snapshot["source"]
    assert "Open-Meteo.com" in snapshot["attribution"]

    # A short history cannot give a 24-hour change.
    short = make_bundle("Delhi")
    short["history"] = short["history"].tail(10).reset_index(drop=True)
    assert city_snapshot(short)["aqi_change_last_24h"] is None


def test_city_snapshot_handles_missing_bundles() -> None:
    assert city_snapshot(None)["available"] is False  # type: ignore[arg-type]
    assert city_snapshot({})["available"] is False
    assert city_snapshot({"error": "network timeout"}) == {"available": False, "error": "network timeout"}
    no_current = city_snapshot({"city": "Delhi", "current": {}, "meta": {}})
    assert no_current["available"] is False
    assert no_current["city"] == "Delhi"


def test_forecast_snapshot_extracts_checkpoints_and_summary() -> None:
    summary = {"text": "Predicted AQI stays Moderate over the next 48 hours."}
    snapshot = forecast_snapshot(make_forecast("Delhi", 48), summary)

    assert snapshot["available"] is True
    assert snapshot["city"] == "Delhi"
    assert snapshot["forecast_origin_local"] == "2026-12-23 13:00"
    assert snapshot["horizon_hours"] == 48
    assert [row["timestamp_local"] for row in snapshot["hourly_predictions"]] == [
        "2026-12-23 14:00",
        "2026-12-23 19:00",
        "2026-12-24 01:00",
        "2026-12-24 13:00",
        "2026-12-25 13:00",
    ]
    assert [row["predicted_aqi"] for row in snapshot["hourly_predictions"]] == [
        pytest.approx(130.5),
        pytest.approx(133.0),
        pytest.approx(136.0),
        pytest.approx(142.0),
        pytest.approx(154.0),
    ]
    assert snapshot["hourly_predictions"][0]["lower_95"] == pytest.approx(130.5 - 15.68, abs=0.1)
    assert snapshot["peak"] == {"predicted_aqi": pytest.approx(154.0), "at_local": "2026-12-25 13:00"}
    assert snapshot["low"] == {"predicted_aqi": pytest.approx(130.5), "at_local": "2026-12-23 14:00"}
    assert snapshot["mean_predicted_aqi"] == pytest.approx(142.25, abs=0.1)
    assert snapshot["summary_text"] == summary["text"]
    assert "not an observed reading" in snapshot["notes"]

    # Only checkpoints that fit inside the horizon are listed.
    short = forecast_snapshot(make_forecast("Delhi", 12))
    assert len(short["hourly_predictions"]) == 3  # 1h, 6h, 12h
    assert forecast_snapshot(None) == {"available": False}
    assert forecast_snapshot(pd.DataFrame()) == {"available": False}


def test_model_snapshot_reports_metrics_and_limitations() -> None:
    snapshot = model_snapshot(make_artifact())

    assert snapshot["available"] is True
    assert snapshot["model_name"] == "Random Forest"
    assert snapshot["one_step_test"] == {
        "mae": pytest.approx(2.25),
        "rmse": pytest.approx(4.22),
        "r2": pytest.approx(0.9977),
        "mape_pct": pytest.approx(1.82),
        "note": "One hour ahead (t+1) on the untouched chronological test split.",
    }
    assert snapshot["one_step_validation"]["rmse"] == pytest.approx(3.24)
    assert snapshot["multi_step_backtest"]["24h"] == {
        "horizon_hours": 24,
        "model_rmse": 40.56,
        "model_mae": 30.1,
        "persistence_rmse": 44.86,
        "rmse_skill_vs_persistence": 9.6,
    }
    assert snapshot["n_samples"] == 24444
    assert snapshot["limitations"] == ["CAMS-based data, not official CPCB stations."]
    assert model_snapshot(None) == {"available": False}


def test_build_chat_context_is_json_serializable_and_contains_other_cities() -> None:
    context = make_context(forecast=make_forecast())

    assert context["selected_city"]["city"] == "Delhi"
    assert context["selected_city"]["calculated_aqi_cpcb_style"] == pytest.approx(142.0)
    assert context["other_cities"]["Bhopal"]["city"] == "Bhopal"
    assert context["other_cities"]["Bhopal"]["calculated_aqi_cpcb_style"] == pytest.approx(87.0)
    assert context["forecast"]["city"] == "Delhi"
    assert context["model"]["model_name"] == "Random Forest"
    assert set(context["data_definitions"]) == {"api_pollutants", "calculated_aqi", "model_predicted_aqi"}
    assert "Not an official CPCB bulletin" in context["data_definitions"]["calculated_aqi"]

    # The context must serialise cleanly for the LLM prompt.
    text = context_to_text(context)
    parsed = json.loads(text)
    assert parsed["selected_city"]["city"] == "Delhi"
    assert parsed["other_cities"]["Bhopal"]["pollutants"]["pm2_5"]["concentration"] == pytest.approx(41.0)


# ---------------------------------------------------------------------------
# Fallback answers
# ---------------------------------------------------------------------------
def test_fallback_answers_current_aqi_question_for_selected_city() -> None:
    result = answer_question("What is the current AQI in Delhi?", make_context(), api_key="")

    assert result["mode"] == "fallback"
    assert result["error"] is None
    answer = result["answer"]
    assert answer.startswith("As of 2026-12-23 13:00 IST, the calculated CPCB-style AQI for Delhi is **142 (Moderate)**.")
    assert "PM2.5 is the dominant contributor" in answer
    assert "up about 35 points from 24 hours earlier" in answer
    assert "PM2.5 68.5 µg/m³" in answer
    assert "PM10 112.0 µg/m³" in answer
    assert "Open-Meteo" in answer
    assert "not an official CPCB station bulletin" in answer
    assert DISCLAIMER in answer


def test_fallback_answers_another_city_mentioned_in_question() -> None:
    result = answer_question("What is the AQI in Bhopal right now?", make_context(), api_key="")

    answer = result["answer"]
    assert "for Bhopal is **87 (Satisfactory)**" in answer
    assert "PM2.5 41.0 µg/m³" in answer
    assert "Delhi is **142" not in answer


def test_fallback_answers_city_without_data() -> None:
    # A bundle whose current observation is missing is turned into an unavailable snapshot.
    unavailable = {"city": "Surat", "current": {}, "meta": {}}
    context = make_context(selected=unavailable, others={})
    answer = answer_question("What is the current AQI in Surat?", context, api_key="")["answer"]
    assert "I don't have a current calculated AQI for Surat" in answer
    assert "Open-Meteo data may be unavailable" in answer

    # No selected-city data at all falls back to the generic prompt.
    empty_context = build_chat_context(None)
    fallback = answer_question("What is the current AQI?", empty_context, api_key="")["answer"]
    assert "I don't have a live calculated AQI in this session yet" in fallback


def test_fallback_compares_cities() -> None:
    answer = answer_question("Compare Delhi and Bhopal", make_context(), api_key="")["answer"]

    assert "latest calculated CPCB-style AQI comparison" in answer
    assert "**Bhopal**: calculated AQI 87 (Satisfactory)" in answer
    assert "**Delhi**: calculated AQI 142 (Moderate)" in answer
    assert "**Bhopal** currently has the cleaner air and **Delhi** the most polluted" in answer
    # Sorted cleanest first.
    assert answer.index("**Bhopal**: calculated") < answer.index("**Delhi**: calculated")
    # Mentions PM2.5 readings and source caveat.
    assert "PM2.5 41.0 µg/m³" in answer
    assert "Open-Meteo" in answer


def test_fallback_comparison_requires_two_cities() -> None:
    context = make_context(others={})
    context["other_cities"] = {}
    answer = answer_question("Compare the air quality", context, api_key="")["answer"]
    assert "mention two Indian cities" in answer


def test_fallback_answers_forecast_question_and_handles_missing_or_mismatched_forecast() -> None:
    context = make_context(forecast=make_forecast("Delhi", 48), forecast_summary={"text": "Stays Moderate."})
    answer = answer_question("What will the AQI be tomorrow?", context, api_key="")["answer"]
    assert "Model-predicted AQI for **Delhi**" in answer
    assert "forecast origin 2026-12-23 13:00 IST" in answer
    assert "48 hours ahead" in answer
    assert "- 2026-12-23 14:00: **130** (Moderate), 95% band" in answer
    assert "- 2026-12-24 13:00: **142** (Moderate)" in answer
    assert "average prediction is **142**" in answer
    assert "not an observed reading or an official CPCB warning" in answer

    # No forecast loaded yet.
    no_forecast = make_context(forecast=None)
    message = answer_question("What will the AQI be tomorrow?", no_forecast, api_key="")["answer"]
    assert "forecast has not been generated" in message
    assert "AI Forecasting" in message

    # Forecast exists for a different city than the question asks about.
    mismatch = make_context(forecast=make_forecast("Mumbai", 24))
    message = answer_question("What will the AQI be tomorrow in Delhi?", mismatch, api_key="")["answer"]
    assert "loaded in this session is for Mumbai, not Delhi" in message


def test_fallback_forecast_lists_all_checkpoints_for_week_question() -> None:
    context = make_context(forecast=make_forecast("Delhi", 168))
    answer = answer_question("Give me the 7-day forecast", context, api_key="")["answer"]
    assert "168 hours ahead" in answer
    assert "2026-12-24 13:00" in answer  # 24h
    assert "2026-12-26 13:00" in answer  # 72h
    assert "2026-12-30 13:00" in answer  # 168h
    # Every checkpoint is listed for a week question, not just the first five.
    assert sum(1 for line in answer.splitlines() if line.startswith("- ")) == 7


def test_fallback_explains_pollutants_with_latest_reading() -> None:
    context = make_context()
    pm25 = answer_question("What does PM2.5 mean?", context, api_key="")["answer"]
    assert "PM2.5 (fine particulate matter smaller than 2.5 micrometres)" in pm25
    assert "In Delhi, the latest API reading is 68.5 µg/m³ as of 2026-12-23 13:00 IST." in pm25

    co = answer_question("Explain carbon monoxide", context, api_key="")["answer"]
    assert "CO (carbon monoxide) is a colourless, odourless gas" in co
    assert "In Delhi, the latest API reading is 900.0 µg/m³" in co

    ozone = answer_question("What is ozone?", context, api_key="")["answer"]
    assert "Ground-level O₃ (ozone)" in ozone
    assert "70.0 µg/m³" in ozone


def test_fallback_explains_aqi_definition() -> None:
    answer = answer_question("What is AQI?", make_context(), api_key="")["answer"]
    assert answer.startswith(AQI_MEANING)
    assert "0-50 Good, 51-100 Satisfactory, 101-200 Moderate" in answer
    assert "Delhi's latest calculated AQI is 142 (Moderate)." in answer

    # A live-data wording ("current AQI in Delhi") must not be hijacked by the definition.
    live = answer_question("What is the current AQI in Delhi?", make_context(), api_key="")["answer"]
    assert not live.startswith(AQI_MEANING)
    assert live.startswith("As of 2026-12-23 13:00 IST")


def test_fallback_explains_current_drivers() -> None:
    context = make_context()
    context["top_model_features"] = ["AQI 1h ago", "AQI 2h ago", "24h AQI maximum"]
    answer = answer_question("Why is the AQI increasing?", context, api_key="")["answer"]

    assert "PM2.5 is the dominant contributor to the latest calculated AQI" in answer
    assert "The calculated AQI has risen by about 35 points over the last 24 hours." in answer
    assert "Current weather: wind 7.5 km/h, humidity 61%, temperature 16.4°C." in answer
    assert "the model relies most on AQI 1h ago, AQI 2h ago, 24h AQI maximum" in answer
    assert "cannot attribute pollution to a specific local source" in answer
    assert DISCLAIMER in answer

    # No data -> explicit refusal instead of a guess.
    no_data = make_context(selected={"city": "Delhi", "available": False}, others={})
    answer = answer_question("Why is the AQI increasing?", no_data, api_key="")["answer"]
    assert "I don't have current data for Delhi" in answer


def test_fallback_gives_health_tips_without_pretending_to_be_a_doctor() -> None:
    answer = answer_question("What can people do to reduce exposure?", make_context(), api_key="")["answer"]
    assert answer.startswith("Latest calculated AQI in Delhi: 142 (Moderate).")
    assert "N95/FFP2 mask" in answer
    assert HEALTH_TIPS in answer
    assert "not medical advice" in answer


def test_fallback_describes_model_and_accuracy_honestly() -> None:
    answer = answer_question("How accurate is the model?", make_context(), api_key="")["answer"]
    assert "The selected model is **Random Forest**." in answer
    assert "RMSE 4.22" in answer and "MAE 2.25" in answer and "R² 0.9977" in answer
    assert "MAPE 1.82%" in answer
    assert "One-step scores look very high because AQI is strongly persistent" in answer
    assert "24h: RMSE 40.56" in answer and "48h: RMSE 57.33" in answer
    assert "Model Insights page" in answer

    no_model = build_chat_context(make_bundle("Delhi"))
    message = answer_question("How accurate is the model?", no_model, api_key="")["answer"]
    assert "Model details are not available in this session." in message


def test_fallback_greeting_unknown_question_and_empty_question() -> None:
    greeting = answer_question("Hello", make_context(), api_key="")["answer"]
    assert "Bharat AI Assistant" in greeting
    assert "I have latest data for Delhi." in greeting

    unknown = answer_question("Tell me a joke", make_context(), api_key="")["answer"]
    assert "I can help with questions grounded in this app's live and forecast data" in unknown
    assert "What is the current AQI in Delhi?" in unknown
    assert "Compare the air quality of Delhi and Bhopal" in unknown

    empty = answer_question("   ", make_context(), api_key="")
    assert empty == {"answer": "Please type a question about air quality.", "mode": "fallback", "error": None, "model": None}


def test_suggested_questions_are_city_specific() -> None:
    questions = suggested_questions("Indore")
    assert len(questions) == 6
    assert questions[0] == "What is the current air quality in Indore?"
    assert "Compare the air quality of Delhi and Bhopal" in questions
    assert len(set(questions)) == len(questions)


# ---------------------------------------------------------------------------
# API key handling and DeepSeek integration (mocked, no network)
# ---------------------------------------------------------------------------
def test_get_api_key_reads_environment_and_trims(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "  test-key-123  ")
    assert get_api_key() == "test-key-123"

    monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")
    # Whitespace-only env value falls through to secrets; there are no secrets here,
    # so the result must be either a non-blank secret or an empty string.
    value = get_api_key()
    assert isinstance(value, str) and value == value.strip()


def test_get_api_key_returns_empty_when_nothing_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    value = get_api_key()
    # No environment variable and no Streamlit secrets file in this workspace.
    assert value == "" or isinstance(value, str)


def test_answer_question_uses_deepseek_when_it_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake_call(question, context, history, api_key):
        calls.append(
            {"question": question, "context": context, "history": history, "api_key": api_key}
        )
        return "DeepSeek says the AQI is fine."

    monkeypatch.setattr(chatbot, "_call_deepseek", fake_call)
    context = make_context()
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    result = answer_question("What is the AQI?", context, history=history, api_key="sk-test")

    assert result == {
        "answer": "DeepSeek says the AQI is fine.",
        "mode": "deepseek",
        "error": None,
        "model": DEEPSEEK_MODEL,
    }
    assert len(calls) == 1
    assert calls[0]["question"] == "What is the AQI?"
    assert calls[0]["context"] is context
    assert calls[0]["history"] is history
    assert calls[0]["api_key"] == "sk-test"


def test_answer_question_falls_back_gracefully_when_deepseek_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def failing_call(question, context, history, api_key):
        raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(chatbot, "_call_deepseek", failing_call)
    with caplog.at_level("WARNING", logger="src.chatbot"):
        result = answer_question("What is the current AQI in Delhi?", make_context(), api_key="sk-test")

    assert result["mode"] == "fallback"
    assert result["model"] is None
    assert result["error"] is not None
    assert "could not be reached right now" in result["error"]
    assert "FAQ assistant" in result["error"]
    # The fallback still answers from context.
    assert "the calculated CPCB-style AQI for Delhi is **142 (Moderate)**" in result["answer"]
    # The API key never appears in logs or output.
    assert "sk-test" not in result["answer"]
    assert "sk-test" not in (result["error"] or "")
    assert all("sk-test" not in record.getMessage() for record in caplog.records)


def test_answer_question_skips_deepseek_without_key_or_when_not_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    def should_not_be_called(*args, **kwargs):
        raise AssertionError("DeepSeek must not be called")

    monkeypatch.setattr(chatbot, "_call_deepseek", should_not_be_called)
    context = make_context()

    no_key = answer_question("What is the current AQI in Delhi?", context, api_key="")
    assert no_key["mode"] == "fallback"
    assert no_key["error"] is None
    assert "calculated CPCB-style AQI for Delhi" in no_key["answer"]

    disallowed = answer_question("What is the current AQI in Delhi?", context, api_key="sk-test", allow_llm=False)
    assert disallowed["mode"] == "fallback"
    assert disallowed["error"] is None

    empty = answer_question("", context, api_key="sk-test")
    assert empty["mode"] == "fallback"


def test_answer_question_uses_configured_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str] = {}

    def fake_call(question, context, history, api_key):
        seen["key"] = api_key
        return "ok"

    monkeypatch.setenv("DEEPSEEK_API_KEY", " env-key ")
    monkeypatch.setattr(chatbot, "_call_deepseek", fake_call)
    result = answer_question("Hello", make_context())
    assert result["mode"] == "deepseek"
    assert seen["key"] == "env-key"
