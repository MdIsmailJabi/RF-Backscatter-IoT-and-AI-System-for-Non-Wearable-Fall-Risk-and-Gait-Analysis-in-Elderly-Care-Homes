import datetime as dt, pytest
import numpy as np
from sim import episode
from ml import features, train, evaluate
from app import Engine

def test_ground_truth_never_reaches_inference():
    with pytest.raises(ValueError):
        features(episode("walk", 1))

def test_alert_rules():
    e, t = Engine(None), dt.datetime(2026, 1, 1)
    e.handle("R", t, "fall", .9)
    e.handle("R", t, "fall", .9)  # deduped
    for _ in range(3):
        e.handle("R", t, "fall_risk_gait", .8)
    assert [a["severity"] for a in e.query("select * from alerts")] == ["CRITICAL", "WARNING"]

def test_run_records_live_signal_and_fall_alert():
    class FallModel:
        classes_ = np.array(["normal_gait", "fall_risk_gait", "fall", "non_event"])

        def predict_proba(self, samples):
            return np.array([[.01, .01, .97, .01]])

    e = Engine(FallModel())
    result = e.run("R003", "simulated_fall", 4, dt.datetime(2026, 1, 1))

    assert result["label"] == "fall"
    assert len(e.signal["R003"]) == 50
    assert result["alert"]["severity"] == "CRITICAL"
    assert e.query("select severity from alerts")[0]["severity"] == "CRITICAL"

def test_manual_activity_holds_until_auto_tour_is_reenabled():
    e = Engine(None)

    e.set_scenario("sleep_still")

    assert e.current_event == "sleep_still"
    assert not e.auto_mode
    assert e.event_started_at is not None

def test_simulated_fall_alert_does_not_change_classifier_prediction():
    class NonFallModel:
        classes_ = np.array(["normal_gait", "fall_risk_gait", "fall", "non_event"])

        def predict_proba(self, samples):
            return np.array([[.01, .01, .01, .97]])

    e = Engine(NonFallModel())
    result = e.run("R003", "simulated_fall", 4, dt.datetime(2026, 1, 1))

    assert result["label"] == "non_event"
    assert result["alert"]["type"] == "simulated_fall"
    assert result["alert"]["severity"] == "CRITICAL"

def test_fall_detection():
    assert evaluate(train())["report"]["fall"]["f1-score"] > .85
