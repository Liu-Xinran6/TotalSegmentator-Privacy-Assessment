"""Four focused privacy tests for TotalSegmentator Issue A (telemetry).

Proposed requirements:
A1: Telemetry is disabled on a new installation, and neither sending path
    transmits statistics until a user/administrator enables it.
A2: Even after opt-in, telemetry omits persistent installation IDs and
    unnecessary prediction counters. This reduces *direct* linking, but does
    NOT prove network-level anonymity (IP, time, and task type may remain).
A3: Run telemetry does not include license numbers; license validation is
    a separate concern.

All HTTP POST requests are intercepted. No model, GPU, real patient data, or
live connection to the statistics server is needed.

Run from the repository root:
    python -m pytest privacy_tests/test_issue_a_telemetry_revised.py -v

Failures reflect proposed privacy requirements; they are not, on their own,
evidence of a GDPR violation.
"""

import pytest
from totalsegmentator import config as config_module

RUN_PARAMS = {
    "task": "total",
    "fast": False,
    "preview": False,
    "multilabel": False,
    "roi_subset": None,
    "statistics": False,
    "radiomics": False,
}


@pytest.fixture
def fresh_install(tmp_path, monkeypatch):
    """Keep this test separate from the user's actual configuration."""
    monkeypatch.setenv("TOTALSEG_HOME_DIR", str(tmp_path / "fresh_totalseg"))


@pytest.fixture
def posts(monkeypatch):
    """Intercept HTTP POSTs from both functions in config.py."""
    recorded = []

    def fake_post(url, json=None, **kwargs):
        recorded.append({"url": str(url), "payload": dict(json or {})})

        class FakeResponse:
            ok = True

            def json(self):
                return {"status": "ok"}

        return FakeResponse()

    monkeypatch.setattr(config_module.requests, "post", fake_post)
    return recorded


def send_both(config):
    """Simulate both telemetry paths, without running a segmentation model."""
    config_module.send_usage_stats(config, dict(RUN_PARAMS))
    config_module.send_usage_stats_application("synthetic_test_app")


# A1: Default configuration, independent of whether a POST is made.
def test_telemetry_is_disabled_by_default(fresh_install):
    config = config_module.setup_totalseg()
    assert config["send_usage_stats"] is False


# A1: Check behavior, including the second telemetry-sending function.
def test_fresh_installation_sends_no_telemetry(fresh_install, posts):
    config = config_module.setup_totalseg()
    send_both(config)
    assert posts == [], (
        "Fresh installation produced telemetry POST(s): "
        + ", ".join(item["url"] for item in posts)
    )


# A2: Two simulated runs and two application invocations after explicit opt-in.
def test_telemetry_runs_are_not_linkable(fresh_install, posts):
    config_module.setup_totalseg()
    config_module.set_config_key("send_usage_stats", True)

    for _ in range(2):
        # Real inference increments the local counter before run statistics.
        config = config_module.increase_prediction_counter()
        send_both(config)

    assert len(posts) == 4, (
        f"After opt-in, expected 4 intercepted telemetry POSTs; got {len(posts)}."
    )

    violations = []
    for request in posts:
        payload = request["payload"]
        if "totalseg_id" in payload:
            violations.append(f"{request['url']}: persistent totalseg_id")
        if "log_totalseg_run" in request["url"] and "prediction_counter" in payload:
            violations.append(f"{request['url']}: prediction_counter")

    assert not violations, (
        f"Found {len(violations)} unnecessary linking fields. "    
        f"Examples: {violations[:3]}"
    )


# A3: License checks can remain separate; run statistics need no license ID.
def test_telemetry_does_not_send_license_number(fresh_install, posts):
    config_module.setup_totalseg()
    config = config_module.set_config_key("send_usage_stats", True)
    config = config_module.set_config_key(
        "license_number", "SYNTHETIC_LICENSE_FOR_TEST_ONLY"
    )

    config_module.send_usage_stats(config, dict(RUN_PARAMS))

    assert len(posts) == 1, f"Expected one intercepted run POST, got {len(posts)}."
    assert "log_totalseg_run" in posts[0]["url"]
    assert "license_number" not in posts[0]["payload"], (
        "Usage statistics contain the configured license number."
    )
