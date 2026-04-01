import json
from urllib.error import HTTPError, URLError

import pytest
from ml_core.sei import NormalizedSeiFrame

from worker_app.speed_limits import (
    enrich_frames_with_speed_limits,
    fetch_speed_limit_mps_from_osm,
    parse_maxspeed_to_mps,
)


def _frame(
    frame_seq_no: int,
    *,
    lat: float | None,
    lon: float | None,
    heading_deg: float = 0.0,
    steering_deg: float = 0.0,
    speed_mps: float = 10.0,
) -> NormalizedSeiFrame:
    return NormalizedSeiFrame(
        frame_seq_no=frame_seq_no,
        timestamp_sec=frame_seq_no / 36.0,
        vehicle_speed_mps=speed_mps,
        steering_wheel_angle=steering_deg,
        linear_acceleration_mps2_x=0.0,
        linear_acceleration_mps2_y=0.0,
        linear_acceleration_mps2_z=0.0,
        brake_applied=False,
        accelerator_pedal_position=0.2,
        blinker_on_left=False,
        blinker_on_right=False,
        gear_state="GEAR_DRIVE",
        heading_deg=heading_deg,
        autopilot_state="NONE",
        latitude_deg=lat,
        longitude_deg=lon,
        raw_payload={},
    )


def test_parse_maxspeed_to_mps_variants() -> None:
    assert parse_maxspeed_to_mps("35 mph") == 35 * 0.44704
    assert parse_maxspeed_to_mps("80 km/h") == 80 * (1000.0 / 3600.0)
    # Numeric values without a unit are interpreted as km/h in OSM.
    assert parse_maxspeed_to_mps("50") == 50 * (1000.0 / 3600.0)
    assert parse_maxspeed_to_mps("signals") is None


def test_enrich_frames_with_speed_limits_queries_once_without_turn() -> None:
    frames = [
        _frame(0, lat=47.6205, lon=-122.3493),
        _frame(1, lat=47.6205, lon=-122.3493),
        _frame(2, lat=None, lon=None),
        _frame(3, lat=47.6208, lon=-122.3495),
    ]
    calls: list[tuple[float, float]] = []

    def fake_fetcher(lat: float, lon: float) -> float:
        calls.append((lat, lon))
        if lat > 47.6206:
            return 22.22
        return 13.41

    enriched = enrich_frames_with_speed_limits(
        frames,
        enabled=True,
        fetcher=fake_fetcher,
    )

    assert len(calls) == 1
    assert enriched[0].speed_limit_mps == 13.41
    assert enriched[1].speed_limit_mps == 13.41
    assert enriched[2].speed_limit_mps == 13.41
    assert enriched[3].speed_limit_mps == 13.41


def test_enrich_frames_with_speed_limits_requeries_after_turn_detection() -> None:
    frames = [
        _frame(0, lat=47.6205, lon=-122.3493, heading_deg=0.0, steering_deg=1.0, speed_mps=9.0),
        _frame(1, lat=47.6205, lon=-122.3493, heading_deg=2.0, steering_deg=1.0, speed_mps=9.0),
        _frame(2, lat=47.6206, lon=-122.3494, heading_deg=38.0, steering_deg=26.0, speed_mps=11.0),
        _frame(3, lat=47.6206, lon=-122.3494, heading_deg=41.0, steering_deg=8.0, speed_mps=10.0),
        _frame(4, lat=47.6207, lon=-122.3495, heading_deg=44.0, steering_deg=2.0, speed_mps=10.0),
    ]
    calls: list[tuple[float, float]] = []

    def fake_fetcher(lat: float, lon: float) -> float:
        calls.append((lat, lon))
        if lat >= 47.6206:
            return 22.22
        return 13.41

    enriched = enrich_frames_with_speed_limits(
        frames,
        enabled=True,
        fetcher=fake_fetcher,
        min_frames_between_turn_queries=1,
    )

    assert len(calls) == 2
    assert enriched[0].speed_limit_mps == 13.41
    assert enriched[1].speed_limit_mps == 13.41
    assert enriched[2].speed_limit_mps == 22.22
    assert enriched[4].speed_limit_mps == 22.22


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        _ = (exc_type, exc, tb)
        return False


def test_fetch_speed_limit_uses_fallback_endpoint_after_429(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_urlopen(request, timeout: float):  # noqa: ANN001
        _ = timeout
        calls.append(request.full_url)
        if "overpass-api.de" in request.full_url:
            raise HTTPError(request.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, None)
        return _FakeHttpResponse({"elements": [{"tags": {"maxspeed": "35 mph"}}]})

    monkeypatch.setattr("worker_app.speed_limits.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("worker_app.speed_limits.time.sleep", lambda _: None)

    limit = fetch_speed_limit_mps_from_osm(
        28.4687,
        -81.4610,
        endpoint="https://overpass-api.de/api/interpreter",
        fallback_endpoints=("https://overpass.openstreetmap.fr/api/interpreter",),
        max_retries_per_endpoint=0,
    )

    assert limit == pytest.approx(35 * 0.44704)
    assert len(calls) == 2
    assert "overpass-api.de" in calls[0]
    assert "overpass.openstreetmap.fr" in calls[1]


def test_fetch_speed_limit_retries_transient_url_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"count": 0}

    def fake_urlopen(request, timeout: float):  # noqa: ANN001
        _ = (request, timeout)
        state["count"] += 1
        if state["count"] < 3:
            raise URLError("temporary network issue")
        return _FakeHttpResponse({"elements": [{"tags": {"maxspeed": "50"}}]})

    monkeypatch.setattr("worker_app.speed_limits.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("worker_app.speed_limits.time.sleep", lambda _: None)

    limit = fetch_speed_limit_mps_from_osm(
        28.4687,
        -81.4610,
        endpoint="https://overpass-api.de/api/interpreter",
        max_retries_per_endpoint=2,
        retry_backoff_base_sec=0.01,
    )

    assert state["count"] == 3
    assert limit == pytest.approx(50 * (1000.0 / 3600.0))
