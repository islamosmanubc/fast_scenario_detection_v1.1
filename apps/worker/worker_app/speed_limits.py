from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
import urllib.parse
import urllib.request
from dataclasses import replace
from typing import Callable

from ml_core.sei import NormalizedSeiFrame

_MAXSPEED_KEYS = ("maxspeed", "maxspeed:forward", "maxspeed:backward", "maxspeed:advisory")
_RETRIABLE_HTTP_CODES = {429, 500, 502, 503, 504}


def _to_mps(speed: float, unit: str) -> float:
    if unit == "mph":
        return speed * 0.44704
    if unit == "kmh":
        return speed * (1000.0 / 3600.0)
    return speed


def parse_maxspeed_to_mps(value: str | None) -> float | None:
    if not value:
        return None

    text = value.strip().lower()
    if not text:
        return None

    # Keep the first speed value when multiple values are provided.
    text = text.split(";", maxsplit=1)[0].strip()

    mph_match = re.search(r"(\d+(?:\.\d+)?)\s*mph", text)
    if mph_match:
        return _to_mps(float(mph_match.group(1)), unit="mph")

    kmh_match = re.search(r"(\d+(?:\.\d+)?)\s*(km/?h|kph)", text)
    if kmh_match:
        return _to_mps(float(kmh_match.group(1)), unit="kmh")

    numeric_match = re.search(r"(\d+(?:\.\d+)?)", text)
    if numeric_match:
        # OSM convention: plain numeric maxspeed is km/h unless unit is explicit.
        return _to_mps(float(numeric_match.group(1)), unit="kmh")

    return None


def _parse_overpass_speed_limit(response_payload: dict[str, object]) -> float | None:
    elements = response_payload.get("elements", [])
    if not isinstance(elements, list):
        return None

    candidates: list[float] = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        tags = element.get("tags")
        if not isinstance(tags, dict):
            continue
        for key in _MAXSPEED_KEYS:
            value = tags.get(key)
            if not isinstance(value, str):
                continue
            parsed = parse_maxspeed_to_mps(value)
            if parsed is not None:
                candidates.append(parsed)

    if not candidates:
        return None
    # Use the median-like robust center to reduce outlier impact.
    ordered = sorted(candidates)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _parse_retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None

    text = value.strip()
    if not text:
        return None

    try:
        numeric_value = float(text)
        if numeric_value < 0:
            return None
        return numeric_value
    except ValueError:
        pass

    try:
        retry_at = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)

    delay_sec = (retry_at - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, delay_sec)


def fetch_speed_limit_mps_from_osm(
    latitude_deg: float,
    longitude_deg: float,
    *,
    endpoint: str = "https://overpass-api.de/api/interpreter",
    fallback_endpoints: tuple[str, ...] = (),
    radius_m: float = 40.0,
    timeout_sec: float = 8.0,
    max_retries_per_endpoint: int = 2,
    retry_backoff_base_sec: float = 0.8,
    retry_backoff_max_sec: float = 6.0,
) -> float | None:
    ordered_endpoints: list[str] = []
    seen_endpoints: set[str] = set()
    for candidate in [endpoint, *fallback_endpoints]:
        normalized = candidate.strip()
        if not normalized or normalized in seen_endpoints:
            continue
        seen_endpoints.add(normalized)
        ordered_endpoints.append(normalized)

    query = (
        f'[out:json][timeout:25];'
        f'way(around:{radius_m:.1f},{latitude_deg:.7f},{longitude_deg:.7f})'
        f'["highway"]["maxspeed"];out tags 20;'
    )
    retries = max(0, max_retries_per_endpoint)
    backoff_base = max(0.0, retry_backoff_base_sec)
    backoff_max = max(backoff_base, retry_backoff_max_sec)

    for active_endpoint in ordered_endpoints:
        for attempt in range(retries + 1):
            request_url = f"{active_endpoint}?data={urllib.parse.quote(query)}"
            request = urllib.request.Request(
                request_url,
                method="GET",
                headers={"User-Agent": "fast-scenario-worker/0.1"},
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout_sec) as response:  # noqa: S310
                    raw = response.read().decode("utf-8")
                    payload = json.loads(raw)
            except HTTPError as exc:
                should_retry = exc.code in _RETRIABLE_HTTP_CODES and attempt < retries
                if not should_retry:
                    break
                retry_after = _parse_retry_after_seconds(exc.headers.get("Retry-After")) if exc.headers else None
                delay_sec = retry_after if retry_after is not None else min(backoff_max, backoff_base * (2**attempt))
                if delay_sec > 0:
                    time.sleep(delay_sec)
                continue
            except URLError:
                if attempt >= retries:
                    break
                delay_sec = min(backoff_max, backoff_base * (2**attempt))
                if delay_sec > 0:
                    time.sleep(delay_sec)
                continue
            except TimeoutError:
                if attempt >= retries:
                    break
                delay_sec = min(backoff_max, backoff_base * (2**attempt))
                if delay_sec > 0:
                    time.sleep(delay_sec)
                continue
            except Exception:
                break

            if not isinstance(payload, dict):
                break
            return _parse_overpass_speed_limit(payload)

    return None


def _unwrap_heading_deg(values: list[float]) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    offset = 0.0
    for idx in range(1, len(values)):
        prev_raw = values[idx - 1]
        current_raw = values[idx]
        delta = current_raw - prev_raw
        if delta > 180.0:
            offset -= 360.0
        elif delta < -180.0:
            offset += 360.0
        out.append(current_raw + offset)
    return out


def _first_valid_coord_index(frames: list[NormalizedSeiFrame]) -> int | None:
    for idx, frame in enumerate(frames):
        if frame.latitude_deg is not None and frame.longitude_deg is not None:
            return idx
    return None


def enrich_frames_with_speed_limits(
    frames: list[NormalizedSeiFrame],
    *,
    enabled: bool,
    query_coord_precision: int = 4,
    max_queries: int = 250,
    osm_endpoint: str = "https://overpass-api.de/api/interpreter",
    osm_fallback_endpoints: tuple[str, ...] = (),
    query_radius_m: float = 40.0,
    request_timeout_sec: float = 8.0,
    request_max_retries_per_endpoint: int = 2,
    request_retry_backoff_base_sec: float = 0.8,
    request_retry_backoff_max_sec: float = 6.0,
    turn_heading_change_deg: float = 35.0,
    turn_min_steering_deg: float = 20.0,
    turn_release_steering_deg: float = 10.0,
    turn_min_speed_mps: float = 2.5,
    min_frames_between_turn_queries: int = 18,
    fetcher: Callable[[float, float], float | None] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[NormalizedSeiFrame]:
    if not enabled or not frames:
        return frames

    lookup = fetcher or (
        lambda lat, lon: fetch_speed_limit_mps_from_osm(
            lat,
            lon,
            endpoint=osm_endpoint,
            fallback_endpoints=osm_fallback_endpoints,
            radius_m=query_radius_m,
            timeout_sec=request_timeout_sec,
            max_retries_per_endpoint=request_max_retries_per_endpoint,
            retry_backoff_base_sec=request_retry_backoff_base_sec,
            retry_backoff_max_sec=request_retry_backoff_max_sec,
        )
    )

    def query_limit(frame: NormalizedSeiFrame, *, queried_count: int) -> tuple[float | None, int]:
        if frame.latitude_deg is None or frame.longitude_deg is None:
            return None, queried_count
        key = (round(frame.latitude_deg, query_coord_precision), round(frame.longitude_deg, query_coord_precision))
        if key in cache:
            return cache[key], queried_count
        if queried_count >= max_queries:
            cache[key] = None
            return None, queried_count
        value = lookup(key[0], key[1])
        cache[key] = value
        return value, queried_count + 1

    cache: dict[tuple[float, float], float | None] = {}
    queried = 0
    limits: list[float | None] = [None for _ in frames]
    headings = _unwrap_heading_deg([frame.heading_deg for frame in frames])

    # Query once at the beginning, then query again only after each detected turn.
    first_coord_idx = _first_valid_coord_index(frames)
    current_limit: float | None = None
    if first_coord_idx is not None:
        current_limit, queried = query_limit(frames[first_coord_idx], queried_count=queried)

    last_query_idx = first_coord_idx if first_coord_idx is not None else -10_000
    stable_heading_anchor = headings[first_coord_idx] if first_coord_idx is not None else headings[0]
    turn_active = False
    pending_turn_requery = False

    total_frames = len(frames)
    for idx, frame in enumerate(frames):
        limits[idx] = current_limit

        steering_abs = abs(frame.steering_wheel_angle)
        heading_change_from_anchor = abs(headings[idx] - stable_heading_anchor)
        is_turning_now = (
            frame.vehicle_speed_mps >= turn_min_speed_mps
            and steering_abs >= turn_min_steering_deg
            and heading_change_from_anchor >= turn_heading_change_deg
        )

        if not turn_active and is_turning_now:
            turn_active = True
            pending_turn_requery = True

        if pending_turn_requery and (idx - last_query_idx) >= min_frames_between_turn_queries:
            value, queried = query_limit(frame, queried_count=queried)
            if value is not None:
                current_limit = value
                limits[idx] = current_limit
            last_query_idx = idx
            pending_turn_requery = False

        if turn_active and steering_abs <= turn_release_steering_deg:
            turn_active = False
            stable_heading_anchor = headings[idx]

        if progress_callback is not None and (idx == total_frames - 1 or idx % 48 == 0):
            progress_callback(idx + 1, total_frames)

    # Fill missing gaps from nearest known value so the review UI can always render
    # a current speed-limit readout when at least one nearby lookup succeeded.
    last_seen: float | None = None
    for idx in range(len(limits)):
        if limits[idx] is not None:
            last_seen = limits[idx]
        elif last_seen is not None:
            limits[idx] = last_seen

    next_seen: float | None = None
    for idx in range(len(limits) - 1, -1, -1):
        if limits[idx] is not None:
            next_seen = limits[idx]
        elif next_seen is not None:
            limits[idx] = next_seen

    return [replace(frame, speed_limit_mps=limits[idx]) for idx, frame in enumerate(frames)]
