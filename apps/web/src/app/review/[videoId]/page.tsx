"use client";
/* eslint-disable @next/next/no-img-element */

import { useEffect, useMemo, useRef, useState } from "react";
import { useParams, useRouter } from "next/navigation";

import { PageShell } from "@/components/page-shell";
import {
  fetchSimilarEventWindows,
  fetchSimilarVideos,
  fetchVideo,
  fetchVideoEvents,
  fetchVideoObjectDetections,
  fetchVideoSeiFrames,
  fetchVideoTimeline,
  videoAssetUrl,
  videoThumbnailUrl,
} from "@/lib/api-client";
import type {
  EventRecord,
  SEIFrame,
  SimilarVideoMatch,
  VideoObjectDetections,
  VideoRecord,
  VideoTimeline,
} from "@fast-scenario/schemas";

const EVENT_COLORS: Record<string, string> = {
  harsh_brake: "bg-red-500",
  harsh_accel: "bg-amber-500",
  harsh_turn: "bg-blue-500",
  aggressive_driving: "bg-violet-600",
  lane_departure: "bg-fuchsia-600",
  signaled_lane_departure: "bg-purple-500",
  speeding: "bg-orange-600",
  severe_speeding: "bg-rose-700",
  following_distance: "bg-cyan-600",
  tailgating: "bg-red-700",
  fcw_warning: "bg-amber-600",
  collision_warning: "bg-orange-700",
  near_collision: "bg-red-800",
  near_pedestrian_collision: "bg-pink-700",
  object_in_lane: "bg-emerald-700",
  vru_at_risk: "bg-teal-700",
};

function eventBadgeTone(eventType: string): string {
  const tones: Record<string, string> = {
    lane_departure: "bg-amber-100 text-amber-900",
    speeding: "bg-rose-100 text-rose-900",
    following_distance: "bg-sky-100 text-sky-900",
    tailgating: "bg-orange-100 text-orange-900",
    collision_warning: "bg-red-100 text-red-900",
    fcw_warning: "bg-fuchsia-100 text-fuchsia-900",
    harsh_turn: "bg-emerald-100 text-emerald-900",
    aggressive_driving: "bg-violet-100 text-violet-900",
    severe_speeding: "bg-pink-100 text-pink-900",
    near_collision: "bg-red-100 text-red-900",
  };
  return tones[eventType] ?? "bg-slate-100 text-slate-800";
}

const FOLLOWING_VEHICLE_CLASSES = new Set(["bus", "car", "motorcycle", "truck"]);
const EGO_LANE_HORIZON_Y_RATIO = 0.5;
const EGO_LANE_BOTTOM_HALF_WIDTH_RATIO = 0.4;
const EGO_LANE_TOP_HALF_WIDTH_RATIO = 0.02;
const EGO_LANE_TOP_CENTER_SHIFT_RATIO = 0.16;
const EGO_LANE_RISK_MARGIN_RATIO = 0.1;
const MAX_ROI_STEERING_WHEEL_ANGLE_DEG = 45;
const MIN_ESTIMATED_DISTANCE_M = 4;
const MAX_ESTIMATED_DISTANCE_M = 60;
const FOLLOWING_MAX_DISTANCE_M = 35;
const FOLLOWING_HEADWAY_SEC = 1.8;

type ScoredDetection = {
  className: string;
  detection: VideoObjectDetections["frames"][number]["detections"][number];
  estimatedDistanceM: number;
  headwaySec: number | null;
  inEgoLane: boolean;
  inRiskCorridor: boolean;
  laneOffsetRatio: number;
  index: number;
};

type RetrievalMode = "full_video" | "time_series" | "event_video" | "joint";

const RETRIEVAL_MODES: Array<{ id: RetrievalMode; label: string }> = [
  { id: "full_video", label: "Full Video" },
  { id: "time_series", label: "Time Series" },
  { id: "event_video", label: "Video Window" },
  { id: "joint", label: "Joint" },
];

const EVENT_RETRIEVAL_POINT_TYPES: Record<Exclude<RetrievalMode, "full_video">, "time_series" | "event" | "multi_vector"> = {
  time_series: "time_series",
  event_video: "event",
  joint: "multi_vector",
};

const RETRIEVAL_MODE_TITLES: Record<RetrievalMode, string> = {
  full_video: "Similar Videos",
  time_series: "Similar Event Windows By Time Series",
  event_video: "Similar Event Windows By Video",
  joint: "Similar Event Windows By Joint Search",
};

function formatSeconds(value: number): string {
  return `${value.toFixed(2)}s`;
}

function isRrfMatch(match: SimilarVideoMatch): boolean {
  return Boolean(match.embedding_model?.includes("RRF"));
}

function matchScoreLabel(match: SimilarVideoMatch): string {
  return isRrfMatch(match) ? "RRF score" : "Similarity";
}

function formatMatchScore(match: SimilarVideoMatch): string {
  return isRrfMatch(match) ? match.similarity.toFixed(4) : match.similarity.toFixed(2);
}

function formatOptionalTimeRange(start?: number | null, end?: number | null): string | null {
  if (start === undefined || start === null) {
    return null;
  }
  if (end === undefined || end === null) {
    return formatSeconds(start);
  }
  return `${formatSeconds(start)} - ${formatSeconds(end)}`;
}

function formatSpeed(valueMps: number | null | undefined): string {
  if (valueMps === null || valueMps === undefined) {
    return "N/A";
  }
  const kmh = valueMps * 3.6;
  const mph = valueMps * 2.23694;
  return `${kmh.toFixed(1)} km/h (${mph.toFixed(1)} mph)`;
}

function clamp(value: number, low = 0, high = 1): number {
  if (value < low) {
    return low;
  }
  if (value > high) {
    return high;
  }
  return value;
}

function normalizeClassName(className: string): string {
  const normalized = className.trim().toLowerCase().replaceAll("-", " ").replaceAll("_", " ");
  if (normalized === "bike") {
    return "bicycle";
  }
  if (normalized === "motorbike") {
    return "motorcycle";
  }
  if (normalized === "pedestrian") {
    return "person";
  }
  return normalized;
}

function estimateDistanceMeters(bottomY: number, inputHeight: number): number {
  const bottomYRatio = clamp(bottomY / Math.max(inputHeight, 1), 0, 1);
  if (bottomYRatio <= EGO_LANE_HORIZON_Y_RATIO) {
    return MAX_ESTIMATED_DISTANCE_M;
  }
  const normalizedDepth = clamp((1 - bottomYRatio) / Math.max(1e-3, 1 - EGO_LANE_HORIZON_Y_RATIO), 0, 1);
  return MIN_ESTIMATED_DISTANCE_M + normalizedDepth ** 2 * (MAX_ESTIMATED_DISTANCE_M - MIN_ESTIMATED_DISTANCE_M);
}

function laneGeometry(inputWidth: number, inputHeight: number, steeringWheelAngle: number) {
  const horizonYPx = inputHeight * EGO_LANE_HORIZON_Y_RATIO;
  const steeringRatio = clamp(steeringWheelAngle / Math.max(MAX_ROI_STEERING_WHEEL_ANGLE_DEG, 1), -1, 1);
  const bottomCenterX = inputWidth / 2;
  const topCenterX = bottomCenterX + steeringRatio * EGO_LANE_TOP_CENTER_SHIFT_RATIO * inputWidth;
  const bottomHalfWidth = inputWidth * EGO_LANE_BOTTOM_HALF_WIDTH_RATIO * (1 + 0.12 * Math.abs(steeringRatio));
  const topHalfWidth = inputWidth * EGO_LANE_TOP_HALF_WIDTH_RATIO * (1 + 0.3 * Math.abs(steeringRatio));
  return { horizonYPx, bottomCenterX, topCenterX, bottomHalfWidth, topHalfWidth };
}

function projectIntoLane(
  centerXPx: number,
  bottomYPx: number,
  inputWidth: number,
  inputHeight: number,
  steeringWheelAngle: number,
) {
  const { horizonYPx, bottomCenterX, topCenterX, bottomHalfWidth, topHalfWidth } = laneGeometry(
    inputWidth,
    inputHeight,
    steeringWheelAngle,
  );
  if (bottomYPx < horizonYPx) {
    return { inEgoLane: false, inRiskCorridor: false, laneOffsetRatio: Number.POSITIVE_INFINITY };
  }

  const interpolation = clamp((bottomYPx - horizonYPx) / Math.max(1, inputHeight - horizonYPx), 0, 1);
  const laneCenterX = topCenterX + interpolation * (bottomCenterX - topCenterX);
  const laneHalfWidth = Math.max(1, topHalfWidth + interpolation * (bottomHalfWidth - topHalfWidth));
  const laneOffsetRatio = Math.abs(centerXPx - laneCenterX) / laneHalfWidth;
  const extraMarginPx = inputWidth * EGO_LANE_RISK_MARGIN_RATIO;
  return {
    inEgoLane: laneOffsetRatio <= 1,
    inRiskCorridor: Math.abs(centerXPx - laneCenterX) <= laneHalfWidth + extraMarginPx,
    laneOffsetRatio,
  };
}

function buildLaneRoiPoints(inputWidth: number, inputHeight: number, steeringWheelAngle: number): string {
  const { horizonYPx, bottomCenterX, topCenterX, bottomHalfWidth, topHalfWidth } = laneGeometry(
    inputWidth,
    inputHeight,
    steeringWheelAngle,
  );
  return [
    `${bottomCenterX - bottomHalfWidth},${inputHeight}`,
    `${topCenterX - topHalfWidth},${horizonYPx}`,
    `${topCenterX + topHalfWidth},${horizonYPx}`,
    `${bottomCenterX + bottomHalfWidth},${inputHeight}`,
  ].join(" ");
}

export default function ReviewPage() {
  const params = useParams<{ videoId: string }>();
  const router = useRouter();
  const videoId = params.videoId;
  const [video, setVideo] = useState<VideoRecord | null>(null);
  const [timeline, setTimeline] = useState<VideoTimeline | null>(null);
  const [events, setEvents] = useState<EventRecord[]>([]);
  const [seiFrames, setSeiFrames] = useState<SEIFrame[]>([]);
  const [objectDetections, setObjectDetections] = useState<VideoObjectDetections | null>(null);
  const [similarVideos, setSimilarVideos] = useState<SimilarVideoMatch[]>([]);
  const [similarVideosLoading, setSimilarVideosLoading] = useState(false);
  const [similarVideosError, setSimilarVideosError] = useState<string | null>(null);
  const [hasFetchedSimilarVideos, setHasFetchedSimilarVideos] = useState(false);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("full_video");
  const [lastRetrievalMode, setLastRetrievalMode] = useState<RetrievalMode>("full_video");
  const [lastRetrievalEvent, setLastRetrievalEvent] = useState<EventRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  const [videoDurationSec, setVideoDurationSec] = useState(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    let cancelled = false;

    const load = async () => {
      try {
        const [videoData, timelineData, eventData, seiFrameData, objectDetectionData] = await Promise.all([
          fetchVideo(videoId),
          fetchVideoTimeline(videoId),
          fetchVideoEvents(videoId),
          fetchVideoSeiFrames(videoId),
          fetchVideoObjectDetections(videoId),
        ]);
        if (cancelled) {
          return;
        }
        setVideo(videoData);
        setTimeline(timelineData);
        setEvents(eventData);
        setSeiFrames(seiFrameData);
        setObjectDetections(objectDetectionData);
      } catch (loadError) {
        if (!cancelled) {
          setError((loadError as Error).message);
        }
      }
    };

    load();
    return () => {
      cancelled = true;
    };
  }, [videoId]);

  const timelineFps = useMemo(() => {
    if (timeline?.fps && timeline.fps > 0) {
      return timeline.fps;
    }
    if (video?.fps && video.fps > 0) {
      return video.fps;
    }
    return 1;
  }, [timeline?.fps, video?.fps]);

  const durationSec = useMemo(() => {
    if (timeline?.duration_sec && timeline.duration_sec > 0) {
      return timeline.duration_sec;
    }
    if (videoDurationSec > 0) {
      return videoDurationSec;
    }
    return video?.duration_sec ?? 0;
  }, [timeline?.duration_sec, videoDurationSec, video?.duration_sec]);

  const maxFrame = useMemo(() => {
    if (timeline?.frame_count && timeline.frame_count > 0) {
      return timeline.frame_count;
    }
    if (durationSec > 0 && timelineFps > 0) {
      return Math.max(1, Math.round(durationSec * timelineFps));
    }
    return 1;
  }, [timeline?.frame_count, durationSec, timelineFps]);

  const currentFrame = useMemo(
    () => Math.max(0, Math.min(maxFrame, Math.round(currentTimeSec * timelineFps))),
    [currentTimeSec, maxFrame, timelineFps],
  );
  const playheadPct = useMemo(() => (maxFrame > 0 ? (currentFrame / maxFrame) * 100 : 0), [currentFrame, maxFrame]);
  const currentSeiFrame = useMemo(() => {
    if (seiFrames.length === 0) {
      return null;
    }
    let nearest = seiFrames[0];
    let bestDistance = Math.abs(nearest.frame_seq_no - currentFrame);
    for (const frame of seiFrames) {
      const distance = Math.abs(frame.frame_seq_no - currentFrame);
      if (distance < bestDistance) {
        nearest = frame;
        bestDistance = distance;
      }
      if (distance === 0) {
        break;
      }
    }
    return nearest;
  }, [seiFrames, currentFrame]);

  const currentDetectionFrame = useMemo(() => {
    const frames = objectDetections?.frames ?? [];
    if (frames.length === 0) {
      return null;
    }

    let nearest = frames[0];
    let bestDistance = Math.abs(nearest.frame_seq_no - currentFrame);
    for (const frame of frames) {
      const distance = Math.abs(frame.frame_seq_no - currentFrame);
      if (distance < bestDistance) {
        nearest = frame;
        bestDistance = distance;
      }
      if (distance === 0) {
        break;
      }
    }

    const maxOverlayDistance = Math.max(1, Math.floor((objectDetections?.sample_interval_frames ?? 1) / 2));
    if (bestDistance > maxOverlayDistance) {
      return null;
    }

    return nearest;
  }, [currentFrame, objectDetections]);

  const scoredDetections = useMemo<ScoredDetection[]>(() => {
    if (!currentDetectionFrame || !objectDetections || !currentSeiFrame) {
      return [];
    }

    const inputWidth = Math.max(objectDetections.input_width, 1);
    const inputHeight = Math.max(objectDetections.input_height, 1);
    return currentDetectionFrame.detections
      .map((detection, index) => {
        const centerXPx = (detection.x1 + detection.x2) / 2;
        const bottomYPx = detection.y2;
        const projection = projectIntoLane(
          centerXPx,
          bottomYPx,
          inputWidth,
          inputHeight,
          currentSeiFrame.steering_wheel_angle,
        );
        const estimatedDistanceM = estimateDistanceMeters(bottomYPx, inputHeight);
        return {
          className: normalizeClassName(detection.class_name),
          detection,
          estimatedDistanceM,
          headwaySec:
            currentSeiFrame.vehicle_speed_mps > 3
              ? estimatedDistanceM / Math.max(currentSeiFrame.vehicle_speed_mps, 0.1)
              : null,
          inEgoLane: projection.inEgoLane,
          inRiskCorridor: projection.inRiskCorridor,
          laneOffsetRatio: projection.laneOffsetRatio,
          index,
        };
      })
      .sort((left, right) => left.estimatedDistanceM - right.estimatedDistanceM);
  }, [currentDetectionFrame, currentSeiFrame, objectDetections]);

  const highlightedLeadVehicle = useMemo(() => {
    return (
      scoredDetections.find(
        (detection) =>
          FOLLOWING_VEHICLE_CLASSES.has(detection.className) &&
          detection.inEgoLane &&
          detection.estimatedDistanceM <= FOLLOWING_MAX_DISTANCE_M &&
          (detection.headwaySec ?? Number.POSITIVE_INFINITY) < FOLLOWING_HEADWAY_SEC,
      ) ?? null
    );
  }, [scoredDetections]);

  const retrievalAnchorEvent = useMemo(() => {
    if (events.length === 0) {
      return null;
    }

    const activeEvent = events.find(
      (event) => currentTimeSec >= event.start_time_sec && currentTimeSec <= event.end_time_sec,
    );
    if (activeEvent) {
      return activeEvent;
    }

    let nearest = events[0];
    let nearestDistance = Number.POSITIVE_INFINITY;
    for (const event of events) {
      const distance =
        currentTimeSec < event.start_time_sec
          ? event.start_time_sec - currentTimeSec
          : Math.max(0, currentTimeSec - event.end_time_sec);
      if (distance < nearestDistance) {
        nearest = event;
        nearestDistance = distance;
      }
    }
    return nearest;
  }, [currentTimeSec, events]);

  const egoLaneRoiPoints = useMemo(() => {
    if (!objectDetections || !currentSeiFrame) {
      return null;
    }
    return buildLaneRoiPoints(
      Math.max(objectDetections.input_width, 1),
      Math.max(objectDetections.input_height, 1),
      currentSeiFrame.steering_wheel_angle,
    );
  }, [currentSeiFrame, objectDetections]);

  const currentDetectionCount = scoredDetections.length;

  const syncCurrentTime = () => {
    if (videoRef.current) {
      setCurrentTimeSec(videoRef.current.currentTime);
    }
  };

  const syncDuration = () => {
    if (videoRef.current) {
      const duration = Number.isFinite(videoRef.current.duration) ? videoRef.current.duration : 0;
      setVideoDurationSec(duration);
    }
  };

  const seekToFrame = (frame: number) => {
    const targetFrame = Math.max(0, frame);
    const targetTime = targetFrame / Math.max(timelineFps, 1);
    if (videoRef.current) {
      videoRef.current.currentTime = targetTime;
    }
    setCurrentTimeSec(targetTime);
  };

  const loadSimilarVideos = async () => {
    try {
      setSimilarVideosLoading(true);
      setSimilarVideosError(null);
      const mode = retrievalMode;
      const anchorEvent = mode === "full_video" ? null : retrievalAnchorEvent;
      if (mode !== "full_video" && !anchorEvent) {
        throw new Error("No event window is available for event-level retrieval.");
      }
      const matches =
        mode === "full_video"
          ? await fetchSimilarVideos(videoId, 8)
          : await fetchSimilarEventWindows(
              {
                video_id: videoId,
                event_id: anchorEvent?.event_id,
                point_type: EVENT_RETRIEVAL_POINT_TYPES[mode],
              },
              8,
            );
      setSimilarVideos(matches);
      setLastRetrievalMode(mode);
      setLastRetrievalEvent(anchorEvent);
      setHasFetchedSimilarVideos(true);
    } catch (loadError) {
      setSimilarVideos([]);
      setSimilarVideosError((loadError as Error).message);
      setHasFetchedSimilarVideos(true);
    } finally {
      setSimilarVideosLoading(false);
    }
  };

  return (
    <PageShell title="Review Video">
      <p className="text-sm text-slate-700">Video ID: {videoId}</p>
      {error ? <p className="mt-3 text-sm text-red-600">{error}</p> : null}

      <div className="mt-4 rounded border border-slate-200 bg-white p-4">
        <div className="relative">
          {video?.has_video_asset === false ? (
            <div
              className="flex aspect-video items-center justify-center rounded border border-dashed border-slate-300 bg-slate-50 text-center text-sm text-slate-600"
              data-testid="review-video-placeholder"
            >
              Imported review JSON preview. The original video asset is not available in this workspace.
            </div>
          ) : (
            <video
              ref={videoRef}
              className="block w-full rounded border border-slate-200"
              controls
              preload="metadata"
              src={videoAssetUrl(videoId)}
              onLoadedMetadata={syncDuration}
              onDurationChange={syncDuration}
              onTimeUpdate={syncCurrentTime}
              onSeeked={syncCurrentTime}
              data-testid="review-video"
            />
          )}
          <div className="pointer-events-none absolute inset-0 overflow-hidden rounded">
            {objectDetections && egoLaneRoiPoints ? (
              <svg
                className="absolute inset-0 h-full w-full"
                viewBox={`0 0 ${Math.max(objectDetections.input_width, 1)} ${Math.max(objectDetections.input_height, 1)}`}
                preserveAspectRatio="none"
                aria-label="Ego lane region of interest"
                data-testid="ego-lane-roi"
              >
                <polygon
                  points={egoLaneRoiPoints}
                  fill="rgba(8, 145, 178, 0.12)"
                  stroke="#0891b2"
                  strokeWidth="2"
                  strokeDasharray="10 6"
                />
              </svg>
            ) : null}
            {scoredDetections.map((scoredDetection) => {
              const { detection } = scoredDetection;
              const inputWidth = Math.max(objectDetections?.input_width ?? 640, 1);
              const inputHeight = Math.max(objectDetections?.input_height ?? 480, 1);
              const width = Math.max(0, detection.x2 - detection.x1);
              const height = Math.max(0, detection.y2 - detection.y1);
              const isHighlightedLeadVehicle = highlightedLeadVehicle?.index === scoredDetection.index;

              return (
                <div
                  key={`${currentDetectionFrame?.frame_seq_no ?? currentFrame}-${detection.class_name}-${scoredDetection.index}`}
                  className={`absolute border-2 ${
                    isHighlightedLeadVehicle ? "border-amber-400 bg-amber-300/15" : "border-lime-400 bg-lime-400/10"
                  }`}
                  style={{
                    left: `${(detection.x1 / inputWidth) * 100}%`,
                    top: `${(detection.y1 / inputHeight) * 100}%`,
                    width: `${(width / inputWidth) * 100}%`,
                    height: `${(height / inputHeight) * 100}%`,
                  }}
                  data-testid="detection-overlay-box"
                  aria-label={`${detection.class_name} estimated distance ${scoredDetection.estimatedDistanceM.toFixed(1)} meters`}
                >
                  <span
                    className={`absolute left-0 top-0 -translate-y-full rounded px-1 py-0.5 text-[10px] font-semibold text-slate-950 ${
                      isHighlightedLeadVehicle ? "bg-amber-400" : "bg-lime-400"
                    }`}
                  >
                    {isHighlightedLeadVehicle ? "Lead " : ""}
                    {detection.class_name} {scoredDetection.estimatedDistanceM.toFixed(1)}m
                  </span>
                </div>
              );
            })}
          </div>
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <div
            className="inline-flex overflow-hidden rounded border border-slate-300"
            role="group"
            aria-label="Retrieval mode"
          >
            {RETRIEVAL_MODES.map((mode) => {
              const isSelected = retrievalMode === mode.id;
              const isEventMode = mode.id !== "full_video";
              return (
                <button
                  key={mode.id}
                  type="button"
                  className={`border-r border-slate-300 px-3 py-1 text-sm transition last:border-r-0 disabled:cursor-not-allowed disabled:opacity-50 ${
                    isSelected ? "bg-slate-900 text-white" : "bg-white text-slate-700 hover:bg-slate-50"
                  }`}
                  onClick={() => setRetrievalMode(mode.id)}
                  disabled={similarVideosLoading || (isEventMode && !retrievalAnchorEvent)}
                  aria-pressed={isSelected}
                >
                  {mode.label}
                </button>
              );
            })}
          </div>
          <button
            className="rounded border border-slate-300 px-3 py-1 text-sm transition hover:border-slate-400 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
            type="button"
            onClick={() => {
              void loadSimilarVideos();
            }}
            disabled={similarVideosLoading || (retrievalMode !== "full_video" && !retrievalAnchorEvent)}
          >
            {similarVideosLoading ? "Retrieving..." : "Retrieve Similar Videos"}
          </button>
        </div>
        {retrievalMode !== "full_video" && retrievalAnchorEvent ? (
          <p className="mt-2 text-xs text-slate-600">
            Query event: {retrievalAnchorEvent.event_type} | {formatSeconds(retrievalAnchorEvent.start_time_sec)} -{" "}
            {formatSeconds(retrievalAnchorEvent.end_time_sec)}
          </p>
        ) : null}
        <p className="mt-2 text-xs text-slate-600">
          YOLO26 overlay: model {objectDetections?.model_name ?? "N/A"} | dtype {objectDetections?.inference_dtype ?? "N/A"} |
          {" "}sample every {objectDetections?.sample_interval_frames ?? "N/A"} frames | sampled FPS{" "}
          {objectDetections ? objectDetections.sampled_fps.toFixed(2) : "N/A"} | current sampled frame{" "}
          {currentDetectionFrame?.frame_seq_no ?? "N/A"} | displayed detections: {currentDetectionCount}
        </p>
      </div>

      <div className="mt-4 rounded border border-slate-200 bg-white p-4">
        <h2 className="text-sm font-semibold text-slate-900">{RETRIEVAL_MODE_TITLES[lastRetrievalMode]}</h2>
        {hasFetchedSimilarVideos && lastRetrievalMode !== "full_video" && lastRetrievalEvent ? (
          <p className="mt-1 text-xs text-slate-600">
            Query event: {lastRetrievalEvent.event_type} | {formatSeconds(lastRetrievalEvent.start_time_sec)} -{" "}
            {formatSeconds(lastRetrievalEvent.end_time_sec)}
          </p>
        ) : null}
        {!hasFetchedSimilarVideos && !similarVideosLoading ? (
          <p className="mt-2 text-sm text-slate-600">
            Use the retrieve button above to find the closest processed videos in the embedding index.
          </p>
        ) : null}
        {similarVideosLoading ? <p className="mt-2 text-sm text-slate-600">Searching the retrieval index...</p> : null}
        {similarVideosError ? <p className="mt-2 text-sm text-red-600">{similarVideosError}</p> : null}
        {hasFetchedSimilarVideos && !similarVideosLoading && !similarVideosError && similarVideos.length === 0 ? (
          <p className="mt-2 text-sm text-slate-600">No similar processed videos were found for this review.</p>
        ) : null}
        {similarVideos.length > 0 ? (
          <div className="mt-3 grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {similarVideos.map((match) => (
              <button
                key={match.video_id}
                type="button"
                onClick={() => router.push(`/review/${match.video_id}`)}
                className="rounded border border-slate-200 bg-slate-50 p-3 text-left transition hover:border-slate-400 hover:bg-white focus:outline-none focus:ring-2 focus:ring-slate-400"
              >
                {match.has_thumbnail_asset ? (
                  <img
                    alt={match.source_filename}
                    className="h-36 w-full rounded border border-slate-200 object-cover"
                    src={videoThumbnailUrl(match.video_id)}
                  />
                ) : (
                  <div className="flex h-36 w-full items-center justify-center rounded border border-slate-200 bg-slate-100 text-sm text-slate-600">
                    No thumbnail
                  </div>
                )}
                <p className="mt-3 truncate text-sm font-semibold text-slate-900">{match.source_filename}</p>
                <p className="mt-1 text-xs text-slate-600">
                  {matchScoreLabel(match)}: {formatMatchScore(match)}
                </p>
                {formatOptionalTimeRange(match.start_time_sec, match.end_time_sec) ? (
                  <p className="mt-1 text-xs font-medium text-slate-700">
                    Matched window: {formatOptionalTimeRange(match.start_time_sec, match.end_time_sec)}
                  </p>
                ) : null}
                <div className="mt-2 flex flex-wrap gap-2">
                  {match.major_events.slice(0, 3).map((event) => (
                    <span
                      key={event.event_id}
                      className={`rounded-full px-2 py-1 text-[11px] font-medium ${eventBadgeTone(event.event_type)}`}
                    >
                      {event.event_type}
                    </span>
                  ))}
                </div>
                <ul className="mt-3 space-y-1 text-xs text-slate-600">
                  {match.major_events.slice(0, 2).map((event) => (
                    <li key={`${match.video_id}-${event.event_id}`} className="line-clamp-2">
                      <span className="font-medium text-slate-700">
                        {formatOptionalTimeRange(event.start_time_sec, event.end_time_sec)}
                      </span>
                      {" "}
                      {event.summary}
                    </li>
                  ))}
                </ul>
              </button>
            ))}
          </div>
        ) : null}
      </div>

      <div className="mt-4 rounded border border-slate-200 bg-white p-4">
        <h2 className="text-sm font-semibold text-slate-900">Timeline</h2>
        <div className="mt-3 h-8 w-full overflow-visible rounded bg-slate-100">
          <div className="relative h-8 w-full">
            {timeline?.events.map((event) => {
              const startPct = (event.start_frame / maxFrame) * 100;
              const widthPct = Math.max(1, ((event.end_frame - event.start_frame + 1) / maxFrame) * 100);
              const color = EVENT_COLORS[event.event_type] ?? "bg-slate-600";
              const tooltipLabel = `${event.event_type} | start: ${formatSeconds(event.start_time_sec)} | end: ${formatSeconds(event.end_time_sec)}`;

              return (
                <div
                  key={event.event_id}
                  className={`group absolute top-1 h-6 rounded ${color}`}
                  style={{ left: `${startPct}%`, width: `${widthPct}%` }}
                  title={tooltipLabel}
                  aria-label={tooltipLabel}
                >
                  <div className="pointer-events-none absolute -top-10 left-1/2 z-20 hidden -translate-x-1/2 whitespace-nowrap rounded bg-slate-900 px-2 py-1 text-xs text-white shadow-lg group-hover:block">
                    {event.event_type} | {formatSeconds(event.start_time_sec)} - {formatSeconds(event.end_time_sec)}
                  </div>
                </div>
              );
            })}
            <div
              className="pointer-events-none absolute inset-y-0 z-30"
              style={{ left: `${Math.max(0, Math.min(100, playheadPct))}%` }}
              aria-label={`Current frame ${currentFrame}`}
            >
              <div className="h-full w-0.5 -translate-x-1/2 bg-slate-900" />
            </div>
          </div>
        </div>
        <p className="mt-2 text-xs text-slate-600">
          Frame range: 0 - {timeline?.frame_count ?? 0} | FPS: {timelineFps} | Duration: {durationSec.toFixed(2)}s | Current:{" "}
          {formatSeconds(currentTimeSec)} (frame {currentFrame})
        </p>
      </div>

      <div className="mt-4 rounded border border-slate-200 bg-white p-4">
        <h2 className="text-sm font-semibold text-slate-900">Current Telemetry</h2>
        <p className="mt-2 text-sm text-slate-700">
          Current ego speed: <span className="font-medium">{formatSpeed(currentSeiFrame?.vehicle_speed_mps)}</span>
        </p>
        <p className="mt-1 text-sm text-slate-700">
          Current speed limit: <span className="font-medium">{formatSpeed(currentSeiFrame?.speed_limit_mps)}</span>
        </p>
        <p className="mt-1 text-sm text-slate-700">
          Current sampled detections:{" "}
          <span className="font-medium">
            {currentDetectionCount > 0
              ? scoredDetections
                  .map((detection) => `${detection.detection.class_name} ${detection.estimatedDistanceM.toFixed(1)}m`)
                  .join(", ")
              : "None in current sampled frame"}
          </span>
        </p>
        <p className="mt-1 text-sm text-slate-700">
          Highlighted in-lane lead vehicle:{" "}
          <span className="font-medium">
            {highlightedLeadVehicle
              ? `${highlightedLeadVehicle.detection.class_name} ${highlightedLeadVehicle.estimatedDistanceM.toFixed(1)}m`
              : "None"}
          </span>
        </p>
      </div>

      <div className="mt-4 rounded border border-slate-200 bg-white p-4">
        <h2 className="text-sm font-semibold text-slate-900">Filmstrip (Event Segments)</h2>
        <div className="mt-3 flex gap-3 overflow-x-auto pb-2">
          {events.length === 0 ? (
            <p className="text-sm text-slate-600">No events detected yet.</p>
          ) : (
            events.map((event) => (
              <button
                key={event.event_id}
                type="button"
                onClick={() => seekToFrame(event.start_frame)}
                className="min-w-[240px] rounded border border-slate-200 bg-slate-50 p-3 text-left transition hover:border-slate-400 hover:bg-white focus:outline-none focus:ring-2 focus:ring-slate-400"
                aria-label={`Jump to ${event.event_type} start frame ${event.start_frame}`}
              >
                <p className="text-sm font-medium text-slate-900">{event.event_type}</p>
                <p className="mt-1 text-xs text-slate-600">
                  Frames {event.start_frame} - {event.end_frame}
                </p>
                <p className="text-xs text-slate-600">
                  Time {event.start_time_sec.toFixed(2)}s - {event.end_time_sec.toFixed(2)}s
                </p>
                <p className="mt-2 text-xs font-medium text-sky-700">Click to jump to frame {event.start_frame}</p>
              </button>
            ))
          )}
        </div>
      </div>

      <div className="mt-4 rounded border border-slate-200 bg-white p-4">
        <h2 className="text-sm font-semibold text-slate-900">Event Evidence</h2>
        {events.length === 0 ? (
          <p className="mt-2 text-sm text-slate-600">No event evidence available yet.</p>
        ) : (
          <ul className="mt-2 space-y-3">
            {events.map((event) => (
              <li key={event.event_id} className="rounded border border-slate-200 p-3">
                <p className="text-sm font-semibold text-slate-900">{event.event_type}</p>
                <p className="text-xs text-slate-600">
                  Start/End Frame: {event.start_frame} / {event.end_frame}
                </p>
                <p className="text-xs text-slate-600">
                  Confidence: {event.confidence.toFixed(2)} | Severity: {event.severity}
                </p>
                <p className="mt-1 text-sm text-slate-700">{event.summary}</p>
                <pre className="mt-2 overflow-x-auto rounded bg-slate-100 p-2 text-xs text-slate-700">
                  {JSON.stringify(event.numeric_evidence, null, 2)}
                </pre>
              </li>
            ))}
          </ul>
        )}
      </div>
    </PageShell>
  );
}
