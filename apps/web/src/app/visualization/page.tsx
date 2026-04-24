"use client";
/* eslint-disable @next/next/no-img-element */

import {
  startTransition,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type WheelEvent as ReactWheelEvent,
} from "react";
import { useRouter } from "next/navigation";
import type { EmbeddingVisualizationLabel, EmbeddingVisualizationPoint, SimilarVideoMatch } from "@fast-scenario/schemas";

import { PageShell } from "@/components/page-shell";
import { fetchEmbeddingVisualization, fetchSimilarVideos, videoThumbnailUrl } from "@/lib/api-client";

const MAP_WIDTH = 1440;
const MAP_HEIGHT = 920;
const MAP_PADDING = 108;
const VIEWPORT_MARGIN = 48;
const MIN_ZOOM = 0.35;
const MAX_ZOOM = 5;
const PAN_OVERSCROLL = 180;
const POINT_RADIUS = 8;
const LABEL_HEIGHT = 32;
const HOVER_CARD_WIDTH = 300;
const HOVER_CARD_HEIGHT = 212;

const EVENT_PALETTE: Record<string, { dot: string; ring: string; fill: string; labelBg: string; labelBorder: string }> = {
  baseline_driving: {
    dot: "#64748b",
    ring: "rgba(100, 116, 139, 0.24)",
    fill: "rgba(148, 163, 184, 0.14)",
    labelBg: "rgba(241, 245, 249, 0.92)",
    labelBorder: "rgba(100, 116, 139, 0.26)",
  },
  harsh_brake: {
    dot: "#1d4ed8",
    ring: "rgba(29, 78, 216, 0.24)",
    fill: "rgba(96, 165, 250, 0.14)",
    labelBg: "rgba(219, 234, 254, 0.92)",
    labelBorder: "rgba(29, 78, 216, 0.26)",
  },
  harsh_accel: {
    dot: "#0f766e",
    ring: "rgba(15, 118, 110, 0.24)",
    fill: "rgba(45, 212, 191, 0.14)",
    labelBg: "rgba(204, 251, 241, 0.92)",
    labelBorder: "rgba(15, 118, 110, 0.26)",
  },
  harsh_turn: {
    dot: "#16a34a",
    ring: "rgba(22, 163, 74, 0.24)",
    fill: "rgba(74, 222, 128, 0.14)",
    labelBg: "rgba(220, 252, 231, 0.92)",
    labelBorder: "rgba(22, 163, 74, 0.26)",
  },
  aggressive_driving: {
    dot: "#7c3aed",
    ring: "rgba(124, 58, 237, 0.24)",
    fill: "rgba(196, 181, 253, 0.14)",
    labelBg: "rgba(237, 233, 254, 0.92)",
    labelBorder: "rgba(124, 58, 237, 0.26)",
  },
  lane_departure: {
    dot: "#d97706",
    ring: "rgba(217, 119, 6, 0.24)",
    fill: "rgba(251, 191, 36, 0.14)",
    labelBg: "rgba(254, 243, 199, 0.92)",
    labelBorder: "rgba(217, 119, 6, 0.26)",
  },
  signaled_lane_departure: {
    dot: "#f59e0b",
    ring: "rgba(245, 158, 11, 0.24)",
    fill: "rgba(253, 224, 71, 0.14)",
    labelBg: "rgba(254, 249, 195, 0.92)",
    labelBorder: "rgba(245, 158, 11, 0.26)",
  },
  speeding: {
    dot: "#dc2626",
    ring: "rgba(220, 38, 38, 0.24)",
    fill: "rgba(248, 113, 113, 0.14)",
    labelBg: "rgba(254, 226, 226, 0.92)",
    labelBorder: "rgba(220, 38, 38, 0.26)",
  },
  severe_speeding: {
    dot: "#e11d48",
    ring: "rgba(225, 29, 72, 0.24)",
    fill: "rgba(244, 63, 94, 0.14)",
    labelBg: "rgba(255, 228, 230, 0.92)",
    labelBorder: "rgba(225, 29, 72, 0.26)",
  },
  following_distance: {
    dot: "#0284c7",
    ring: "rgba(2, 132, 199, 0.24)",
    fill: "rgba(56, 189, 248, 0.14)",
    labelBg: "rgba(224, 242, 254, 0.92)",
    labelBorder: "rgba(2, 132, 199, 0.26)",
  },
  tailgating: {
    dot: "#f97316",
    ring: "rgba(249, 115, 22, 0.24)",
    fill: "rgba(251, 146, 60, 0.14)",
    labelBg: "rgba(255, 237, 213, 0.92)",
    labelBorder: "rgba(249, 115, 22, 0.26)",
  },
  fcw_warning: {
    dot: "#9333ea",
    ring: "rgba(147, 51, 234, 0.24)",
    fill: "rgba(192, 132, 252, 0.14)",
    labelBg: "rgba(243, 232, 255, 0.92)",
    labelBorder: "rgba(147, 51, 234, 0.26)",
  },
  collision_warning: {
    dot: "#b91c1c",
    ring: "rgba(185, 28, 28, 0.24)",
    fill: "rgba(239, 68, 68, 0.14)",
    labelBg: "rgba(254, 226, 226, 0.92)",
    labelBorder: "rgba(185, 28, 28, 0.26)",
  },
  near_collision: {
    dot: "#991b1b",
    ring: "rgba(153, 27, 27, 0.24)",
    fill: "rgba(220, 38, 38, 0.14)",
    labelBg: "rgba(254, 226, 226, 0.92)",
    labelBorder: "rgba(153, 27, 27, 0.26)",
  },
  near_pedestrian_collision: {
    dot: "#db2777",
    ring: "rgba(219, 39, 119, 0.24)",
    fill: "rgba(244, 114, 182, 0.14)",
    labelBg: "rgba(252, 231, 243, 0.92)",
    labelBorder: "rgba(219, 39, 119, 0.26)",
  },
  object_in_lane: {
    dot: "#65a30d",
    ring: "rgba(101, 163, 13, 0.24)",
    fill: "rgba(163, 230, 53, 0.14)",
    labelBg: "rgba(236, 252, 203, 0.92)",
    labelBorder: "rgba(101, 163, 13, 0.26)",
  },
  vru_at_risk: {
    dot: "#0891b2",
    ring: "rgba(8, 145, 178, 0.24)",
    fill: "rgba(34, 211, 238, 0.14)",
    labelBg: "rgba(207, 250, 254, 0.92)",
    labelBorder: "rgba(8, 145, 178, 0.26)",
  },
};

type CameraState = {
  scale: number;
  offsetX: number;
  offsetY: number;
};

type ViewportSize = {
  width: number;
  height: number;
};

type DragState = {
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startOffsetX: number;
  startOffsetY: number;
  startScale: number;
};

type ContentBounds = {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
};

type ScreenPosition = {
  x: number;
  y: number;
};

type EventRegion = {
  eventType: string;
  label: string;
  centerX: number;
  centerY: number;
  radius: number;
  pointCount: number;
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

function displayEventLabel(eventType: string): string {
  return eventType.replaceAll("_", " ").replace(/\b\w/g, (match) => match.toUpperCase());
}

function eventPalette(eventType: string) {
  return EVENT_PALETTE[eventType] ?? EVENT_PALETTE.baseline_driving;
}

function primaryEventType(point: EmbeddingVisualizationPoint): string {
  return point.dominant_event_types[0] ?? point.major_events[0]?.event_type ?? point.all_tags[0] ?? "baseline_driving";
}

function clampNumber(value: number, min: number, max: number): number {
  if (value < min) {
    return min;
  }
  if (value > max) {
    return max;
  }
  return value;
}

function normalizePositions(values: number[], size: number): (value: number) => number {
  if (values.length === 0) {
    return () => size / 2;
  }

  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const span = maximum - minimum;
  if (!Number.isFinite(span) || span < 1e-6) {
    return () => size / 2;
  }

  return (value: number) => {
    const normalized = (value - minimum) / span;
    return MAP_PADDING + normalized * Math.max(size - MAP_PADDING * 2, 1);
  };
}

function pointMatchesFilter(point: EmbeddingVisualizationPoint, filter: string | null): boolean {
  if (!filter) {
    return true;
  }

  if (point.dominant_event_types.includes(filter) || point.all_tags.includes(filter)) {
    return true;
  }
  return point.major_events.some((event) => event.event_type === filter);
}

function estimateLabelWidth(label: string): number {
  return Math.max(168, Math.min(320, label.length * 9.2));
}

function buildContentBounds(
  points: EmbeddingVisualizationPoint[],
  eventRegions: EventRegion[],
  xScale: (value: number) => number,
  yScale: (value: number) => number,
): ContentBounds {
  if (points.length === 0 && eventRegions.length === 0) {
    return { minX: 0, maxX: MAP_WIDTH, minY: 0, maxY: MAP_HEIGHT };
  }

  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;

  for (const point of points) {
    const centerX = xScale(point.x);
    const centerY = yScale(point.y);
    minX = Math.min(minX, centerX - POINT_RADIUS * 2);
    maxX = Math.max(maxX, centerX + POINT_RADIUS * 2);
    minY = Math.min(minY, centerY - POINT_RADIUS * 2);
    maxY = Math.max(maxY, centerY + POINT_RADIUS * 2);
  }

  for (const region of eventRegions) {
    const centerX = region.centerX;
    const centerY = region.centerY;
    const labelWidth = estimateLabelWidth(region.label);
    minX = Math.min(minX, centerX - region.radius, centerX - labelWidth / 2);
    maxX = Math.max(maxX, centerX + region.radius, centerX + labelWidth / 2);
    minY = Math.min(minY, centerY - region.radius, centerY - LABEL_HEIGHT / 2);
    maxY = Math.max(maxY, centerY + region.radius, centerY + LABEL_HEIGHT / 2);
  }

  return { minX, maxX, minY, maxY };
}

function buildEventRegions(
  points: EmbeddingVisualizationPoint[],
  xScale: (value: number) => number,
  yScale: (value: number) => number,
): EventRegion[] {
  const grouped = new Map<string, ScreenPosition[]>();

  for (const point of points) {
    const eventType = primaryEventType(point);
    const positions = grouped.get(eventType) ?? [];
    positions.push({ x: xScale(point.x), y: yScale(point.y) });
    grouped.set(eventType, positions);
  }

  return Array.from(grouped.entries())
    .map(([eventType, positions]) => {
      const centerX = positions.reduce((sum, position) => sum + position.x, 0) / positions.length;
      const centerY = positions.reduce((sum, position) => sum + position.y, 0) / positions.length;
      const maxDistance = positions.reduce((maximum, position) => {
        const distance = Math.hypot(position.x - centerX, position.y - centerY);
        return Math.max(maximum, distance);
      }, 0);

      return {
        eventType,
        label: displayEventLabel(eventType),
        centerX,
        centerY,
        radius: Math.max(64, maxDistance + 28 + Math.min(42, Math.sqrt(positions.length) * 5)),
        pointCount: positions.length,
      };
    })
    .sort((left, right) => right.pointCount - left.pointCount);
}

function fitCameraToBounds(bounds: ContentBounds, viewportSize: ViewportSize): CameraState {
  const boundsWidth = Math.max(bounds.maxX - bounds.minX, 1);
  const boundsHeight = Math.max(bounds.maxY - bounds.minY, 1);
  const fitWidth = Math.max(viewportSize.width - VIEWPORT_MARGIN * 2, 1);
  const fitHeight = Math.max(viewportSize.height - VIEWPORT_MARGIN * 2, 1);
  const scale = clampNumber(Math.min(fitWidth / boundsWidth, fitHeight / boundsHeight), MIN_ZOOM, MAX_ZOOM);
  const centerX = (bounds.minX + bounds.maxX) / 2;
  const centerY = (bounds.minY + bounds.maxY) / 2;

  return {
    scale,
    offsetX: viewportSize.width / 2 - centerX * scale,
    offsetY: viewportSize.height / 2 - centerY * scale,
  };
}

function constrainCamera(camera: CameraState, viewportSize: ViewportSize): CameraState {
  const scaledWidth = MAP_WIDTH * camera.scale;
  const scaledHeight = MAP_HEIGHT * camera.scale;

  let offsetX = camera.offsetX;
  let offsetY = camera.offsetY;

  if (scaledWidth <= viewportSize.width) {
    const centeredX = (viewportSize.width - scaledWidth) / 2;
    offsetX = clampNumber(offsetX, centeredX - PAN_OVERSCROLL, centeredX + PAN_OVERSCROLL);
  } else {
    offsetX = clampNumber(offsetX, viewportSize.width - scaledWidth - PAN_OVERSCROLL, PAN_OVERSCROLL);
  }

  if (scaledHeight <= viewportSize.height) {
    const centeredY = (viewportSize.height - scaledHeight) / 2;
    offsetY = clampNumber(offsetY, centeredY - PAN_OVERSCROLL, centeredY + PAN_OVERSCROLL);
  } else {
    offsetY = clampNumber(offsetY, viewportSize.height - scaledHeight - PAN_OVERSCROLL, PAN_OVERSCROLL);
  }

  return {
    scale: clampNumber(camera.scale, MIN_ZOOM, MAX_ZOOM),
    offsetX,
    offsetY,
  };
}

function projectToScreen(worldX: number, worldY: number, camera: CameraState): ScreenPosition {
  return {
    x: worldX * camera.scale + camera.offsetX,
    y: worldY * camera.scale + camera.offsetY,
  };
}

function previewPosition(point: ScreenPosition, viewportSize: ViewportSize): ScreenPosition {
  return {
    x: clampNumber(point.x + 18, 16, Math.max(16, viewportSize.width - HOVER_CARD_WIDTH - 16)),
    y: clampNumber(point.y - HOVER_CARD_HEIGHT / 2, 16, Math.max(16, viewportSize.height - HOVER_CARD_HEIGHT - 16)),
  };
}

export default function VisualizationPage() {
  const router = useRouter();
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const cameraRef = useRef<CameraState>({
    scale: 1,
    offsetX: 0,
    offsetY: 0,
  });
  const dragStateRef = useRef<DragState | null>(null);
  const dragMovedRef = useRef(false);
  const suppressPointClickRef = useRef(false);

  const [points, setPoints] = useState<EmbeddingVisualizationPoint[]>([]);
  const [labels, setLabels] = useState<EmbeddingVisualizationLabel[]>([]);
  const [embeddingVersion, setEmbeddingVersion] = useState("");
  const [selectedVideoId, setSelectedVideoId] = useState<string | null>(null);
  const [hoveredVideoId, setHoveredVideoId] = useState<string | null>(null);
  const [selectedFilter, setSelectedFilter] = useState<string | null>(null);
  const [neighbors, setNeighbors] = useState<SimilarVideoMatch[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [viewportSize, setViewportSize] = useState<ViewportSize>({ width: MAP_WIDTH, height: MAP_HEIGHT });
  const [camera, setCamera] = useState<CameraState>(() =>
    fitCameraToBounds({ minX: 0, maxX: MAP_WIDTH, minY: 0, maxY: MAP_HEIGHT }, { width: MAP_WIDTH, height: MAP_HEIGHT }),
  );
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    cameraRef.current = camera;
  }, [camera]);

  useEffect(() => {
    let cancelled = false;

    const load = async () => {
      try {
        setLoading(true);
        setError(null);
        const response = await fetchEmbeddingVisualization();
        if (cancelled) {
          return;
        }
        setPoints(response.points);
        setLabels(response.labels);
        setEmbeddingVersion(response.embedding_version);
        setSelectedVideoId((current) => current ?? response.points[0]?.video_id ?? null);
      } catch (loadError) {
        if (!cancelled) {
          setError((loadError as Error).message);
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };

    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  const filteredPoints = useMemo(
    () => points.filter((point) => pointMatchesFilter(point, selectedFilter)),
    [points, selectedFilter],
  );
  const deferredPoints = useDeferredValue(filteredPoints);

  useEffect(() => {
    if (deferredPoints.length === 0) {
      setSelectedVideoId(null);
      setHoveredVideoId(null);
      return;
    }

    if (!selectedVideoId || !deferredPoints.some((point) => point.video_id === selectedVideoId)) {
      setSelectedVideoId(deferredPoints[0].video_id);
    }
    if (hoveredVideoId && !deferredPoints.some((point) => point.video_id === hoveredVideoId)) {
      setHoveredVideoId(null);
    }
  }, [deferredPoints, hoveredVideoId, selectedVideoId]);

  const selectedPoint = useMemo(
    () => deferredPoints.find((point) => point.video_id === selectedVideoId) ?? null,
    [deferredPoints, selectedVideoId],
  );
  const hoveredPoint = useMemo(
    () => deferredPoints.find((point) => point.video_id === hoveredVideoId) ?? null,
    [deferredPoints, hoveredVideoId],
  );

  useEffect(() => {
    if (!selectedPoint) {
      setNeighbors([]);
      return;
    }

    let cancelled = false;
    const loadNeighbors = async () => {
      try {
        const response = await fetchSimilarVideos(selectedPoint.video_id, 8);
        if (!cancelled) {
          setNeighbors(response);
        }
      } catch {
        if (!cancelled) {
          setNeighbors([]);
        }
      }
    };

    void loadNeighbors();
    return () => {
      cancelled = true;
    };
  }, [selectedPoint]);

  const xScale = useMemo(() => normalizePositions(deferredPoints.map((point) => point.x), MAP_WIDTH), [deferredPoints]);
  const yScale = useMemo(() => normalizePositions(deferredPoints.map((point) => point.y), MAP_HEIGHT), [deferredPoints]);

  const eventRegions = useMemo(() => buildEventRegions(deferredPoints, xScale, yScale), [deferredPoints, xScale, yScale]);

  const filterOptions = useMemo(() => {
    const allEventTypes = new Set<string>();
    points.forEach((point) => {
      point.dominant_event_types.forEach((eventType) => allEventTypes.add(eventType));
      point.all_tags.forEach((tag) => allEventTypes.add(tag));
      point.major_events.forEach((event) => allEventTypes.add(event.event_type));
    });
    return Array.from(allEventTypes).sort((left, right) => left.localeCompare(right));
  }, [points]);

  const contentBounds = useMemo(
    () => buildContentBounds(deferredPoints, eventRegions, xScale, yScale),
    [deferredPoints, eventRegions, xScale, yScale],
  );

  useEffect(() => {
    const element = viewportRef.current;
    if (!element) {
      return;
    }

    const updateSize = () => {
      setViewportSize({
        width: element.clientWidth > 0 ? element.clientWidth : MAP_WIDTH,
        height: element.clientHeight > 0 ? element.clientHeight : MAP_HEIGHT,
      });
    };

    updateSize();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", updateSize);
      return () => window.removeEventListener("resize", updateSize);
    }

    const observer = new ResizeObserver(() => updateSize());
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (deferredPoints.length === 0) {
      return;
    }
    setCamera(constrainCamera(fitCameraToBounds(contentBounds, viewportSize), viewportSize));
  }, [contentBounds, deferredPoints.length, selectedFilter, viewportSize]);

  useEffect(() => {
    const handlePointerMove = (event: PointerEvent) => {
      const dragState = dragStateRef.current;
      if (!dragState || dragState.pointerId !== event.pointerId) {
        return;
      }

      const deltaX = event.clientX - dragState.startClientX;
      const deltaY = event.clientY - dragState.startClientY;
      if (!dragMovedRef.current && Math.hypot(deltaX, deltaY) >= 4) {
        dragMovedRef.current = true;
        suppressPointClickRef.current = true;
        setIsDragging(true);
      }

      if (!dragMovedRef.current) {
        return;
      }

      setCamera(
        constrainCamera(
          {
            scale: dragState.startScale,
            offsetX: dragState.startOffsetX + deltaX,
            offsetY: dragState.startOffsetY + deltaY,
          },
          viewportSize,
        ),
      );
    };

    const handlePointerUp = (event: PointerEvent) => {
      const dragState = dragStateRef.current;
      if (!dragState || dragState.pointerId !== event.pointerId) {
        return;
      }
      dragStateRef.current = null;
      setIsDragging(false);
    };

    window.addEventListener("pointermove", handlePointerMove);
    window.addEventListener("pointerup", handlePointerUp);
    window.addEventListener("pointercancel", handlePointerUp);
    return () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", handlePointerUp);
      window.removeEventListener("pointercancel", handlePointerUp);
    };
  }, [viewportSize]);

  const zoomAtViewportPosition = (nextScale: number, anchorX: number, anchorY: number) => {
    const clampedScale = clampNumber(nextScale, MIN_ZOOM, MAX_ZOOM);
    setCamera((current) => {
      const worldX = (anchorX - current.offsetX) / current.scale;
      const worldY = (anchorY - current.offsetY) / current.scale;
      return constrainCamera(
        {
          scale: clampedScale,
          offsetX: anchorX - worldX * clampedScale,
          offsetY: anchorY - worldY * clampedScale,
        },
        viewportSize,
      );
    });
  };

  const zoomAroundCenter = (factor: number) => {
    zoomAtViewportPosition(camera.scale * factor, viewportSize.width / 2, viewportSize.height / 2);
  };

  const resetViewport = () => {
    setCamera(constrainCamera(fitCameraToBounds(contentBounds, viewportSize), viewportSize));
  };

  const handleViewportWheel = (event: ReactWheelEvent<HTMLDivElement>) => {
    event.preventDefault();
    const rect = event.currentTarget.getBoundingClientRect();
    const anchorX = event.clientX - rect.left;
    const anchorY = event.clientY - rect.top;
    const zoomFactor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
    zoomAtViewportPosition(camera.scale * zoomFactor, anchorX, anchorY);
  };

  const handleViewportPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    dragStateRef.current = {
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startClientY: event.clientY,
      startOffsetX: cameraRef.current.offsetX,
      startOffsetY: cameraRef.current.offsetY,
      startScale: cameraRef.current.scale,
    };
    dragMovedRef.current = false;
    suppressPointClickRef.current = false;
    setIsDragging(false);
  };

  const hoverPreview = hoveredPoint
    ? {
        point: hoveredPoint,
        position: previewPosition(
          projectToScreen(xScale(hoveredPoint.x), yScale(hoveredPoint.y), camera),
          viewportSize,
        ),
      }
    : null;

  return (
    <PageShell title="Visualization" maxWidthClassName="max-w-[min(100vw-2rem,1920px)]">
      <p className="max-w-4xl text-sm text-slate-700">
        Corpus-weighted event-mixture embeddings projected with latent-space SVD plus t-SNE. Videos render as points,
        colored by dominant event, while translucent event regions show the dominant scenario groups in the space.
      </p>

      {error ? (
        <div className="mt-6 rounded border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">{error}</div>
      ) : null}

      {loading ? (
        <div className="mt-6 rounded border border-slate-200 bg-white p-6 text-sm text-slate-600">
          Building embedding map from processed videos...
        </div>
      ) : null}

      {!loading && deferredPoints.length === 0 && !error ? (
        <div className="mt-6 rounded border border-slate-200 bg-white p-6 text-sm text-slate-600">
          No indexed videos are available yet.
        </div>
      ) : null}

      {!loading && deferredPoints.length > 0 ? (
        <div className="mt-6 space-y-6">
          <section className="rounded-3xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-sm font-medium text-slate-900">{deferredPoints.length} indexed videos</p>
                <p className="text-xs text-slate-500">Embedding version: {embeddingVersion}</p>
                <p className="text-xs text-slate-500">Detected clusters: {labels.length}</p>
                <p className="mt-1 text-xs text-slate-500">
                  Drag to move. Scroll or use the controls to zoom. Hover a point to preview it.
                </p>
              </div>
              <div className="flex flex-wrap items-center justify-end gap-2">
                <div className="flex flex-wrap gap-2">
                  <button
                    className={`rounded-full px-3 py-1 text-xs ${selectedFilter === null ? "bg-slate-900 text-white" : "border border-slate-300 text-slate-700"}`}
                    type="button"
                    onClick={() => {
                      startTransition(() => setSelectedFilter(null));
                    }}
                  >
                    All Videos
                  </button>
                  {filterOptions.slice(0, 12).map((eventType) => (
                    <button
                      key={eventType}
                      className={`rounded-full px-3 py-1 text-xs ${selectedFilter === eventType ? "bg-slate-900 text-white" : "border border-slate-300 text-slate-700"}`}
                      type="button"
                      onClick={() => {
                        startTransition(() => setSelectedFilter(eventType));
                      }}
                    >
                      {eventType}
                    </button>
                  ))}
                </div>
                <div className="flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-2 py-1">
                  <button
                    aria-label="Zoom out embedding map"
                    className="rounded-full border border-slate-300 bg-white px-2 py-1 text-xs text-slate-700"
                    type="button"
                    onClick={() => zoomAroundCenter(1 / 1.2)}
                  >
                    -
                  </button>
                  <span className="min-w-12 text-center text-xs font-medium text-slate-700">{camera.scale.toFixed(2)}x</span>
                  <button
                    aria-label="Zoom in embedding map"
                    className="rounded-full border border-slate-300 bg-white px-2 py-1 text-xs text-slate-700"
                    type="button"
                    onClick={() => zoomAroundCenter(1.2)}
                  >
                    +
                  </button>
                  <button
                    aria-label="Fit embedding map to viewport"
                    className="rounded-full border border-slate-300 bg-white px-3 py-1 text-xs text-slate-700"
                    type="button"
                    onClick={resetViewport}
                  >
                    Fit
                  </button>
                </div>
              </div>
            </div>

            <div
              ref={viewportRef}
              aria-label="Embedding space viewport"
              className={`relative mt-4 overflow-hidden rounded-[28px] border border-slate-200 bg-[radial-gradient(circle_at_top,_rgba(59,130,246,0.12),_transparent_42%),linear-gradient(180deg,#f8fafc_0%,#e2e8f0_100%)] select-none ${isDragging ? "cursor-grabbing" : "cursor-grab"}`}
              style={{ height: `${MAP_HEIGHT}px` }}
              onDragStart={(event) => event.preventDefault()}
              onPointerDown={handleViewportPointerDown}
              onWheel={handleViewportWheel}
              role="application"
            >
              <div
                className="absolute left-0 top-0"
                style={{
                  width: `${MAP_WIDTH}px`,
                  height: `${MAP_HEIGHT}px`,
                  transform: `translate(${camera.offsetX}px, ${camera.offsetY}px) scale(${camera.scale})`,
                  transformOrigin: "0 0",
                  touchAction: "none",
                }}
              >
                <div
                  aria-hidden="true"
                  className="absolute inset-0 opacity-50"
                  style={{
                    backgroundImage:
                      "linear-gradient(to right, rgba(148,163,184,0.14) 1px, transparent 1px), linear-gradient(to bottom, rgba(148,163,184,0.14) 1px, transparent 1px)",
                    backgroundSize: "96px 96px",
                  }}
                />
                <div aria-hidden="true" className="absolute inset-0 rounded-[28px] border border-white/60" />
                <div aria-hidden="true" className="absolute inset-x-12 bottom-16 top-16 rounded-full border border-sky-100/60" />

                {eventRegions.map((region) => {
                  const palette = eventPalette(region.eventType);
                  return (
                    <div key={`region-${region.eventType}`} className="pointer-events-none absolute" style={{ left: `${region.centerX}px`, top: `${region.centerY}px` }}>
                      <div
                        className="absolute rounded-full border"
                        style={{
                          left: `${-region.radius}px`,
                          top: `${-region.radius}px`,
                          width: `${region.radius * 2}px`,
                          height: `${region.radius * 2}px`,
                          backgroundColor: palette.fill,
                          borderColor: palette.labelBorder,
                        }}
                      />
                      <div
                        className="absolute rounded-full px-4 py-1.5 text-[11px] font-semibold uppercase tracking-[0.18em] text-slate-700 shadow-sm backdrop-blur"
                        style={{
                          left: "0",
                          top: "0",
                          transform: "translate(-50%, -50%)",
                          backgroundColor: palette.labelBg,
                          border: `1px solid ${palette.labelBorder}`,
                        }}
                      >
                        {region.label}
                      </div>
                    </div>
                  );
                })}

                {deferredPoints.map((point) => {
                  const eventType = primaryEventType(point);
                  const palette = eventPalette(eventType);
                  const isSelected = point.video_id === selectedPoint?.video_id;
                  const isHovered = point.video_id === hoveredPoint?.video_id;
                  return (
                    <button
                      key={point.video_id}
                      aria-label={`Inspect ${point.source_filename}`}
                      className="absolute rounded-full border-2 transition-transform focus:outline-none focus:ring-2 focus:ring-slate-900/20"
                      style={{
                        left: `${xScale(point.x)}px`,
                        top: `${yScale(point.y)}px`,
                        transform: `translate(-50%, -50%) scale(${isSelected ? 1.45 : isHovered ? 1.25 : 1})`,
                        width: `${POINT_RADIUS * 2}px`,
                        height: `${POINT_RADIUS * 2}px`,
                        backgroundColor: palette.dot,
                        borderColor: isSelected || isHovered ? "#0f172a" : "rgba(255,255,255,0.86)",
                        boxShadow: isSelected || isHovered ? `0 0 0 8px ${palette.ring}` : "0 2px 8px rgba(15,23,42,0.14)",
                      }}
                      type="button"
                      onMouseEnter={() => setHoveredVideoId(point.video_id)}
                      onMouseLeave={() => setHoveredVideoId((current) => (current === point.video_id ? null : current))}
                      onFocus={() => setHoveredVideoId(point.video_id)}
                      onBlur={() => setHoveredVideoId((current) => (current === point.video_id ? null : current))}
                      onClick={() => {
                        if (suppressPointClickRef.current) {
                          suppressPointClickRef.current = false;
                          return;
                        }
                        setSelectedVideoId(point.video_id);
                      }}
                    >
                      <span className="sr-only">{eventType}</span>
                    </button>
                  );
                })}
              </div>

              {hoverPreview ? (
                <div
                  className="pointer-events-none absolute z-30 w-[300px] rounded-2xl border border-slate-200 bg-white/95 p-3 shadow-xl backdrop-blur"
                  style={{
                    left: `${hoverPreview.position.x}px`,
                    top: `${hoverPreview.position.y}px`,
                  }}
                >
                  {hoverPreview.point.has_thumbnail_asset ? (
                    <img
                      alt={hoverPreview.point.source_filename}
                      className="h-32 w-full rounded-xl object-cover"
                      src={videoThumbnailUrl(hoverPreview.point.video_id)}
                    />
                  ) : (
                    <div className="flex h-32 items-center justify-center rounded-xl bg-slate-200 text-sm font-medium text-slate-600">
                      No thumbnail
                    </div>
                  )}
                  <div className="mt-3">
                    <p className="truncate text-sm font-semibold text-slate-900">{hoverPreview.point.source_filename}</p>
                    <p className="mt-1 text-[11px] uppercase tracking-[0.16em] text-slate-500">
                      {hoverPreview.point.cluster_label ?? "Unclustered video"}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-2">
                      {hoverPreview.point.major_events.slice(0, 3).map((event) => (
                        <span
                          key={event.event_id}
                          className={`rounded-full px-2 py-1 text-[11px] font-medium ${eventBadgeTone(event.event_type)}`}
                        >
                          {event.event_type}
                        </span>
                      ))}
                    </div>
                    <ul className="mt-3 space-y-1 text-[11px] text-slate-600">
                      {hoverPreview.point.major_events.slice(0, 3).map((event) => (
                        <li key={`${event.event_id}-summary`} className="line-clamp-1">
                          {event.summary}
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              ) : null}
            </div>

            <div className="mt-4 flex flex-wrap gap-2">
              {eventRegions.map((region) => {
                const palette = eventPalette(region.eventType);
                return (
                  <span
                    key={`legend-${region.eventType}`}
                    className="rounded-full border px-3 py-1 text-xs font-medium text-slate-700"
                    style={{
                      backgroundColor: palette.labelBg,
                      borderColor: palette.labelBorder,
                    }}
                  >
                    {region.label} · {region.pointCount}
                  </span>
                );
              })}
            </div>
          </section>

          {selectedPoint ? (
            <section className="grid gap-6 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,0.9fr)]">
              <div className="rounded-3xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="grid gap-4 md:grid-cols-[240px_minmax(0,1fr)]">
                  <div className="rounded-2xl border border-slate-200 bg-slate-50 p-3">
                    {selectedPoint.has_thumbnail_asset ? (
                      <img
                        alt={selectedPoint.source_filename}
                        className="h-40 w-full rounded-xl object-cover"
                        src={videoThumbnailUrl(selectedPoint.video_id)}
                      />
                    ) : (
                      <div className="flex h-40 items-center justify-center rounded-xl bg-slate-200 text-sm font-medium text-slate-600">
                        No thumbnail
                      </div>
                    )}
                    <button
                      className="mt-4 w-full rounded-xl bg-slate-900 px-4 py-2 text-sm text-white"
                      type="button"
                      onClick={() => router.push(`/review/${selectedPoint.video_id}`)}
                    >
                      Open Review
                    </button>
                  </div>

                  <div className="rounded-2xl border border-slate-200 p-4">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <p className="text-sm font-semibold text-slate-900">{selectedPoint.source_filename}</p>
                        <p className="mt-1 text-xs uppercase tracking-[0.18em] text-slate-500">
                          {selectedPoint.cluster_label ?? "Unclustered video"}
                        </p>
                      </div>
                      <div
                        className="h-4 w-4 rounded-full border-2 border-white shadow"
                        style={{ backgroundColor: eventPalette(primaryEventType(selectedPoint)).dot }}
                      />
                    </div>
                    <div className="mt-3 flex flex-wrap gap-2">
                      {selectedPoint.dominant_event_types.map((eventType) => (
                        <span key={eventType} className={`rounded-full px-2 py-1 text-[11px] font-medium ${eventBadgeTone(eventType)}`}>
                          {eventType}
                        </span>
                      ))}
                    </div>
                    <ul className="mt-4 space-y-2 text-xs text-slate-600">
                      {selectedPoint.major_events.slice(0, 5).map((event) => (
                        <li key={event.event_id} className="rounded-xl border border-slate-100 bg-slate-50 p-3">
                          <div className="flex items-center justify-between gap-3">
                            <span className="font-medium text-slate-900">{event.event_type}</span>
                            <span className="text-[11px] text-slate-500">difficulty {event.difficulty_rank}</span>
                          </div>
                          <p className="mt-1">{event.summary}</p>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>

              <div className="rounded-3xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="rounded-2xl border border-slate-200 p-4">
                  <p className="text-sm font-semibold text-slate-900">Nearest neighbors</p>
                  <ul className="mt-3 space-y-2">
                    {neighbors.map((neighbor) => (
                      <li key={neighbor.video_id}>
                        <button
                          className="flex w-full items-center gap-3 rounded-xl border border-slate-100 p-2 text-left hover:bg-slate-50"
                          type="button"
                          onClick={() => setSelectedVideoId(neighbor.video_id)}
                        >
                          {neighbor.has_thumbnail_asset ? (
                            <img
                              alt={neighbor.source_filename}
                              className="h-12 w-20 rounded-lg object-cover"
                              src={videoThumbnailUrl(neighbor.video_id)}
                            />
                          ) : (
                            <div className="flex h-12 w-20 items-center justify-center rounded-lg bg-slate-200 text-[11px] text-slate-600">
                              No thumb
                            </div>
                          )}
                          <div className="min-w-0">
                            <p className="truncate text-xs font-medium text-slate-900">{neighbor.source_filename}</p>
                            <p className="text-[11px] text-slate-500">Similarity {neighbor.similarity.toFixed(2)}</p>
                          </div>
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </section>
          ) : null}
        </div>
      ) : null}
    </PageShell>
  );
}
