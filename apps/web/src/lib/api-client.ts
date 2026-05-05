import type {
  EmbeddingIndexBuildResponse,
  EmbeddingVisualizationResponse,
  EventModelEmbeddingBuildStatus,
  EventRecord,
  ImportReviewResponse,
  Job,
  ProcessingSessionRecord,
  SEIFrame,
  SimilarVideoMatch,
  UploadFolderResponse,
  UploadVideoResponse,
  VideoObjectDetections,
  VideoRecord,
  VideoTimeline,
} from "@fast-scenario/schemas";

export type ApiHealthResponse = {
  status: string;
  app: string;
  gemini_enabled: boolean;
};

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000/api";

async function parseJsonOrThrow<T>(response: Response, label: string): Promise<T> {
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`${label} failed (${response.status}): ${detail}`);
  }
  return response.json() as Promise<T>;
}

export async function fetchHealth(): Promise<ApiHealthResponse> {
  const response = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
  return parseJsonOrThrow<ApiHealthResponse>(response, "Health check");
}

export async function uploadVideo(file: File): Promise<UploadVideoResponse> {
  const form = new FormData();
  form.append("file", file);

  const response = await fetch(`${API_BASE_URL}/videos/upload`, {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow<UploadVideoResponse>(response, "Upload");
}

export async function uploadVideoFolder(
  files: File[],
  relativePaths: string[],
  displayName?: string,
): Promise<UploadFolderResponse> {
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  relativePaths.forEach((relativePath) => form.append("relative_paths", relativePath));
  if (displayName) {
    form.append("display_name", displayName);
  }

  const response = await fetch(`${API_BASE_URL}/videos/upload-folder`, {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow<UploadFolderResponse>(response, "Folder upload");
}

export async function importReviewJson(file: File): Promise<ImportReviewResponse> {
  const form = new FormData();
  form.append("file", file);

  const response = await fetch(`${API_BASE_URL}/videos/import-review-json`, {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow<ImportReviewResponse>(response, "Review JSON import");
}

export async function fetchJob(jobId: string): Promise<Job> {
  const response = await fetch(`${API_BASE_URL}/jobs/${jobId}`, { cache: "no-store" });
  return parseJsonOrThrow<Job>(response, "Job fetch");
}

export async function fetchVideo(videoId: string): Promise<VideoRecord> {
  const response = await fetch(`${API_BASE_URL}/videos/${videoId}`, { cache: "no-store" });
  return parseJsonOrThrow<VideoRecord>(response, "Video fetch");
}

export async function fetchVideoEvents(videoId: string): Promise<EventRecord[]> {
  const response = await fetch(`${API_BASE_URL}/videos/${videoId}/events`, { cache: "no-store" });
  return parseJsonOrThrow<EventRecord[]>(response, "Video events fetch");
}

export async function fetchVideoTimeline(videoId: string): Promise<VideoTimeline> {
  const response = await fetch(`${API_BASE_URL}/videos/${videoId}/timeline`, { cache: "no-store" });
  return parseJsonOrThrow<VideoTimeline>(response, "Video timeline fetch");
}

export async function fetchVideoSeiFrames(videoId: string): Promise<SEIFrame[]> {
  const response = await fetch(`${API_BASE_URL}/videos/${videoId}/sei-frames`, { cache: "no-store" });
  return parseJsonOrThrow<SEIFrame[]>(response, "Video SEI frames fetch");
}

export async function fetchVideoObjectDetections(videoId: string): Promise<VideoObjectDetections> {
  const response = await fetch(`${API_BASE_URL}/videos/${videoId}/object-detections`, { cache: "no-store" });
  return parseJsonOrThrow<VideoObjectDetections>(response, "Video object detections fetch");
}

export async function fetchProcessingSession(sessionId: string): Promise<ProcessingSessionRecord> {
  const response = await fetch(`${API_BASE_URL}/processing-sessions/${sessionId}`, { cache: "no-store" });
  return parseJsonOrThrow<ProcessingSessionRecord>(response, "Processing session fetch");
}

export async function fetchEmbeddingVisualization(): Promise<EmbeddingVisualizationResponse> {
  const response = await fetch(`${API_BASE_URL}/retrieval/visualization`, { cache: "no-store" });
  return parseJsonOrThrow<EmbeddingVisualizationResponse>(response, "Embedding visualization fetch");
}

export async function fetchEventModelEmbeddingBuildStatus(): Promise<EventModelEmbeddingBuildStatus> {
  const response = await fetch(`${API_BASE_URL}/retrieval/event-model-embeddings/status`, { cache: "no-store" });
  return parseJsonOrThrow<EventModelEmbeddingBuildStatus>(response, "Event vector database status fetch");
}

export async function startEventModelEmbeddingBuild(options?: {
  retryUnavailable?: boolean;
}): Promise<EventModelEmbeddingBuildStatus> {
  const response = await fetch(`${API_BASE_URL}/retrieval/event-model-embeddings/build`, {
    method: "POST",
    headers: options?.retryUnavailable ? { "Content-Type": "application/json" } : undefined,
    body: options?.retryUnavailable ? JSON.stringify({ retry_unavailable: true }) : undefined,
  });
  return parseJsonOrThrow<EventModelEmbeddingBuildStatus>(response, "Event vector database build");
}

export async function fetchSimilarVideos(videoId: string, limit = 8): Promise<SimilarVideoMatch[]> {
  const response = await fetch(`${API_BASE_URL}/retrieval/videos/${videoId}/neighbors?limit=${limit}`, {
    cache: "no-store",
  });
  return parseJsonOrThrow<SimilarVideoMatch[]>(response, "Similar videos fetch");
}

export async function fetchSimilarEventWindows(
  point: {
    video_id: string;
    event_id?: string | null;
    point_type: "event" | "time_series" | "multi_vector";
  },
  limit = 8,
): Promise<SimilarVideoMatch[]> {
  const params = new URLSearchParams({
    video_id: point.video_id,
    event_id: point.event_id ?? "",
    point_type: point.point_type,
    limit: String(limit),
  });
  const response = await fetch(`${API_BASE_URL}/retrieval/event-neighbors?${params.toString()}`, {
    cache: "no-store",
  });
  return parseJsonOrThrow<SimilarVideoMatch[]>(response, "Similar event windows fetch");
}

export async function rebuildEmbeddingIndex(): Promise<EmbeddingIndexBuildResponse> {
  const response = await fetch(`${API_BASE_URL}/retrieval/rebuild-index`, {
    method: "POST",
  });
  return parseJsonOrThrow<EmbeddingIndexBuildResponse>(response, "Embedding index rebuild");
}

export function videoAssetUrl(videoId: string): string {
  return `${API_BASE_URL}/videos/${videoId}/asset`;
}

export function videoThumbnailUrl(videoId: string): string {
  return `${API_BASE_URL}/videos/${videoId}/thumbnail`;
}

export function reviewExportUrl(videoId: string): string {
  return `${API_BASE_URL}/videos/${videoId}/review-export`;
}

export function apiBaseUrl(): string {
  return API_BASE_URL;
}
