import type {
  EventRecord,
  Job,
  SEIFrame,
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

export function videoAssetUrl(videoId: string): string {
  return `${API_BASE_URL}/videos/${videoId}/asset`;
}

export function apiBaseUrl(): string {
  return API_BASE_URL;
}
