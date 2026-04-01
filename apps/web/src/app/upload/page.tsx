"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";

import { PageShell } from "@/components/page-shell";
import { apiBaseUrl, fetchJob, fetchVideo } from "@/lib/api-client";
import type { Job, UploadVideoResponse } from "@fast-scenario/schemas";

type UploadState = "idle" | "uploading" | "queued" | "processing" | "completed" | "failed";
type ProcessingDurations = Record<string, number>;

const PROCESSING_STEP_LABELS: Array<{ key: string; label: string }> = [
  { key: "extract_embedded_sei", label: "Extract embedded SEI telemetry" },
  { key: "sample_object_detection_frames", label: "Sample and resize YOLO26 frames" },
  { key: "load_object_detection_model", label: "Load YOLO26 model" },
  { key: "run_object_detection", label: "Run YOLO26 batched inference" },
  { key: "postprocess_object_detections", label: "Postprocess YOLO26 detections" },
  { key: "run_object_detection_total", label: "Total YOLO26 stage" },
  { key: "retrieve_osm_speed_limits", label: "Retrieve OSM speed-limit information" },
  { key: "detect_scenarios", label: "Process data and detect scenarios" },
  { key: "persist_results", label: "Persist results" },
  { key: "total_processing", label: "Total processing time" },
];

function clampProgress(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  if (value < 0) {
    return 0;
  }
  if (value > 100) {
    return 100;
  }
  return value;
}

function parseProcessingDurations(value: unknown): ProcessingDurations | null {
  if (!value || typeof value !== "object") {
    return null;
  }
  const candidate = value as Record<string, unknown>;
  const parsed: ProcessingDurations = {};
  for (const [key, raw] of Object.entries(candidate)) {
    if (typeof raw === "number" && Number.isFinite(raw)) {
      parsed[key] = raw;
    }
  }
  return Object.keys(parsed).length > 0 ? parsed : null;
}

function formatSeconds(value: number): string {
  return `${value.toFixed(2)}s`;
}

function uploadWithProgress(file: File, onProgress: (pct: number) => void): Promise<UploadVideoResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file);

    xhr.open("POST", `${apiBaseUrl()}/videos/upload`);
    xhr.responseType = "json";

    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) {
        return;
      }
      const pct = Math.round((event.loaded / event.total) * 100);
      onProgress(pct);
    };

    xhr.onerror = () => {
      reject(new Error("Network error while uploading video"));
    };

    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(new Error(`Upload failed (${xhr.status})`));
        return;
      }
      resolve(xhr.response as UploadVideoResponse);
    };

    xhr.send(form);
  });
}

export default function UploadPage() {
  const router = useRouter();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadState, setUploadState] = useState<UploadState>("idle");
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [videoId, setVideoId] = useState<string | null>(null);
  const [processingDurations, setProcessingDurations] = useState<ProcessingDurations | null>(null);

  const loadProcessingDurations = useCallback(async (targetVideoId: string) => {
    try {
      const video = await fetchVideo(targetVideoId);
      const metadata = video.metadata as Record<string, unknown>;
      setProcessingDurations(parseProcessingDurations(metadata.processing_step_durations_sec));
    } catch {
      setProcessingDurations(null);
    }
  }, []);

  useEffect(() => {
    if (!job || !videoId) {
      return;
    }
    if (job.status === "completed") {
      setUploadState("completed");
      void loadProcessingDurations(videoId);
      return;
    }
    if (job.status === "failed") {
      setUploadState("failed");
      setError(job.message ?? "Video processing failed");
      return;
    }

    const timer = setInterval(async () => {
      try {
        const latestJob = await fetchJob(job.job_id);
        setJob(latestJob);
        if (latestJob.status === "completed") {
          setUploadState("completed");
          void loadProcessingDurations(videoId);
          clearInterval(timer);
        }
        if (latestJob.status === "failed") {
          setUploadState("failed");
          setError(latestJob.message ?? "Video processing failed");
          clearInterval(timer);
        }
      } catch (pollError) {
        setError((pollError as Error).message);
        clearInterval(timer);
      }
    }, 2000);

    return () => clearInterval(timer);
  }, [job, videoId, loadProcessingDurations]);

  const canUpload = useMemo(
    () => Boolean(selectedFile) && uploadState !== "uploading",
    [selectedFile, uploadState]
  );
  const processingProgress = useMemo(() => {
    if (!job) {
      return 0;
    }
    if (typeof job.progress_pct === "number") {
      return clampProgress(job.progress_pct);
    }
    if (job.status === "completed" || job.status === "failed") {
      return 100;
    }
    return 0;
  }, [job]);

  const onUpload = async () => {
    if (!selectedFile) {
      setError("Select a video file first.");
      return;
    }

    try {
      setError(null);
      setUploadState("uploading");
      setUploadProgress(0);
      setProcessingDurations(null);

      const result = await uploadWithProgress(selectedFile, setUploadProgress);
      setVideoId(result.video_id);
      const currentJob = await fetchJob(result.job_id);
      setJob(currentJob);
      if (currentJob.status === "completed") {
        setUploadState("completed");
      } else if (currentJob.status === "failed") {
        setUploadState("failed");
      } else if (currentJob.status === "processing") {
        setUploadState("processing");
      } else {
        setUploadState("queued");
      }
      if (currentJob.status === "completed") {
        void loadProcessingDurations(result.video_id);
      }
    } catch (uploadError) {
      setUploadState("failed");
      setError((uploadError as Error).message);
    }
  };

  return (
    <PageShell title="Upload Video">
      <p className="text-sm text-slate-700">
        Upload a Tesla dashcam `.mp4` with embedded SEI telemetry to start Milestone 1 processing.
      </p>

      <div className="mt-6 rounded border border-slate-300 bg-white p-6">
        <label className="mb-3 block text-sm font-medium text-slate-800" htmlFor="video-upload">
          Select Video
        </label>
        <input
          className="block w-full rounded border border-slate-300 bg-slate-50 px-3 py-2 text-sm"
          id="video-upload"
          type="file"
          accept="video/mp4"
          onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)}
        />

        <button
          className="mt-4 rounded bg-slate-900 px-4 py-2 text-sm text-white disabled:cursor-not-allowed disabled:opacity-50"
          type="button"
          disabled={!canUpload}
          onClick={onUpload}
        >
          Upload And Process
        </button>

        {uploadState === "uploading" ? (
          <div className="mt-4">
            <p className="mb-1 text-sm text-slate-700">Uploading: {uploadProgress}%</p>
            <div className="h-2 w-full rounded bg-slate-200">
              <div className="h-2 rounded bg-slate-900" style={{ width: `${uploadProgress}%` }} />
            </div>
          </div>
        ) : null}

        {job ? (
          <div className="mt-4 rounded border border-slate-200 bg-slate-50 p-3 text-sm text-slate-700">
            <p>
              Job: <span className="font-mono">{job.job_id}</span>
            </p>
            <p>Status: {job.status}</p>
            {job.message ? <p>Message: {job.message}</p> : null}
            <div className="mt-3">
              <p className="mb-1 text-sm text-slate-700">Processing progress: {Math.round(processingProgress)}%</p>
              <div className="h-2 w-full rounded bg-slate-200">
                <div className="h-2 rounded bg-slate-900" style={{ width: `${processingProgress}%` }} />
              </div>
            </div>
            {processingDurations ? (
              <div className="mt-3 rounded border border-slate-200 bg-white p-3">
                <p className="font-medium text-slate-800">Processing Step Timings</p>
                <ul className="mt-2 space-y-1 text-xs text-slate-700">
                  {PROCESSING_STEP_LABELS.filter((item) => processingDurations[item.key] !== undefined).map((item) => (
                    <li key={item.key}>
                      {item.label}:{" "}
                      <span className="font-mono">{formatSeconds(processingDurations[item.key])}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        ) : null}

        {uploadState === "completed" && videoId ? (
          <button
            className="mt-4 rounded border border-slate-300 px-4 py-2 text-sm"
            type="button"
            onClick={() => router.push(`/review/${videoId}`)}
          >
            Open Review Page
          </button>
        ) : null}

        {error ? <p className="mt-3 text-sm text-red-600">{error}</p> : null}
      </div>
    </PageShell>
  );
}
