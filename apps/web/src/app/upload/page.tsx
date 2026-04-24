"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";

import { PageShell } from "@/components/page-shell";
import { apiBaseUrl, fetchJob, fetchProcessingSession, fetchVideo } from "@/lib/api-client";
import type {
  Job,
  ProcessingSessionRecord,
  ProcessingSessionVideoItem,
  UploadFolderResponse,
  UploadSourceType,
  UploadVideoResponse,
} from "@fast-scenario/schemas";

type UploadState = "idle" | "uploading" | "queued" | "processing" | "completed" | "failed";
type ProcessingDurations = Record<string, number>;
type FolderInputMode = "browser_upload" | "local_path";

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

function buildXhrError(label: string, xhr: XMLHttpRequest): Error {
  const statusPrefix = `${label} failed (${xhr.status})`;
  const response = xhr.response;
  const responseWithDetail = response as { detail?: unknown } | null;
  if (responseWithDetail && typeof responseWithDetail.detail === "string") {
    return new Error(`${statusPrefix}: ${responseWithDetail.detail}`);
  }
  const responseText = xhr.responseText?.trim();
  if (responseText) {
    return new Error(`${statusPrefix}: ${responseText}`);
  }
  return new Error(statusPrefix);
}

function sendXhrRequest<T>(
  path: string,
  body: Document | XMLHttpRequestBodyInit | null,
  onProgress: (pct: number) => void,
  options?: { contentType?: string; label?: string },
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${apiBaseUrl()}${path}`);
    xhr.responseType = "json";
    if (options?.contentType) {
      xhr.setRequestHeader("Content-Type", options.contentType);
    }

    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) {
        return;
      }
      const pct = Math.round((event.loaded / event.total) * 100);
      onProgress(pct);
    };

    xhr.onerror = () => {
      reject(new Error(`${options?.label ?? "Upload"} failed: network error during upload`));
    };

    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(buildXhrError(options?.label ?? "Upload", xhr));
        return;
      }
      resolve(xhr.response as T);
    };

    xhr.send(body);
  });
}

function statusBadgeClass(status: string): string {
  if (status === "completed") {
    return "bg-emerald-100 text-emerald-800";
  }
  if (status === "processing") {
    return "bg-sky-100 text-sky-800";
  }
  if (status === "failed") {
    return "bg-rose-100 text-rose-800";
  }
  return "bg-slate-100 text-slate-700";
}

function deriveFolderName(relativePaths: string[]): string | null {
  for (const relativePath of relativePaths) {
    const parts = relativePath.split("/").filter(Boolean);
    if (parts.length >= 2) {
      return parts[0];
    }
  }
  return null;
}

function deriveFolderNameFromLocalPath(folderPath: string): string | null {
  const trimmed = folderPath.trim().replace(/[\\/]+$/, "");
  if (!trimmed) {
    return null;
  }
  const parts = trimmed.split(/[\\/]/).filter(Boolean);
  return parts.length > 0 ? parts[parts.length - 1] : null;
}

export default function UploadPage() {
  const router = useRouter();
  const [uploadMode, setUploadMode] = useState<UploadSourceType>("single_video");
  const [selectedVideoFile, setSelectedVideoFile] = useState<File | null>(null);
  const [selectedJsonFile, setSelectedJsonFile] = useState<File | null>(null);
  const [selectedFolderFiles, setSelectedFolderFiles] = useState<File[]>([]);
  const [selectedFolderPaths, setSelectedFolderPaths] = useState<string[]>([]);
  const [folderInputMode, setFolderInputMode] = useState<FolderInputMode>("browser_upload");
  const [localFolderPath, setLocalFolderPath] = useState<string>("");
  const [uploadState, setUploadState] = useState<UploadState>("idle");
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [videoId, setVideoId] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [processingDurations, setProcessingDurations] = useState<ProcessingDurations | null>(null);
  const [processingSession, setProcessingSession] = useState<ProcessingSessionRecord | null>(null);

  const resetRuntimeState = useCallback(() => {
    setUploadState("idle");
    setUploadProgress(0);
    setError(null);
    setJob(null);
    setVideoId(null);
    setSessionId(null);
    setProcessingDurations(null);
    setProcessingSession(null);
  }, []);

  const changeMode = (mode: UploadSourceType) => {
    setUploadMode(mode);
    resetRuntimeState();
  };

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

  useEffect(() => {
    if (!sessionId) {
      return;
    }

    let cancelled = false;
    let timer: ReturnType<typeof setInterval> | null = null;

    const load = async () => {
      try {
        const session = await fetchProcessingSession(sessionId);
        if (cancelled) {
          return;
        }
        setProcessingSession(session);
        if (session.status === "completed" || session.status === "partial") {
          setUploadState("completed");
          if (timer) {
            clearInterval(timer);
          }
          return;
        }
        if (session.status === "failed") {
          setUploadState("failed");
          setError(session.message ?? "Folder processing failed");
          if (timer) {
            clearInterval(timer);
          }
          return;
        }
        setUploadState(session.status === "queued" ? "queued" : "processing");
      } catch (pollError) {
        if (!cancelled) {
          setError((pollError as Error).message);
          setUploadState("failed");
        }
        if (timer) {
          clearInterval(timer);
        }
      }
    };

    void load();
    timer = setInterval(() => {
      void load();
    }, 2000);

    return () => {
      cancelled = true;
      if (timer) {
        clearInterval(timer);
      }
    };
  }, [sessionId]);

  const canUpload = useMemo(() => {
    if (uploadState === "uploading") {
      return false;
    }
    if (uploadMode === "single_video") {
      return Boolean(selectedVideoFile);
    }
    if (uploadMode === "review_json") {
      return Boolean(selectedJsonFile);
    }
    if (folderInputMode === "local_path") {
      return localFolderPath.trim().length > 0;
    }
    return selectedFolderFiles.length > 0;
  }, [folderInputMode, localFolderPath, selectedFolderFiles.length, selectedJsonFile, selectedVideoFile, uploadMode, uploadState]);

  const processingProgress = useMemo(() => {
    if (processingSession) {
      return clampProgress(processingSession.progress_pct);
    }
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
  }, [job, processingSession]);

  const folderDisplayName = useMemo(() => deriveFolderName(selectedFolderPaths), [selectedFolderPaths]);
  const localFolderDisplayName = useMemo(() => deriveFolderNameFromLocalPath(localFolderPath), [localFolderPath]);

  const activeFolderItems = useMemo(
    () => (processingSession?.items ?? []).filter((item) => item.status === "processing").slice(0, 6),
    [processingSession],
  );
  const recentCompletedFolderItems = useMemo(
    () =>
      (processingSession?.items ?? [])
        .filter((item) => item.status === "completed")
        .slice(-5)
        .reverse(),
    [processingSession],
  );

  const onUpload = async () => {
    try {
      setError(null);
      setUploadState("uploading");
      setUploadProgress(0);
      setProcessingDurations(null);
      setJob(null);
      setVideoId(null);
      setSessionId(null);
      setProcessingSession(null);

      if (uploadMode === "single_video") {
        if (!selectedVideoFile) {
          setError("Select a video file first.");
          setUploadState("failed");
          return;
        }

        const form = new FormData();
        form.append("file", selectedVideoFile);
        const result = await sendXhrRequest<UploadVideoResponse>("/videos/upload", form, setUploadProgress, {
          label: "Upload",
        });
        setVideoId(result.video_id);
        const currentJob = await fetchJob(result.job_id);
        setJob(currentJob);
        if (currentJob.status === "completed") {
          setUploadState("completed");
          void loadProcessingDurations(result.video_id);
        } else if (currentJob.status === "failed") {
          setUploadState("failed");
          setError(currentJob.message ?? "Video processing failed");
        } else if (currentJob.status === "processing") {
          setUploadState("processing");
        } else {
          setUploadState("queued");
        }
        return;
      }

      if (uploadMode === "review_json") {
        if (!selectedJsonFile) {
          setError("Select a review JSON file first.");
          setUploadState("failed");
          return;
        }

        const form = new FormData();
        form.append("file", selectedJsonFile);
        const result = await sendXhrRequest<{ video_id: string }>("/videos/import-review-json", form, setUploadProgress, {
          label: "Review JSON import",
        });
        setVideoId(result.video_id);
        setUploadState("completed");
        void loadProcessingDurations(result.video_id);
        return;
      }

      if (folderInputMode === "local_path") {
        const trimmedFolderPath = localFolderPath.trim();
        if (!trimmedFolderPath) {
          setError("Enter a local folder path first.");
          setUploadState("failed");
          return;
        }

        const requestBody = JSON.stringify({
          folder_path: trimmedFolderPath,
          display_name: localFolderDisplayName,
          recursive: true,
        });
        const result = await sendXhrRequest<UploadFolderResponse>(
          "/videos/queue-local-folder",
          requestBody,
          setUploadProgress,
          {
            contentType: "application/json",
            label: "Local folder queue",
          },
        );
        setSessionId(result.session_id);
        setUploadState(result.status === "failed" ? "failed" : "queued");
        if (result.status === "failed") {
          setError(result.message);
        }
        return;
      }

      if (selectedFolderFiles.length === 0) {
        setError("Select a folder with at least one .mp4 file.");
        setUploadState("failed");
        return;
      }

      const form = new FormData();
      selectedFolderFiles.forEach((file) => form.append("files", file));
      selectedFolderPaths.forEach((relativePath) => form.append("relative_paths", relativePath));
      if (folderDisplayName) {
        form.append("display_name", folderDisplayName);
      }
      const result = await sendXhrRequest<UploadFolderResponse>("/videos/upload-folder", form, setUploadProgress, {
        label: "Folder upload",
      });
      setSessionId(result.session_id);
      setUploadState(result.status === "failed" ? "failed" : "queued");
      if (result.status === "failed") {
        setError(result.message);
      }
    } catch (uploadError) {
      setUploadState("failed");
      setError((uploadError as Error).message);
    }
  };

  const openReview = () => {
    if (uploadMode === "video_folder" && sessionId) {
      router.push(`/review/session/${sessionId}`);
      return;
    }
    if (videoId) {
      router.push(`/review/${videoId}`);
    }
  };

  const directoryInputProps = { webkitdirectory: "", directory: "" } as Record<string, string>;

  return (
    <PageShell title="Upload Inputs">
      <p className="text-sm text-slate-700">
        Upload a single Tesla `.mp4`, a processed review `.json`, or an entire folder of `.mp4` videos.
      </p>

      <div className="mt-6 rounded border border-slate-300 bg-white p-6">
        <div className="flex flex-wrap gap-2">
          <button
            className={`rounded px-3 py-2 text-sm ${uploadMode === "single_video" ? "bg-slate-900 text-white" : "border border-slate-300 text-slate-700"}`}
            type="button"
            onClick={() => changeMode("single_video")}
          >
            Single Video
          </button>
          <button
            className={`rounded px-3 py-2 text-sm ${uploadMode === "video_folder" ? "bg-slate-900 text-white" : "border border-slate-300 text-slate-700"}`}
            type="button"
            onClick={() => changeMode("video_folder")}
          >
            Folder Of Videos
          </button>
          <button
            className={`rounded px-3 py-2 text-sm ${uploadMode === "review_json" ? "bg-slate-900 text-white" : "border border-slate-300 text-slate-700"}`}
            type="button"
            onClick={() => changeMode("review_json")}
          >
            Review JSON
          </button>
        </div>

        <div className="mt-5">
          {uploadMode === "single_video" ? (
            <>
              <label className="mb-3 block text-sm font-medium text-slate-800" htmlFor="video-upload">
                Select Video
              </label>
              <input
                className="block w-full rounded border border-slate-300 bg-slate-50 px-3 py-2 text-sm"
                id="video-upload"
                type="file"
                accept="video/mp4"
                onChange={(event) => setSelectedVideoFile(event.target.files?.[0] ?? null)}
              />
            </>
          ) : null}

          {uploadMode === "video_folder" ? (
            <>
              <div className="mb-3 flex flex-wrap gap-2">
                <button
                  className={`rounded px-3 py-2 text-sm ${folderInputMode === "browser_upload" ? "bg-slate-900 text-white" : "border border-slate-300 text-slate-700"}`}
                  type="button"
                  onClick={() => setFolderInputMode("browser_upload")}
                >
                  Browser Upload
                </button>
                <button
                  className={`rounded px-3 py-2 text-sm ${folderInputMode === "local_path" ? "bg-slate-900 text-white" : "border border-slate-300 text-slate-700"}`}
                  type="button"
                  onClick={() => setFolderInputMode("local_path")}
                >
                  Local Folder Path
                </button>
              </div>
              <p className="mb-4 text-xs text-slate-600">
                Use <span className="font-medium">Local Folder Path</span> for large datasets that already live on this machine.
                It queues videos directly from disk instead of pushing every file through the browser.
              </p>

              {folderInputMode === "browser_upload" ? (
                <>
                  <label className="mb-3 block text-sm font-medium text-slate-800" htmlFor="folder-upload">
                    Select Folder Of Videos
                  </label>
                  <input
                    {...directoryInputProps}
                    className="block w-full rounded border border-slate-300 bg-slate-50 px-3 py-2 text-sm"
                    id="folder-upload"
                    type="file"
                    accept="video/mp4"
                    multiple
                    onChange={(event) => {
                      const files = Array.from(event.target.files ?? []).filter(
                        (candidate): candidate is File => candidate.name.toLowerCase().endsWith(".mp4"),
                      );
                      setSelectedFolderFiles(files);
                      setSelectedFolderPaths(
                        files.map((file) => ((file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name)),
                      );
                    }}
                  />
                  <p className="mt-2 text-xs text-slate-600">
                    {selectedFolderFiles.length > 0
                      ? `${selectedFolderFiles.length} video(s) selected${folderDisplayName ? ` from ${folderDisplayName}` : ""}.`
                      : "Choose a directory to queue all `.mp4` files inside it."}
                  </p>
                </>
              ) : null}

              {folderInputMode === "local_path" ? (
                <>
                  <label className="mb-3 block text-sm font-medium text-slate-800" htmlFor="local-folder-path">
                    Local Folder Path
                  </label>
                  <input
                    className="block w-full rounded border border-slate-300 bg-slate-50 px-3 py-2 text-sm"
                    id="local-folder-path"
                    type="text"
                    placeholder="/absolute/path/to/front_videos"
                    value={localFolderPath}
                    onChange={(event) => setLocalFolderPath(event.target.value)}
                  />
                  <p className="mt-2 text-xs text-slate-600">
                    {localFolderDisplayName
                      ? `Queue videos directly from ${localFolderDisplayName}.`
                      : "Enter an absolute folder path on the API host. All `.mp4` files under it will be queued."}
                  </p>
                </>
              ) : null}
            </>
          ) : null}

          {uploadMode === "review_json" ? (
            <>
              <label className="mb-3 block text-sm font-medium text-slate-800" htmlFor="review-json-upload">
                Select Review JSON
              </label>
              <input
                className="block w-full rounded border border-slate-300 bg-slate-50 px-3 py-2 text-sm"
                id="review-json-upload"
                type="file"
                accept=".json,application/json"
                onChange={(event) => setSelectedJsonFile(event.target.files?.[0] ?? null)}
              />
            </>
          ) : null}
        </div>

        <button
          className="mt-4 rounded bg-slate-900 px-4 py-2 text-sm text-white disabled:cursor-not-allowed disabled:opacity-50"
          type="button"
          disabled={!canUpload}
          onClick={onUpload}
        >
          {uploadMode === "review_json" ? "Upload And Preview" : "Upload And Process"}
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
                      {item.label}: <span className="font-mono">{formatSeconds(processingDurations[item.key])}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        ) : null}

        {processingSession ? (
          <div className="mt-4 rounded border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="font-semibold text-slate-900">{processingSession.display_name}</p>
                <p className="text-xs text-slate-600">
                  Session <span className="font-mono">{processingSession.session_id}</span>
                </p>
              </div>
              <span className={`rounded-full px-2 py-1 text-xs font-medium ${statusBadgeClass(processingSession.status)}`}>
                {processingSession.status}
              </span>
            </div>

            <div className="mt-4 grid gap-3 md:grid-cols-4">
              <div className="rounded border border-slate-200 bg-white p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Completed</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">
                  {processingSession.completed_videos}/{processingSession.total_videos}
                </p>
              </div>
              <div className="rounded border border-slate-200 bg-white p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Active</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">{processingSession.processing_videos}</p>
              </div>
              <div className="rounded border border-slate-200 bg-white p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Queued</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">{processingSession.queued_videos}</p>
              </div>
              <div className="rounded border border-slate-200 bg-white p-3">
                <p className="text-xs uppercase tracking-wide text-slate-500">Failed</p>
                <p className="mt-1 text-lg font-semibold text-slate-900">{processingSession.failed_videos}</p>
              </div>
            </div>

            <div className="mt-4">
              <div className="flex items-center justify-between text-xs text-slate-600">
                <span>{processingSession.message ?? "Folder processing in progress."}</span>
                <span>{Math.round(processingProgress)}%</span>
              </div>
              <div className="mt-2 h-3 w-full rounded-full bg-slate-200">
                <div className="h-3 rounded-full bg-sky-600" style={{ width: `${processingProgress}%` }} />
              </div>
            </div>

            {activeFolderItems.length > 0 ? (
              <div className="mt-4 rounded border border-slate-200 bg-white p-3">
                <p className="font-medium text-slate-900">Currently Active</p>
                <ul className="mt-2 space-y-2">
                  {activeFolderItems.map((item) => (
                    <li key={item.video_id} className="rounded border border-slate-100 p-2">
                      <div className="flex items-center justify-between gap-3">
                        <span className="truncate font-medium text-slate-900">{item.relative_path ?? item.source_filename}</span>
                        <span className="text-xs text-slate-600">{Math.round(item.progress_pct ?? 0)}%</span>
                      </div>
                      <p className="mt-1 text-xs text-slate-600">{item.message ?? "Processing..."}</p>
                      <div className="mt-2 h-1.5 rounded-full bg-slate-100">
                        <div className="h-1.5 rounded-full bg-sky-500" style={{ width: `${item.progress_pct ?? 0}%` }} />
                      </div>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {recentCompletedFolderItems.length > 0 ? (
              <div className="mt-4 rounded border border-slate-200 bg-white p-3">
                <p className="font-medium text-slate-900">Recently Completed</p>
                <ul className="mt-2 space-y-1 text-xs text-slate-600">
                  {recentCompletedFolderItems.map((item) => (
                    <li key={item.video_id} className="flex items-center justify-between gap-3">
                      <span className="truncate">{item.relative_path ?? item.source_filename}</span>
                      <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-emerald-800">ready</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            <div className="mt-4 max-h-80 overflow-auto rounded border border-slate-200 bg-white">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead className="bg-slate-50 text-left text-slate-600">
                  <tr>
                    <th className="px-3 py-2 font-medium">Video</th>
                    <th className="px-3 py-2 font-medium">Status</th>
                    <th className="px-3 py-2 font-medium">Progress</th>
                    <th className="px-3 py-2 font-medium">Current Step</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {processingSession.items.map((item: ProcessingSessionVideoItem) => (
                    <tr key={item.video_id}>
                      <td className="px-3 py-2 text-slate-800">{item.relative_path ?? item.source_filename}</td>
                      <td className="px-3 py-2">
                        <span className={`rounded-full px-2 py-0.5 ${statusBadgeClass(item.status)}`}>{item.status}</span>
                      </td>
                      <td className="px-3 py-2 text-slate-700">{Math.round(item.progress_pct ?? 0)}%</td>
                      <td className="px-3 py-2 text-slate-600">{item.message ?? "Waiting in queue..."}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}

        {uploadMode === "review_json" && uploadState === "completed" && videoId ? (
          <div className="mt-4 rounded border border-slate-200 bg-slate-50 p-3 text-sm text-slate-700">
            <p>Review JSON imported successfully.</p>
            {processingDurations ? (
              <div className="mt-3 rounded border border-slate-200 bg-white p-3">
                <p className="font-medium text-slate-800">Imported Processing Step Timings</p>
                <ul className="mt-2 space-y-1 text-xs text-slate-700">
                  {PROCESSING_STEP_LABELS.filter((item) => processingDurations[item.key] !== undefined).map((item) => (
                    <li key={item.key}>
                      {item.label}: <span className="font-mono">{formatSeconds(processingDurations[item.key])}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        ) : null}

        {(uploadState === "completed" || (uploadMode === "video_folder" && processingSession?.status === "partial")) &&
        (videoId || sessionId) ? (
          <button
            className="mt-4 rounded border border-slate-300 px-4 py-2 text-sm"
            type="button"
            onClick={openReview}
          >
            Open Review
          </button>
        ) : null}

        {error ? <p className="mt-3 text-sm text-red-600">{error}</p> : null}
      </div>
    </PageShell>
  );
}
