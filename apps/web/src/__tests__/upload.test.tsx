import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import UploadPage from "../app/upload/page";

const mockPush = vi.fn();
const mockFetchJob = vi.fn();
const mockFetchVideo = vi.fn();
const mockFetchProcessingSession = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
}));

vi.mock("@/lib/api-client", () => ({
  apiBaseUrl: vi.fn(() => "http://localhost:8000/api"),
  fetchJob: (...args: unknown[]) => mockFetchJob(...args),
  fetchVideo: (...args: unknown[]) => mockFetchVideo(...args),
  fetchProcessingSession: (...args: unknown[]) => mockFetchProcessingSession(...args),
}));

class MockXMLHttpRequest {
  static responsePayload: Record<string, unknown> = {
    video_id: "vid-1",
    job_id: "job-1",
    status: "queued" as const,
    message: "queued",
  };

  responseType = "";
  response: object | null = null;
  responseText = "";
  status = 200;
  upload: { onprogress: ((event: ProgressEvent) => void) | null } = { onprogress: null };
  onerror: (() => void) | null = null;
  onload: (() => void) | null = null;

  open(method: string, url: string): void {
    void method;
    void url;
  }

  setRequestHeader(name: string, value: string): void {
    void name;
    void value;
  }

  send(body: unknown): void {
    void body;
    this.response = MockXMLHttpRequest.responsePayload;
    this.responseText = JSON.stringify(MockXMLHttpRequest.responsePayload);
    this.onload?.();
  }
}

describe("UploadPage", () => {
  beforeEach(() => {
    mockPush.mockReset();
    mockFetchJob.mockReset();
    mockFetchVideo.mockReset();
    mockFetchProcessingSession.mockReset();
    MockXMLHttpRequest.responsePayload = {
      video_id: "vid-1",
      job_id: "job-1",
      status: "queued",
      message: "queued",
    };
    vi.stubGlobal("XMLHttpRequest", MockXMLHttpRequest as unknown as typeof XMLHttpRequest);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders the YOLO26 processing duration when available", async () => {
    mockFetchJob.mockResolvedValue({
      job_id: "job-1",
      video_id: "vid-1",
      status: "completed",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      message: "completed",
      progress_pct: 100,
    });
    mockFetchVideo.mockResolvedValue({
      video_id: "vid-1",
      source_filename: "sample.mp4",
      storage_path: "data/object_store/videos/vid-1.mp4",
      duration_sec: 12,
      fps: 36.01,
      status: "completed",
      created_at: new Date().toISOString(),
      has_embedded_sei: true,
      all_tags: [],
      metadata: {
        processing_step_durations_sec: {
          extract_embedded_sei: 0.272,
          sample_object_detection_frames: 2.18,
          load_object_detection_model: 0.44,
          run_object_detection: 5.12,
          postprocess_object_detections: 0.31,
          run_object_detection_total: 8.05,
          retrieve_osm_speed_limits: 1.061,
          detect_scenarios: 0.228,
          persist_results: 0.038,
          total_processing: 37.397,
        },
      },
    });

    render(<UploadPage />);

    const fileInput = screen.getByLabelText("Select Video");
    const file = new File(["video"], "sample.mp4", { type: "video/mp4" });
    fireEvent.change(fileInput, { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload And Process" }));

    await waitFor(() => {
      expect(screen.getByText("Run YOLO26 batched inference:")).toBeInTheDocument();
    });

    expect(screen.getByText("5.12s")).toBeInTheDocument();
    expect(screen.getByText("Sample and resize YOLO26 frames:")).toBeInTheDocument();
    expect(screen.getByText("Retrieve OSM speed-limit information:")).toBeInTheDocument();
  });

  it("routes folder uploads to the folder review page after completion", async () => {
    MockXMLHttpRequest.responsePayload = {
      session_id: "session-1",
      status: "queued" as const,
      total_videos: 2,
      message: "queued",
    };
    mockFetchProcessingSession.mockResolvedValue({
      session_id: "session-1",
      source_type: "video_folder",
      display_name: "trip-01",
      status: "completed",
      total_videos: 2,
      queued_videos: 0,
      processing_videos: 0,
      completed_videos: 2,
      failed_videos: 0,
      progress_pct: 100,
      message: "done",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      items: [
        {
          video_id: "vid-1",
          job_id: "job-1",
          source_filename: "front.mp4",
          relative_path: "trip-01/front.mp4",
          status: "completed",
          progress_pct: 100,
          message: "done",
          has_video_asset: true,
          has_thumbnail_asset: true,
          has_review_export: true,
          major_events: [],
        },
      ],
    });

    render(<UploadPage />);

    fireEvent.click(screen.getByRole("button", { name: "Folder Of Videos" }));

    const folderInput = screen.getByLabelText("Select Folder Of Videos");
    const front = new File(["video"], "front.mp4", { type: "video/mp4" });
    const rear = new File(["video"], "rear.mp4", { type: "video/mp4" });
    Object.defineProperty(front, "webkitRelativePath", { value: "trip-01/front.mp4" });
    Object.defineProperty(rear, "webkitRelativePath", { value: "trip-01/rear.mp4" });

    fireEvent.change(folderInput, { target: { files: [front, rear] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload And Process" }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Open Review" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Open Review" }));
    expect(mockPush).toHaveBeenCalledWith("/review/session/session-1");
  });

  it("queues a local folder path and routes to the folder review page", async () => {
    MockXMLHttpRequest.responsePayload = {
      session_id: "session-local",
      status: "queued" as const,
      total_videos: 500,
      message: "queued",
    };
    mockFetchProcessingSession.mockResolvedValue({
      session_id: "session-local",
      source_type: "video_folder",
      display_name: "front_videos",
      status: "completed",
      total_videos: 500,
      queued_videos: 0,
      processing_videos: 0,
      completed_videos: 500,
      failed_videos: 0,
      progress_pct: 100,
      message: "Processed 500/500 videos.",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      items: [
        {
          video_id: "vid-local-1",
          job_id: "job-local-1",
          source_filename: "2026-04-07_09-57-16-front.mp4",
          relative_path: "2026-04-07_09-57-16-front.mp4",
          status: "completed",
          progress_pct: 100,
          message: "Finished 2026-04-07_09-57-16-front.mp4",
          has_video_asset: true,
          has_thumbnail_asset: false,
          has_review_export: false,
          major_events: [],
        },
      ],
    });

    render(<UploadPage />);

    fireEvent.click(screen.getByRole("button", { name: "Folder Of Videos" }));
    fireEvent.click(screen.getByRole("button", { name: "Local Folder Path" }));
    fireEvent.change(screen.getByLabelText("Local Folder Path"), {
      target: { value: "H:\\matt3r\\sei_videos_downloader\\front_videos" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Upload And Process" }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Open Review" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Open Review" }));
    expect(mockPush).toHaveBeenCalledWith("/review/session/session-local");
  });
});
