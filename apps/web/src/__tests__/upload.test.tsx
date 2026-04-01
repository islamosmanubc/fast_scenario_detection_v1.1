import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import UploadPage from "../app/upload/page";

const mockPush = vi.fn();
const mockFetchJob = vi.fn();
const mockFetchVideo = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
}));

vi.mock("@/lib/api-client", () => ({
  apiBaseUrl: vi.fn(() => "http://localhost:8000/api"),
  fetchJob: (...args: unknown[]) => mockFetchJob(...args),
  fetchVideo: (...args: unknown[]) => mockFetchVideo(...args),
}));

class MockXMLHttpRequest {
  static responsePayload = {
    video_id: "vid-1",
    job_id: "job-1",
    status: "queued" as const,
    message: "queued",
  };

  responseType = "";
  response: object | null = null;
  status = 200;
  upload: { onprogress: ((event: ProgressEvent) => void) | null } = { onprogress: null };
  onerror: (() => void) | null = null;
  onload: (() => void) | null = null;

  open(method: string, url: string): void {
    void method;
    void url;
  }

  send(body: FormData): void {
    void body;
    this.response = MockXMLHttpRequest.responsePayload;
    this.onload?.();
  }
}

describe("UploadPage", () => {
  beforeEach(() => {
    mockPush.mockReset();
    mockFetchJob.mockReset();
    mockFetchVideo.mockReset();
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
});
