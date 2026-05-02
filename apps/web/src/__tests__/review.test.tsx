import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import ReviewPage from "../app/review/[videoId]/page";

const mockPush = vi.fn();
const mockFetchSimilarVideos = vi.fn();
const mockFetchSimilarEventWindows = vi.fn();

vi.mock("next/navigation", () => ({
  useParams: () => ({ videoId: "vid-1" }),
  useRouter: () => ({ push: mockPush }),
}));

vi.mock("@/lib/api-client", () => ({
  fetchVideo: vi.fn(async () => ({
    video_id: "vid-1",
    source_filename: "sample.mp4",
    storage_path: "data/object_store/videos/vid-1.mp4",
    duration_sec: 2.5,
    fps: 36,
    status: "completed",
    created_at: new Date().toISOString(),
    has_embedded_sei: true,
    all_tags: ["harsh_turn"],
    metadata: {},
  })),
  fetchVideoTimeline: vi.fn(async () => ({
    video_id: "vid-1",
    fps: 36,
    frame_count: 90,
    duration_sec: 2.5,
    events: [
      {
        event_id: "event-1",
        event_type: "harsh_turn",
        start_frame: 10,
        end_frame: 28,
        start_time_sec: 0.3,
        end_time_sec: 0.8,
        confidence: 0.82,
        severity: "medium",
        summary: "Harsh turn detected",
      },
    ],
  })),
  fetchVideoEvents: vi.fn(async () => [
    {
      event_id: "event-1",
      video_id: "vid-1",
      event_type: "harsh_turn",
      start_frame: 10,
      end_frame: 28,
      start_time_sec: 0.3,
      end_time_sec: 0.8,
      confidence: 0.82,
      severity: "medium",
      tags: ["harsh_turn"],
      summary: "Harsh turn detected",
      numeric_evidence: {
        peak_steering_wheel_angle_deg: 34.2,
      },
    },
  ]),
  fetchVideoSeiFrames: vi.fn(async () => [
    {
      frame_seq_no: 0,
      timestamp_sec: 0.0,
      vehicle_speed_mps: 11.2,
      steering_wheel_angle: 0,
      linear_acceleration_mps2_x: 0,
      linear_acceleration_mps2_y: 0,
      linear_acceleration_mps2_z: 0,
      brake_applied: false,
      accelerator_pedal_position: 0.2,
      blinker_on_left: false,
      blinker_on_right: false,
      gear_state: "GEAR_DRIVE",
      heading_deg: 0,
      autopilot_state: "NONE",
      latitude_deg: 47.62,
      longitude_deg: -122.34,
      speed_limit_mps: 13.4,
    },
    {
      frame_seq_no: 10,
      timestamp_sec: 10 / 36,
      vehicle_speed_mps: 12.5,
      steering_wheel_angle: 2,
      linear_acceleration_mps2_x: 0.1,
      linear_acceleration_mps2_y: 0.2,
      linear_acceleration_mps2_z: 0,
      brake_applied: false,
      accelerator_pedal_position: 0.3,
      blinker_on_left: false,
      blinker_on_right: false,
      gear_state: "GEAR_DRIVE",
      heading_deg: 1,
      autopilot_state: "NONE",
      latitude_deg: 47.62,
      longitude_deg: -122.34,
      speed_limit_mps: 13.4,
    },
  ]),
  fetchVideoObjectDetections: vi.fn(async () => ({
    video_id: "vid-1",
    source_fps: 36,
    sampled_fps: 2,
    sample_interval_frames: 18,
    input_width: 640,
    input_height: 480,
    confidence_threshold: 0.3,
    model_name: "yolo26n.pt",
    inference_dtype: "fp16",
    frames: [
      {
        frame_seq_no: 10,
        timestamp_sec: 10 / 36,
        detections: [
          {
            class_name: "car",
            confidence: 0.91,
            x1: 10,
            y1: 20,
            x2: 110,
            y2: 140,
          },
        ],
      },
    ],
  })),
  fetchSimilarVideos: (...args: unknown[]) => mockFetchSimilarVideos(...args),
  fetchSimilarEventWindows: (...args: unknown[]) => mockFetchSimilarEventWindows(...args),
  videoAssetUrl: vi.fn(() => "http://localhost:8000/api/videos/vid-1/asset"),
  videoThumbnailUrl: vi.fn((videoId: string) => `http://localhost:8000/api/videos/${videoId}/thumbnail`),
}));

describe("ReviewPage", () => {
  beforeEach(() => {
    mockPush.mockReset();
    mockFetchSimilarVideos.mockReset();
    mockFetchSimilarEventWindows.mockReset();
    mockFetchSimilarVideos.mockResolvedValue([
      {
        video_id: "vid-2",
        source_filename: "neighbor.mp4",
        session_id: "session-1",
        similarity: 0.93,
        all_tags: ["harsh_turn", "speeding"],
        major_events: [
          {
            event_id: "neighbor-event-1",
            event_type: "harsh_turn",
            severity: "high",
            confidence: 0.91,
            difficulty_rank: 2,
            start_time_sec: 0.4,
            end_time_sec: 0.9,
            summary: "Neighbor harsh turn event",
          },
        ],
        has_thumbnail_asset: true,
      },
    ]);
	    mockFetchSimilarEventWindows.mockResolvedValue([
	      {
	        video_id: "vid-3",
	        source_filename: "joint-neighbor.mp4",
	        session_id: "session-1",
	        embedding_model: "Chronos + Cosmos · RRF · zvec",
	        similarity: 0.67,
	        start_time_sec: 0.5,
	        end_time_sec: 1.0,
	        all_tags: ["harsh_turn"],
        major_events: [
          {
            event_id: "neighbor-event-2",
            event_type: "harsh_turn",
            severity: "medium",
            confidence: 0.88,
            difficulty_rank: 1,
            start_time_sec: 0.5,
            end_time_sec: 1.0,
            summary: "Joint neighbor event",
          },
        ],
        has_thumbnail_asset: false,
      },
    ]);
  });

  it("renders timeline and filmstrip event details", async () => {
    render(<ReviewPage />);

    await waitFor(() => {
      expect(screen.getByText("Timeline")).toBeInTheDocument();
    });

    expect(screen.getByText("Filmstrip (Event Segments)")).toBeInTheDocument();
    expect(screen.getByText("Frames 10 - 28")).toBeInTheDocument();
    expect(screen.getByText(/Confidence: 0.82/)).toBeInTheDocument();
    expect(screen.getByText("Harsh turn detected")).toBeInTheDocument();
    expect(screen.getByLabelText("harsh_turn | start: 0.30s | end: 0.80s")).toBeInTheDocument();
    expect(screen.getByText(/Current ego speed:/)).toBeInTheDocument();
    expect(screen.getByText(/Current speed limit:/)).toBeInTheDocument();
    expect(screen.getByText(/YOLO26 overlay: model yolo26n.pt/)).toBeInTheDocument();
    expect(screen.getByLabelText("Ego lane region of interest")).toBeInTheDocument();

    const seekButton = screen.getByRole("button", { name: "Jump to harsh_turn start frame 10" });
    const video = screen.getByTestId("review-video") as HTMLVideoElement;
    fireEvent.click(seekButton);

    expect(video.currentTime).toBeCloseTo(10 / 36, 4);
    expect(screen.getByText(/Current: .* \(frame 10\)/)).toBeInTheDocument();
    expect(screen.getByLabelText("car estimated distance 60.0 meters")).toBeInTheDocument();
    expect(screen.getByText(/Highlighted in-lane lead vehicle:/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Retrieve Similar Videos" }));

    await waitFor(() => {
      expect(screen.getByText("neighbor.mp4")).toBeInTheDocument();
    });
	    expect(mockFetchSimilarVideos).toHaveBeenCalledWith("vid-1", 8);
	    expect(screen.getByText(/Similarity: 0.93/)).toBeInTheDocument();
	    expect(screen.getByText("0.40s - 0.90s")).toBeInTheDocument();
	    expect(screen.getByText("Neighbor harsh turn event")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Joint" }));
    fireEvent.click(screen.getByRole("button", { name: "Retrieve Similar Videos" }));

    await waitFor(() => {
      expect(screen.getByText("joint-neighbor.mp4")).toBeInTheDocument();
    });
    expect(mockFetchSimilarEventWindows).toHaveBeenCalledWith(
      {
        video_id: "vid-1",
        event_id: "event-1",
        point_type: "multi_vector",
      },
      8,
    );
	    expect(screen.getByText("Similar Event Windows By Joint Search")).toBeInTheDocument();
	    expect(screen.getByText("Matched window: 0.50s - 1.00s")).toBeInTheDocument();
	    expect(screen.getByText(/RRF score: 0.6700/)).toBeInTheDocument();
	    expect(screen.getByText("Joint neighbor event")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /joint-neighbor\.mp4/i }));
    expect(mockPush).toHaveBeenCalledWith("/review/vid-3");
  });
});
