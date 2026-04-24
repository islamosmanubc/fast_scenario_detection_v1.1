import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import ProcessingSessionReviewPage from "../app/review/session/[sessionId]/page";

const mockPush = vi.fn();
const mockFetchProcessingSession = vi.fn();

vi.mock("next/navigation", () => ({
  useParams: () => ({ sessionId: "session-1" }),
  useRouter: () => ({ push: mockPush }),
}));

vi.mock("@/lib/api-client", () => ({
  fetchProcessingSession: (...args: unknown[]) => mockFetchProcessingSession(...args),
  videoThumbnailUrl: vi.fn((videoId: string) => `http://localhost:8000/api/videos/${videoId}/thumbnail`),
}));

describe("ProcessingSessionReviewPage", () => {
  beforeEach(() => {
    mockPush.mockReset();
    mockFetchProcessingSession.mockReset();
  });

  it("renders processed folder videos and opens a completed review", async () => {
    mockFetchProcessingSession.mockResolvedValue({
      session_id: "session-1",
      source_type: "video_folder",
      display_name: "trip-01",
      status: "completed",
      total_videos: 1,
      queued_videos: 0,
      processing_videos: 0,
      completed_videos: 1,
      failed_videos: 0,
      progress_pct: 100,
      message: "Processed 1/1 videos.",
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
          message: "Finished front.mp4",
          has_video_asset: true,
          has_thumbnail_asset: true,
          has_review_export: true,
          major_events: [
            {
              event_id: "event-1",
              event_type: "collision_warning",
              severity: "high",
              confidence: 0.91,
              difficulty_rank: 5,
              start_time_sec: 0.3,
              end_time_sec: 0.5,
              summary: "Synthetic folder event",
            },
          ],
        },
      ],
    });

    render(<ProcessingSessionReviewPage />);

    await waitFor(() => {
      expect(screen.getByText("trip-01")).toBeInTheDocument();
    });

    expect(screen.getByText("Top Detected Scenarios")).toBeInTheDocument();
    expect(screen.getByText("collision_warning")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Open Review" }));
    expect(mockPush).toHaveBeenCalledWith("/review/vid-1");
  });
});
