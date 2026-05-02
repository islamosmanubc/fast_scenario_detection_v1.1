import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import VisualizationPage from "../app/visualization/page";

const mockPush = vi.fn();
const mockFetchEmbeddingVisualization = vi.fn();
const mockFetchSimilarVideos = vi.fn();
const mockFetchSimilarEventWindows = vi.fn();
const mockFetchEventModelEmbeddingBuildStatus = vi.fn();
const mockStartEventModelEmbeddingBuild = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
}));

vi.mock("@/lib/api-client", () => ({
  fetchEmbeddingVisualization: (...args: unknown[]) => mockFetchEmbeddingVisualization(...args),
  fetchEventModelEmbeddingBuildStatus: (...args: unknown[]) => mockFetchEventModelEmbeddingBuildStatus(...args),
  fetchSimilarEventWindows: (...args: unknown[]) => mockFetchSimilarEventWindows(...args),
  fetchSimilarVideos: (...args: unknown[]) => mockFetchSimilarVideos(...args),
  startEventModelEmbeddingBuild: (...args: unknown[]) => mockStartEventModelEmbeddingBuild(...args),
  videoThumbnailUrl: vi.fn((videoId: string) => `http://localhost:8000/api/videos/${videoId}/thumbnail`),
}));

describe("VisualizationPage", () => {
  beforeEach(() => {
    mockPush.mockReset();
    mockFetchEmbeddingVisualization.mockReset();
    mockFetchSimilarVideos.mockReset();
    mockFetchSimilarEventWindows.mockReset();
    mockFetchEventModelEmbeddingBuildStatus.mockReset();
    mockStartEventModelEmbeddingBuild.mockReset();
  });

  it("renders the embedding map and opens the selected review", async () => {
    mockFetchEmbeddingVisualization.mockResolvedValue({
      embedding_version: "event-mixture-svd-tsne-v3",
      total_videos: 2,
      labels: [
        {
          cluster_id: 0,
          label: "Lane Departure Cluster",
          x: -1.2,
          y: 0.8,
          video_count: 3,
          dominant_event_types: ["lane_departure"],
        },
      ],
      points: [
        {
          video_id: "vid-1",
          source_filename: "lane.mp4",
          session_id: "session-1",
          x: -1.1,
          y: 0.9,
          cluster_id: 0,
          cluster_label: "Lane Departure Cluster",
          all_tags: ["lane_departure"],
          dominant_event_types: ["lane_departure"],
          major_events: [
            {
              event_id: "event-1",
              event_type: "lane_departure",
              severity: "high",
              confidence: 0.89,
              difficulty_rank: 3,
              start_time_sec: 10,
              end_time_sec: 12,
              summary: "Lane drift",
            },
          ],
          has_thumbnail_asset: true,
        },
        {
          video_id: "vid-2",
          source_filename: "mixed.mp4",
          session_id: "session-1",
          x: 0.2,
          y: 0.1,
          cluster_id: 1,
          cluster_label: "Mixed Risk Cluster",
          all_tags: ["lane_departure", "speeding"],
          dominant_event_types: ["lane_departure", "speeding"],
          major_events: [],
          has_thumbnail_asset: true,
        },
      ],
    });
    mockFetchEventModelEmbeddingBuildStatus.mockResolvedValue({
      status: "partial",
      task_id: null,
      total_videos: 2,
      cached_videos: 1,
      missing_videos: 1,
      total_event_windows: 4,
      chronos_event_windows: 2,
      cosmos_event_windows: 2,
      complete_event_windows: 2,
      unavailable_event_windows: 0,
      resolved_event_windows: 2,
      processed_videos: 0,
      current_video_id: null,
      started_at: null,
      updated_at: null,
      completed_at: null,
      message: "Event vector database is partially built.",
    });
    mockFetchSimilarVideos.mockResolvedValue([
      {
        video_id: "vid-2",
        source_filename: "mixed.mp4",
        session_id: "session-1",
        similarity: 0.92,
        all_tags: ["lane_departure", "speeding"],
        major_events: [],
        has_thumbnail_asset: true,
      },
    ]);

    render(<VisualizationPage />);

    await waitFor(() => {
      expect(screen.getByText("Lane Departure Cluster")).toBeInTheDocument();
    });

    expect(screen.getByText(/Full-video summary:/)).toHaveTextContent("event-mixture-svd-tsne-v3");
    await waitFor(() => {
      expect(screen.getByText("Nearest full videos")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Open Review" }));
    expect(mockPush).toHaveBeenCalledWith("/review/vid-1");
  });

  it("switches event-window neighbors to joint search", async () => {
    mockFetchEmbeddingVisualization.mockResolvedValue({
      embedding_version: "event-mixture-svd-tsne-v3",
      total_videos: 2,
      labels: [],
      points: [],
      event_points: [],
      time_series_points: [
        {
          point_id: "time:event-1",
          point_type: "time_series",
          video_id: "vid-1",
          event_id: "event-1",
          event_type: "harsh_turn",
          event_summary: "Harsh turn detected",
          source_filename: "turn.mp4",
          session_id: "session-1",
          x: 0,
          y: 0,
          cluster_id: 0,
          cluster_label: "Turns",
          all_tags: ["harsh_turn"],
          dominant_event_types: ["harsh_turn"],
          major_events: [
            {
              event_id: "event-1",
              event_type: "harsh_turn",
              severity: "medium",
              confidence: 0.8,
              difficulty_rank: 1,
              start_time_sec: 4,
              end_time_sec: 12,
              summary: "Harsh turn detected",
            },
          ],
          start_time_sec: 4,
          end_time_sec: 12,
          embedding_model: "amazon/chronos-2",
          has_thumbnail_asset: true,
        },
      ],
      video_points: [],
      event_labels: [],
      time_series_labels: [],
      video_labels: [],
    });
    mockFetchEventModelEmbeddingBuildStatus.mockResolvedValue({
      status: "completed",
      task_id: null,
      total_videos: 2,
      cached_videos: 2,
      missing_videos: 0,
      total_event_windows: 2,
      chronos_event_windows: 2,
      cosmos_event_windows: 2,
      complete_event_windows: 2,
      unavailable_event_windows: 0,
      resolved_event_windows: 2,
      processed_videos: 0,
      current_video_id: null,
      started_at: null,
      updated_at: null,
      completed_at: null,
      message: "Event vector database is complete.",
    });
    mockFetchSimilarEventWindows.mockResolvedValue([
      {
        point_id: "event:event-2",
        point_type: "event",
        video_id: "vid-2",
        event_id: "event-2",
        event_type: "harsh_turn",
        source_filename: "joint.mp4",
        session_id: "session-1",
        similarity: 0.55,
        all_tags: ["harsh_turn"],
        major_events: [],
        has_thumbnail_asset: true,
      },
    ]);

    render(<VisualizationPage />);

    await waitFor(() => {
      expect(mockFetchSimilarEventWindows).toHaveBeenCalledWith(
        {
          video_id: "vid-1",
          event_id: "event-1",
          point_type: "time_series",
        },
        8,
      );
    });

    fireEvent.click(screen.getByRole("button", { name: "Joint" }));

    await waitFor(() => {
      expect(mockFetchSimilarEventWindows).toHaveBeenCalledWith(
        {
          video_id: "vid-1",
          event_id: "event-1",
          point_type: "multi_vector",
        },
        8,
      );
    });
    expect(screen.getByText("Nearest event windows by joint search")).toBeInTheDocument();
  });
});
