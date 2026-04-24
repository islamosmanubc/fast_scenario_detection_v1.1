import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import VisualizationPage from "../app/visualization/page";

const mockPush = vi.fn();
const mockFetchEmbeddingVisualization = vi.fn();
const mockFetchSimilarVideos = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
}));

vi.mock("@/lib/api-client", () => ({
  fetchEmbeddingVisualization: (...args: unknown[]) => mockFetchEmbeddingVisualization(...args),
  fetchSimilarVideos: (...args: unknown[]) => mockFetchSimilarVideos(...args),
  videoThumbnailUrl: vi.fn((videoId: string) => `http://localhost:8000/api/videos/${videoId}/thumbnail`),
}));

describe("VisualizationPage", () => {
  beforeEach(() => {
    mockPush.mockReset();
    mockFetchEmbeddingVisualization.mockReset();
    mockFetchSimilarVideos.mockReset();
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

    expect(screen.getByText(/Embedding version:/)).toHaveTextContent("event-mixture-svd-tsne-v3");
    await waitFor(() => {
      expect(screen.getByText("Nearest neighbors")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Open Review" }));
    expect(mockPush).toHaveBeenCalledWith("/review/vid-1");
  });
});
