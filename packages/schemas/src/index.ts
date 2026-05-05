export type JobStatus = "queued" | "processing" | "completed" | "failed";
export type UploadSourceType = "single_video" | "video_folder" | "review_json";
export type ProcessingSessionStatus = "queued" | "processing" | "completed" | "failed" | "partial";

export type Job = {
  job_id: string;
  video_id: string | null;
  session_id?: string | null;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  message?: string;
  progress_pct?: number;
};

export type UploadVideoResponse = {
  video_id: string;
  job_id: string;
  status: JobStatus;
  message: string;
};

export type UploadFolderResponse = {
  session_id: string;
  status: ProcessingSessionStatus;
  total_videos: number;
  message: string;
};

export type QueueLocalFolderRequest = {
  folder_path: string;
  display_name?: string | null;
  recursive?: boolean;
};

export type ImportReviewResponse = {
  video_id: string;
  status: VideoStatus;
  message: string;
};

export type VideoStatus = "uploaded" | "processing" | "completed" | "failed";

export type VideoRecord = {
  video_id: string;
  session_id?: string | null;
  source_filename: string;
  storage_path?: string;
  duration_sec: number;
  fps: number;
  status: VideoStatus;
  created_at: string;
  has_embedded_sei: boolean;
  has_video_asset?: boolean;
  has_thumbnail_asset?: boolean;
  has_review_export?: boolean;
  all_tags: string[];
  metadata: Record<string, unknown>;
};

export type EventSeverity = "low" | "medium" | "high" | "critical";

export type EventRecord = {
  event_id: string;
  video_id: string;
  event_type: string;
  start_frame: number;
  end_frame: number;
  start_time_sec: number;
  end_time_sec: number;
  confidence: number;
  severity: EventSeverity;
  tags: string[];
  summary: string;
  numeric_evidence: Record<string, unknown>;
};

export type ObjectDetectionBox = {
  class_name: string;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
};

export type ObjectDetectionFrame = {
  frame_seq_no: number;
  timestamp_sec: number;
  detections: ObjectDetectionBox[];
};

export type VideoObjectDetections = {
  video_id: string;
  source_fps: number;
  sampled_fps: number;
  sample_interval_frames: number;
  input_width: number;
  input_height: number;
  confidence_threshold: number;
  model_name: string;
  inference_dtype: "fp16" | "fp32";
  frames: ObjectDetectionFrame[];
};

export type TimelineEvent = {
  event_id: string;
  event_type: string;
  start_frame: number;
  end_frame: number;
  start_time_sec: number;
  end_time_sec: number;
  confidence: number;
  severity: EventSeverity;
  summary: string;
};

export type VideoTimeline = {
  video_id: string;
  fps: number;
  frame_count: number;
  duration_sec: number;
  events: TimelineEvent[];
};

export type SearchRequest = {
  query?: string;
  tags?: string[];
  limit?: number;
};

export type SearchResult = {
  video_id: string;
  event_id?: string;
  score: number;
  tags: string[];
  summary: string;
};

export type SEIFrame = {
  frame_seq_no: number;
  timestamp_sec: number;
  vehicle_speed_mps: number;
  steering_wheel_angle: number;
  linear_acceleration_mps2_x: number;
  linear_acceleration_mps2_y: number;
  linear_acceleration_mps2_z: number;
  brake_applied: boolean;
  accelerator_pedal_position: number;
  blinker_on_left: boolean;
  blinker_on_right: boolean;
  gear_state: string;
  heading_deg: number;
  autopilot_state: string;
  latitude_deg: number | null;
  longitude_deg: number | null;
  speed_limit_mps: number | null;
};

export type MajorEventSummary = {
  event_id: string;
  event_type: string;
  severity: EventSeverity;
  confidence: number;
  difficulty_rank: number;
  start_time_sec: number;
  end_time_sec: number;
  summary: string;
};

export type ProcessingSessionVideoItem = {
  video_id: string;
  job_id: string;
  source_filename: string;
  relative_path?: string | null;
  status: JobStatus;
  progress_pct?: number;
  message?: string | null;
  has_video_asset?: boolean;
  has_thumbnail_asset?: boolean;
  has_review_export?: boolean;
  major_events: MajorEventSummary[];
};

export type ProcessingSessionRecord = {
  session_id: string;
  source_type: UploadSourceType;
  display_name: string;
  status: ProcessingSessionStatus;
  total_videos: number;
  queued_videos: number;
  processing_videos: number;
  completed_videos: number;
  failed_videos: number;
  progress_pct: number;
  message?: string | null;
  created_at: string;
  updated_at: string;
  items: ProcessingSessionVideoItem[];
};

export type ReviewExportData = {
  export_version: string;
  exported_at: string;
  video: VideoRecord;
  timeline: VideoTimeline;
  events: EventRecord[];
  sei_frames: SEIFrame[];
  object_detections: VideoObjectDetections;
  major_events: MajorEventSummary[];
};

export type SimilarVideoMatch = {
  point_id?: string | null;
  point_type?: "video" | "event" | "time_series" | null;
  video_id: string;
  source_filename: string;
  session_id?: string | null;
  event_id?: string | null;
  event_type?: string | null;
  event_confidence?: number | null;
  event_severity?: EventSeverity | null;
  event_summary?: string | null;
  start_time_sec?: number | null;
  end_time_sec?: number | null;
  embedding_model?: string | null;
  similarity: number;
  all_tags: string[];
  major_events: MajorEventSummary[];
  has_thumbnail_asset: boolean;
};

export type EmbeddingVisualizationPoint = {
  point_id?: string | null;
  point_type: "video" | "event" | "time_series";
  embedding_model?: string | null;
  video_id: string;
  source_filename: string;
  session_id?: string | null;
  event_id?: string | null;
  event_type?: string | null;
  event_confidence?: number | null;
  event_severity?: EventSeverity | null;
  event_summary?: string | null;
  start_time_sec?: number | null;
  end_time_sec?: number | null;
  time_bucket_index?: number | null;
  x: number;
  y: number;
  cluster_id?: number | null;
  cluster_label?: string | null;
  all_tags: string[];
  dominant_event_types: string[];
  major_events: MajorEventSummary[];
  has_thumbnail_asset: boolean;
};

export type EmbeddingVisualizationLabel = {
  cluster_id: number;
  label: string;
  x: number;
  y: number;
  video_count: number;
  dominant_event_types: string[];
};

export type EmbeddingVisualizationResponse = {
  embedding_version: string;
  total_videos: number;
  points: EmbeddingVisualizationPoint[];
  labels: EmbeddingVisualizationLabel[];
  video_points: EmbeddingVisualizationPoint[];
  video_labels: EmbeddingVisualizationLabel[];
  event_points: EmbeddingVisualizationPoint[];
  event_labels: EmbeddingVisualizationLabel[];
  time_series_points: EmbeddingVisualizationPoint[];
  time_series_labels: EmbeddingVisualizationLabel[];
};

export type EmbeddingIndexBuildResponse = {
  status: "completed" | "partial" | "failed";
  embedding_version: string;
  indexed_videos: number;
  skipped_videos: number;
  message: string;
};

export type EventModelEmbeddingBuildStatus = {
  status: "not_started" | "queued" | "processing" | "completed" | "partial" | "failed";
  task_id?: string | null;
  total_videos: number;
  cached_videos: number;
  missing_videos: number;
  total_event_windows: number;
  chronos_event_windows: number;
  cosmos_event_windows: number;
  complete_event_windows: number;
  unavailable_event_windows: number;
  resolved_event_windows: number;
  processed_videos: number;
  current_video_id?: string | null;
  started_at?: string | null;
  updated_at?: string | null;
  completed_at?: string | null;
  message: string;
};
