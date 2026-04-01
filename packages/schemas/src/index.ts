export type JobStatus = "queued" | "processing" | "completed" | "failed";

export type Job = {
  job_id: string;
  video_id: string | null;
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

export type VideoStatus = "uploaded" | "processing" | "completed" | "failed";

export type VideoRecord = {
  video_id: string;
  source_filename: string;
  storage_path?: string;
  duration_sec: number;
  fps: number;
  status: VideoStatus;
  created_at: string;
  has_embedded_sei: boolean;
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
