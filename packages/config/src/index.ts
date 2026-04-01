export type FeatureFlags = {
  ENABLE_GEMINI_ENRICHMENT: boolean;
  ENABLE_EVENT_HARD_CLASSES: boolean;
  ENABLE_VIDEO_CLIP_EXPORT: boolean;
  ENABLE_TRAFFIC_CONTROL_DETECTION: boolean;
  ENABLE_MAP_SPEED_LIMITS: boolean;
};

function readFlag(name: string, defaultValue: boolean): boolean {
  const raw = process.env[name];
  if (raw === undefined) {
    return defaultValue;
  }

  return raw.toLowerCase() === "true";
}

export const featureFlags: FeatureFlags = {
  ENABLE_GEMINI_ENRICHMENT: readFlag("ENABLE_GEMINI_ENRICHMENT", false),
  ENABLE_EVENT_HARD_CLASSES: readFlag("ENABLE_EVENT_HARD_CLASSES", false),
  ENABLE_VIDEO_CLIP_EXPORT: readFlag("ENABLE_VIDEO_CLIP_EXPORT", true),
  ENABLE_TRAFFIC_CONTROL_DETECTION: readFlag("ENABLE_TRAFFIC_CONTROL_DETECTION", true),
  ENABLE_MAP_SPEED_LIMITS: readFlag("ENABLE_MAP_SPEED_LIMITS", false)
};

export const env = {
  NEXT_PUBLIC_API_BASE_URL: process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000/api",
  API_BASE_PATH: process.env.API_BASE_PATH ?? "/api",
  VECTOR_DB_PROVIDER: process.env.VECTOR_DB_PROVIDER ?? "pgvector",
  OBJECT_DETECTOR: process.env.OBJECT_DETECTOR ?? "yolo26",
  OBJECT_DETECTOR_MODEL: process.env.OBJECT_DETECTOR_MODEL ?? "yolo26n.pt",
  OBJECT_DETECTOR_DEVICE: process.env.OBJECT_DETECTOR_DEVICE ?? "cuda:0",
  OBJECT_DETECTOR_USE_FP16: process.env.OBJECT_DETECTOR_USE_FP16 ?? "true",
  OBJECT_DETECTOR_SAMPLE_FPS: process.env.OBJECT_DETECTOR_SAMPLE_FPS ?? "2.0",
  OBJECT_DETECTOR_INPUT_WIDTH: process.env.OBJECT_DETECTOR_INPUT_WIDTH ?? "640",
  OBJECT_DETECTOR_INPUT_HEIGHT: process.env.OBJECT_DETECTOR_INPUT_HEIGHT ?? "480",
  OBJECT_DETECTOR_CONFIDENCE_THRESHOLD: process.env.OBJECT_DETECTOR_CONFIDENCE_THRESHOLD ?? "0.3",
  TRACKER: process.env.TRACKER ?? "bytetrack",
  OBJECT_STORAGE_ROOT_DIR: process.env.OBJECT_STORAGE_ROOT_DIR ?? "data/object_store",
  PROCESSING_ARTIFACTS_DIR: process.env.PROCESSING_ARTIFACTS_DIR ?? "data/artifacts"
};
