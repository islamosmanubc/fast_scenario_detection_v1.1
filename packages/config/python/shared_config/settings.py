from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[4]
_ENV_FILE = _REPO_ROOT / ".env"


class FeatureFlags(BaseModel):
    ENABLE_GEMINI_ENRICHMENT: bool = False
    ENABLE_EVENT_HARD_CLASSES: bool = False
    ENABLE_VIDEO_CLIP_EXPORT: bool = True
    ENABLE_TRAFFIC_CONTROL_DETECTION: bool = True
    ENABLE_MAP_SPEED_LIMITS: bool = True


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    APP_ENV: str = "development"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_BASE_PATH: str = "/api"

    DATABASE_URL: str = "postgresql+psycopg://fast_scenario:fast_scenario@localhost:5432/fast_scenario"
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"
    CELERY_TASK_QUEUE: str = "fast_scenario_v1"
    CELERY_TASK_ALWAYS_EAGER: bool = False
    AUTO_CREATE_DB_SCHEMA: bool = True

    MINIO_ENDPOINT: str = "localhost:9000"
    MINIO_BUCKET: str = "fast-scenario-videos"
    MINIO_ROOT_USER: str = "minioadmin"
    MINIO_ROOT_PASSWORD: str = "minioadmin"
    OBJECT_STORAGE_ROOT_DIR: str = "data/object_store"
    PROCESSING_ARTIFACTS_DIR: str = "data/artifacts"
    SEI_SOURCE_FPS: float = 36.0
    OSM_OVERPASS_ENDPOINT: str = "https://overpass-api.de/api/interpreter"
    OSM_OVERPASS_FALLBACK_ENDPOINTS: str = (
        "https://overpass.openstreetmap.fr/api/interpreter,"
        "https://lz4.overpass-api.de/api/interpreter"
    )
    OSM_OVERPASS_MAX_RETRIES_PER_ENDPOINT: int = 2
    OSM_OVERPASS_RETRY_BACKOFF_BASE_SEC: float = 0.8
    OSM_OVERPASS_RETRY_BACKOFF_MAX_SEC: float = 6.0
    OSM_SPEED_LIMIT_QUERY_RADIUS_M: float = 40.0
    OSM_SPEED_LIMIT_COORD_PRECISION: int = 4
    OSM_SPEED_LIMIT_MAX_QUERIES: int = 250
    OSM_SPEED_LIMIT_REQUEST_TIMEOUT_SEC: float = 8.0

    ENABLE_GEMINI_ENRICHMENT: bool = False
    ENABLE_EVENT_HARD_CLASSES: bool = False
    ENABLE_VIDEO_CLIP_EXPORT: bool = True
    ENABLE_TRAFFIC_CONTROL_DETECTION: bool = True
    ENABLE_MAP_SPEED_LIMITS: bool = True

    VECTOR_DB_PROVIDER: str = "pgvector"
    EVENT_EMBEDDING_CHRONOS_BATCH_SIZE: int = 64
    EVENT_EMBEDDING_COSMOS_BATCH_SIZE: int = 4
    OBJECT_DETECTOR: str = "yolo26"
    OBJECT_DETECTOR_MODEL: str = "yolo26n.pt"
    OBJECT_DETECTOR_DEVICE: str = "cpu"
    OBJECT_DETECTOR_USE_FP16: bool = False
    OBJECT_DETECTOR_SAMPLE_FPS: float = 2.0
    OBJECT_DETECTOR_INPUT_WIDTH: int = 640
    OBJECT_DETECTOR_INPUT_HEIGHT: int = 480
    OBJECT_DETECTOR_BATCH_SIZE: int = 8
    OBJECT_DETECTOR_CONFIDENCE_THRESHOLD: float = 0.3
    TRACKER: str = "bytetrack"

    @model_validator(mode="after")
    def resolve_local_paths(self) -> "AppSettings":
        object_storage = Path(self.OBJECT_STORAGE_ROOT_DIR)
        if not object_storage.is_absolute():
            self.OBJECT_STORAGE_ROOT_DIR = str((_REPO_ROOT / object_storage).resolve())

        artifacts = Path(self.PROCESSING_ARTIFACTS_DIR)
        if not artifacts.is_absolute():
            self.PROCESSING_ARTIFACTS_DIR = str((_REPO_ROOT / artifacts).resolve())
        return self

    @property
    def feature_flags(self) -> FeatureFlags:
        return FeatureFlags(
            ENABLE_GEMINI_ENRICHMENT=self.ENABLE_GEMINI_ENRICHMENT,
            ENABLE_EVENT_HARD_CLASSES=self.ENABLE_EVENT_HARD_CLASSES,
            ENABLE_VIDEO_CLIP_EXPORT=self.ENABLE_VIDEO_CLIP_EXPORT,
            ENABLE_TRAFFIC_CONTROL_DETECTION=self.ENABLE_TRAFFIC_CONTROL_DETECTION,
            ENABLE_MAP_SPEED_LIMITS=self.ENABLE_MAP_SPEED_LIMITS,
        )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()
