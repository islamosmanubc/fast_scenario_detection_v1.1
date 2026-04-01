from fastapi import APIRouter

from app.config import get_settings

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str | bool]:
    settings = get_settings()
    return {
        "status": "ok",
        "app": "fast-scenario-api",
        "gemini_enabled": settings.ENABLE_GEMINI_ENRICHMENT,
    }
