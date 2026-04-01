from fastapi import APIRouter

from app.api.routes import admin, events, health, jobs, search, videos

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(jobs.router, prefix="/jobs", tags=["jobs"])
api_router.include_router(videos.router, prefix="/videos", tags=["videos"])
api_router.include_router(events.router, prefix="/events", tags=["events"])
api_router.include_router(search.router, prefix="/search", tags=["search"])
api_router.include_router(admin.router, tags=["ops"])
