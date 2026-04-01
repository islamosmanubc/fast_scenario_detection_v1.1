from fastapi import APIRouter
from shared_schemas import SearchRequest, SearchResult

router = APIRouter()


@router.post("", response_model=list[SearchResult])
def search(payload: SearchRequest) -> list[SearchResult]:
    _ = payload
    return []
