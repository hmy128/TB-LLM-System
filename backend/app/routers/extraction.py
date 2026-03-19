from fastapi import APIRouter

from app.schemas.extraction import ExtractRequest, ExtractResponse
from app.services.extraction_pipeline import TimeKGExtractor

router = APIRouter(prefix="/api", tags=["extraction"])

_extractor = TimeKGExtractor()


@router.post("/extract", response_model=ExtractResponse)
def extract_article(request: ExtractRequest) -> ExtractResponse:
    """Run the pipeline on a single input article and return all intermediate results."""
    return _extractor.run(title=request.title or "", text=request.text)
