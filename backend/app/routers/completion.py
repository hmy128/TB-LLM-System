"""Completion router.

This router wraps the completion service and returns a stable envelope.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.completion import CompleteRequest, CompleteResponse
from app.services.tgl_completion import run_completion

router = APIRouter(prefix="/api", tags=["completion"])


@router.post("/complete", response_model=CompleteResponse)
async def complete(req: CompleteRequest) -> CompleteResponse:
    payload = req.model_dump(exclude_none=True)
    try:
        out = run_completion(payload)
        return CompleteResponse(ok=True, data=out, payload=payload)
    except ValueError as e:
        # User input / mapping error
        return CompleteResponse(ok=False, error=str(e), payload=payload)
    except Exception as e:
        # Unexpected server error (still return envelope so frontend can show it)
        return CompleteResponse(ok=False, error=f"Internal error: {type(e).__name__}: {e}", payload=payload)
