"""Pydantic schemas for completion API.

We return a stable envelope so the frontend can reliably:
- show loading/success/error states
- render intermediate/debug fields from the completion result

Envelope fields:
- ok: bool
- data: completion result when ok=True
- error: error message when ok=False
- payload: optional echo of the input payload (debug)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class CompleteRequest(BaseModel):
    """Request payload for /api/complete.

    Depending on task:
    - tail: needs head + relation + timestamp
    - head: needs tail + relation + timestamp
    - relation: needs head + tail + timestamp

    Inputs can be provided as text or ids.
    """

    task: str = Field(default="tail", description="tail|head|relation")

    # text inputs
    head_text: Optional[str] = None
    relation_text: Optional[str] = None
    tail_text: Optional[str] = None
    timestamp_text: Optional[str] = None

    # id inputs
    head: Optional[int] = None
    relation: Optional[int] = None
    tail: Optional[int] = None
    timestamp: Optional[int] = None

    # runtime options
    k: Optional[int] = None
    hist_len: Optional[int] = None


class CompleteResponse(BaseModel):
    """Response envelope."""

    ok: bool = True
    data: Optional[Any] = None
    error: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None
