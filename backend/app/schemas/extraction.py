from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    title: Optional[str] = Field(default=None, description="Optional document title")
    text: str = Field(..., description="Raw article text")


class Entity(BaseModel):
    id: int
    name: str
    type: Optional[str] = None
    description: Optional[str] = None


class EntityPair(BaseModel):
    h_id: int
    t_id: int
    h_name: str
    t_name: str


class RelationRetrievalItem(BaseModel):
    relation: str
    rationale: Optional[str] = None


class RelationDecision(BaseModel):
    relation: str
    confidence: float = 0.0
    short_reason: Optional[str] = None


class Triplet(BaseModel):
    h: str
    r: str
    t: str
    supported: bool
    evidence: Optional[str] = None


class Quadruple(BaseModel):
    h: str
    r: str
    t: str
    time_text: str
    time_normalized: Optional[str] = None
    evidence: Optional[str] = None


class PairIntermediate(BaseModel):
    pair: EntityPair
    evidence_snippet: str
    relation_summary: str
    retrieved_relations: List[RelationRetrievalItem]
    chosen_relation: RelationDecision
    judged_triplet: Triplet
    time_anchor: Optional[Quadruple] = None


class ExtractResponse(BaseModel):
    time_attachable: bool
    message: str
    entities: List[Entity]
    selected_entity_pairs: List[EntityPair]
    intermediates: List[PairIntermediate]
    quadruples: List[Quadruple]
