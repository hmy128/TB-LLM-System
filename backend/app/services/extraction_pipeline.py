import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dateutil import parser as dateutil_parser

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore

from app.core.config import settings
from app.core.llm_client import LLMClient
from app.schemas.extraction import (
    Entity,
    EntityPair,
    ExtractResponse,
    PairIntermediate,
    Quadruple,
    RelationDecision,
    RelationRetrievalItem,
    Triplet,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def read_jsonl(file_path: Path) -> List[dict]:
    data: List[dict] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def load_relations() -> Tuple[List[str], Dict[str, str]]:
    """Load relation name list from rel_info.json.
    Returns:
        relations: list of relation human-readable names
        name2pid: mapping name -> property id (e.g., P580)
    """
    rel_info_path = DATA_DIR / "rel_info.json"
    rel_info = json.loads(rel_info_path.read_text(encoding="utf-8"))
    # rel_info in repo is a dict: {"P6": "head of government", ...}
    pid2name = rel_info
    name2pid = {v: k for k, v in pid2name.items()}
    relations = sorted(list(name2pid.keys()))
    return relations, name2pid


SENT_SPLIT_RE = re.compile(r"(?<=[。！？.!?])\s+")


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = SENT_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def evidence_snippet(text: str, h: str, t: str, max_sents: int = 3) -> str:
    """Mimic the repo's evidence gathering: prefer sentences containing both entities."""
    sents = split_sentences(text)
    both = [s for s in sents if (h in s and t in s)]
    if both:
        return " ".join(both[:max_sents])
    either = [s for s in sents if (h in s or t in s)]
    return " ".join(either[:max_sents]) if either else text[:600]


JSON_BLOCK_RE = re.compile(r"\{.*\}|\[.*\]", re.S)


def _safe_json_loads(s: str) -> Optional[object]:
    s = s.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        m = JSON_BLOCK_RE.search(s)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None


def normalize_time(time_text: str) -> Optional[str]:
    """Normalize a time expression to YYYY-MM-DD or YYYY when possible."""
    if not time_text or time_text.strip().upper() in {"NONE", "NO", "N/A"}:
        return None

    t = time_text.strip()

    # Year-only quick path
    m = re.search(r"(?<!\d)(\d{4})(?!\d)", t)
    if m and len(t) <= 8:
        return m.group(1)

    try:
        dt = dateutil_parser.parse(t, fuzzy=True, default=dateutil_parser.parse("2000-01-01"))
        return dt.strftime("%Y-%m-%d")
    except Exception:
        # fallback to year if present
        if m:
            return m.group(1)
        return None


class TimeKGExtractor:
    """Single-document pipeline built from the original EP-RSR repo's prompting stages."""

    def __init__(self, llm: Optional[LLMClient] = None):
        self.llm = llm or LLMClient()
        self.relations, self.rel_name2pid = load_relations()
        # From the original repo: rel2temp_with_1.json (Pxx -> template)
        self.rel_pid2temp = json.loads((DATA_DIR / "rel2temp_with_1.json").read_text(encoding="utf-8"))

        # Embedding retrieval assets (loaded lazily)
        self._embedder = None
        self._train_embeddings = None
        self._train_embeddings_norm = None
        self._train_meta = None

    # ---------- Embedding retrieval helpers (from EP-RSR retrieval idea) ----------
    @staticmethod
    def _read_jsonl(path: Path) -> List[dict]:
        out = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                out.append(json.loads(line))
        return out

    @staticmethod
    def _deal_head_description(entity: str, entity_description: str) -> str:
        prefix = entity + " is "
        if entity_description.startswith(prefix):
            return entity_description[len(prefix):]
        return entity_description

    @staticmethod
    def _add_period_if_missing(s: str) -> str:
        punctuation = set('!.,?;:')
        s = (s or "").rstrip()
        if s and s[-1] in punctuation:
            return s[:-1] + ","
        return s + ","

    @classmethod
    def _build_embedding_sentence(cls, entity_h: str, entity_t: str, h_desc: str, t_desc: str, entities_description: str) -> str:
        h_desc = cls._add_period_if_missing(h_desc)
        t_desc = cls._add_period_if_missing(t_desc)
        h_desc = cls._deal_head_description(entity_h, h_desc)
        t_desc = cls._deal_head_description(entity_t, t_desc)
        return f"\u201c{entity_h}\u201d is {h_desc}\u201c{entity_t}\u201d is {t_desc}the relation between \u201c{entity_h}\u201d and \u201c{entity_t}\u201d in the context:{entities_description}"

    def _ensure_embedding_assets(self) -> None:
        if settings.RETRIEVAL_MODE.lower() != "embedding":
            return
        if self._train_embeddings_norm is not None:
            return

        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed. Please `pip install sentence-transformers`. ")

        # Resolve paths relative to repo root (timekg_system/)
        root = Path(__file__).resolve().parents[3]
        emb_path = Path(settings.TRAIN_EMBEDDINGS_PATH)
        meta_path = Path(settings.TRAIN_META_JSONL_PATH)
        if not emb_path.is_absolute():
            emb_path = root / emb_path
        if not meta_path.is_absolute():
            meta_path = root / meta_path

        if not emb_path.exists():
            raise FileNotFoundError(
                f"Train embeddings not found: {emb_path}. Please copy your generated 'docred_train_annotated_embeddings_0-3053.npy' to this path or set TRAIN_EMBEDDINGS_PATH."
            )
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Train meta jsonl not found: {meta_path}. This file must align with embeddings row order. Please copy your generated train_annotated relation_summary jsonl here or set TRAIN_META_JSONL_PATH."
            )

        self._embedder = SentenceTransformer(settings.EMBEDDING_MODEL_PATH)
        train_emb = np.load(str(emb_path))
        if train_emb.ndim != 2:
            raise ValueError(f"Invalid train embedding shape: {train_emb.shape}")
        train_emb = train_emb.astype(np.float32)
        # normalize for fast cosine similarity
        norms = np.linalg.norm(train_emb, axis=1, keepdims=True) + 1e-12
        train_emb_norm = train_emb / norms

        train_meta = self._read_jsonl(meta_path)
        if len(train_meta) != train_emb_norm.shape[0]:
            raise ValueError(
                f"Train meta length ({len(train_meta)}) != embeddings rows ({train_emb_norm.shape[0]}). They must match exactly."
            )

        self._train_embeddings = train_emb
        self._train_embeddings_norm = train_emb_norm
        self._train_meta = train_meta

    # ---------- Stage 0: entity extraction (added) ----------
    def extract_entities(self, title: str, text: str) -> List[Entity]:
        prompt = f"""You are doing information extraction.

Given an article, extract a list of salient entities that appear explicitly in the text.
Return JSON only.

Output JSON schema:
[
  {{"name": "...", "type": "PERSON|ORG|GPE|LOC|EVENT|WORK|OTHER"}}
]

Rules:
- Entities MUST appear in the text.
- Keep names short and surface-form (no explanations).
- Prefer persons, organizations, countries/cities, works, events.
- Maximum {settings.MAX_ENTITIES} entities.
- Do NOT output anything except JSON.

Title: {title}

Text:
{text}
"""
        r = self.llm.generate(prompt, temperature=0.2, max_new_tokens=768)
        data = _safe_json_loads(r.assistant)
        entities: List[Entity] = []
        seen = set()
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", "")).strip()
                if not name or name in seen:
                    continue
                if name not in text:
                    continue
                seen.add(name)
                etype = item.get("type")
                entities.append(Entity(id=len(entities), name=name, type=etype))
                if len(entities) >= settings.MAX_ENTITIES:
                    break
        return entities

    # ---------- Stage 1: entity pair selection (from repo) ----------
    def select_entity_pairs(self, title: str, text: str, entities: List[Entity]) -> List[EntityPair]:
        entity_list = [e.name for e in entities]
        instruction = """
Given a text and an entity list as input, list the entity pairs that can be identified as possibly containing a relation.

STRICT OUTPUT RULES:
1. Output ONLY entity pairs.
2. Each line must follow EXACTLY this format:
entity_h ## entity_t
3. entity_h and entity_t MUST be copied EXACTLY from the provided entity list.
4. Do NOT create new entity names.
5. Do NOT add explanations, numbering, or extra text.
6. Do NOT output entities that are not in the entity list.
7. Do NOT output empty lines.
"""
        prompt = f"""{instruction}

## Text:
{text}

## Entity list:
{entity_list}
"""
        r = self.llm.generate(prompt, temperature=0.2, max_new_tokens=1024)
        lines = [ln.strip() for ln in r.assistant.splitlines() if ln.strip()]
        pairs: List[EntityPair] = []
        seen = set()
        name2id = {e.name: e.id for e in entities}
        for ln in lines:
            if "##" not in ln:
                continue
            h, t = [x.strip() for x in ln.split("##", 1)]
            if h not in name2id or t not in name2id:
                continue
            key = (name2id[h], name2id[t])
            if key in seen:
                continue
            seen.add(key)
            pairs.append(EntityPair(h_id=key[0], t_id=key[1], h_name=h, t_name=t))
            if len(pairs) >= settings.MAX_ENTITY_PAIRS:
                break
        return pairs

    # ---------- Stage 2: entity information (from repo style) ----------
    def describe_entities(self, title: str, text: str, entities: List[Entity]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for e in entities:
            prompt = f"""The text is as follows:

{title}
{text}

What is "{e.name}"? (For example, US is a country and 12 is a number) Answer in one sentence.
Only output answers without outputting anything else.
The answer is:"""
            r = self.llm.generate(prompt, temperature=0.2, max_new_tokens=128)
            out[e.name] = r.assistant.strip()
        return out

    # ---------- Stage 3: relation summary (from repo style) ----------
    def summarize_relation(self, title: str, text: str, h: str, t: str) -> str:
        prompt = f"""The text is as follows:

{title}
{text}

What is the relationship between {h} and {t}?
Answer in one sentence.
Only output answers without outputting anything else."""
        r = self.llm.generate(prompt, temperature=0.2, max_new_tokens=128)
        return r.assistant.strip()

    # ---------- Stage 4: retrieval ----------
    # Required change: retrieve candidate relations by nearest-neighbor search over
    # docred_train_annotated_embeddings_0-3053.npy (generated by the user's script).
    def retrieve_relations(
        self,
        *,
        h: str,
        t: str,
        h_desc: str,
        t_desc: str,
        context: str,
        top_k: int,
        nn_k: int = 20,
    ) -> List[RelationRetrievalItem]:
        mode = (settings.RETRIEVAL_MODE or "embedding").lower()

        # --- Embedding retrieval (preferred) ---
        if mode == "embedding":
            self._ensure_embedding_assets()
            assert self._embedder is not None
            assert self._train_embeddings_norm is not None
            assert self._train_meta is not None

            # IMPORTANT: sentence format must match the one used for train embeddings
            query_sentence = self._build_embedding_sentence(
                h,
                t,
                h_desc or "no description",
                t_desc or "no description",
                context or "",
            )
            q = self._embedder.encode([query_sentence], normalize_embeddings=True)
            q = q.astype(np.float32)[0]

            # cosine similarity with pre-normalized train embeddings (dot product)
            sims = np.dot(self._train_embeddings_norm, q).astype(float)

            if nn_k <= 0:
                nn_k = max(top_k, 20)
            nn_k = min(nn_k, sims.shape[0])

            # top nn_k indices
            top_idx = np.argpartition(-sims, nn_k - 1)[:nn_k]
            top_idx = top_idx[np.argsort(-sims[top_idx])]

            # Aggregate relation votes from retrieved train rows
            rel_best: Dict[str, float] = {}
            rel_example_title: Dict[str, str] = {}
            rel_example_text: Dict[str, str] = {}

            for i in top_idx:
                meta = self._train_meta[int(i)]
                score = float(sims[int(i)])
                ex_title = str(meta.get("title", ""))

                labels = meta.get("label_rel") or meta.get("label") or meta.get("labels")
                # 容错：如果有人把 label_rel 写成字符串，就拆一下
                if isinstance(labels, str):
                    labels = [x.strip() for x in labels.replace(";", ",").split(",") if x.strip()]
                if not isinstance(labels, list):
                    continue

                ex_text = str(meta.get("entities_description", "")).strip()

                for rel in labels:
                    if not isinstance(rel, str):
                        continue
                    if rel == "no_relation":
                        continue
                    if (rel not in rel_best) or (score > rel_best[rel]):
                        rel_best[rel] = score
                        rel_example_title[rel] = ex_title
                        rel_example_text[rel] = ex_text

            ranked = sorted(rel_best.items(), key=lambda x: x[1], reverse=True)[:top_k]

            out: List[RelationRetrievalItem] = []
            for rel, sc in ranked:
                example_title = rel_example_title.get(rel, "")
                example_text = rel_example_text.get(rel, "")
                if example_text:
                    example_text = (example_text[:160] + "…") if len(example_text) > 160 else example_text

                rationale = f"retrieved from train embeddings | best_sim={sc:.3f}"
                if example_title:
                    rationale += f" | example_title={example_title}"
                if example_text:
                    rationale += f" | example={example_text}"

                out.append(RelationRetrievalItem(relation=rel, rationale=rationale))
            return out

        # --- Fallback: LLM ranking over relation inventory (legacy) ---
        rels = self.relations
        rel_list_str = "\n".join([f"- {x}" for x in rels])
        prompt = f"""You are a retrieval module.

    Given the context about the head and tail entities, select the TOP {top_k} most plausible relations from the candidate list.

    Return JSON only.
    Output schema:
    [
    {{"relation": "<relation name from list>", "rationale": "<short reason>"}}
    ]

    Rules:
    - relation MUST be copied exactly from the list.
    - Do NOT output relations not in the list.
    - No additional text.

    Head: {h}
    Tail: {t}
    Head description: {h_desc}
    Tail description: {t_desc}
    Context:
    {context}

    Candidate relations:
    {rel_list_str}
    """
        r = self.llm.generate(prompt, temperature=0.0, max_new_tokens=512)
        data = _safe_json_loads(r)
        out: List[RelationRetrievalItem] = []
        if isinstance(data, list):
            for item in data[:top_k]:
                if isinstance(item, dict) and isinstance(item.get("relation"), str):
                    out.append(RelationRetrievalItem(relation=item["relation"], rationale=str(item.get("rationale", ""))))
        return out


        # --- Fallback: LLM ranking over relation inventory (legacy) ---
        rels = self.relations
        rel_list_str = "\\n".join([f"- {x}" for x in rels])
        prompt = f"""You are a retrieval module.

Given the context about the head and tail entities, select the TOP {top_k} most plausible relations from the candidate list.

Return JSON only.
Output schema:
[
  {{"relation": "<relation name from list>", "rationale": "<short reason>"}}
]

Rules:
- relation MUST be copied exactly from the list.
- Do NOT output relations not in the list.
- No additional text.

Head: {h}
Tail: {t}
Head description: {h_desc}
Tail description: {t_desc}
Context:
{context}

Candidate relations:
{rel_list_str}
"""
        r = self.llm.generate(prompt, temperature=0.0, max_new_tokens=512)
        data = _safe_json_loads(r.assistant)
        out: List[RelationRetrievalItem] = []
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                rel = str(item.get("relation", "")).strip()
                if rel in rels:
                    out.append(RelationRetrievalItem(relation=rel, rationale=str(item.get("rationale", "")).strip() or None))
                if len(out) >= top_k:
                    break
        return out

    def render_relation_template(self, rel_name: str, h: str, t: str) -> str:
        pid = self.rel_name2pid.get(rel_name)
        if pid and pid in self.rel_pid2temp:
            tmp = self.rel_pid2temp[pid]
        else:
            tmp = self.rel_pid2temp.get("no_relation", "<head> <tail>")
        return tmp.replace("<head>", h).replace("<tail>", t)

# ---------- Stage 5: multiple-choice decision (LLM) ----------
    def choose_relation(
        self,
        text: str,
        h: str,
        t: str,
        evidence: str,
        h_desc: str,
        t_desc: str,
        candidates: List[str],
    ) -> RelationDecision:
        cand_lines = []
        for c in candidates + ["no_relation"]:
            tmpl = self.render_relation_template(c, h, t) if c != "no_relation" else "(none)"
            cand_lines.append(f"- {c}: {tmpl}")
        cand_str = "\n".join(cand_lines)
        prompt = f"""You are a relation classifier for document-level relation extraction.

Decide the best relation between head and tail, using ONLY the given evidence.

Return JSON only with this schema:
{{
  "relation": "<one item from candidate list or no_relation>",
  "confidence": 0.0-1.0,
  "short_reason": "<one short sentence>"
}}

Head: {h}
Tail: {t}

Head description: {h_desc}
Tail description: {t_desc}

Evidence snippet:
{evidence}

Candidate relations:
{cand_str}
"""
        r = self.llm.generate(prompt, temperature=0.0, max_new_tokens=256)
        data = _safe_json_loads(r.assistant) or {}
        rel = str(data.get("relation", "no_relation")).strip()
        if rel not in set(candidates + ["no_relation"]):
            rel = "no_relation"
        try:
            conf = float(data.get("confidence", 0.0))
        except Exception:
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        reason = str(data.get("short_reason", "")).strip() or None
        return RelationDecision(relation=rel, confidence=conf, short_reason=reason)

    # ---------- Stage 6: triplet fact judgement (LLM) ----------
    def judge_fact(self, text: str, h: str, r: str, t: str, evidence: str) -> Triplet:
        prompt = f"""You are a fact-checker.

Given the article and an extracted triplet (head, relation, tail), decide whether the triplet is supported by the text.

Return JSON only:
{{
  "supported": true/false,
  "evidence": "<a short quote or paraphrase from the text that supports/refutes>",
  "note": "<optional short note>"
}}

Article:
{text}

Triplet:
({h}, {r}, {t})

Evidence snippet (may help):
{evidence}
"""
        resp = self.llm.generate(prompt, temperature=0.0, max_new_tokens=256)
        data = _safe_json_loads(resp.assistant) or {}
        supported = bool(data.get("supported", False))
        ev = str(data.get("evidence", "")).strip() or None
        return Triplet(h=h, r=r, t=t, supported=supported, evidence=ev)

    # ---------- Stage 7: time anchoring (added) ----------
    def anchor_time(self, text: str, h: str, r: str, t: str, evidence: str) -> Optional[Quadruple]:
        prompt = f"""You are a temporal grounding module.

Given an article and a supported fact (head, relation, tail), find the time expression in the article that best anchors WHEN this relation holds (e.g., a date, year, month-year, or time range).

Return JSON only:
{{
  "time_text": "<exact time expression copied from the text, or NONE if not present>",
  "evidence": "<the sentence/phrase where the time is mentioned>"
}}

Rules:
- time_text must be a substring that appears in the article, if possible.
- If you cannot find any explicit time expression, output time_text as NONE.

Article:
{text}

Fact:
({h}, {r}, {t})

Evidence snippet:
{evidence}
"""
        resp = self.llm.generate(prompt, temperature=0.0, max_new_tokens=256)
        data = _safe_json_loads(resp.assistant) or {}
        time_text = str(data.get("time_text", "")).strip()
        if not time_text or time_text.upper() == "NONE":
            return None
        if time_text not in text:
            # allow minor normalization, but keep original for display
            pass
        normalized = normalize_time(time_text)
        ev = str(data.get("evidence", "")).strip() or None
        return Quadruple(h=h, r=r, t=t, time_text=time_text, time_normalized=normalized, evidence=ev)

    # ---------- Orchestrator ----------
    def run(self, title: str, text: str) -> ExtractResponse:
        title = title or "Untitled"
        entities = self.extract_entities(title, text)
        entity_desc = self.describe_entities(title, text, entities) if entities else {}
        for e in entities:
            if e.name in entity_desc:
                e.description = entity_desc[e.name]

        pairs = self.select_entity_pairs(title, text, entities) if entities else []
        intermediates: List[PairIntermediate] = []
        quadruples: List[Quadruple] = []

        # Cap pairs to avoid massive requests
        for pair in pairs[: settings.MAX_ENTITY_PAIRS]:
            h = pair.h_name
            t = pair.t_name
            ev = evidence_snippet(text, h, t)
            rel_sum = self.summarize_relation(title, text, h, t)

            retrieved = self.retrieve_relations(
                h=h,
                t=t,
                h_desc=entity_desc.get(h, "no description"),
                t_desc=entity_desc.get(t, "no description"),
                context=ev,
                top_k=settings.RETRIEVAL_TOP_K,
                nn_k=20,
            )
            retrieved_names = [x.relation for x in retrieved] or []

            chosen = self.choose_relation(
                text=text,
                h=h,
                t=t,
                evidence=ev,
                h_desc=entity_desc.get(h, "no description"),
                t_desc=entity_desc.get(t, "no description"),
                candidates=retrieved_names or self.relations[: settings.RETRIEVAL_TOP_K],
            )

            judged = self.judge_fact(text, h, chosen.relation, t, ev) if chosen.relation != "no_relation" else Triplet(h=h, r="no_relation", t=t, supported=False, evidence=None)

            q: Optional[Quadruple] = None
            if judged.supported and chosen.relation != "no_relation":
                q = self.anchor_time(text, h, chosen.relation, t, ev)
                if q:
                    quadruples.append(q)

            intermediates.append(
                PairIntermediate(
                    pair=pair,
                    evidence_snippet=ev,
                    relation_summary=rel_sum,
                    retrieved_relations=retrieved,
                    chosen_relation=chosen,
                    judged_triplet=judged,
                    time_anchor=q,
                )
            )

        time_attachable = len(quadruples) > 0
        msg = "OK: extracted quadruples." if time_attachable else "No quadruples found (article may not be time-attachable)."

        return ExtractResponse(
            time_attachable=time_attachable,
            message=msg,
            entities=entities,
            selected_entity_pairs=pairs,
            intermediates=intermediates,
            quadruples=quadruples,
        )
