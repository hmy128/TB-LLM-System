"""Filter articles that are likely "time-attachable".

This is the extra script you requested.
It reads a DocRED-style JSON file (list of docs with fields like title/sents/vertexSet...),
reconstructs the article text, and uses a large model (the same local Llama3 API as the repo)
to judge whether the article contains at least one explicit time expression that can anchor a factual relation.

Usage:
  python -m app.scripts.filter_time_attachable \
    --input app/data/docred_train_annotated.json \
    --output /tmp/time_attachable.jsonl \
    --max 200

Requirements:
  - Start the local Llama3 server from the original repo:
      python 0.pre_model/llama3-api.py
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

from app.core.llm_client import LLMClient


YEAR_RE = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")
DATE_RE = re.compile(r"\b(?:\d{1,2}[/-])?\d{1,2}[/-]\d{2,4}\b")


def docred_to_text(doc: Dict) -> str:
    # DocRED stores sentences as lists of tokens
    sents = doc.get("sents", [])
    out_words: List[str] = []
    for sent in sents:
        out_words.extend(sent)
    return " ".join(out_words)


def is_time_attachable_llm(llm: LLMClient, title: str, text: str) -> Dict:
    prompt = f"""You are a classifier for temporal information.

Question: Can this article support extracting at least one relation fact (head, relation, tail) that can be anchored to an explicit time expression in the text?

Return JSON only:
{{
  \"time_attachable\": true/false,
  \"time_expressions\": [\"...\"],
  \"reason\": \"one short sentence\"
}}

Rules:
- If the article contains no explicit time expressions (date/year/month), answer false.
- If it contains time expressions but they are unrelated to any factual relation, answer false.
- time_expressions must be exact substrings from the article when possible.

Title: {title}

Article:
{text}
"""
    r = llm.generate(prompt, temperature=0.0, max_new_tokens=256)
    try:
        data = json.loads(r.assistant)
    except Exception:
        # fall back to a best-effort extraction
        data = {"time_attachable": False, "time_expressions": [], "reason": "LLM output not JSON"}
    # Normalize
    data["time_attachable"] = bool(data.get("time_attachable", False))
    if not isinstance(data.get("time_expressions"), list):
        data["time_expressions"] = []
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True, help="DocRED-style JSON file")
    ap.add_argument("--output", type=str, required=True, help="Output JSONL with time-attachable docs")
    ap.add_argument("--max", type=int, default=0, help="Max number of docs to process (0 = all)")
    ap.add_argument("--prefilter_regex", action="store_true", help="If set, skip LLM calls when no obvious date/year is present")
    args = ap.parse_args()

    input_path = Path(args.input)
    docs = json.loads(input_path.read_text(encoding="utf-8"))

    llm = LLMClient()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    kept = 0
    with out_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            if args.max and processed >= args.max:
                break
            title = doc.get("title", "")
            text = docred_to_text(doc)

            if args.prefilter_regex:
                if not (YEAR_RE.search(text) or DATE_RE.search(text)):
                    processed += 1
                    continue

            result = is_time_attachable_llm(llm, title=title, text=text)
            processed += 1

            if result.get("time_attachable"):
                kept += 1
                rec = {
                    "title": title,
                    "time_expressions": result.get("time_expressions", []),
                    "reason": result.get("reason"),
                    "text": text,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if processed % 20 == 0:
                print(f"processed={processed} kept={kept}")

    print(f"DONE processed={processed} kept={kept} -> {out_path}")


if __name__ == "__main__":
    main()
