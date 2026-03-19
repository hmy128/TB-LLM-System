import json
from dataclasses import dataclass
from typing import List, Optional

import requests

from app.core.config import settings


@dataclass
class LLMResponse:
    raw: str
    assistant: str


def _extract_assistant_text(decoded: str) -> str:
    """Extract the assistant message from a Llama-3 chat template decode.

    The original repo's 0.pre_model/llama3-api.py returns a fully-decoded string that
    contains template tokens like:

        <|start_header_id|>assistant<|end_header_id|> ... <|eot_id|>

    We slice out the assistant span and strip it.
    """

    start_token = "<|start_header_id|>assistant<|end_header_id|>"
    end_token = "<|eot_id|>"

    start_pos = decoded.find(start_token)
    if start_pos >= 0:
        after = decoded[start_pos + len(start_token) :]
        end_pos = after.find(end_token)
        if end_pos >= 0:
            return after[:end_pos].strip()
        return after.strip()

    # Fallback: no tokens found (some deployments may differ)
    return decoded.strip()


class LLMClient:
    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or settings.LLM_BASE_URL).rstrip("/")

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        timeout_s: int = 180,
    ) -> LLMResponse:
        payload = {
            "system_prompt": system_prompt,
            "message": [prompt],
            "temperature": temperature if temperature is not None else settings.LLM_TEMPERATURE,
            "max_new_tokens": max_new_tokens if max_new_tokens is not None else settings.LLM_MAX_NEW_TOKENS,
        }

        r = requests.post(self.base_url + "/", json=payload, timeout=timeout_s)
        r.raise_for_status()

        # The server returns a JSON list of decoded strings.
        # Unfortunately it returns as text representation sometimes, so be defensive.
        try:
            data = r.json()
        except Exception:
            data = json.loads(r.text)

        if not isinstance(data, list) or not data:
            return LLMResponse(raw=str(data), assistant="")

        decoded = data[0]
        assistant = _extract_assistant_text(decoded)
        return LLMResponse(raw=decoded, assistant=assistant)

    def generate_batch(
        self,
        prompts: List[str],
        system_prompt: str = "",
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        timeout_s: int = 300,
    ) -> List[LLMResponse]:
        payload = {
            "system_prompt": system_prompt,
            "message": prompts,
            "temperature": temperature if temperature is not None else settings.LLM_TEMPERATURE,
            "max_new_tokens": max_new_tokens if max_new_tokens is not None else settings.LLM_MAX_NEW_TOKENS,
        }
        r = requests.post(self.base_url + "/", json=payload, timeout=timeout_s)
        r.raise_for_status()
        try:
            data = r.json()
        except Exception:
            data = json.loads(r.text)

        out: List[LLMResponse] = []
        if isinstance(data, list):
            for decoded in data:
                out.append(LLMResponse(raw=str(decoded), assistant=_extract_assistant_text(str(decoded))))
        return out
