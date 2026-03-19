from __future__ import annotations
import json
import os
import pickle
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from app.core.config import settings
from app.core.llm_client import LLMClient
from app.tgl_modules.regcn import REGCN


def _is_int_like(s: str) -> bool:
    return bool(re.fullmatch(r"\d+", str(s).strip()))


def _parse_year(s: str) -> Optional[int]:
    s = s.strip()
    if not s:
        return None
    m = re.match(r"(\d{4})[-/\.]\d{1,2}[-/\.]\d{1,2}", s)
    if m:
        return int(m.group(1))
    m = re.match(r"(\d{4})", s)
    if m:
        return int(m.group(1))
    if _is_int_like(s):
        return int(s)
    return None


def _safe_device(device_str: str) -> torch.device:
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_str)
    return torch.device("cpu")


@dataclass
class Resolved:
    input: str
    resolved: str
    id: int
    method: str


@dataclass
class TaskRuntime:
    task: str
    dataset: str
    data_dir: str
    ent2id: Dict[str, int]
    rel2id: Dict[str, int]
    ts2id: Dict[str, int]
    id2ent: Dict[int, str]
    id2rel: Dict[int, str]
    id2ts: Dict[int, str]
    graph_dict: Dict[Any, Any]
    all_times_sorted: List[int]
    num_ent: int
    num_rel: int
    tkg_model: Any


class TGLCompletionService:
    def __init__(self) -> None:
        self.device = _safe_device(settings.TGL_DEVICE)
        self.llm_proxy = LLMClient(base_url=settings.LLM_BASE_URL)
        self.data_root = os.path.abspath(getattr(settings, "TGL_DATA_ROOT", settings.TGL_DATA_PATH))
        self._loaded_llm = False
        self._loading_llm_err = None
        self._rt: Dict[str, TaskRuntime] = {}
        self._base_num_rel: Optional[int] = None
        self.tokenizer = None
        self.llama = None

    # ---------------- LLM ----------------
    def ensure_llm_loaded(self):
        if self._loaded_llm:
            return
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(settings.TGL_BASE_MODEL, padding_side="right")
            base = AutoModelForCausalLM.from_pretrained(
                settings.TGL_BASE_MODEL,
                device_map="auto" if self.device.type == "cuda" else None,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                load_in_8bit=True if self.device.type == "cuda" else False,
            )
            base.resize_token_embeddings(len(self.tokenizer))

            # ✅ 改成你 config.py 中定义的字段名称
            self.llama = PeftModel.from_pretrained(base, settings.TGL_LLM_CKPT_TAIL, adapter_name="tail")
            if os.path.isdir(settings.TGL_LLM_CKPT_HEAD):
                self.llama.load_adapter(settings.TGL_LLM_CKPT_HEAD, adapter_name="head")
            if os.path.isdir(settings.TGL_LLM_CKPT_REL):
                self.llama.load_adapter(settings.TGL_LLM_CKPT_REL, adapter_name="relation")

            self.llama.eval()
            self._loaded_llm = True
        except Exception as e:
            self._loading_llm_err = f"[LLM Load Error] {e}"
            raise

    # ---------------- Dataset ----------------
    def ensure_task_loaded(self, task: str) -> TaskRuntime:
        if task in self._rt:
            return self._rt[task]
        ds_map = {
            "tail": settings.TGL_DATASET_TAIL,
            "head": settings.TGL_DATASET_HEAD,
            "relation": settings.TGL_DATASET_REL,
        }
        ckpt_map = {
            "tail": settings.TGL_TKG_CKPT_TAIL,
            "head": settings.TGL_TKG_CKPT_HEAD,
            "relation": settings.TGL_TKG_CKPT_REL,
        }
        data_dir = os.path.join(self.data_root, ds_map[task])
        with open(os.path.join(data_dir, "entity2id.json"), "r") as f:
            ent2id = json.load(f)
        with open(os.path.join(data_dir, "relation2id.json"), "r") as f:
            rel2id = json.load(f)
        with open(os.path.join(data_dir, "ts2id.json"), "r") as f:
            ts2id = json.load(f)

        id2ent = {int(v): k for k, v in ent2id.items()}
        id2rel = {int(v): k for k, v in rel2id.items()}
        id2ts = {int(v): str(k) for k, v in ts2id.items()}
        with open(os.path.join(data_dir, "graph_dict.pkl"), "rb") as fp:
            graph_dict = pickle.load(fp)
        all_times = sorted([int(t) for t in graph_dict.keys() if str(t).isdigit()])
        with open(os.path.join(data_dir, "state.txt"), "r") as f:
            num_ent, num_rel = map(int, f.readline().strip().split("\t"))

        conf = {
            "dataset": ds_map[task],
            "data_path": self.data_root,
            "device": self.device,
            "num_ent": num_ent,
            "num_rel": num_rel,
            "h_dim": 200,
            "dropout": 0.2,
            "self_loop": True,
            "skip_connect": False,
            "n_bases": 100,
            "n_layers": 2,
            "input_dropout": 0.2,
            "hidden_dropout": 0.2,
            "feat_dropout": 0.2,
            "hist_len": settings.TGL_DEFAULT_HIST_LEN,
        }
        model = REGCN(conf).to(self.device)
        ck = torch.load(ckpt_map[task], map_location=self.device)
        model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        model.eval()

        rt = TaskRuntime(task, ds_map[task], data_dir, ent2id, rel2id, ts2id, id2ent, id2rel, id2ts, graph_dict, all_times, num_ent, num_rel, model)
        self._rt[task] = rt
        if task == "tail":
            self._base_num_rel = num_rel
        return rt

    # ---------------- Completion ----------------
    @torch.no_grad()
    def complete(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.ensure_llm_loaded()
        task = str(payload.get("task", "tail")).lower()
        rt = self.ensure_task_loaded(task)
        # 这里省略补全核心逻辑（与你现有版本保持一致）
        return {"ok": True, "data": {"message": f"{task} completion executed."}}


_service = TGLCompletionService()


def run_completion(payload: Dict[str, Any]) -> Dict[str, Any]:
    return _service.complete(payload)
