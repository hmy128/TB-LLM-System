from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Runtime configuration.

    Defaults are set for the original repo's local Llama3 FastAPI server:
    0.pre_model/llama3-api.py -> http://127.0.0.1:6006
    """

    # Local llama3-api.py server
    LLM_BASE_URL: str = "http://127.0.0.1:6006"
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_NEW_TOKENS: int = 1024

    # Retrieval: top-k candidate relations to show
    RETRIEVAL_TOP_K: int = 8

    # Retrieval mode
    # - "embedding": retrieve relations by nearest-neighbor search over precomputed DocRED train embeddings
    # - "llm": fallback (LLM ranking over relation inventory)
    RETRIEVAL_MODE: str = "embedding"

    # ---------------- Embedding retrieval assets ----------------
    # 1) Your generated file: docred_train_annotated_embeddings_0-3053.npy
    # Put it here, or override by env TRAIN_EMBEDDINGS_PATH=/abs/path/xxx.npy
    TRAIN_EMBEDDINGS_PATH: str = "backend/app/data/docred_train_annotated_embeddings_0-3053.npy"

    # 2) Meta jsonl aligned with embedding rows (MUST have SAME ROW ORDER)
    # Your sample line looks like:
    # {"entity_h": "...", "entity_t": "...", "entities_description": "...", "title": "...", "label_rel": ["..."]}
    #
    # Put a copy here, or override by env TRAIN_META_JSONL_PATH=/abs/path/xxx.jsonl
    TRAIN_META_JSONL_PATH: str = "backend/app/data/result_docred_train_annotated_relation_summary_0-3053.jsonl"

    # The SentenceTransformer model path used to compute query embeddings
    # IMPORTANT: must match the model used when you created the train embeddings
    EMBEDDING_MODEL_PATH: str = "/data/hmy/all-mpnet-base-v2"

    # Safety: cap counts to avoid exploding requests
    MAX_ENTITIES: int = 25
    MAX_ENTITY_PAIRS: int = 60

    # =========================
    # 补全（TGL-LLM）配置
    # =========================
    # 数据集根目录：要求里面有 IR/ IR_head/ IR_rel 等子目录
    # 例如：/home/mzq/NDSC/hmy/TGL-LLM-main/data
    TGL_DATA_PATH: str = "/home/mzq/NDSC/hmy/TGL-LLM-main/data"

    # ---------- 任务 -> 数据集 ----------
    # tail  : IR
    # head  : IR_head（你通过 make_ir_head_splits.py 生成）
    # relation: IR_rel（你通过复制/生成脚本得到）
    TGL_DATASET_TAIL: str = "IR"
    TGL_DATASET_HEAD: str = "IR_head"
    TGL_DATASET_REL: str = "IR_rel"

    # ---------- 任务 -> REGCN checkpoint ----------
    # tail/relation 通常可复用 IR 的 REGCN；head 用 IR_head 自己的 REGCN
    TGL_TKG_CKPT_TAIL: str = "/home/mzq/NDSC/hmy/TGL-LLM-main/checkpoints/regcn/IR/REGCN"
    TGL_TKG_CKPT_HEAD: str = "/home/mzq/NDSC/hmy/TGL-LLM-main/checkpoints/regcn/IR_head/REGCN"
    TGL_TKG_CKPT_REL: str = "/home/mzq/NDSC/hmy/TGL-LLM-main/checkpoints/regcn/IR/REGCN"

    # ---------- 任务 -> LLM stage2 checkpoint（model_final 目录） ----------
    # 你已训练好：
    # - IR_head: /home/mzq/.../Test_9_Hit_len_3_IR_head_10000/model_final
    # - IR_rel : /home/mzq/.../Test_9_Hit_len_3_IR_rel_10000/model_final
    # tail 仍使用你现在系统里已有的 IR tail 模型（如需替换，改这里即可）
    TGL_LLM_CKPT_TAIL: str = "/home/mzq/NDSC/hmy/TGL-LLM-main/checkpoints/LLM/Test_9_Hit_len_3_IR_99679/model_final"
    TGL_LLM_CKPT_HEAD: str = "/home/mzq/NDSC/hmy/TGL-LLM-main/checkpoints/LLM/Test_9_Hit_len_3_IR_head_10000/model_final"
    TGL_LLM_CKPT_REL: str = "/home/mzq/NDSC/hmy/TGL-LLM-main/checkpoints/LLM/Test_9_Hit_len_3_IR_rel_10000/model_final"

    # base Llama 路径
    TGL_BASE_MODEL: str = "/data/hmy/Meta-Llama-3-8B-Instruct"

    # 推理设备
    TGL_DEVICE: str = "cuda:0"

    # 默认候选数 / 历史长度（与训练时保持一致）
    TGL_DEFAULT_K: int = 9
    TGL_DEFAULT_HIST_LEN: int = 3

    # 候选生成：recent 窗口
    TGL_RECENT_WINDOW: int = 3


settings = Settings()
