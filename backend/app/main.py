from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers.extraction import router as extraction_router
from app.routers.completion import router as completion_router

app = FastAPI(title="TimeKG Extractor", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(extraction_router)
app.include_router(completion_router)

@app.get("/")
def health():
    return {"status": "ok"}
