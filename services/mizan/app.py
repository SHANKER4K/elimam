import os

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

MODEL_ID = os.environ.get("MODEL_ID", "ALJIACHI/Mizan-Embeddings-0.1B")
MAX_SEQ = int(os.environ.get("MAX_SEQ_LENGTH", "512"))
THREADS = int(os.environ.get("TORCH_NUM_THREADS", "4"))
BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "8"))

torch.set_num_threads(THREADS)
model = SentenceTransformer(MODEL_ID, device="cpu")
model.max_seq_length = MAX_SEQ
model.eval()

app = FastAPI(title="Mizan Embeddings")


class EmbedRequest(BaseModel):
    inputs: str | list[str]


@app.get("/health")
def health():
    return {
        "ok": True,
        "model": MODEL_ID,
        "dim": model.get_sentence_embedding_dimension(),
        "max_seq_length": model.max_seq_length,
    }


@app.post("/embed")
def embed(req: EmbedRequest):
    texts = [req.inputs] if isinstance(req.inputs, str) else list(req.inputs)
    with torch.inference_mode():
        vecs = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    return vecs.tolist()
