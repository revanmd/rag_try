import sys
import os
from transformers.utils import import_utils
if not hasattr(import_utils, "is_torch_fx_available"):
    def is_torch_fx_available():
        try:
            import torch.fx
            return True
        except ImportError:
            return False
    import_utils.is_torch_fx_available = is_torch_fx_available

from pprint import pprint
import numpy as np
from huggingface_hub import snapshot_download
from FlagEmbedding import BGEM3FlagModel
from pymilvus import AnnSearchRequest, WeightedRanker
from pymilvus import (
    connections,
    Collection,
    utility
)


# ─────────────────────────────────────────────
# 2. MILVUS CONNECTION
# ─────────────────────────────────────────────
def connect_milvus(host: str, port: str):
    connections.connect("default", host=host, port=port)
    print(f"Connect ke Milvus {host}:{port}")

def get_collection(name: str) -> Collection:
    """
    Load collection yang sudah ada di Milvus.
    """
    if not utility.has_collection(name):
        raise ValueError(f"Collection '{name}' tidak ditemukan.")

    collection = Collection(name=name)
    collection.load()

    print(f"✅ Collection '{name}' berhasil dimuat ({collection.num_entities} entitas)")
    return collection

# ─────────────────────────────────────────────
# 3. EMBEDDING DENGAN BGE-M3
# ─────────────────────────────────────────────

def download_embedding_model(local_path: str = "../data/bge-m3-local"):
    """
    Download model BGE-M3 dari HuggingFace dan simpan ke local path.
    """
    abs_path = os.path.abspath(local_path)

    if os.path.exists(abs_path) and os.listdir(abs_path):
        print(f"Model sudah ada di '{abs_path}', skip download.")
        return abs_path

    print(f"Mengunduh model BGE-M3 ke '{abs_path}'...")

    # Gunakan snapshot_download — lebih reliable untuk simpan ke custom path
    snapshot_download(
        repo_id="BAAI/bge-m3",
        local_dir=abs_path,
        local_dir_use_symlinks=False  # Simpan file asli, bukan symlink
    )

    print(f"Model BGE-M3 berhasil disimpan di '{abs_path}'")
    return abs_path

def load_embedding_model(local_path: str = "../data/bge-m3-local"):
    """
    Muat model BGE-M3 dari local path.
    Otomatis download jika belum ada.
    """
    abs_path = download_embedding_model(local_path)

    print("Memuat model BGE-M3...")
    model = BGEM3FlagModel(abs_path, use_fp16=True)
    print("Model BGE-M3 siap")

    return model

# ─────────────────────────────────────────────
# 5. CONTOH PENCARIAN (opsional, untuk verifikasi)
# ─────────────────────────────────────────────
def search_query(
        collection: Collection, model, 
        query: str, 
        mode_filter: str = "public", 
        user_id: str = "",
        limit: int = 10, 
        limit_dense: int = 50
    ):
    """
    Hybrid Search (Dense + Sparse) dengan BGE-M3 dan filter akses.
    """
    
    q_output = model.encode([query], return_dense=True, return_sparse=True)
    dense_vec = q_output['dense_vecs'][0].tolist()
    sparse_vec = q_output['lexical_weights'][0]

    if mode_filter == "public":
        expr = "mode == 'public'"
    else:
        # User bisa akses dokumen public DAN dokumen private miliknya sendiri
        expr = f"mode == 'public' || (mode == 'private' && user_id == '{user_id}')"

    req_dense = AnnSearchRequest(
        data=[dense_vec],
        anns_field="dense_vector",
        param={"metric_type": "IP", "params": {"nprobe": 16}},
        limit=limit_dense,
        expr=expr  # Filter diterapkan di sini
    )

    # 4. Siapkan Request untuk Sparse Search (Lexical)
    req_sparse = AnnSearchRequest(
        data=[sparse_vec],
        anns_field="sparse_vector",
        param={"metric_type": "IP"},
        limit=limit_dense,
        expr=expr  # Filter juga diterapkan di sini
    )

    results = collection.hybrid_search(
        reqs=[req_dense, req_sparse],
        rerank=WeightedRanker(0.6, 0.4), # Ubah ranker menjadi rerank
        limit=limit,

        output_fields=["document_title", "chunk_title", "category", "mode", "user_id"]
    )

    print(f"\n🔍 [Hybrid Search] Top-{limit} hasil untuk query: \"{query}\"")
    for hit in results[0]:
        pprint(hit)

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    MILVUS_HOST = "localhost"
    MILVUS_PORT = "19530"
    COLLECTION_NAME = "aipims"

    connect_milvus(MILVUS_HOST, MILVUS_PORT)

    collection = get_collection(COLLECTION_NAME)
    model = load_embedding_model()

    search_query(
        collection, model,
        query="nganu SMWT",
        mode_filter="public",
        limit=10,
        limit_dense=20,
    )