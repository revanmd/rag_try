# fix broken import beda versi transformer dengan FlagEmbeding
import sys
from transformers.utils import import_utils
if not hasattr(import_utils, "is_torch_fx_available"):
    def is_torch_fx_available():
        try:
            import torch.fx
            return True
        except ImportError:
            return False
    import_utils.is_torch_fx_available = is_torch_fx_available

import pandas as pd
import numpy as np
import os
import pickle
from tqdm import tqdm
from FlagEmbedding import BGEM3FlagModel
from huggingface_hub import snapshot_download
from pymilvus import AnnSearchRequest, WeightedRanker
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    Function,
    FunctionType
)


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CSV_PATH       = "../data/chunks_cleaned.csv"
DUMP_DIR       = "../data/dumps"               # folder output dump

MILVUS_HOST    = "localhost"
MILVUS_PORT    = "19530"
COLLECTION_NAME = "aipims_v2"

DENSE_DIM  = 1024
BATCH_SIZE = 10

TEXT_FIELDS_TO_EMBED = ["chunk_title", "content"]


# ─────────────────────────────────────────────
# 1. READ CSV
# ─────────────────────────────────────────────
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype="str")
    required_cols = [
        "media_id", "document_id", "document_title",
        "chunk_id", "chunk_title", "content",
        "category", "mode", "user_id",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan di CSV: {missing}")

    df["user_id"]       = df["user_id"].fillna("").astype(str)
    df["mode"]          = df["mode"].str.strip().str.lower()
    df["content"]       = df["content"].str[:65535]
    df["document_title"]= df["document_title"].str[:1000]
    df["chunk_id"]      = df["chunk_id"].astype(int)
    df["chunk_title"]   = df["chunk_title"].str[:65535]

    # ONLY FOR THE TEST
    df = df[:1000]

    print(f"CSV : {len(df)} baris")
    return df


# ─────────────────────────────────────────────
# 2. MILVUS
# ─────────────────────────────────────────────
def connect_milvus(host: str, port: str):
    connections.connect("default", host=host, port=port)
    print(f"Connect ke Milvus {host}:{port}")


def create_collection(name: str, dense_dim: int) -> Collection:
    if utility.has_collection(name):
        print(f"⚠️  Collection '{name}' sudah ada — dihapus dan dibuat ulang.")
        utility.drop_collection(name)

    fields = [
        FieldSchema(name="pk",             dtype=DataType.INT64,         is_primary=True, auto_id=True),
        FieldSchema(name="media_id",       dtype=DataType.VARCHAR,       max_length=10),
        FieldSchema(name="document_id",    dtype=DataType.VARCHAR,       max_length=10),
        FieldSchema(name="document_title", dtype=DataType.VARCHAR,       max_length=1000, enable_analyzer=True), 
        FieldSchema(name="title_bm25_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
        FieldSchema(name="document_number", dtype=DataType.VARCHAR,       max_length=100),
        FieldSchema(name="document_issued", dtype=DataType.VARCHAR,       max_length=10),
        FieldSchema(name="chunk_id",       dtype=DataType.INT64),
        FieldSchema(name="chunk_title",    dtype=DataType.VARCHAR,       max_length=65535),
        FieldSchema(name="content",        dtype=DataType.VARCHAR,       max_length=65535),
        FieldSchema(name="category",       dtype=DataType.VARCHAR,       max_length=256),
        FieldSchema(name="mode",           dtype=DataType.VARCHAR,       max_length=16),
        FieldSchema(name="user_id",        dtype=DataType.VARCHAR,       max_length=256),
        FieldSchema(name="dense_vector",   dtype=DataType.FLOAT_VECTOR,  dim=dense_dim),
        FieldSchema(name="sparse_vector",  dtype=DataType.SPARSE_FLOAT_VECTOR),
    ]

    # 2. Tambahkan Fungsi BM25
    bm25_func = Function(
        name="bm25_process",
        function_type=FunctionType.BM25, 
        input_field_names=["document_title"],
        output_field_names=["title_bm25_vector"]
    )

    schema     = CollectionSchema(fields, functions=[bm25_func], description="Document chunks with BGE-M3 embeddings")
    collection = Collection(name=name, schema=schema)
    print(f"✅ Collection '{name}' berhasil dibuat")
    return collection


def build_index(collection: Collection):
    index_dense = {
        "metric_type": "IP",
        "index_type":  "IVF_FLAT",
        "params":      {"nlist": 1024},
    }
    index_sparse = {
        "metric_type": "IP",
        "index_type":  "SPARSE_INVERTED_INDEX",
        "params":      {"drop_ratio_build": 0.3},
    }
    index_params_bm25 = {
        "index_type": "SPARSE_INVERTED_INDEX", 
        "metric_type": "BM25",
        "params": {"drop_ratio_build": 0.0}
    }
    collection.create_index(field_name="title_bm25_vector", index_params=index_params_bm25)
    collection.create_index(field_name="dense_vector",  index_params=index_dense)
    collection.create_index(field_name="sparse_vector", index_params=index_sparse) 
    collection.load()
    print("✅ Index berhasil dibuat dan collection di-load ke memori")


# ─────────────────────────────────────────────
# 3. MODEL
# ─────────────────────────────────────────────
def download_embedding_model(local_path: str = "../data/bge-m3-local"):
    abs_path = os.path.abspath(local_path)
    if os.path.exists(abs_path) and os.listdir(abs_path):
        print(f"Model sudah ada di '{abs_path}', skip download.")
        return abs_path

    print(f"Mengunduh model BGE-M3 ke '{abs_path}'...")
    snapshot_download(
        repo_id="BAAI/bge-m3",
        local_dir=abs_path,
        local_dir_use_symlinks=False
    )
    print(f"Model BGE-M3 berhasil disimpan di '{abs_path}'")
    return abs_path


def load_embedding_model(local_path: str = "../data/bge-m3-local"):
    abs_path = download_embedding_model(local_path)
    print("Memuat model BGE-M3...")
    model = BGEM3FlagModel(abs_path, use_fp16=True, devices="cpu")
    print("Model BGE-M3 siap")
    return model


# ─────────────────────────────────────────────
# 4. ENCODE & DUMP  ← FUNGSI BARU
# ─────────────────────────────────────────────
def encode_and_dump(df: pd.DataFrame, model, dump_dir: str = DUMP_DIR):
    """
    Encode semua teks dengan BGE-M3 lalu simpan ke 3 file:
      - metadata.csv      : dataframe tanpa vektor
      - dense_vecs.npy    : dense vectors  (float32)
      - sparse_vecs.pkl   : sparse vectors (list of dict)
    """
    os.makedirs(dump_dir, exist_ok=True)

    all_dense  = []
    all_sparse = []

    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Encoding"):
        batch = df.iloc[start : start + BATCH_SIZE]
        texts = [
            f"{row['chunk_title']}\n{row['content']}"
            for _, row in batch.iterrows()
        ]

        output = model.encode(
            texts,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
            max_length=512,
        )
        all_dense.extend(output["dense_vecs"].tolist())
        all_sparse.extend(output["lexical_weights"])

    # Simpan metadata
    meta_path   = os.path.join(dump_dir, "metadata.csv")
    dense_path  = os.path.join(dump_dir, "dense_vecs.npy")
    sparse_path = os.path.join(dump_dir, "sparse_vecs.pkl")

    df.to_csv(meta_path, index=False)
    np.save(dense_path, np.array(all_dense, dtype=np.float32))
    with open(sparse_path, "wb") as f:
        pickle.dump(all_sparse, f)

    print(f"✅ Dump selesai:")
    print(f"   metadata  → {meta_path}")
    print(f"   dense     → {dense_path}")
    print(f"   sparse    → {sparse_path}")


def load_dump(dump_dir: str = DUMP_DIR):
    """
    Load hasil dump dari encode_and_dump().
    Return: df, dense_vecs (list), sparse_vecs (list of dict)
    """
    meta_path   = os.path.join(dump_dir, "metadata.csv")
    dense_path  = os.path.join(dump_dir, "dense_vecs.npy")
    sparse_path = os.path.join(dump_dir, "sparse_vecs.pkl")

    df                   = pd.read_csv(meta_path, dtype="str")
    
    doc_info_path = os.path.join("..", "data", "document_number_issued_at.csv")
    doc_info_df = pd.read_csv(doc_info_path, dtype="str").drop_duplicates(subset=["id"])
    doc_number_map = doc_info_df.set_index("id")["number"]
    doc_issued_map = doc_info_df.set_index("id")["issued_at"]
    
    df["document_number"] = df["document_id"].map(doc_number_map)
    df["document_issued"] = df["document_id"].map(doc_issued_map)

    df["chunk_id"]       = df["chunk_id"].astype(int)
    df["content"]        = df["content"].str[:60000]
    df["chunk_title"]    = df["chunk_title"].str[:60000]
    df["document_title"] = df["document_title"].str[:990]

    dense_vecs  = np.load(dense_path).tolist()


    with open(sparse_path, "rb") as f:
        sparse_vecs = pickle.load(f)

    print(f"✅ Dump di-load: {len(df)} baris")
    return df, dense_vecs, sparse_vecs


# ─────────────────────────────────────────────
# 5. INJECT
# ─────────────────────────────────────────────
def inject(df: pd.DataFrame, collection: Collection, model):
    """Inject langsung — encode on-the-fly (tanpa dump)."""
    total    = len(df)
    inserted = 0

    for start in tqdm(range(0, total, BATCH_SIZE), desc="Injecting"):
        batch = df.iloc[start : start + BATCH_SIZE]
        texts = [f"{row['chunk_title']}\n{row['content']}" for _, row in batch.iterrows()]

        output      = model.encode(texts, return_dense=True, return_sparse=True, return_colbert_vecs=False, max_length=512)
        dense_vecs  = output["dense_vecs"].tolist()
        sparse_vecs = output["lexical_weights"]

        collection.insert(_build_rows(batch, dense_vecs, sparse_vecs))
        inserted += len(batch)

    collection.flush()
    print(f"\n✅ Total {inserted} baris diinjeksikan ke '{collection.name}'")


def inject_from_dump(df: pd.DataFrame, dense_vecs: list, sparse_vecs: list, collection: Collection):
    """Inject dari hasil dump — tidak butuh model/GPU."""
    total    = len(df)
    inserted = 0

    for start in tqdm(range(0, total, BATCH_SIZE), desc="Injecting from dump"):
        try:
            batch   = df.iloc[start : start + BATCH_SIZE]
            d_batch = dense_vecs[start : start + BATCH_SIZE]
            s_batch = sparse_vecs[start : start + BATCH_SIZE]

            collection.insert(_build_rows(batch, d_batch, s_batch))
            inserted += len(batch)
        except Exception as e:
            print()
            raise e

    collection.flush()
    print(f"\n✅ Total {inserted} baris diinjeksikan ke '{collection.name}'")


def _build_rows(batch: pd.DataFrame, dense: list, sparse: list) -> list:
    """Susun data sesuai urutan FieldSchema di create_collection."""
    return [
        batch["media_id"].fillna("").astype(str).tolist(),           # media_id
        batch["document_id"].fillna("").astype(str).tolist(),        # document_id
        batch["document_title"].fillna("").astype(str).tolist(),     # document_title
        # title_bm25_vector (skip karena diisi otomatis oleh Function BM25)
        batch["document_number"].fillna("").astype(str).tolist(),    # document_number
        batch["document_issued"].fillna("").astype(str).tolist(),    # document_issued
        batch["chunk_id"].astype(int).tolist(),                      # chunk_id
        batch["chunk_title"].fillna("").astype(str).tolist(),        # chunk_title
        batch["content"].fillna("").astype(str).tolist(),             # content
        batch["category"].fillna("").astype(str).tolist(),           # category
        batch["mode"].fillna("").astype(str).tolist(),               # mode
        batch["user_id"].fillna("").astype(str).tolist(),            # user_id
        dense,                                                       # dense_vector
        sparse,                                                      # sparse_vector
    ]


# ─────────────────────────────────────────────
# 6. SEARCH
# ─────────────────────────────────────────────
def example_search(collection: Collection, model,
                   query: str, mode_filter: str = "public", user_id: str = ""):
    q_output   = model.encode([query], return_dense=True, return_sparse=True)
    dense_vec  = q_output["dense_vecs"][0].tolist()
    sparse_vec = q_output["lexical_weights"][0]

    if mode_filter == "public":
        expr = "mode == 'public'"
    else:
        expr = f"mode == 'public' || (mode == 'private' && user_id == '{user_id}')"

    req_dense = AnnSearchRequest(
        data=[dense_vec], anns_field="dense_vector",
        param={"metric_type": "IP", "params": {"nprobe": 16}},
        limit=10, expr=expr,
    )
    req_sparse = AnnSearchRequest(
        data=[sparse_vec], anns_field="sparse_vector",
        param={"metric_type": "IP"},
        limit=10, expr=expr,
    )

    results = collection.hybrid_search(
        reqs=[req_dense, req_sparse],
        rerank=WeightedRanker(0.7, 0.3),
        limit=5,
        output_fields=["document_title", "chunk_title", "category", "mode", "user_id"],
    )

    print(f"\n🔍 Top-5 hasil untuk query: \"{query}\"")
    if results:
        for hit in results[0]:
            print(
                f"  score={hit.score:.4f} | "
                f"doc='{hit.entity.get('document_title')}' | "
                f"chunk='{hit.entity.get('chunk_title')}' | "
                f"mode={hit.entity.get('mode')} | "
                f"user_id={hit.entity.get('user_id')}"
            )
    else:
        print("Tidak ada hasil ditemukan.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["encode", "inject", "full"],
        default="full",
        help=(
            "encode = hanya encode & dump ke file (pakai GPU di PC rumah)\n"
            "inject = inject dari dump ke Milvus (di server, tanpa GPU)\n"
            "full   = encode + inject sekaligus (default)"
        ),
    )
    args = parser.parse_args()

    # ── MODE: ENCODE ONLY (jalankan di PC rumah pakai GPU) ──
    if args.mode == "encode":
        df = load_csv(CSV_PATH)
        download_embedding_model()
        model = load_embedding_model()
        encode_and_dump(df, model)

    # ── MODE: INJECT ONLY (jalankan di server, tidak butuh GPU) ──
    elif args.mode == "inject":
        connect_milvus(MILVUS_HOST, MILVUS_PORT)
        collection = create_collection(COLLECTION_NAME, DENSE_DIM)
        df, dense_vecs, sparse_vecs = load_dump()
        inject_from_dump(df, dense_vecs, sparse_vecs, collection)
        build_index(collection)

    # ── MODE: FULL (encode + inject langsung, butuh GPU + Milvus) ──
    else:
        df = load_csv(CSV_PATH)
        connect_milvus(MILVUS_HOST, MILVUS_PORT)
        collection = create_collection(COLLECTION_NAME, DENSE_DIM)
        download_embedding_model()
        model = load_embedding_model()
        inject(df, collection, model)
        build_index(collection)
        example_search(collection, model, query="Pedoman K3", mode_filter="public")