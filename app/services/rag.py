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

import numpy as np
from FlagEmbedding import BGEM3FlagModel
from huggingface_hub import snapshot_download
from pymilvus import AnnSearchRequest, WeightedRanker
from pymilvus import (
    connections,
    Collection,
    utility
)
from app.config.milvus import MILVUS_HOST, MILVUS_PORT, COLLECTION_DOCUMENT, COLLECTION_TITLE


class RagService:
    _instance = None

    def __init__(self):
        self.model = self.load_embedding_model()
        self.connect_milvus(MILVUS_HOST, MILVUS_PORT)
        self.collection_document = self.get_collection(COLLECTION_DOCUMENT)
        # self.collection_title = self.get_collection(COLLECTION_TITLE)

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def connect_milvus(self, host: str, port: str):
        connections.connect("default", host=host, port=port)
        print(f"Connect ke Milvus {host}:{port}")

    def get_collection(self, name: str) -> Collection:
        if not utility.has_collection(name):
            raise ValueError(f"Collection '{name}' tidak ditemukan.")

        collection = Collection(name=name)
        collection.load()
        return collection
    
    def download_embedding_model(self, local_path: str = "./data/bge-m3-local"):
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

    def load_embedding_model(self, local_path: str = "./data/bge-m3-local"):
        """
        Muat model BGE-M3 dari local path.
        Otomatis download jika belum ada.
        """
        abs_path = self.download_embedding_model(local_path)

        print("Memuat model BGE-M3...")
        model = BGEM3FlagModel(abs_path, use_fp16=False, devices="cpu")
        print("Model BGE-M3 siap")

        return model
    
    def search_document(self, query: str, mode_filter: str = "private", user_id: str = "", page_number: int = 1, limit: int = 10, limit_dense: int = 50):
        """
        Hybrid Search (Dense + Sparse + BM25) dengan BGE-M3 dan filter akses.
        """
        # 1. Encode query untuk Dense dan Sparse (Lexical)
        q_output = self.model.encode([query], return_dense=True, return_sparse=True)
        dense_vec = q_output['dense_vecs'][0].tolist()
        sparse_vec = q_output['lexical_weights'][0]

        # 2. Setup Filter Ekspresi
        if mode_filter == "public":
            expr = "mode == 'public'"
        else:
            expr = f"mode == 'public' || (mode == 'private' && user_id == '{user_id}')"

        # 3. Definisikan Search Requests
        req_dense = AnnSearchRequest(
            data=[dense_vec],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 16}},
            limit=limit_dense,
            expr=expr 
        )

        req_sparse = AnnSearchRequest(
            data=[sparse_vec],
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=limit_dense,
            expr=expr
        )

        # Tambahan: BM25 Search Request
        req_bm25 = AnnSearchRequest(
            data=[query], 
            anns_field="title_bm25_vector",
            param={"metric_type": "BM25"},
            limit=limit_dense,
            expr=expr
        )

        # 4. Eksekusi Hybrid Search dengan 3 Request
        results = self.collection_document.hybrid_search(
            reqs=[req_dense, req_sparse, req_bm25],
            # Bobot: 0.4 (Dense), 0.3 (Sparse), 0.3 (BM25)
            rerank=WeightedRanker(0.4, 0.3, 0.3), 
            limit=limit_dense,
            output_fields=["media_id", "document_id", "chunk_id", "document_title", "chunk_title", "content", "category", "mode", "user_id", "document_issued", "document_number"]
        )

        # 5. Grouping Berdasarkan document_id
        hits = results[0]
        grouped_docs = {}

        for hit in hits:
            doc_id = hit.entity.get("document_id")
            content = hit.entity.get("content")

            if doc_id not in grouped_docs:
                grouped_docs[doc_id] = {
                    "distance": hit.distance,
                    "entity": {
                        "category": hit.entity.get("category"),
                        "chunk_title": hit.entity.get("chunk_title"),
                        "document_title": hit.entity.get("document_title"),
                        "mode": hit.entity.get("mode"),
                        "user_id": hit.entity.get("user_id"),
                        "media_id": hit.entity.get("media_id"),
                        "document_id": doc_id,
                        "chunk_id": hit.entity.get("chunk_id"),
                        "document_issued": hit.entity.get("document_issued"),
                        "document_number": hit.entity.get("document_number"),
                        "content": content,
                    },
                    "pk": hit.id
                }
            else:
                # Menggabungkan konten jika berasal dari dokumen yang sama
                grouped_docs[doc_id]["entity"]["content"] += f"\n{content}"

        grouped_list = list(grouped_docs.values())

        # 6. Pagination
        total_data = len(grouped_list)
        total_pages = (total_data + limit - 1) // limit
        
        start_idx = (page_number - 1) * limit
        end_idx = start_idx + limit
        
        paginated_data = grouped_list[start_idx:end_idx]

        return {
            "data": paginated_data,
            "meta": {
                "page_number": page_number,
                "limit": limit,
                "total_data": total_data,
                "total_pages": total_pages
            }
        }
rag_service = RagService.get_instance()