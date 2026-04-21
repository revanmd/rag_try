# Deployment Guide untuk PRIMS RAG API

Panduan ini berisi langkah-langkah untuk melakukan deployment aplikasi PRIMS RAG menggunakan Docker.

## Prasyarat
- [Python 3.11](https://www.python.org/downloads/) (sebagai referensi environment dasar).
- [Docker](https://docs.docker.com/get-docker/) terinstall di server/mesin lokal.

## Langkah-langkah Deployment Menggunakan Docker CLI

### 1. Build Docker Image
Buka terminal dan arahkan ke direktori root proyek ini, lalu jalankan perintah berikut:

```bash
docker build -t prims-rag-api:latest .
```

### 2. Menjalankan Container
Jalankan container menggunakan perintah berikut:

```bash
docker run -d \
  --name prims-rag-container \
  -p 8000:8000 \
  --env-file .env \
  prims-rag-api:latest
```

*Penjelasan Parameter:*
- `--env-file .env`: Menggunakan file `.env` (jika ada) untuk environment variables yang dibutuhkan seperti host milvus, dll.

## Catatan Tambahan
- **Otomatisasi Download Model**: Sesuai dengan skrip yang berjalan, pada saat pertama kali API dijalankan, aplikasi akan secara otomatis membuat direktori data dan mengunduh model BGE-M3 ke dalam container tanpa memerlukan intervensi tambahan. Proses ini mungkin memakan waktu bergantung pada kecepatan internet. Anda bisa memonitor prosesnya melalui logs:
  ```bash
  docker logs -f prims-rag-container
  ```