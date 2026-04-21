# Menggunakan base image Python 3.11
FROM python:3.11-slim

# Set environment variable agar output Python tidak ter-buffer
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Set direktori kerja di dalam container
WORKDIR /app

# Install system dependencies yang mungkin dibutuhkan untuk kompilasi beberapa package
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy file requirements
COPY requirements.txt /app/

# Install dependensi Python
# Catatan: Kita menggunakan extra-index-url versi cpu untuk memperkecil ukuran image
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy seluruh source code aplikasi
COPY . /app/

# Ekspos port yang digunakan oleh FastAPI
EXPOSE 8000

# Command untuk menjalankan aplikasi
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]