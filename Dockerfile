# Reproducible CPU environment for training/inference
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System deps for soundfile and build tools (if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt

# Install CPU PyTorch first to avoid picking CUDA wheels
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1

# Then other deps
RUN pip install -r requirements.txt

COPY . /app

# Default command shows help
CMD ["python", "-m", "horn_classifier.train", "--help"]