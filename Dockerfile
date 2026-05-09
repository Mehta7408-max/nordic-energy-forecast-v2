FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

# Python deps (install torch CPU-only for smaller image)
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# App code
COPY . .

# Create data/artifacts directories
RUN mkdir -p data artifacts

# Default: run the pipeline
CMD ["python", "run_pipeline.py"]
