FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY src/ ./src/
COPY configs/ ./configs/
COPY tests/ ./tests/

# Create output directory
RUN mkdir -p outputs data

# Default command: run all experiments defined in configs/
CMD ["python", "-m", "src.experiments.runner"]
