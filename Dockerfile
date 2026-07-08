FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    POETRY_VERSION=2.1.3 \
    POETRY_HOME="/opt/poetry" \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl git build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sSL https://install.python-poetry.org | python3 -
ENV PATH="$POETRY_HOME/bin:$PATH"

WORKDIR /app

COPY pyproject.toml poetry.lock* ./

RUN conda remove torchvision --force -y 2>/dev/null || true \
    && pip install torchvision --index-url https://download.pytorch.org/whl/cu121 --quiet \
    && poetry install --only main --no-root --no-ansi 2>&1 | grep -v "^Skipping\|already installed" || true \
    && pip install pandas scikit-learn tqdm networkx --quiet \
    && pip install "transformers>=4.45.0,<5.0.0" huggingface_hub accelerate --quiet

# ── runtime ──────────────────────────────────────────────
FROM base AS runtime
WORKDIR /app
COPY . .
ENV PYTHONPATH=/app/src:/app
CMD ["python", "scripts/train.py"]

# ── dev ──────────────────────────────────────────────────
FROM base AS dev
RUN pip install pytest pytest-cov jupyter rich --quiet
WORKDIR /app
COPY . .
ENV PYTHONPATH=/app/src:/app
CMD ["bash"]
