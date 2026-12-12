# DM100-R v8.0 Zero-Cost Cloud 6DOF Simulator (Hugging Face Spaces & Google Cloud Run)
# Builds native ISO C++20 `_dm100_cpp` + serves Web 3D Explorer & `/api/simulate` on port 7860.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DM100_BACKEND=cpp_full \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PORT=7860

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends build-essential cmake ninja-build git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml CMakeLists.txt README.md ./
COPY cpp ./cpp
COPY src ./src
COPY configs ./configs
COPY docs/web ./docs/web
COPY cloud_sim ./cloud_sim

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "fastapi>=0.115" "uvicorn[standard]>=0.30" "pydantic>=2.7" && \
    pip install --no-cache-dir -e .

EXPOSE 7860
CMD ["sh", "-c", "uvicorn cloud_sim.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
