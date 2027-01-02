# Built by deploy/demo.sh, which sends only files that git knows: no .env and no training data.
FROM python:3.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# torch without the 3 GB of NVIDIA libraries: the chat's small model needs about 3 ms on a processor
RUN uv export -q --frozen --no-dev --no-hashes --no-emit-project --prune torch --prune nvidia-nccl-cu13 -o /tmp/requirements.txt \
 && uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu "torch==$(grep -A1 '^name = "torch"' uv.lock | sed -n 's/version = "\(.*\)"/\1/p')" \
 && uv pip install --system --no-cache -r /tmp/requirements.txt
# MALLOC_ARENA_MAX: with many threads, Linux keeps freed memory per thread; 2 saves about 400 MB per copy under load
ENV HF_HOME=/models MPLCONFIGDIR=/tmp/matplotlib PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2
RUN python -c "from sentence_transformers import SentenceTransformer as S; [S('sentence-transformers/' + m) for m in ('all-MiniLM-L6-v2', 'paraphrase-multilingual-MiniLM-L12-v2')]"
ENV HF_HUB_OFFLINE=1
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/* && useradd -m airq && chown airq /app
COPY --chown=airq . .
USER airq
# A missing system library must stop the build, not the running copies
RUN SUPABASE_URL=https://x.supabase.co SUPABASE_KEY=x SUPABASE_JWT_SECRET=x python -c "import app.main, cv2, lightgbm, xgboost, shap"
EXPOSE 8000
# One process per container; Kubernetes adds copies
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
