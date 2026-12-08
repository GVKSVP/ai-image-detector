# CPU image. Weights are NOT inside: mount ./checkpoints at /app/checkpoints or set MODEL_URL.
#   docker build -t ai-image-detector .
#   docker run -p 8501:8501 -v ./checkpoints:/app/checkpoints:ro -e CHECKPOINT=/app/checkpoints/v2/best.pt ai-image-detector
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/app MODE=all API_PORT=8000 APP_PORT=8501 DEVICE=cpu

RUN useradd --uid 1000 --create-home --home-dir /home/app app
WORKDIR /app

COPY requirements.txt .
# CPU-only torch first (the default wheel drags in ~3 GB of CUDA libraries). requirements.txt then sees
# torch as already installed. opencv-python is swapped for the headless build (no libGL/X11 needed).
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt \
 && pip uninstall -y opencv-python \
 && pip install "opencv-python-headless>=4.9"

COPY api ./api
COPY app ./app
COPY web ./web
COPY src ./src
COPY configs ./configs
COPY deploy/start.sh ./deploy/start.sh
RUN sed -i 's/\r$//' deploy/start.sh && chmod +x deploy/start.sh \
 && mkdir -p /app/checkpoints /app/data/raw/feedback/train /app/data/custom_generators \
 && (python -m src.provenance update-trust \
     || echo "WARNING: C2PA trust list not downloaded: signatures are still checked, but no signer counts as trusted") \
 && chown -R app:app /app/checkpoints /app/data

USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('API_PORT','8000'), timeout=4)"
CMD ["sh", "/app/deploy/start.sh"]
