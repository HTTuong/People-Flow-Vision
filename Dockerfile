# CPU-only image that counts people crossing a line in a video. Small and non-root.
#   docker build -t people-flow-vision .
#   docker run --rm people-flow-vision                      # the made-up sample clip
#   docker run --rm -v "$PWD/my:/data:ro" people-flow-vision --video /data/clip.mp4 --line config/line.yaml
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics

# OpenCV (pulled in by Ultralytics) needs these two system libraries.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU wheels of PyTorch: about a tenth of the size of the default CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
RUN pip install . && useradd --create-home --uid 10001 app && mkdir -p weights sample \
 && chown -R app:app /app

USER app
# Weights and the sample clip are fetched and made at build time, so the container needs no network.
# The cd runs in a subshell: without the brackets the clip was written to weights/sample/.
RUN (cd weights && python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')") \
 && python -m src.sample_clip /app/sample/walk.mp4 \
 && test -s /app/sample/walk.mp4 && test -s /app/weights/yolo26n.pt

ENTRYPOINT ["python", "-m", "src.count_video"]
CMD ["--video", "sample/walk.mp4", "--line", "config/line.yaml"]
