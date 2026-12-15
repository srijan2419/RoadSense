FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ROADSENSE_UI_BIND=0.0.0.0
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 fonts-dejavu-core ffmpeg && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.0 torchvision==0.20.0 \
    && python -m pip install --no-cache-dir -r requirements.txt
RUN useradd -m road
COPY .streamlit/ .streamlit/
COPY api.py camera.py dashboard.py launch.py vision.py render.py perception.py scene_meta.json ./
COPY pi/roadsigns.py pi/
COPY data/drive.mp4 data/signs.mp4 data/
COPY data/examples/ data/examples/
COPY models/scene_deeplabv3plus.pt models/
COPY models/detector/roadsigns.ts models/detector/
COPY output/RoadSense-drive.mp4 output/replay.json output/frames.csv output/detections.csv output/
COPY output/RoadSense-Pi.mp4 output/pi-replay.json output/
USER road
EXPOSE 8514
HEALTHCHECK --start-period=60s --interval=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8114/health',timeout=5); urllib.request.urlopen('http://127.0.0.1:8514/_stcore/health',timeout=5)"
CMD ["python","launch.py","--headless"]
