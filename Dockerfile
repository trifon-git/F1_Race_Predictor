# Container for Hugging Face Spaces (Docker SDK) or any host. Serves on :7860.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces run as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# Bake data into the image so the first visitor doesn't wait. Weather is
# best-effort: the app still works if Open-Meteo is unreachable at build time.
RUN python -m f1predictor update || echo "data prefetch failed; the app will fetch at startup"

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
