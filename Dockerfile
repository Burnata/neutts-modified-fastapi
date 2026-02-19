FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    SR=24000

# System deps required by NeuTTS
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libsndfile1 \
    espeak-ng \
    build-essential \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir -r requirements.txt

# Clone NeuTTS and install its deps (NOT pip install -e)
RUN git clone --depth=1 https://github.com/neuphonic/neutts.git /app/neutts
RUN pip install neutts




EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]