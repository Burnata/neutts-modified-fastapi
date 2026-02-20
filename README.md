# NeuTTS FastAPI Server (Docker + CPU Optimized)

A lightweight FastAPI server that provides:

✅ Voice cloning via keyword  
✅ Save voices (`ref.wav + ref.txt`)  
✅ Generate TTS using keyword  
✅ Store generated audio on server  
✅ Docker + CPU optimized  
✅ Works fully offline on CPU  

---

# 📁 Project Structure

```
.
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── main.py                # FastAPI server
├── client.py              # Python client SDK
├── samples/               # example reference files
└── data/                  # mounted volume (persistent)
    ├── voices/
    └── outputs/
```

`data/` is mounted into the container and stores:

- saved voices
- generated WAV files
- model caches (Hugging Face / Torch), so models are downloaded once

---

# 🚀 Build Docker Image

Run inside project folder:

```bash
docker build -t neutts .
```

---

# ▶️ Run Container (recommended)

```bash
docker run -d \
  --name neutts-api \
  --restart unless-stopped \
  -p 8880:8000 \
  -v "$(pwd)/data:/data" \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HOME=/data/.cache/huggingface \
  -e HUGGINGFACE_HUB_CACHE=/data/.cache/huggingface/hub \
  -e TRANSFORMERS_CACHE=/data/.cache/huggingface/transformers \
  -e TORCH_HOME=/data/.cache/torch \
  -e XDG_CACHE_HOME=/data/.cache \
  -e WARM_VOICE_CACHE_ON_STARTUP=0 \
  -e OMP_NUM_THREADS=8 \
  -e MKL_NUM_THREADS=8 \
  -e OPENBLAS_NUM_THREADS=8 \
  -e NUMEXPR_NUM_THREADS=8 \
  -e VECLIB_MAXIMUM_THREADS=8 \
  neutts
```

---

# 🐳 Run with Docker Compose (easier)

```bash
docker compose up -d --build
```

Stop:

```bash
docker compose down
```

---

# 🔌 API Endpoints

## Health

```bash
curl http://localhost:8880/health
```

---

## List voices

```bash
curl http://localhost:8880/v1/voices
```

---

## Save voice

```bash
curl -X POST http://localhost:8880/v1/voices/save \
  -F keyword=trump \
  -F ref_text="$(cat samples/trump.txt)" \
  -F ref_audio=@samples/trump.wav \
  -F overwrite=true
```

---

## Generate TTS

```bash
curl -X POST http://localhost:8880/v1/tts \
  --data-urlencode "keyword=trump" \
  --data-urlencode "text=Hello from NeuTTS" \
  --data-urlencode "store=true"
```

Response:

```json
{
  "download_url": "/files/outputs/trump/<id>.wav"
}
```

Download:

```bash
curl -L http://localhost:8880/files/outputs/trump/<id>.wav -o out.wav
```

---

# 🧠 Python Client Usage

Install:

```bash
pip install requests
```

Example:

```python
from client import NeuTTSClient

tts = NeuTTSClient("http://localhost:8880")

ref_text = open("samples/trump.txt").read()

tts.save_voice("trump", "samples/trump.wav", ref_text, overwrite=True)

tts.tts(
    keyword="trump",
    text="Hello world from the server",
    out_wav="output.wav"
)
```

---

# ⚡ Performance Tips

### CPU only tuning (important)

Already set in Docker:

```
OMP_NUM_THREADS=8
MKL_NUM_THREADS=8
OPENBLAS_NUM_THREADS=8
NUMEXPR_NUM_THREADS=8
```

Set close to your physical cores.

---

### Prevent model re-downloads across restarts

Keep these env vars pointed to a persistent volume (`/data`):

```
HF_HOME=/data/.cache/huggingface
HUGGINGFACE_HUB_CACHE=/data/.cache/huggingface/hub
TRANSFORMERS_CACHE=/data/.cache/huggingface/transformers
TORCH_HOME=/data/.cache/torch
XDG_CACHE_HOME=/data/.cache
```

First run downloads model files; next runs should reuse cache.

---

### Faster startup with many voices

Disable eager voice ref-code warmup (enabled by env):

```
WARM_VOICE_CACHE_ON_STARTUP=0
```

This makes startup faster; the first request per voice does the one-time encode.

---

### Avoid disk I/O when possible

Use:

```
store=false
```

to return audio bytes directly.

---

### Serialize inference (optional)

For CPU models, avoid many concurrent requests. One worker is usually fastest.

---

### Faster model choices (speed/quality tradeoff)

Use smaller repos in `docker-compose.yml` if latency matters more than quality:

```
BACKBONE_REPO=neuphonic/neutts-nano-q8-gguf
CODEC_REPO=neuphonic/distill-neucodec
```

---

# 🧰 Useful Docker Commands

### Logs

```bash
docker logs -f neutts-api
```

### Exec into container

```bash
docker exec -it neutts-api sh
```

### Stop + remove

```bash
docker rm -f neutts-api
```

---

# 📝 Notes

• Uses NeuTTS GGUF models for efficient CPU inference  
• No GPU required  
• Works on low‑power machines  
• Data persists via volume mount  

---

# ✅ Done

Your server should now be available at:

```
http://localhost:8880
```
