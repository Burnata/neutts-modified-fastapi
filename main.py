import io
import os
import re
import time
import uuid
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from neutts.neutts import NeuTTS


# -----------------------------
# ENV / CONFIG
# -----------------------------
BACKBONE_REPO = os.getenv("BACKBONE_REPO", "neuphonic/neutts-air")
CODEC_REPO = os.getenv("CODEC_REPO", "neuphonic/neucodec")
BACKBONE_DEVICE = os.getenv("BACKBONE_DEVICE", "cpu")
CODEC_DEVICE = os.getenv("CODEC_DEVICE", "cpu")
SR = int(os.getenv("SR", "24000"))

DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
VOICES_DIR = DATA_DIR / "voices"
OUTPUTS_DIR = DATA_DIR / "outputs"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

# If you want to cap uploads
MAX_REF_AUDIO_MB = float(os.getenv("MAX_REF_AUDIO_MB", "50"))
WARM_VOICE_CACHE_ON_STARTUP = os.getenv("WARM_VOICE_CACHE_ON_STARTUP", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
TTS_CHUNK_SILENCE_MS = int(os.getenv("TTS_CHUNK_SILENCE_MS", "70"))

# In-memory cache: keyword -> ref_codes (object returned by tts.encode_reference)
_ref_cache: Dict[str, Any] = {}
tts: Optional[NeuTTS] = None

app = FastAPI(title="NeuTTS Voice Server", version="1.0.0")


# -----------------------------
# Helpers
# -----------------------------
def now() -> float:
    return time.perf_counter()


def safe_keyword(keyword: str) -> str:
    """
    Allow simple identifiers: letters, digits, underscore, dash.
    """
    if keyword is None:
        raise HTTPException(400, "keyword is required")
    kw = keyword.strip().lower()
    if not kw:
        raise HTTPException(400, "keyword is empty")
    if not re.fullmatch(r"[a-z0-9_\-]{1,64}", kw):
        raise HTTPException(400, "keyword must match [a-z0-9_-]{1,64}")
    return kw


def voice_dir(keyword: str) -> Path:
    return VOICES_DIR / keyword


def voice_paths(keyword: str) -> dict:
    vd = voice_dir(keyword)
    return {
        "dir": vd,
        "ref_audio": vd / "ref.wav",
        "ref_text": vd / "ref.txt",
    }


def ensure_dirs():
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def seed_voices_from_samples():
    """
    Seed VOICES_DIR with bundled samples if missing.
    """
    if not SAMPLES_DIR.exists():
        return

    for wav_path in SAMPLES_DIR.glob("*.wav"):
        kw = wav_path.stem.lower()
        txt_path = SAMPLES_DIR / f"{kw}.txt"
        if not txt_path.exists():
            continue

        paths = voice_paths(kw)
        if paths["dir"].exists():
            continue

        paths["dir"].mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(wav_path), str(paths["ref_audio"]))
        shutil.copy2(str(txt_path), str(paths["ref_text"]))


def read_text_file(p: Path) -> str:
    if not p.exists():
        raise HTTPException(404, f"Missing file: {p.name}")
    return p.read_text(encoding="utf-8").strip()


def write_wav_bytes(wav: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return buf.getvalue()


def response_media_type(response_format: str) -> str:
    fmt = (response_format or "wav").lower()
    if fmt == "wav":
        return "audio/wav"
    if fmt == "pcm":
        return "audio/pcm"
    raise HTTPException(400, "response_format must be one of: wav, pcm")


def encode_audio_bytes(wav: np.ndarray, sr: int, response_format: str) -> bytes:
    fmt = (response_format or "wav").lower()
    if fmt == "wav":
        return write_wav_bytes(wav, sr)
    if fmt == "pcm":
        # 16-bit little-endian PCM
        wav16 = np.clip(wav, -1.0, 1.0)
        wav16 = (wav16 * 32767.0).astype(np.int16)
        return wav16.tobytes()
    raise HTTPException(400, "response_format must be one of: wav, pcm")


def normalize_tts_text(text: str) -> str:
    """
    Light normalization before synthesis.
    Keeps punctuation but flattens multiline/bulleted formatting that often harms long-form generation.
    """
    if text is None:
        return ""
    txt = text.replace("\r", " ").replace("\n", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def split_text_into_chunks(text: str) -> List[str]:
    """
    Split text on sentence-like boundaries for stable long-form synthesis.
    A boundary is created whenever a '.' or ':' appears.
    """
    text = (text or "").strip()
    if not text:
        return []

    chunks: List[str] = []
    current: List[str] = []

    for i, ch in enumerate(text):
        current.append(ch)
        if ch == ".":
            prev_c = text[i - 1] if i > 0 else ""
            next_c = text[i + 1] if i + 1 < len(text) else ""
            if prev_c.isdigit() and next_c.isdigit():
                continue
        if ch in ".:":
            chunk = "".join(current).strip()
            if chunk and chunk not in {".", ":"}:
                chunks.append(chunk)
            current = []

    tail = "".join(current).strip()
    if tail:
        chunks.append(tail)

    return chunks or [text]


def infer_chunked_text(
    model: NeuTTS,
    text: str,
    ref_codes,
    ref_text: str,
) -> tuple[np.ndarray, float, List[str], str]:
    """
    Run TTS on chunked text and concatenate outputs.
    """
    clean_text = normalize_tts_text(text)
    chunks = split_text_into_chunks(clean_text)
    if not chunks:
        raise HTTPException(400, "text is empty")

    pause_samples = max(0, int((TTS_CHUNK_SILENCE_MS / 1000.0) * SR))
    parts: List[np.ndarray] = []
    infer_total_s = 0.0

    for i, chunk in enumerate(chunks):
        t0 = now()
        chunk_wav = model.infer(chunk, ref_codes, ref_text)
        infer_total_s += (now() - t0)
        if len(chunk_wav) > 0:
            parts.append(chunk_wav)
        if pause_samples > 0 and i < len(chunks) - 1:
            parts.append(np.zeros(pause_samples, dtype=np.float32))

    if not parts:
        raise HTTPException(500, "Model produced empty audio")

    wav = np.concatenate(parts).astype(np.float32, copy=False)
    return wav, infer_total_s, chunks, clean_text


def load_ref_codes(keyword: str):
    """
    Load/calc cached ref_codes for a keyword.
    """
    global tts
    if tts is None:
        raise HTTPException(503, "Model not initialized")

    keyword = safe_keyword(keyword)
    if keyword in _ref_cache:
        return _ref_cache[keyword]

    paths = voice_paths(keyword)
    if not paths["ref_audio"].exists() or not paths["ref_text"].exists():
        raise HTTPException(404, f"Voice '{keyword}' not found. Use /v1/voices/save first.")

    t0 = now()
    ref_codes = tts.encode_reference(str(paths["ref_audio"]))
    dt = now() - t0
    _ref_cache[keyword] = ref_codes
    print(f"[cache] encode_reference keyword={keyword} took {dt*1000:.2f} ms")
    return ref_codes


def evict_cache(keyword: str):
    keyword = safe_keyword(keyword)
    _ref_cache.pop(keyword, None)


def list_voice_keywords():
    if not VOICES_DIR.exists():
        return []
    out = []
    for d in VOICES_DIR.iterdir():
        if d.is_dir():
            kw = d.name
            p = voice_paths(kw)
            if p["ref_audio"].exists() and p["ref_text"].exists():
                out.append(kw)
    out.sort()
    return out


# -----------------------------
# Startup
# -----------------------------
@app.on_event("startup")
def startup():
    global tts
    ensure_dirs()
    seed_voices_from_samples()
    t0 = now()
    tts = NeuTTS(
        backbone_repo=BACKBONE_REPO,
        backbone_device=BACKBONE_DEVICE,
        codec_repo=CODEC_REPO,
        codec_device=CODEC_DEVICE,
    )
    dt = now() - t0
    print(f"[startup] NeuTTS loaded in {dt:.3f}s")
    print(f"[startup] voices_dir={VOICES_DIR} outputs_dir={OUTPUTS_DIR}")

    if WARM_VOICE_CACHE_ON_STARTUP:
        # Warm cache for all available voices
        for kw in list_voice_keywords():
            try:
                _ = load_ref_codes(kw)
            except HTTPException as exc:
                print(f"[startup] cache warmup failed keyword={kw}: {exc.detail}")
    else:
        print("[startup] voice cache warmup disabled (WARM_VOICE_CACHE_ON_STARTUP=0)")


# Serve outputs as static files (download URLs)
app.mount("/files", StaticFiles(directory=str(DATA_DIR), html=False), name="files")


# -----------------------------
# Endpoints
# -----------------------------
@app.get("/health")
def health():
    return {
        "ok": True,
        "sr": SR,
        "backbone_repo": BACKBONE_REPO,
        "codec_repo": CODEC_REPO,
        "backbone_device": BACKBONE_DEVICE,
        "codec_device": CODEC_DEVICE,
        "voices": len(list_voice_keywords()),
        "cache_size": len(_ref_cache),
    }


@app.get("/v1/voices")
def get_voices():
    """
    List saved voices.
    """
    return {"voices": list_voice_keywords()}


@app.get("/audio/voices")
def get_audio_voices():
    """
    OpenAI-style helper endpoint: list available voices.
    """
    voices = list_voice_keywords()
    return {
        "object": "list",
        "data": [{"id": v, "object": "voice"} for v in voices],
    }


@app.get("/v1/audio/voices")
def get_audio_voices_v1():
    return get_audio_voices()


@app.get("/audio/models")
def get_audio_models():
    """
    OpenAI-style helper endpoint: list available models.
    """
    return {
        "object": "list",
        "data": [
            {
                "id": "neutts",
                "object": "model",
                "owned_by": "local",
            }
        ],
    }


@app.get("/v1/audio/models")
def get_audio_models_v1():
    return get_audio_models()


@app.post("/v1/voices/save")
async def save_voice(
    keyword: str = Form(...),
    ref_text: str = Form(...),
    ref_audio: UploadFile = File(...),
    overwrite: bool = Form(False),
):
    """
    Save a voice under a keyword by uploading:
      - ref_audio (wav)
      - ref_text (string)
    Stores:
      /data/voices/<keyword>/ref.wav
      /data/voices/<keyword>/ref.txt
    Also pre-encodes and caches ref_codes for speed.
    """
    global tts
    if tts is None:
        raise HTTPException(503, "Model not initialized")

    kw = safe_keyword(keyword)
    if not ref_audio.filename:
        raise HTTPException(400, "ref_audio file required")

    # Basic content/type checks
    ct = (ref_audio.content_type or "").lower()
    if "wav" not in ct and not ref_audio.filename.lower().endswith(".wav"):
        raise HTTPException(400, "ref_audio must be a .wav file")

    # Size check (best-effort)
    data = await ref_audio.read()
    mb = len(data) / (1024 * 1024)
    if mb > MAX_REF_AUDIO_MB:
        raise HTTPException(413, f"ref_audio too large: {mb:.1f} MB (max {MAX_REF_AUDIO_MB} MB)")

    ref_text_clean = (ref_text or "").strip()
    if not ref_text_clean:
        raise HTTPException(400, "ref_text is empty")

    paths = voice_paths(kw)
    if paths["dir"].exists() and not overwrite:
        raise HTTPException(409, f"Voice '{kw}' already exists. Use overwrite=true to replace.")

    # Replace directory atomically-ish
    tmp_dir = VOICES_DIR / f".tmp_{kw}_{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tmp_wav = tmp_dir / "ref.wav"
    tmp_txt = tmp_dir / "ref.txt"

    tmp_wav.write_bytes(data)
    tmp_txt.write_text(ref_text_clean, encoding="utf-8")

    # Move into place
    if paths["dir"].exists():
        shutil.rmtree(paths["dir"])
    tmp_dir.rename(paths["dir"])

    # Evict + pre-encode (so first TTS call is fast)
    evict_cache(kw)
    t0 = now()
    _ = load_ref_codes(kw)
    enc_s = now() - t0

    return {
        "ok": True,
        "keyword": kw,
        "stored": {
            "ref_audio": str(paths["ref_audio"]),
            "ref_text": str(paths["ref_text"]),
        },
        "encode_reference_seconds": round(enc_s, 4),
    }


@app.delete("/v1/voices/{keyword}")
def delete_voice(keyword: str):
    """
    Delete a saved voice and evict cache.
    """
    kw = safe_keyword(keyword)
    paths = voice_paths(kw)
    if not paths["dir"].exists():
        raise HTTPException(404, f"Voice '{kw}' not found")

    shutil.rmtree(paths["dir"], ignore_errors=True)
    evict_cache(kw)

    return {"ok": True, "deleted": kw}


@app.post("/v1/tts")
def tts_generate(
    keyword: str,
    text: str,
    store: bool = True,
    normalize: bool = False,
):
    """
    Generate audio using a saved voice keyword.
    - Stores output as /data/outputs/<keyword>/<uuid>.wav if store=true
    - Returns a download URL (/files/outputs/...)
    """
    global tts
    if tts is None:
        raise HTTPException(503, "Model not initialized")

    kw = safe_keyword(keyword)
    text = (text or "").strip()
    if not text:
        raise HTTPException(400, "text is empty")

    paths = voice_paths(kw)
    ref_text = read_text_file(paths["ref_text"])
    ref_codes = load_ref_codes(kw)

    wav, infer_s, chunks, clean_text = infer_chunked_text(tts, text, ref_codes, ref_text)

    # optional normalize
    if normalize and len(wav) > 0:
        peak = float(np.max(np.abs(wav)))
        if peak > 0:
            wav = wav / peak

    audio_s = (len(wav) / SR) if SR > 0 else 0.0
    rtf = (infer_s / audio_s) if audio_s > 0 else None

    if not store:
        # Return WAV bytes directly
        wav_bytes = write_wav_bytes(wav, SR)
        return StreamingResponse(
            io.BytesIO(wav_bytes),
            media_type="audio/wav",
            headers={"Content-Disposition": f"attachment; filename={kw}.wav"},
        )

    # Store on disk
    out_dir = OUTPUTS_DIR / kw
    out_dir.mkdir(parents=True, exist_ok=True)
    out_id = uuid.uuid4().hex
    out_path = out_dir / f"{out_id}.wav"
    sf.write(str(out_path), wav, SR)

    # Download URL via StaticFiles mounted at /files (root is /data)
    download_url = f"/files/outputs/{kw}/{out_id}.wav"

    return JSONResponse(
        {
            "ok": True,
            "keyword": kw,
            "id": out_id,
            "chunks": len(chunks),
            "input_chars": len(text),
            "normalized_chars": len(clean_text),
            "sr": SR,
            "samples": int(len(wav)),
            "audio_seconds": audio_s,
            "infer_seconds": infer_s,
            "rtf": rtf,
            "download_url": download_url,
        }
    )


# -----------------------------
# OpenAI-compatible TTS
# -----------------------------
class OpenAITTSPayload(BaseModel):
    model: str = Field(..., description="Ignored, kept for OpenAI compatibility")
    input: str = Field(..., min_length=1)
    voice: str = Field(..., min_length=1)
    response_format: Optional[str] = Field("wav", description="wav or pcm")
    speed: Optional[float] = Field(1.0, ge=0.25, le=4.0)


@app.post("/v1/audio/speech")
async def openai_tts(request: Request):
    """
    OpenAI-style TTS endpoint:
    POST /v1/audio/speech
    Accepts input from:
    - JSON body: {model, input, voice, response_format, speed}
    - Form data: form fields with model, input, voice, response_format, speed
    """
    global tts
    if tts is None:
        raise HTTPException(503, "Model not initialized")

    # Extract parameters from multiple sources for robustness
    content_type = request.headers.get("content-type", "").lower()
    
    kw = None
    text = None
    response_format = "wav"
    
    try:
        if "application/json" in content_type:
            # JSON body
            data = await request.json()
            payload = OpenAITTSPayload(**data)
            kw = safe_keyword(payload.voice)
            text = (payload.input or "").strip()
            response_format = payload.response_format or "wav"
        else:
            # Try form data
            form_data = await request.form()
            voice = form_data.get("voice", "").strip()
            input_text = form_data.get("input", "").strip()
            
            if not voice or not input_text:
                # Try JSON as fallback
                data = await request.json()
                payload = OpenAITTSPayload(**data)
                kw = safe_keyword(payload.voice)
                text = (payload.input or "").strip()
                response_format = payload.response_format or "wav"
            else:
                kw = safe_keyword(voice)
                text = input_text
                response_format = form_data.get("response_format", "wav")
    except Exception as e:
        raise HTTPException(400, f"Failed to parse request: {str(e)}")
    
    if not text:
        raise HTTPException(400, "input is empty")

    paths = voice_paths(kw)
    ref_text = read_text_file(paths["ref_text"])
    ref_codes = load_ref_codes(kw)

    wav, infer_s, chunks, clean_text = infer_chunked_text(tts, text, ref_codes, ref_text)
    _ = (infer_s, chunks, clean_text)

    # speed is accepted for compatibility but not applied
    wav_bytes = encode_audio_bytes(wav, SR, response_format)
    media_type = response_media_type(response_format)

    return StreamingResponse(
        io.BytesIO(wav_bytes),
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename={kw}.{response_format or 'wav'}"},
    )
