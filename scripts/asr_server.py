#!/usr/bin/env python3
import os
import pathlib
import ssl
import subprocess
import tempfile
from typing import Optional
from celery.result import AsyncResult
from celery_client import celery_app
import threading
import json
import time
import certifi

if os.name == 'nt':
    def create_default_context(purpose=ssl.Purpose.SERVER_AUTH, *, cafile=None, capath=None, cadata=None):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.verify_mode = ssl.CERT_REQUIRED
        context.check_hostname = True
        if cadata is not None:
            context.load_verify_locations(cadata=cadata)
        else:
            context.load_verify_locations(cafile=cafile or certifi.where(), capath=capath)
        return context

    ssl.create_default_context = create_default_context
    os.environ['SSL_CERT_FILE'] = certifi.where()

import nemo.collections.asr as nemo_asr
import soundfile as sf
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from starlette.background import BackgroundTask
from starlette.responses import FileResponse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
DEFAULT_MODEL_PATH = os.path.join(
    REPO_ROOT,
    "nemo_experiments",
    "Speech_To_Text_Finetuning_parakeetv2",
    "2025-12-22_17-32-22",
    "checkpoints",
    "Speech_To_Text_Finetuning_parakeetv2.nemo",
)

app = FastAPI(title="DRDO ASR API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_methods=["*"] ,
    allow_headers=["*"],
)

MODEL = None
TTS_PIPELINES = {}
TTS_SAMPLE_RATE = 24000


def load_model(model_path: Optional[str] = None):
    global MODEL
    if MODEL is None:
        model_path = model_path or DEFAULT_MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ASR model file not found: {model_path}")
        print(f"Loading ASR model from: {model_path}")
        MODEL = nemo_asr.models.ASRModel.restore_from(model_path)
        MODEL.eval()
        if torch.cuda.is_available():
            MODEL = MODEL.to("cuda")
        print("ASR model loaded successfully")
    return MODEL


def load_tts_pipeline(lang_code: str = "a"):
    if lang_code not in TTS_PIPELINES:
        try:
            from kokoro import KPipeline
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Kokoro TTS is not installed. Install it with 'pip install kokoro>=0.9.2'. "
                "Kokoro also requires espeak-ng to be available on the system PATH."
            ) from exc

        print(f"Loading Kokoro TTS pipeline | lang_code={lang_code}")
        TTS_PIPELINES[lang_code] = KPipeline(lang_code=lang_code)
        print("Kokoro TTS pipeline loaded successfully")

    return TTS_PIPELINES[lang_code]


def write_tts_wav(text: str, output_path: str, voice: str = "af_heart", lang_code: str = "a"):
    pipeline = load_tts_pipeline(lang_code)
    wrote_audio = False

    with sf.SoundFile(
        output_path,
        mode="w",
        samplerate=TTS_SAMPLE_RATE,
        channels=1,
        subtype="PCM_16",
    ) as wav_file:
        for _, _, audio in pipeline(text, voice=voice):
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            wav_file.write(audio)
            wrote_audio = True

    if not wrote_audio:
        raise RuntimeError("Kokoro did not return any audio for the supplied text.")

    return output_path


def has_ffmpeg() -> bool:
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def convert_to_wav(input_path: str, output_path: str, target_sr: int = 16000):
    if has_ffmpeg():
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-ar",
            str(target_sr),
            "-ac",
            "1",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed to convert audio: {result.stderr.strip() or result.stdout.strip()}"
            )
        return output_path

    try:
        import librosa
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "librosa is required when ffmpeg is unavailable. Install it with 'pip install librosa'."
        ) from exc

    audio, sr = librosa.load(input_path, sr=target_sr, mono=True)
    sf.write(output_path, audio, target_sr)
    return output_path


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe_audio(audio_file: UploadFile = File(...),
                           mode: str = Form("dialogue")):
    if not audio_file.filename:
        raise HTTPException(400, "Missing audio file")

    suffix = pathlib.Path(audio_file.filename).suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as input_temp:
        input_temp.write(await audio_file.read())
        input_path = input_temp.name

    wav_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    try:
        convert_to_wav(input_path, wav_path)
        model = load_model()

        try:
            transcripts = model.transcribe(paths2audio_files=[wav_path])
        except Exception:
            transcripts = model.transcribe([wav_path])

        if isinstance(transcripts, list):
            result = transcripts[0] if transcripts else ""
        else:
            result = transcripts

        if isinstance(result, dict):
            text = result.get("text") or result.get("transcription") or str(result)
        elif hasattr(result, "text"):
            text = getattr(result, "text") or str(result)
        elif isinstance(result, list):
            text = " ".join(
                item.get("text", str(item)) if isinstance(item, dict) else str(item)
                for item in result
            )
        else:
            text = str(result)
        
        print("OFJORGJOFJOIFJOIFJOIGJ")
        print(mode)
        
        task = celery_app.send_task(
            "opord.convert_transcript",
            args=[text , mode],
      )

        print(f"Queued OPORD conversion | task_id={task.id}")

        threading.Thread(
            target=wait_for_opord_result,
            args=(task.id,),
            daemon=True,
            ).start()

        return {"text": text}
    finally:
        for path in [input_path, wav_path]:
            try:
                os.remove(path)
            except OSError:
                pass


@app.post("/synthesize")
async def synthesize_speech(
    text: str = Form(...),
    voice: str = Form("af_heart"),
    lang_code: str = Form("a"),
):
    text = text.strip()
    voice = voice.strip() or "af_heart"
    lang_code = lang_code.strip() or "a"

    if not text:
        raise HTTPException(400, "Text is required")
    if len(text) > 5000:
        raise HTTPException(400, "Text must be 5000 characters or fewer")

    output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    try:
        write_tts_wav(text, output_path, voice=voice, lang_code=lang_code)
    except RuntimeError as exc:
        try:
            os.remove(output_path)
        except OSError:
            pass
        raise HTTPException(500, str(exc)) from exc
    except Exception as exc:
        try:
            os.remove(output_path)
        except OSError:
            pass
        raise HTTPException(500, f"Speech synthesis failed: {exc}") from exc

    return FileResponse(
        output_path,
        media_type="audio/wav",
        filename="tts-output.wav",
        background=BackgroundTask(lambda: os.path.exists(output_path) and os.remove(output_path)),
    )



def wait_for_opord_result(task_id):
    task = AsyncResult(task_id, app=celery_app)

    while not task.ready():
        time.sleep(1)

    print("\n" + "=" * 80)
    print(f"OPORD JSON READY | task_id={task_id}")

    try:
        print(json.dumps(task.result, indent=2))
    except Exception:
        print(task.result)

    print("=" * 80 + "\n")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
