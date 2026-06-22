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
