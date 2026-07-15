# DRDO2026 ASR Project

This repository contains an NVIDIA NeMo ASR transcription pipeline plus a React/Electron UI in `UI/`.

- `scripts/asr_server.py` — local ASR backend API for audio transcription
- `scripts/run_model.py` — simple Gradio-based ASR demo interface
- `UI/` — React frontend with microphone recording and live transcribe flow

## Prerequisites

### Python / NeMo

### 1. Create the Python environment

```cmd
conda create -n nemo python=3.10
```

### 2. Activate the environment

```cmd
conda activate nemo
```

### 3. Install Python packages

```cmd
pip install nemo_toolkit[asr]
pip install gradio
pip install "kokoro>=0.9.2" soundfile
```

### 4. Optional but recommended:

- `ffmpeg` available in PATH for audio conversion
- `librosa` if ffmpeg is missing:
  ```cmd
  pip install librosa
  ```
- `espeak-ng` available in PATH for Kokoro text-to-speech.

### UI

1. Install Node.js and npm.
2. In the UI folder, install dependencies:
   ```cmd
   cd UI
   npm install
   ```

## Run without UI (API only)

This is the cleanest mode for using the ASR model without the React UI.

1. From the repository root:
   ```cmd
   cd C:\Users\himan\Desktop\DRDO2026
   python scripts\asr_server.py
   ```
2. The server listens on:
   - `http://127.0.0.1:8000`
3. Test the API with a recorded file:
   ```cmd
   curl -X POST "http://127.0.0.1:8000/transcribe" -F "audio_file=@path\to\your_recording.webm"
   ```
4. Generate speech with Kokoro TTS:
   ```cmd
   curl -X POST "http://127.0.0.1:8000/synthesize" -F "text=Move to checkpoint alpha." --output tts-output.wav
   ```

## Run with UI

This mode runs the React UI and the backend together.

1. Start the ASR backend in the `nemo` environment:
   ```cmd
   cd C:\Users\himan\Desktop\DRDO2026
   conda activate nemo
   python scripts\asr_server.py
   ```
2. Open a second terminal and start the UI:
   ```cmd
   cd C:\Users\himan\Desktop\DRDO2026\UI
   npm run dev
   ```
3. Open the browser at:
   - `http://localhost:5173`
4. Use the microphone button in the UI to record audio and send it to the ASR backend.

## Alternative UI: Gradio demo

If you prefer not to use the React UI, you can launch the built-in Gradio interface:

```cmd
cd C:\Users\himan\Desktop\DRDO2026
conda activate nemo
python scripts\run_model.py
```

Then open the Gradio URL printed in the terminal.

## Notes

- Always run `python scripts\asr_server.py` from the repository root, not from `scripts\` itself.
- If the UI shows a React error, make sure the backend returns plain text under the `text` field.
- If your display goes black during transcription, the model may be using the GPU too aggressively. Run the backend on CPU or use a separate inference machine.
- Kokoro TTS uses the default English voice `af_heart` at 24 kHz WAV output.

## Troubleshooting

### Missing `librosa`

If the backend fails with `ModuleNotFoundError: No module named 'librosa'`:

```cmd
conda activate nemo
pip install librosa soundfile
```

### Backend not found

If you run:

```cmd
cd scripts
python scripts\asr_server.py
```

it will fail because it looks for `scripts\scripts\asr_server.py`. Use the repository root instead.
