import json
import soundfile as sf
from pathlib import Path

# -------- CONFIG --------
INPUT_JSON = "/home/himanshu/DRDO/Speech2Text/Dataset/annotations_filtered.json"          # your existing file
AUDIO_DIR = "/home/himanshu/DRDO/Speech2Text/Dataset/audio_Dataset"                      # directory with wav files
OUTPUT_MANIFEST = "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/manifest/train_manifest.json"  # NeMo manifest
# ------------------------

audio_dir = Path(AUDIO_DIR).resolve()

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

with open(OUTPUT_MANIFEST, "w", encoding="utf-8") as out_f:
    for item in data:
        audio_path = audio_dir / item["file"]

        if not audio_path.exists():
            raise FileNotFoundError(f"Missing audio file: {audio_path}")

        # Get duration
        audio_info = sf.info(str(audio_path))
        duration = audio_info.duration

        manifest_entry = {
            "audio_filepath": str(audio_path),
            "text": item["text"],
            "duration": duration
        }

        out_f.write(json.dumps(manifest_entry, ensure_ascii=False) + "\n")

print(f"Manifest written to: {OUTPUT_MANIFEST}")
