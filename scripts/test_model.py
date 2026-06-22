import nemo.collections.asr as nemo_asr

MODEL_PATH = "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/nemo_experiments/Speech_To_Text_Finetuning_parakeetv2/2025-12-22_17-32-22/checkpoints/Speech_To_Text_Finetuning_parakeetv2.nemo"

# Load fine-tuned model
model = nemo_asr.models.ASRModel.restore_from(MODEL_PATH)
model.eval()

# Single file
audio = ["/home/himanshu/DRDO/Speech2Text/Dataset/audio_Dataset/12.wav"]

text = model.transcribe(audio)
print("Prediction:", text[0])
