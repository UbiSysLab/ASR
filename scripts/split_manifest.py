import random

INPUT_MANIFEST = "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/manifest/train_manifest.json"
TRAIN_OUT = "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/manifest/train.json"
VAL_OUT = "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/manifest/val.json"
VAL_RATIO = 0.1
SEED = 42

random.seed(SEED)

with open(INPUT_MANIFEST) as f:
    lines = f.readlines()

random.shuffle(lines)

val_size = max(1, int(len(lines) * VAL_RATIO))
val_lines = lines[:val_size]
train_lines = lines[val_size:]

with open(TRAIN_OUT, "w") as f:
    f.writelines(train_lines)

with open(VAL_OUT, "w") as f:
    f.writelines(val_lines)

print(f"Total samples: {len(lines)}")
print(f"Train: {len(train_lines)}")
print(f"Validation: {len(val_lines)}")
