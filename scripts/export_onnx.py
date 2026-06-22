#!/usr/bin/env python3
"""
Phase 1: Export fine-tuned Parakeet-TDT-0.6B-v2 from .nemo to ONNX format.

Produces 3 ONNX files (encoder, decoder_joint, or encoder, decoder, joint)
plus preprocessor config JSON and tokenizer vocabulary for Unity Sentis integration.

Usage:
    python export_onnx.py [--nemo-path PATH] [--output-dir DIR] [--opset INT] [--device DEVICE]
"""

import argparse
import json
import os
import sys
import zipfile
import shutil

# Force PyTorch to use the legacy ONNX exporter — required because NeMo uses
# dynamic_axes which the new PyTorch 2.9+ exporter cannot convert automatically.
os.environ["TORCH_ONNX_USE_LEGACY_EXPORTER"] = "1"

import torch
from omegaconf import OmegaConf

# Monkey-patch torch.onnx.export to force dynamo=False (legacy exporter).
# PyTorch 2.9 defaults to the new exporter which fails on NeMo's dynamic_axes format.
_original_torch_onnx_export = torch.onnx.export

def _patched_onnx_export(*args, **kwargs):
    kwargs["dynamo"] = False
    return _original_torch_onnx_export(*args, **kwargs)

torch.onnx.export = _patched_onnx_export

# Default paths
DEFAULT_NEMO_PATH = (
    "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/"
    "nemo_experiments/Speech_To_Text_Finetuning_parakeetv2/"
    "2025-12-22_17-32-22/checkpoints/Speech_To_Text_Finetuning_parakeetv2.nemo"
)
DEFAULT_OUTPUT_DIR = "/DATA2/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/onnx_export"


def parse_args():
    parser = argparse.ArgumentParser(description="Export fine-tuned Parakeet to ONNX")
    parser.add_argument("--nemo-path", default=DEFAULT_NEMO_PATH, help="Path to .nemo checkpoint")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output directory for ONNX files")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (17 recommended for Sentis)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Device for export")
    parser.add_argument("--check", action="store_true", help="Run runtime verification after export")
    parser.add_argument("--max-batch", type=int, default=1, help="Max batch size for export")
    return parser.parse_args()


def extract_preprocessor_config(model, output_dir):
    """Extract preprocessor config and save as JSON for Unity team."""
    preprocessor_cfg = OmegaConf.to_container(model.cfg.preprocessor, resolve=True)

    # Keep only the parameters needed to reconstruct mel spectrogram in Unity
    mel_config = {
        "sample_rate": preprocessor_cfg.get("sample_rate", 16000),
        "n_fft": preprocessor_cfg.get("n_fft", 512),
        "window_size_sec": preprocessor_cfg.get("window_size", 0.025),
        "window_stride_sec": preprocessor_cfg.get("window_stride", 0.01),
        "window_type": preprocessor_cfg.get("window", "hann"),
        "n_mels": preprocessor_cfg.get("features", 128),
        "log": preprocessor_cfg.get("log", True),
        "normalize": preprocessor_cfg.get("normalize", "per_feature"),
        "dither": preprocessor_cfg.get("dither", 1e-5),
        "pad_to": preprocessor_cfg.get("pad_to", 0),
        # Derived values for convenience
        "window_size_samples": int(preprocessor_cfg.get("sample_rate", 16000) * preprocessor_cfg.get("window_size", 0.025)),
        "window_stride_samples": int(preprocessor_cfg.get("sample_rate", 16000) * preprocessor_cfg.get("window_stride", 0.01)),
        "hop_length": int(preprocessor_cfg.get("sample_rate", 16000) * preprocessor_cfg.get("window_stride", 0.01)),
    }

    config_path = os.path.join(output_dir, "preprocessor_config.json")
    with open(config_path, "w") as f:
        json.dump(mel_config, f, indent=2)
    print(f"[OK] Preprocessor config saved to: {config_path}")
    print(f"     n_mels={mel_config['n_mels']}, n_fft={mel_config['n_fft']}, "
          f"window={mel_config['window_size_sec']}s, stride={mel_config['window_stride_sec']}s")
    return mel_config


def extract_tokenizer(nemo_path, output_dir):
    """Extract tokenizer files from .nemo archive."""
    tokenizer_dir = os.path.join(output_dir, "tokenizer")
    os.makedirs(tokenizer_dir, exist_ok=True)

    # .nemo files are zip archives
    with zipfile.ZipFile(nemo_path, "r") as zf:
        tokenizer_files = [f for f in zf.namelist() if "tokenizer" in f.lower() or "vocab" in f.lower()]
        if not tokenizer_files:
            print("[WARN] No tokenizer files found inside .nemo archive. Listing all files:")
            for f in zf.namelist():
                print(f"       {f}")
            return None

        print(f"[INFO] Found tokenizer files in .nemo archive:")
        for tf in tokenizer_files:
            print(f"       {tf}")
            zf.extract(tf, tokenizer_dir)

    print(f"[OK] Tokenizer files extracted to: {tokenizer_dir}")
    return tokenizer_dir


def extract_vocabulary_json(model, output_dir):
    """Extract BPE vocabulary as a simple JSON lookup table (token_id -> string)."""
    vocab = {}
    if hasattr(model, 'joint') and hasattr(model.joint, 'vocabulary'):
        vocab_list = model.joint.vocabulary
        for idx, token in enumerate(vocab_list):
            vocab[idx] = token
    elif hasattr(model.cfg, 'joint') and 'vocabulary' in model.cfg.joint:
        vocab_list = list(model.cfg.joint.vocabulary)
        for idx, token in enumerate(vocab_list):
            vocab[idx] = token
    else:
        print("[WARN] Could not extract vocabulary from model. Check model.cfg manually.")
        return None

    # Add blank token (typically index = vocab_size)
    blank_idx = len(vocab)
    vocab[blank_idx] = "<blank>"

    vocab_path = os.path.join(output_dir, "vocabulary.json")
    with open(vocab_path, "w") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)
    print(f"[OK] Vocabulary ({len(vocab)} tokens including blank) saved to: {vocab_path}")
    return vocab_path


def extract_tdt_config(model, output_dir):
    """Extract TDT-specific config (durations) needed for decoding."""
    tdt_cfg = {}
    if hasattr(model.cfg, 'model_defaults') and 'tdt_durations' in model.cfg.model_defaults:
        tdt_cfg["tdt_durations"] = list(model.cfg.model_defaults.tdt_durations)
        tdt_cfg["num_tdt_durations"] = model.cfg.model_defaults.num_tdt_durations
    elif hasattr(model.cfg, 'joint') and 'num_extra_outputs' in model.cfg.joint:
        # num_extra_outputs = num_tdt_durations
        num_dur = model.cfg.joint.num_extra_outputs
        tdt_cfg["tdt_durations"] = list(range(num_dur))
        tdt_cfg["num_tdt_durations"] = num_dur

    if tdt_cfg:
        tdt_path = os.path.join(output_dir, "tdt_config.json")
        with open(tdt_path, "w") as f:
            json.dump(tdt_cfg, f, indent=2)
        print(f"[OK] TDT config saved to: {tdt_path}")
        print(f"     durations={tdt_cfg['tdt_durations']}")
    return tdt_cfg


def export_model(args):
    """Main export pipeline."""
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print("Phase 1: Exporting Fine-tuned Parakeet-TDT-0.6B-v2 to ONNX")
    print("=" * 80)
    print(f"Source:    {args.nemo_path}")
    print(f"Output:    {args.output_dir}")
    print(f"Opset:     {args.opset}")
    print(f"Device:    {args.device}")
    print()

    # Step 1: Load model
    print("[1/6] Loading fine-tuned model...")
    import nemo.collections.asr as nemo_asr
    model = nemo_asr.models.ASRModel.restore_from(args.nemo_path, map_location=args.device)
    model.eval()
    model.freeze()
    print(f"[OK] Model loaded: {model.__class__.__name__}")
    print(f"     Encoder: {model.cfg.encoder._target_}")
    print(f"     Decoder: {model.cfg.decoder._target_}")

    # Step 2: Extract preprocessor config
    print("\n[2/6] Extracting preprocessor config...")
    extract_preprocessor_config(model, args.output_dir)

    # Step 3: Extract tokenizer
    print("\n[3/6] Extracting tokenizer from .nemo archive...")
    extract_tokenizer(args.nemo_path, args.output_dir)

    # Step 4: Extract vocabulary as JSON
    print("\n[4/6] Extracting vocabulary...")
    extract_vocabulary_json(model, args.output_dir)

    # Step 5: Extract TDT config
    print("\n[5/6] Extracting TDT decoding config...")
    extract_tdt_config(model, args.output_dir)

    # Step 6: Export to ONNX
    print("\n[6/6] Exporting to ONNX...")
    onnx_out = os.path.join(args.output_dir, "model.onnx")

    # Force PyTorch to use legacy ONNX exporter (PyTorch 2.9+ changed the API)
    os.environ["TORCH_ONNX_USE_NEW_EXPORTER"] = "0"

    with torch.no_grad(), torch.inference_mode():
        model.to(device=args.device)
        _, descriptions = model.export(
            onnx_out,
            check_trace=args.check,
            check_tolerance=0.01,
            onnx_opset_version=args.opset,
            verbose=True,
        )
        print(f"\n[OK] ONNX export completed!")
        if descriptions:
            for desc in descriptions:
                print(f"     {desc}")

    # List exported files
    print("\n" + "=" * 80)
    print("Exported files:")
    print("=" * 80)
    for f in sorted(os.listdir(args.output_dir)):
        fpath = os.path.join(args.output_dir, f)
        if os.path.isfile(fpath):
            size_mb = os.path.getsize(fpath) / (1024 * 1024)
            print(f"  {f:40s} {size_mb:>10.2f} MB")
        elif os.path.isdir(fpath):
            print(f"  {f}/")

    # Validate ONNX files
    print("\nValidating ONNX files...")
    import onnx
    onnx_files = [f for f in os.listdir(args.output_dir) if f.endswith('.onnx')]
    for onnx_file in sorted(onnx_files):
        onnx_path = os.path.join(args.output_dir, onnx_file)
        try:
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model, full_check=True)
            print(f"  [OK] {onnx_file} — valid")
            # Print input/output shapes
            for inp in onnx_model.graph.input:
                shape = [d.dim_value if d.dim_value else d.dim_param for d in inp.type.tensor_type.shape.dim]
                print(f"       input:  {inp.name} shape={shape}")
            for out in onnx_model.graph.output:
                shape = [d.dim_value if d.dim_value else d.dim_param for d in out.type.tensor_type.shape.dim]
                print(f"       output: {out.name} shape={shape}")
        except Exception as e:
            print(f"  [WARN] {onnx_file} — validation issue: {e}")

    print("\n" + "=" * 80)
    print("Export complete! Next steps:")
    print("  1. Run benchmark:   python benchmark_onnx.py")
    print("  2. Quantize:        python quantize_onnx.py")
    print("  3. Validate:        python validate_onnx.py")
    print("=" * 80)


if __name__ == "__main__":
    args = parse_args()
    export_model(args)
