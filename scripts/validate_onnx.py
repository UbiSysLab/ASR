#!/usr/bin/env python3
"""
Phase 4: Validate ONNX model output against original NeMo model.

Runs the same audio through:
  (a) Original NeMo .nemo model (ground truth)
  (b) ONNX FP32 model via onnxruntime
  (c) ONNX FP16 model via onnxruntime (if available)
  (d) ONNX INT8 model via onnxruntime (if available)

Compares transcription text and measures WER.

Usage:
    python validate_onnx.py --audio-dir DIR [--nemo-path PATH] [--onnx-dir DIR]
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

DEFAULT_NEMO_PATH = (
    "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/"
    "nemo_experiments/Speech_To_Text_Finetuning_parakeetv2/"
    "2025-12-22_17-32-22/checkpoints/Speech_To_Text_Finetuning_parakeetv2.nemo"
)
DEFAULT_ONNX_DIR = "/DATA2/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/onnx_export"


def parse_args():
    parser = argparse.ArgumentParser(description="Validate ONNX export against NeMo model")
    parser.add_argument("--nemo-path", default=DEFAULT_NEMO_PATH, help="Path to .nemo checkpoint")
    parser.add_argument("--onnx-dir", default=DEFAULT_ONNX_DIR, help="Directory with ONNX files")
    parser.add_argument("--audio-dir", default=None, help="Directory with test WAV files (16kHz mono)")
    parser.add_argument("--audio-file", default=None, help="Single audio file to test")
    parser.add_argument("--max-files", type=int, default=20, help="Max number of test files")
    parser.add_argument("--skip-nemo", action="store_true", help="Skip NeMo inference (use cached results)")
    return parser.parse_args()


def find_test_audio(args):
    """Find test audio files."""
    audio_files = []
    if args.audio_file:
        audio_files = [args.audio_file]
    elif args.audio_dir:
        for ext in ["*.wav", "*.flac", "*.mp3"]:
            audio_files.extend(glob.glob(os.path.join(args.audio_dir, ext)))
    else:
        # Try to find audio from the manifest
        manifest_dir = "/DATA2/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/manifest"
        for manifest in ["val.json", "test.json"]:
            mpath = os.path.join(manifest_dir, manifest)
            if os.path.exists(mpath):
                print(f"  Using manifest: {mpath}")
                with open(mpath) as f:
                    for line in f:
                        entry = json.loads(line.strip())
                        if "audio_filepath" in entry:
                            audio_files.append(entry["audio_filepath"])
                        if len(audio_files) >= args.max_files:
                            break
                break

    audio_files = audio_files[:args.max_files]
    # Filter to existing files only
    audio_files = [f for f in audio_files if os.path.exists(f)]
    return audio_files


def compute_wer(reference, hypothesis):
    """Compute Word Error Rate between reference and hypothesis strings."""
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()

    if len(ref_words) == 0:
        return 1.0 if len(hyp_words) > 0 else 0.0

    # Dynamic programming for edit distance
    d = np.zeros((len(ref_words) + 1, len(hyp_words) + 1), dtype=int)
    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = min(
                    d[i - 1][j] + 1,      # deletion
                    d[i][j - 1] + 1,       # insertion
                    d[i - 1][j - 1] + 1,   # substitution
                )

    return d[len(ref_words)][len(hyp_words)] / len(ref_words)


def transcribe_nemo(model, audio_files):
    """Transcribe audio files using NeMo model."""
    results = {}
    for audio_path in audio_files:
        fname = os.path.basename(audio_path)
        try:
            start = time.perf_counter()
            transcriptions = model.transcribe([audio_path])
            elapsed = time.perf_counter() - start

            if transcriptions and len(transcriptions) > 0:
                result = transcriptions[0]
                if hasattr(result, 'text'):
                    text = result.text.strip()
                elif isinstance(result, str):
                    text = result.strip()
                else:
                    text = str(result).strip()
            else:
                text = ""

            results[fname] = {"text": text, "time_s": elapsed}
            print(f"  [NeMo] {fname}: \"{text[:80]}...\" ({elapsed:.2f}s)")
        except Exception as e:
            print(f"  [NeMo] {fname}: ERROR - {e}")
            results[fname] = {"text": "", "time_s": 0, "error": str(e)}

    return results


def transcribe_onnx_full_pipeline(onnx_dir, audio_files, model_label="FP32"):
    """
    Full ONNX pipeline: preprocess audio → encoder → TDT greedy decode.
    Uses onnxruntime for inference. Handles combined decoder_joint model.
    """
    import onnxruntime as ort
    import librosa

    # Find ONNX files
    onnx_files = {}
    for f in sorted(glob.glob(os.path.join(onnx_dir, "*.onnx"))):
        name_lower = os.path.basename(f).lower()
        if "encoder" in name_lower:
            onnx_files["encoder"] = f
        elif "decoder_joint" in name_lower or "decoder-joint" in name_lower:
            onnx_files["decoder_joint"] = f
        elif "decoder" in name_lower:
            onnx_files["decoder"] = f
        elif "joint" in name_lower:
            onnx_files["joint"] = f

    if "encoder" not in onnx_files:
        print(f"  [WARN] No encoder ONNX found in {onnx_dir}")
        return {}

    has_combined = "decoder_joint" in onnx_files
    has_separate = "decoder" in onnx_files and "joint" in onnx_files
    if not has_combined and not has_separate:
        print(f"  [WARN] No decoder/joint ONNX found in {onnx_dir}")
        return {}

    # Load preprocessor config (check this dir, then parent)
    preproc_cfg = None
    for d in [onnx_dir, os.path.dirname(onnx_dir)]:
        p = os.path.join(d, "preprocessor_config.json")
        if os.path.exists(p):
            with open(p) as f:
                preproc_cfg = json.load(f)
            break
    if preproc_cfg is None:
        preproc_cfg = {
            "sample_rate": 16000, "n_fft": 512, "n_mels": 128,
            "hop_length": 160, "window_size_samples": 400,
        }

    # Load vocab
    vocab = {}
    for d in [onnx_dir, os.path.dirname(onnx_dir)]:
        p = os.path.join(d, "vocabulary.json")
        if os.path.exists(p):
            with open(p) as f:
                vocab = json.load(f)
            vocab = {int(k): v for k, v in vocab.items()}
            break

    # Load TDT config
    tdt_durations = [0, 1, 2, 3, 4]
    for d in [onnx_dir, os.path.dirname(onnx_dir)]:
        p = os.path.join(d, "tdt_config.json")
        if os.path.exists(p):
            with open(p) as f:
                tdt_cfg = json.load(f)
                tdt_durations = tdt_cfg.get("tdt_durations", tdt_durations)
            break

    # Create ORT sessions (CPU only — matches Quest 3 target and avoids
    # CUDA EP FP16 precision issues where native half-precision math
    # produces different results from CPU-emulated FP16)
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CPUExecutionProvider"]

    encoder_sess = ort.InferenceSession(onnx_files["encoder"], sess_opts, providers=providers)

    if has_combined:
        dec_joint_sess = ort.InferenceSession(onnx_files["decoder_joint"], sess_opts, providers=providers)
    else:
        decoder_sess = ort.InferenceSession(onnx_files["decoder"], sess_opts, providers=providers)
        joint_sess = ort.InferenceSession(onnx_files["joint"], sess_opts, providers=providers)

    sr = preproc_cfg.get("sample_rate", 16000)
    n_fft = preproc_cfg.get("n_fft", 512)
    n_mels = preproc_cfg.get("n_mels", 128)
    hop_length = preproc_cfg.get("hop_length", 160)
    win_length = preproc_cfg.get("window_size_samples", 400)
    dither = preproc_cfg.get("dither", 0.0)

    # Build input name/dtype maps for encoder
    enc_input_map = {inp.name: inp for inp in encoder_sess.get_inputs()}

    # Build input name/dtype maps for decoder_joint
    if has_combined:
        dj_input_map = {inp.name: inp for inp in dec_joint_sess.get_inputs()}

    results = {}
    for audio_path in audio_files:
        fname = os.path.basename(audio_path)
        try:
            start = time.perf_counter()

            # Load and preprocess audio
            audio, _ = librosa.load(audio_path, sr=sr, mono=True)

            # Add dither (matches NeMo preprocessor)
            if dither > 0:
                audio = audio + dither * np.random.randn(*audio.shape).astype(np.float32)

            # Compute mel spectrogram (matching NeMo's AudioToMelSpectrogramPreprocessor)
            mel = librosa.feature.melspectrogram(
                y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length,
                win_length=win_length, n_mels=n_mels, window="hann",
                power=2.0, norm=None, htk=False,
            )
            mel = np.log(mel + 1e-10)  # log mel

            # Normalize per feature (matches NeMo normalize="per_feature")
            mel_mean = mel.mean(axis=1, keepdims=True)
            mel_std = mel.std(axis=1, keepdims=True) + 1e-10
            mel = (mel - mel_mean) / mel_std

            # Prepare encoder input: (batch, features, time)
            mel_input = mel[np.newaxis, :, :].astype(np.float32)
            mel_length = np.array([mel.shape[1]], dtype=np.int64)

            # Run encoder
            enc_feed = {encoder_sess.get_inputs()[0].name: mel_input}
            if len(encoder_sess.get_inputs()) > 1:
                enc_feed[encoder_sess.get_inputs()[1].name] = mel_length
            enc_outputs = encoder_sess.run(None, enc_feed)
            enc_out = enc_outputs[0]  # (batch, D, T) — NeMo encoder output is (B, D, T)

            # TDT greedy decode
            if has_combined:
                text = tdt_greedy_decode_combined(
                    enc_out, dec_joint_sess, vocab, tdt_durations
                )
            else:
                text = f"[separate decoder/joint not implemented]"

            elapsed = time.perf_counter() - start
            results[fname] = {"text": text, "time_s": elapsed}
            print(f"  [{model_label}] {fname}: \"{text[:80]}\" ({elapsed:.2f}s)")

        except Exception as e:
            import traceback
            print(f"  [{model_label}] {fname}: ERROR - {e}")
            traceback.print_exc()
            results[fname] = {"text": "", "time_s": 0, "error": str(e)}

    return results


def tdt_greedy_decode_combined(enc_out, dec_joint_sess, vocab, tdt_durations):
    """
    TDT greedy decoding with combined decoder_joint ONNX model.

    The combined model takes:
      - encoder_outputs: (B, D, T_slice) — single encoder frame
      - targets: (B, U) int32 — last emitted token
      - target_length: (B,) int32 — always 1
      - input_states_1, input_states_2: (2, B, pred_hidden) — LSTM states

    And returns:
      - outputs: (B, 1, 1, vocab_size+num_durations) — joint logits
      - prednet_lengths: (B,)
      - output_states_1, output_states_2: updated LSTM states
    """
    inputs = dec_joint_sess.get_inputs()
    input_map = {inp.name: inp for inp in inputs}

    # Determine dimensions from model inputs
    # Find LSTM state shape: (2, B, pred_hidden)
    pred_hidden = 640  # default
    for inp in inputs:
        if "states" in inp.name:
            for dim in inp.shape:
                if isinstance(dim, int) and dim > 2 and dim < 2048:
                    pred_hidden = dim
                    break
            break

    # Determine dtype helper
    def dtype_for(inp):
        if "int32" in inp.type.lower():
            return np.int32
        elif "int64" in inp.type.lower():
            return np.int64
        return np.float32

    # enc_out shape: (B, D, T)
    T = enc_out.shape[2]
    num_durations = len(tdt_durations)

    # Determine vocab_size from the output shape
    out_info = dec_joint_sess.get_outputs()[0]
    out_last_dim = None
    for d in out_info.shape:
        if isinstance(d, int):
            out_last_dim = d
    # out_last_dim = vocab_size + num_durations (e.g., 1025 + 5 = 1030)
    if out_last_dim:
        vocab_size = out_last_dim - num_durations  # includes blank
    else:
        vocab_size = max(vocab.keys()) + 1 if vocab else 1025
    blank_idx = vocab_size - 1

    # Initialize LSTM states to zero
    states_1 = np.zeros((2, 1, pred_hidden), dtype=np.float32)
    states_2 = np.zeros((2, 1, pred_hidden), dtype=np.float32)

    # Initial target: blank (start-of-sequence)
    last_token = np.array([[blank_idx]], dtype=np.int32)
    target_length = np.array([1], dtype=np.int32)

    tokens = []
    t = 0
    max_steps = T * 10  # safety limit

    for step in range(max_steps):
        if t >= T:
            break

        # Slice single encoder frame: (B, D, 1)
        enc_frame = enc_out[:, :, t:t+1].astype(np.float32)

        # Build feed dict by matching input names
        feed = {}
        for inp in inputs:
            name = inp.name.lower()
            if "encoder" in name:
                feed[inp.name] = enc_frame
            elif "target_length" in name or "prednet_length" in name:
                feed[inp.name] = target_length.astype(dtype_for(inp))
            elif "target" in name:
                feed[inp.name] = last_token.astype(dtype_for(inp))
            elif "states_1" in name or (("state" in name or "hidden" in name) and "1" in inp.name):
                feed[inp.name] = states_1
            elif "states_2" in name or (("state" in name or "cell" in name) and "2" in inp.name):
                feed[inp.name] = states_2

        outputs = dec_joint_sess.run(None, feed)

        # Parse outputs: logits, prednet_lengths, new_states_1, new_states_2
        logits = outputs[0]  # (B, 1, 1, vocab_size+num_durations)
        states_1 = outputs[2] if len(outputs) > 2 else states_1
        states_2 = outputs[3] if len(outputs) > 3 else states_2

        logits_flat = logits.reshape(-1)
        token_logits = logits_flat[:vocab_size]
        dur_logits = logits_flat[vocab_size:vocab_size + num_durations]

        token_id = int(np.argmax(token_logits))
        dur_id = int(np.argmax(dur_logits))
        duration = tdt_durations[min(dur_id, len(tdt_durations) - 1)]

        if token_id == blank_idx:
            # Blank: advance time
            t += max(duration, 1)
        else:
            # Emit token
            tokens.append(token_id)
            last_token = np.array([[token_id]], dtype=np.int32)
            # Non-blank with TDT: advance by duration
            t += max(duration, 1)

    # Detokenize using SentencePiece convention
    text_pieces = []
    for tid in tokens:
        if tid in vocab:
            piece = vocab[tid]
            piece = piece.replace("\u2581", " ")  # ▁ → space
            text_pieces.append(piece)

    return "".join(text_pieces).strip()


def main():
    args = parse_args()

    print("=" * 80)
    print("Phase 4: Validate ONNX Export Against NeMo Model")
    print("=" * 80)

    # Find test audio
    audio_files = find_test_audio(args)
    if not audio_files:
        print("[ERROR] No test audio files found.")
        print("  Use --audio-dir DIR or --audio-file PATH to specify test audio.")
        print("  Or ensure manifest/val.json exists with audio_filepath entries.")
        sys.exit(1)

    print(f"Found {len(audio_files)} test audio files")
    print()

    # Step 1: NeMo transcription (ground truth)
    nemo_results = {}
    if not args.skip_nemo:
        print("-" * 60)
        print("NeMo Model (Ground Truth)")
        print("-" * 60)
        import nemo.collections.asr as nemo_asr
        import torch
        model = nemo_asr.models.ASRModel.restore_from(args.nemo_path)
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        nemo_results = transcribe_nemo(model, audio_files)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print()

    # Step 2: ONNX FP32 transcription
    onnx_fp32_results = {}
    fp32_has_files = os.path.exists(args.onnx_dir) and any(
        f.endswith(".onnx") for f in os.listdir(args.onnx_dir)
    )
    if fp32_has_files:
        print("-" * 60)
        print("ONNX FP32")
        print("-" * 60)
        onnx_fp32_results = transcribe_onnx_full_pipeline(args.onnx_dir, audio_files, "FP32")
        print()

    # Step 3: ONNX FP16
    fp16_dir = os.path.join(args.onnx_dir, "optimized", "fp16")
    onnx_fp16_results = {}
    if os.path.exists(fp16_dir) and any(f.endswith(".onnx") for f in os.listdir(fp16_dir)):
        print("-" * 60)
        print("ONNX FP16")
        print("-" * 60)
        onnx_fp16_results = transcribe_onnx_full_pipeline(fp16_dir, audio_files, "FP16")
        print()

    # Step 4: ONNX INT8
    int8_dir = os.path.join(args.onnx_dir, "optimized", "int8")
    onnx_int8_results = {}
    if os.path.exists(int8_dir) and any(f.endswith(".onnx") for f in os.listdir(int8_dir)):
        print("-" * 60)
        print("ONNX INT8")
        print("-" * 60)
        onnx_int8_results = transcribe_onnx_full_pipeline(int8_dir, audio_files, "INT8")
        print()

    # Compute WER
    print("=" * 80)
    print("WER COMPARISON")
    print("=" * 80)

    variants = [
        ("FP32", onnx_fp32_results),
        ("FP16", onnx_fp16_results),
        ("INT8", onnx_int8_results),
    ]

    for label, results in variants:
        if not results or not nemo_results:
            continue

        wers = []
        for fname in nemo_results:
            if fname in results:
                ref = nemo_results[fname]["text"]
                hyp = results[fname]["text"]
                if ref and not hyp.startswith("["):
                    wer = compute_wer(ref, hyp)
                    wers.append(wer)

        if wers:
            avg_wer = np.mean(wers) * 100
            print(f"  {label:6s} vs NeMo:  WER = {avg_wer:.2f}%  ({len(wers)} files)")
        else:
            print(f"  {label:6s} vs NeMo:  No comparable results")

    # Save all results
    all_results = {
        "nemo": nemo_results,
        "onnx_fp32": onnx_fp32_results,
        "onnx_fp16": onnx_fp16_results,
        "onnx_int8": onnx_int8_results,
    }
    results_path = os.path.join(args.onnx_dir, "validation_results.json")
    # Convert for JSON serialization
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to: {results_path}")

    print("\n" + "=" * 80)
    print("Validation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
