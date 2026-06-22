#!/usr/bin/env python3
"""
Phase 0: Benchmark ONNX model on CPU-only to estimate Quest 3 feasibility.

Handles NeMo's actual export format:
  - encoder-model.onnx (with external weight files in same directory)
  - decoder_joint-model.onnx (combined decoder+joint)

Usage:
    python benchmark_onnx.py [--onnx-dir DIR] [--audio-duration SECS] [--num-runs INT]
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

DEFAULT_ONNX_DIR = "/DATA2/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/onnx_export"


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark ONNX Parakeet model on CPU")
    parser.add_argument("--onnx-dir", default=DEFAULT_ONNX_DIR, help="Directory containing exported ONNX files")
    parser.add_argument("--audio-duration", type=float, default=5.0, help="Simulated audio duration in seconds")
    parser.add_argument("--num-runs", type=int, default=5, help="Number of benchmark runs (averaged)")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup runs before timing")
    return parser.parse_args()


def find_onnx_files(onnx_dir):
    """Find encoder and decoder_joint ONNX files (NeMo export naming)."""
    files = {}
    for f in sorted(glob.glob(os.path.join(onnx_dir, "*.onnx"))):
        name = os.path.basename(f).lower()
        if "encoder" in name:
            files["encoder"] = f
        elif "decoder_joint" in name or "decoder-joint" in name:
            files["decoder_joint"] = f
        elif "decoder" in name:
            files["decoder"] = f
        elif "joint" in name:
            files["joint"] = f
    return files


def get_dir_size_mb(onnx_dir):
    """Get total size of all model-related files in the directory."""
    total = 0
    for f in os.listdir(onnx_dir):
        fpath = os.path.join(onnx_dir, f)
        if os.path.isfile(fpath) and not f.endswith(".json"):
            total += os.path.getsize(fpath)
    return total / (1024 * 1024)


def benchmark_session(session, feed_dict, num_runs, warmup, label="Model"):
    """Run warmup + timed benchmark on an ONNX session."""
    for i in range(warmup):
        try:
            session.run(None, feed_dict)
        except Exception as e:
            print(f"  [ERROR] {label} warmup failed: {e}")
            return None, None

    latencies = []
    outputs = None
    for _ in range(num_runs):
        start = time.perf_counter()
        outputs = session.run(None, feed_dict)
        latencies.append(time.perf_counter() - start)

    avg = np.mean(latencies)
    output_shapes = [o.shape for o in outputs] if outputs else []
    return avg, output_shapes


def main():
    args = parse_args()
    import onnxruntime as ort

    print("=" * 80)
    print("Phase 0: ONNX Feasibility Benchmark (CPU-only, simulating Quest 3)")
    print("=" * 80)
    print(f"ONNX Dir:       {args.onnx_dir}")
    print(f"Audio Duration: {args.audio_duration}s")
    print(f"Num Runs:       {args.num_runs}")
    print(f"ORT Version:    {ort.__version__}")
    print()

    # Force CPU-only to simulate Quest 3 ARM conditions
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4  # Quest 3 has 4 performance cores
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CPUExecutionProvider"]

    onnx_files = find_onnx_files(args.onnx_dir)
    if not onnx_files:
        print(f"[ERROR] No ONNX files found in {args.onnx_dir}")
        sys.exit(1)

    print("Found ONNX files:")
    for name, path in sorted(onnx_files.items()):
        print(f"  {name:15s}: {os.path.basename(path)} ({os.path.getsize(path)/1024/1024:.1f} MB graph)")
    total_dir_size = get_dir_size_mb(args.onnx_dir)
    print(f"  Total dir size:  {total_dir_size:.1f} MB (including external weights)")
    print()

    results = {}
    time_steps = int(args.audio_duration / 0.01)  # 10ms stride

    # ── ENCODER ──
    if "encoder" in onnx_files:
        print("-" * 60)
        print("ENCODER BENCHMARK")
        print("-" * 60)
        sess = ort.InferenceSession(onnx_files["encoder"], sess_opts, providers=providers)

        for inp in sess.get_inputs():
            print(f"  input:  {inp.name} shape={inp.shape} dtype={inp.type}")
        for out in sess.get_outputs():
            print(f"  output: {out.name} shape={out.shape}")

        # Encoder input: (batch, 128_mel, time) — first dynamic dim is batch=1
        feed = {}
        for inp in sess.get_inputs():
            shape = []
            is_first_dynamic = True
            for dim in inp.shape:
                if isinstance(dim, int):
                    shape.append(dim)
                elif isinstance(dim, str):
                    if is_first_dynamic:
                        shape.append(1)  # first dynamic dim is always batch
                        is_first_dynamic = False
                    else:
                        shape.append(time_steps)  # subsequent dynamic dims are time
                else:
                    shape.append(1)
            if "int" in inp.type.lower():
                feed[inp.name] = np.ones(shape, dtype=np.int64) * time_steps
            else:
                feed[inp.name] = np.random.randn(*shape).astype(np.float32)

        print(f"  Feed: { {k: v.shape for k, v in feed.items()} }")
        enc_latency, enc_out_shapes = benchmark_session(sess, feed, args.num_runs, args.warmup, "Encoder")

        if enc_latency is not None:
            print(f"  Output shapes: {enc_out_shapes}")
            print(f"  Latency: {enc_latency*1000:.1f} ms")
            print(f"  RTF (encoder only): {enc_latency/args.audio_duration:.3f}x")
            results["encoder_latency_ms"] = enc_latency * 1000
        del sess
        print()

    # ── DECODER_JOINT (combined) ──
    if "decoder_joint" in onnx_files:
        print("-" * 60)
        print("DECODER_JOINT BENCHMARK (single decoding step)")
        print("-" * 60)
        sess = ort.InferenceSession(onnx_files["decoder_joint"], sess_opts, providers=providers)

        for inp in sess.get_inputs():
            print(f"  input:  {inp.name} shape={inp.shape} dtype={inp.type}")
        for out in sess.get_outputs():
            print(f"  output: {out.name} shape={out.shape}")

        feed = {}
        for inp in sess.get_inputs():
            shape = []
            for dim in inp.shape:
                if isinstance(dim, int):
                    shape.append(dim)
                else:
                    shape.append(1)
            # Match exact dtype expected by the model
            if "int32" in inp.type.lower():
                feed[inp.name] = np.zeros(shape, dtype=np.int32)
            elif "int64" in inp.type.lower() or "int" in inp.type.lower():
                feed[inp.name] = np.zeros(shape, dtype=np.int64)
            else:
                feed[inp.name] = np.random.randn(*shape).astype(np.float32)

        print(f"  Feed: { {k: v.shape for k, v in feed.items()} }")
        dec_latency, _ = benchmark_session(sess, feed, args.num_runs, args.warmup, "Decoder_Joint")

        if dec_latency is not None:
            print(f"  Single step latency: {dec_latency*1000:.2f} ms")
            results["decoder_joint_step_latency_ms"] = dec_latency * 1000
        del sess
        print()

    # ── SEPARATE DECODER + JOINT (if exported as 3 files) ──
    elif "decoder" in onnx_files and "joint" in onnx_files:
        for name in ["decoder", "joint"]:
            print("-" * 60)
            print(f"{name.upper()} BENCHMARK (single step)")
            print("-" * 60)
            sess = ort.InferenceSession(onnx_files[name], sess_opts, providers=providers)
            feed = {}
            for inp in sess.get_inputs():
                print(f"  input: {inp.name} shape={inp.shape} dtype={inp.type}")
                shape = [d if isinstance(d, int) else 1 for d in inp.shape]
                if "int" in inp.type.lower():
                    feed[inp.name] = np.zeros(shape, dtype=np.int64)
                else:
                    feed[inp.name] = np.random.randn(*shape).astype(np.float32)
            lat, _ = benchmark_session(sess, feed, args.num_runs, args.warmup, name)
            if lat is not None:
                results[f"{name}_step_latency_ms"] = lat * 1000
                print(f"  Single step latency: {lat*1000:.2f} ms")
            del sess
            print()

    # ── FULL PIPELINE ESTIMATE ──
    print("=" * 80)
    print("FULL PIPELINE ESTIMATE")
    print("=" * 80)

    enc_ms = results.get("encoder_latency_ms")

    if "decoder_joint_step_latency_ms" in results:
        step_ms = results["decoder_joint_step_latency_ms"]
        step_label = "decoder_joint"
    elif "decoder_step_latency_ms" in results and "joint_step_latency_ms" in results:
        step_ms = results["decoder_step_latency_ms"] + results["joint_step_latency_ms"]
        step_label = "decoder+joint"
    else:
        step_ms = None
        step_label = "N/A"

    if enc_ms is not None and step_ms is not None:
        tokens_per_sec = 10  # ~10 tokens per second of speech (conservative)
        total_tokens = int(args.audio_duration * tokens_per_sec)
        decoder_total_ms = total_tokens * step_ms
        total_ms = enc_ms + decoder_total_ms
        rtf = total_ms / (args.audio_duration * 1000)

        print(f"  Encoder:          {enc_ms:>10.1f} ms (1 call)")
        print(f"  {step_label:16s}: {decoder_total_ms:>10.1f} ms ({total_tokens} steps x {step_ms:.2f} ms)")
        print(f"  Total pipeline:   {total_ms:>10.1f} ms")
        print(f"  Audio duration:   {args.audio_duration*1000:>10.0f} ms")
        print(f"  Real-Time Factor: {rtf:>10.3f}x")
        print()

        results["total_pipeline_ms"] = total_ms
        results["rtf"] = rtf
        results["audio_duration_s"] = args.audio_duration

        # x86 CPU -> Quest 3 estimates
        # ARM CPU is ~3-5x slower, but Adreno 740 GPU (Sentis GPUCompute) can compensate
        quest3_pessimistic = rtf * 4
        quest3_optimistic = rtf * 1.5

        print(f"  Quest 3 estimate (pessimistic, ARM CPU only): {quest3_pessimistic:.2f}x RTF")
        print(f"  Quest 3 estimate (optimistic, Adreno 740 GPU): {quest3_optimistic:.2f}x RTF")
        print()

        if rtf < 0.3:
            print("  RESULT: EXCELLENT — should run real-time on Quest 3 even with ARM overhead.")
        elif rtf < 1.0:
            print("  RESULT: GOOD — faster than real-time on x86 CPU.")
            print("    Quest 3 with Sentis GPUCompute should be feasible. INT8 recommended.")
        elif rtf < 3.0:
            print("  RESULT: MARGINAL — 1-3x slower than real-time on x86.")
            print("    INT8 quantization + Sentis GPUCompute may work. Must test on device.")
        elif rtf < 10.0:
            print("  RESULT: SLOW — 3-10x slower than real-time.")
            print("    Likely too slow for Quest 3. Consider smaller model or distillation.")
        else:
            print("  RESULT: NOT FEASIBLE — >10x slower than real-time.")
            print("    Options: distill to ~30-50M model, or use server-side inference.")
    else:
        print("  [WARN] Could not compute full pipeline (some benchmarks failed)")

    # ── MEMORY ──
    print()
    print("-" * 60)
    print("MEMORY ESTIMATE")
    print("-" * 60)
    print(f"  Total model (FP32):       {total_dir_size:>8.1f} MB")
    print(f"  Estimated FP16:           {total_dir_size/2:>8.1f} MB")
    print(f"  Estimated INT8 (encoder): {total_dir_size/3:>8.1f} MB")
    print(f"  Quest 3 available RAM:    ~4000-5000 MB")
    results["total_model_size_fp32_mb"] = total_dir_size

    results_path = os.path.join(args.onnx_dir, "benchmark_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {results_path}")
    print("\n" + "=" * 80)
    print("Benchmark complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
