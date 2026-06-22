#!/usr/bin/env python3
"""
Phase 2: Quantize and optimize ONNX models for Quest 3 deployment.

Performs:
  1. ONNX simplification (onnxsim) — fold constants, remove dead ops
  2. FP16 conversion — baseline size reduction
  3. INT8 static quantization — encoder only (biggest win for on-device)

Usage:
    python quantize_onnx.py [--onnx-dir DIR] [--output-dir DIR] [--calibration-data DIR]
"""

import argparse
import glob
import os
import sys
import shutil

import numpy as np
import onnx

DEFAULT_ONNX_DIR = "/DATA2/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/onnx_export"


def parse_args():
    parser = argparse.ArgumentParser(description="Quantize ONNX Parakeet models for Quest 3")
    parser.add_argument("--onnx-dir", default=DEFAULT_ONNX_DIR, help="Directory with exported ONNX files")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: onnx_dir/optimized)")
    parser.add_argument("--skip-simplify", action="store_true", help="Skip onnxsim simplification")
    parser.add_argument("--skip-fp16", action="store_true", help="Skip FP16 conversion")
    parser.add_argument("--skip-int8", action="store_true", help="Skip INT8 quantization")
    parser.add_argument("--calibration-data", default=None,
                        help="Directory with .npy calibration tensors for INT8 static quantization")
    parser.add_argument("--num-calibration", type=int, default=20,
                        help="Number of random calibration samples if no real data provided")
    return parser.parse_args()


def find_onnx_files(onnx_dir):
    """Find encoder, decoder_joint (or separate decoder/joint) ONNX files."""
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


def get_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


def has_external_data(onnx_path):
    """Check if an ONNX model uses external data files."""
    model = onnx.load(onnx_path, load_external_data=False)
    for tensor in model.graph.initializer:
        for entry in tensor.external_data:
            if entry.key == "location":
                return True
    return False


def load_model_with_external_data(onnx_path):
    """Load ONNX model, handling external data by resolving from the model's directory."""
    base_dir = os.path.dirname(onnx_path)
    model = onnx.load(onnx_path, load_external_data=False)
    onnx.load_external_data_for_model(model, base_dir)
    return model


def get_total_model_size(onnx_path):
    """Get total size including external data files."""
    if not has_external_data(onnx_path):
        return get_size_mb(onnx_path)
    base_dir = os.path.dirname(onnx_path)
    model = onnx.load(onnx_path, load_external_data=False)
    total = os.path.getsize(onnx_path)
    seen = set()
    for tensor in model.graph.initializer:
        for entry in tensor.external_data:
            if entry.key == "location" and entry.value not in seen:
                seen.add(entry.value)
                ext_path = os.path.join(base_dir, entry.value)
                if os.path.exists(ext_path):
                    total += os.path.getsize(ext_path)
    return total / (1024 * 1024)


def simplify_model(input_path, output_path):
    """Run onnxsim to simplify the model."""
    import onnxsim

    print(f"  Simplifying {os.path.basename(input_path)}...")
    try:
        if has_external_data(input_path):
            print(f"  Loading model with external data...")
            model = load_model_with_external_data(input_path)
        else:
            model = onnx.load(input_path)

        model_sim, check = onnxsim.simplify(model)
        if check:
            onnx.save(model_sim, output_path)
            new_size = get_size_mb(output_path)
            print(f"  [OK] Simplified → {new_size:.1f} MB")
            return True
        else:
            print(f"  [WARN] Simplification check failed, skipping")
            return False
    except Exception as e:
        print(f"  [WARN] Simplification failed: {e}")
        return False


def convert_to_fp16(input_path, output_path):
    """Convert ONNX model from FP32 to FP16. Handles external data (>2GB) models."""
    print(f"  Converting {os.path.basename(input_path)} to FP16...")
    try:
        orig_size = get_total_model_size(input_path)
        ext_data = has_external_data(input_path)

        if ext_data:
            # For models with external data (>2GB), use ORT's converter which
            # supports infer_shapes_path (avoids protobuf 2GB serialization limit).
            # First, consolidate all external data into one file in a temp dir.
            import tempfile
            from onnxruntime.transformers import float16 as ort_float16

            tmp_dir = os.path.join(os.path.dirname(output_path), "_fp16_tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            consolidated_path = os.path.join(tmp_dir, os.path.basename(input_path))

            print(f"  Consolidating external data to single file...")
            model = load_model_with_external_data(input_path)
            onnx.save(
                model,
                consolidated_path,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=os.path.basename(consolidated_path) + ".data",
                size_threshold=0,
            )
            del model  # Free ~2.4GB

            print(f"  Running ORT float16 converter (path-based, shape-inference safe)...")
            model_fp16 = ort_float16.convert_float_to_float16(
                consolidated_path,  # Pass PATH, not model — triggers infer_shapes_path
                keep_io_types=True,
                force_fp16_initializers=True,
            )

            # Clean up temp consolidated files
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            from onnxconverter_common import float16
            model = onnx.load(input_path)
            model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)

        # Save FP16 model with external data in a single file
        ext_data_name = os.path.basename(output_path).replace(".onnx", ".data")
        ext_data_path = os.path.join(os.path.dirname(output_path), ext_data_name)
        print(f"  Saving with external data to single file: {ext_data_name}")
        onnx.save(
            model_fp16,
            output_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=ext_data_name,
            size_threshold=0,
        )
        onnx_size = os.path.getsize(output_path) / (1024 * 1024)
        data_size = os.path.getsize(ext_data_path) / (1024 * 1024) if os.path.exists(ext_data_path) else 0
        new_size = onnx_size + data_size
        print(f"  [OK] {orig_size:.1f} MB → {new_size:.1f} MB (FP16: {onnx_size:.1f} MB graph + {data_size:.1f} MB data)")
        return True
    except Exception as e:
        print(f"  [WARN] FP16 conversion failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def quantize_int8_dynamic(input_path, output_path):
    """INT8 dynamic quantization (no calibration data needed)."""
    from onnxruntime.quantization import quantize_dynamic, QuantType

    print(f"  Quantizing {os.path.basename(input_path)} to INT8 (dynamic)...")
    try:
        quantize_dynamic(
            input_path,
            output_path,
            weight_type=QuantType.QInt8,
        )
        orig_size = get_size_mb(input_path)
        new_size = get_size_mb(output_path)
        print(f"  [OK] {orig_size:.1f} MB → {new_size:.1f} MB (INT8 dynamic)")
        return True
    except Exception as e:
        print(f"  [ERROR] INT8 dynamic quantization failed: {e}")
        return False


def quantize_int8_static(input_path, output_path, calibration_data_reader):
    """INT8 static quantization with calibration data."""
    from onnxruntime.quantization import quantize_static, QuantType, CalibrationMethod

    print(f"  Quantizing {os.path.basename(input_path)} to INT8 (static)...")
    try:
        quantize_static(
            input_path,
            output_path,
            calibration_data_reader,
            quant_format=onnxruntime.quantization.QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            calibrate_method=CalibrationMethod.MinMax,
        )
        orig_size = get_size_mb(input_path)
        new_size = get_size_mb(output_path)
        print(f"  [OK] {orig_size:.1f} MB → {new_size:.1f} MB (INT8 static)")
        return True
    except Exception as e:
        print(f"  [ERROR] INT8 static quantization failed: {e}")
        print(f"         Falling back to dynamic quantization...")
        return quantize_int8_dynamic(input_path, output_path)


class RandomCalibrationDataReader:
    """Generate random calibration data for INT8 quantization when no real data available."""

    def __init__(self, onnx_path, num_samples=20):
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.inputs = sess.get_inputs()
        self.num_samples = num_samples
        self.current = 0
        del sess

    def get_next(self):
        if self.current >= self.num_samples:
            return None
        self.current += 1

        feed = {}
        for inp in self.inputs:
            shape = []
            for dim in inp.shape:
                if isinstance(dim, int):
                    shape.append(dim)
                elif isinstance(dim, str):
                    if "batch" in dim.lower():
                        shape.append(1)
                    elif "time" in dim.lower() or "length" in dim.lower() or "seq" in dim.lower():
                        # Random audio length: 1-10 seconds at 10ms stride
                        shape.append(np.random.randint(100, 1000))
                    else:
                        shape.append(128)
                else:
                    shape.append(1)

            if "int" in inp.type.lower():
                feed[inp.name] = np.zeros(shape, dtype=np.int64)
            else:
                feed[inp.name] = np.random.randn(*shape).astype(np.float32)

        return feed

    def rewind(self):
        self.current = 0


def main():
    args = parse_args()

    output_dir = args.output_dir or os.path.join(args.onnx_dir, "optimized")
    fp16_dir = os.path.join(output_dir, "fp16")
    int8_dir = os.path.join(output_dir, "int8")
    os.makedirs(fp16_dir, exist_ok=True)
    os.makedirs(int8_dir, exist_ok=True)

    print("=" * 80)
    print("Phase 2: Quantize & Optimize ONNX Models for Quest 3")
    print("=" * 80)
    print(f"Source:  {args.onnx_dir}")
    print(f"Output:  {output_dir}")
    print()

    onnx_files = find_onnx_files(args.onnx_dir)
    if not onnx_files:
        print("[ERROR] No ONNX files found. Run export_onnx.py first.")
        sys.exit(1)

    print("Source ONNX files:")
    for name, path in sorted(onnx_files.items()):
        print(f"  {name:15s}: {get_size_mb(path):.1f} MB")
    print()

    # Copy config/vocab files only (NOT external weight files)
    config_extensions = {".json", ".txt", ".csv", ".yaml", ".yml", ".model", ".vocab"}
    for f in os.listdir(args.onnx_dir):
        src = os.path.join(args.onnx_dir, f)
        if os.path.isfile(src):
            ext = os.path.splitext(f)[1].lower()
            if ext in config_extensions:
                for dest_dir in [fp16_dir, int8_dir]:
                    shutil.copy2(src, os.path.join(dest_dir, f))
        elif os.path.isdir(src) and f == "tokenizer":
            for dest_dir in [fp16_dir, int8_dir]:
                dest = os.path.join(dest_dir, f)
                if not os.path.exists(dest):
                    shutil.copytree(src, dest)

    # Step 1: Simplify (optional, skip for models with external data as it's unreliable)
    simplified_files = {}
    if not args.skip_simplify:
        print("-" * 60)
        print("Step 1: ONNX Simplification")
        print("-" * 60)
        sim_dir = os.path.join(output_dir, "_simplified_tmp")
        os.makedirs(sim_dir, exist_ok=True)
        for name, path in onnx_files.items():
            out_path = os.path.join(sim_dir, os.path.basename(path))
            if simplify_model(path, out_path):
                simplified_files[name] = out_path
            else:
                # Fall back to original path (load from source dir where external data exists)
                simplified_files[name] = path
        print()
    else:
        simplified_files = onnx_files

    # Step 2: FP16 — always load from the correct path (original dir for external data)
    if not args.skip_fp16:
        print("-" * 60)
        print("Step 2: FP16 Conversion")
        print("-" * 60)
        for name, path in simplified_files.items():
            out_path = os.path.join(fp16_dir, os.path.basename(onnx_files[name]).replace(".onnx", "_fp16.onnx"))
            convert_to_fp16(path, out_path)
        print()

    # Step 3: INT8 (encoder only — biggest win; decoder/joint stay FP16)
    if not args.skip_int8:
        print("-" * 60)
        print("Step 3: INT8 Quantization")
        print("-" * 60)

        for name, path in simplified_files.items():
            if name == "encoder":
                out_path = os.path.join(int8_dir, os.path.basename(path).replace(".onnx", "_int8.onnx"))
                reader = RandomCalibrationDataReader(path, args.num_calibration)
                # Try static first, fall back to dynamic
                try:
                    import onnxruntime.quantization
                    quantize_int8_static(path, out_path, reader)
                except Exception:
                    quantize_int8_dynamic(path, out_path)
            else:
                # Decoder and joint: use FP16 (too small to benefit from INT8, LSTM can be sensitive)
                out_path = os.path.join(int8_dir, os.path.basename(path).replace(".onnx", "_fp16.onnx"))
                convert_to_fp16(path, out_path)
        print()

    # Clean up temp simplified dir
    sim_dir = os.path.join(output_dir, "_simplified_tmp")
    if os.path.exists(sim_dir):
        shutil.rmtree(sim_dir)

    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for label, dir_path in [("FP16", fp16_dir), ("INT8 (encoder) + FP16 (decoder/joint)", int8_dir)]:
        total = 0
        print(f"\n  {label}:")
        for f in sorted(os.listdir(dir_path)):
            fpath = os.path.join(dir_path, f)
            if os.path.isfile(fpath) and (f.endswith(".onnx") or f.endswith(".data")):
                size = get_size_mb(fpath)
                total += size
                print(f"    {f:50s} {size:>8.1f} MB")
        print(f"    {'TOTAL':50s} {total:>8.1f} MB")

    print(f"\n  Original FP32 total: {sum(get_total_model_size(p) for p in onnx_files.values()):.1f} MB")

    print("\n" + "=" * 80)
    print("Quantization complete! Next steps:")
    print("  1. Run benchmark_onnx.py --onnx-dir optimized/int8/ to measure INT8 speed")
    print("  2. Run validate_onnx.py to compare WER")
    print("  3. Copy the int8/ folder contents to Unity Assets/StreamingAssets/")
    print("=" * 80)


if __name__ == "__main__":
    main()
