#!/usr/bin/env python3
"""
NVIDIA Parakeet-TDT-0.6B-v2 Model Evaluation Script
Evaluates Parakeet model on the DRDO military audio dataset
Calculates WER, CER, MER, WIL, and WIP metrics
"""

import os
import json
import time
import torch
import nemo.collections.asr as nemo_asr
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import pandas as pd
from jiwer import wer, cer, mer, wil, wip
import tempfile
import re
import string

# Configuration
DATASET_BASE = "/home/himanshu/DRDO/Speech2Text/Dataset"
ANNOTATIONS_FILE = os.path.join(DATASET_BASE, "annotations_filtered.json")
AUDIO_DIR = os.path.join(DATASET_BASE, "audio_Dataset")
OUTPUT_DIR = "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/evaluation"

# Model Configuration
# For pretrained model:
# MODEL_NAME = "nvidia/parakeet-tdt-0.6b-v2"
# For fine-tuned model:
MODEL_PATH = "/home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/nemo_experiments/Speech_To_Text_Finetuning_parakeetv2/2025-12-22_17-32-22/checkpoints/Speech_To_Text_Finetuning_parakeetv2.nemo"
MODEL_NAME = "parakeet-finetuned"  # Display name for reports
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_annotations(annotations_file):
    """Load annotations from JSON file"""
    with open(annotations_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def convert_to_mono(audio_path, target_sr=16000):
    """
    Convert audio to mono and resample to target sample rate
    NeMo models require mono audio at 16kHz
    
    Args:
        audio_path: Path to audio file
        target_sr: Target sample rate (default 16kHz)
    
    Returns:
        temp_path: Path to temporary mono audio file
    """
    try:
        # Load audio with librosa (handles stereo->mono and resampling)
        audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        
        # Create temporary file
        temp_fd, temp_path = tempfile.mkstemp(suffix='.wav')
        os.close(temp_fd)
        
        # Save as mono WAV file
        sf.write(temp_path, audio, target_sr)
        
        return temp_path
    except Exception as e:
        print(f"Error converting audio {audio_path}: {e}")
        return None

def transcribe_audio(model, audio_path):
    """
    Transcribe audio using NVIDIA Parakeet model
    
    Args:
        model: Loaded NeMo ASR model
        audio_path: Path to audio file (must be mono 16kHz)
    
    Returns:
        transcription: Transcribed text
    """
    try:
        # Transcribe with Parakeet
        transcriptions = model.transcribe([audio_path])
        
        if transcriptions and len(transcriptions) > 0:
            # Handle Hypothesis object - get text attribute
            result = transcriptions[0]
            if hasattr(result, 'text'):
                return result.text.strip()
            elif isinstance(result, str):
                return result.strip()
            else:
                return str(result).strip()
        else:
            return ""
    
    except Exception as e:
        print(f"Error during transcription: {e}")
        return ""

def normalize_text(text):
    """
    Normalize text for fair ASR evaluation
    Removes punctuation, converts to lowercase, normalizes whitespace
    This ensures metrics measure actual transcription accuracy, not formatting
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Normalize common contractions and possessives
    text = re.sub(r"we ve", "we have", text)
    text = re.sub(r"can t", "cannot", text)
    text = re.sub(r"won t", "will not", text)
    text = re.sub(r"don t", "do not", text)
    text = re.sub(r"didn t", "did not", text)
    text = re.sub(r"shouldn t", "should not", text)
    text = re.sub(r"wouldn t", "would not", text)
    text = re.sub(r"couldn t", "could not", text)
    text = re.sub(r"hasn t", "has not", text)
    text = re.sub(r"haven t", "have not", text)
    text = re.sub(r"isn t", "is not", text)
    text = re.sub(r"aren t", "are not", text)
    text = re.sub(r"wasn t", "was not", text)
    text = re.sub(r"weren t", "were not", text)
    text = re.sub(r"ll ", " will ", text)
    text = re.sub(r"re ", " are ", text)
    text = re.sub(r"s ", " ", text)  # Remove possessive 's
    
    # Normalize numbers and digits (keep them as-is for military context)
    # Example: "two seven one" stays as is, not converted to digits
    
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text

def calculate_metrics(reference, hypothesis):
    """Calculate WER, CER, MER, WIL, WIP metrics"""
    # Normalize texts
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    
    # Calculate metrics
    try:
        wer_score = wer(ref_norm, hyp_norm) * 100
        cer_score = cer(ref_norm, hyp_norm) * 100
        mer_score = mer(ref_norm, hyp_norm) * 100
        wil_score = wil(ref_norm, hyp_norm) * 100
        wip_score = wip(ref_norm, hyp_norm) * 100
    except Exception as e:
        print(f"Error calculating metrics: {e}")
        wer_score = cer_score = mer_score = wil_score = wip_score = 0.0
    
    return {
        'wer': wer_score,
        'cer': cer_score,
        'mer': mer_score,
        'wil': wil_score,
        'wip': wip_score,
        'ref_normalized': ref_norm,
        'hyp_normalized': hyp_norm
    }

def evaluate_model():
    """Main evaluation function"""
    
    print("="*80)
    print(f"NVIDIA Parakeet-TDT-0.6B-v2 Model Evaluation")
    print("="*80)
    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_NAME}")
    print(f"Dataset: {ANNOTATIONS_FILE}")
    print(f"Audio Directory: {AUDIO_DIR}")
    print("="*80)
    
    # Load annotations
    print("\nLoading annotations...")
    annotations = load_annotations(ANNOTATIONS_FILE)
    total_samples = len(annotations)
    print(f"Total samples: {total_samples}")
    
    # Load NVIDIA Parakeet model
    print(f"\nLoading fine-tuned Parakeet model from: {MODEL_PATH}...")
    start_time = time.time()
    model = nemo_asr.models.ASRModel.restore_from(MODEL_PATH)
    model.eval()
    if DEVICE == "cuda":
        model = model.to(DEVICE)
    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f} seconds")
    
    # Evaluation loop
    results = []
    total_wer = 0
    total_cer = 0
    total_mer = 0
    total_wil = 0
    total_wip = 0
    successful_transcriptions = 0
    failed_transcriptions = 0
    temp_files = []
    
    print("\nStarting evaluation...\n")
    
    for idx, item in enumerate(tqdm(annotations, desc="Processing")):
        audio_file = item['file']
        reference_text = item['text']
        
        audio_path = os.path.join(AUDIO_DIR, audio_file)
        
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found: {audio_path}")
            failed_transcriptions += 1
            continue
        
        # Convert to mono (required for NeMo models)
        mono_audio_path = convert_to_mono(audio_path)
        
        if mono_audio_path is None:
            failed_transcriptions += 1
            continue
        
        temp_files.append(mono_audio_path)
        
        # Calculate audio duration for timing analysis
        try:
            audio_info = sf.info(mono_audio_path)
            audio_duration = audio_info.duration
        except:
            audio_duration = 0
        
        # Transcribe
        transcription_start = time.time()
        hypothesis_text = transcribe_audio(model, mono_audio_path)
        transcription_time = time.time() - transcription_start
        
        if not hypothesis_text:
            print(f"Warning: Empty transcription for {audio_file}")
            hypothesis_text = ""
        
        # Calculate metrics
        metrics = calculate_metrics(reference_text, hypothesis_text)
        
        # Store results
        result = {
            'file': audio_file,
            'reference': reference_text,
            'hypothesis': hypothesis_text,
            'reference_normalized': metrics['ref_normalized'],
            'hypothesis_normalized': metrics['hyp_normalized'],
            'wer': metrics['wer'],
            'cer': metrics['cer'],
            'mer': metrics['mer'],
            'wil': metrics['wil'],
            'wip': metrics['wip'],
            'transcription_time': transcription_time,
            'audio_duration': audio_duration
        }
        results.append(result)
        
        # Update totals
        total_wer += metrics['wer']
        total_cer += metrics['cer']
        total_mer += metrics['mer']
        total_wil += metrics['wil']
        total_wip += metrics['wip']
        successful_transcriptions += 1
        
        # Print sample results
        if (idx + 1) % 20 == 0:
            print(f"\nSample {idx + 1}/{total_samples}")
            print(f"  File: {audio_file}")
            print(f"  WER: {metrics['wer']:.2f}% | CER: {metrics['cer']:.2f}%")
            print(f"  Reference: {reference_text[:80]}...")
            print(f"  Hypothesis: {hypothesis_text[:80]}...")
    
    # Clean up temporary files
    print("\nCleaning up temporary files...")
    for temp_file in temp_files:
        try:
            os.remove(temp_file)
        except:
            pass
    
    # Calculate average metrics
    if successful_transcriptions > 0:
        avg_wer = total_wer / successful_transcriptions
        avg_cer = total_cer / successful_transcriptions
        avg_mer = total_mer / successful_transcriptions
        avg_wil = total_wil / successful_transcriptions
        avg_wip = total_wip / successful_transcriptions
    else:
        avg_wer = avg_cer = avg_mer = avg_wil = avg_wip = 0.0
    
    # Create timestamp for file naming
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save detailed results to CSV
    csv_path = os.path.join(OUTPUT_DIR, f"detailed_results_parakeet_{timestamp}.csv")
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Detailed results saved to: {csv_path}")
    
    # Calculate summary statistics
    total_audio_duration = df['audio_duration'].sum()
    total_transcription_time = df['transcription_time'].sum()
    rtf = total_transcription_time / total_audio_duration if total_audio_duration > 0 else 0
    
    summary = {
        'model': 'NVIDIA Parakeet-TDT-0.6B-v2 (Fine-tuned)',
        'model_name': MODEL_NAME,
        'model_path': MODEL_PATH,
        'device': DEVICE,
        'timestamp': timestamp,
        'total_samples': total_samples,
        'successful_transcriptions': successful_transcriptions,
        'failed_transcriptions': failed_transcriptions,
        'metrics': {
            'wer': round(avg_wer, 2),
            'cer': round(avg_cer, 2),
            'mer': round(avg_mer, 2),
            'wil': round(avg_wil, 2),
            'wip': round(avg_wip, 2)
        },
        'performance': {
            'model_load_time_seconds': round(load_time, 2),
            'total_audio_duration_seconds': round(total_audio_duration, 2),
            'total_transcription_time_seconds': round(total_transcription_time, 2),
            'real_time_factor': round(rtf, 4),
            'avg_transcription_time_per_file': round(df['transcription_time'].mean(), 3)
        }
    }
    
    # Save summary to JSON
    json_path = os.path.join(OUTPUT_DIR, f"aggregate_metrics_parakeet_{timestamp}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Aggregate metrics saved to: {json_path}")
    
    # Generate markdown report
    report_path = os.path.join(OUTPUT_DIR, f"evaluation_report_parakeet_{timestamp}.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# NVIDIA Parakeet-TDT-0.6B-v2 Fine-tuned Model Evaluation Report\n\n")
        f.write(f"**Model:** {MODEL_NAME}\n")
        f.write(f"**Checkpoint:** {MODEL_PATH}\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Device:** {DEVICE}\n\n")
        
        f.write(f"## Dataset Information\n\n")
        f.write(f"- Total Samples: {total_samples}\n")
        f.write(f"- Successful Transcriptions: {successful_transcriptions}\n")
        f.write(f"- Failed Transcriptions: {failed_transcriptions}\n\n")
        
        f.write(f"## Performance Metrics\n\n")
        f.write(f"| Metric | Score |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| WER (Word Error Rate) | {avg_wer:.2f}% |\n")
        f.write(f"| CER (Character Error Rate) | {avg_cer:.2f}% |\n")
        f.write(f"| MER (Match Error Rate) | {avg_mer:.2f}% |\n")
        f.write(f"| WIL (Word Information Lost) | {avg_wil:.2f}% |\n")
        f.write(f"| WIP (Word Information Preserved) | {avg_wip:.2f}% |\n\n")
        
        f.write(f"## Timing Statistics\n\n")
        f.write(f"- Model Load Time: {load_time:.2f} seconds\n")
        f.write(f"- Total Audio Duration: {total_audio_duration:.2f} seconds ({total_audio_duration/60:.2f} minutes)\n")
        f.write(f"- Total Transcription Time: {total_transcription_time:.2f} seconds ({total_transcription_time/60:.2f} minutes)\n")
        f.write(f"- Real-Time Factor (RTF): {rtf:.4f}\n")
        f.write(f"- Average Time per File: {df['transcription_time'].mean():.3f} seconds\n\n")
        
        f.write(f"## Top 5 Best Results (Lowest WER)\n\n")
        top_5_best = df.nsmallest(5, 'wer')[['file', 'wer', 'cer', 'reference', 'hypothesis']]
        for idx, row in top_5_best.iterrows():
            f.write(f"### {row['file']}\n")
            f.write(f"- **WER:** {row['wer']:.2f}% | **CER:** {row['cer']:.2f}%\n")
            f.write(f"- **Reference:** {row['reference']}\n")
            f.write(f"- **Hypothesis:** {row['hypothesis']}\n\n")
        
        f.write(f"## Top 5 Worst Results (Highest WER)\n\n")
        top_5_worst = df.nlargest(5, 'wer')[['file', 'wer', 'cer', 'reference', 'hypothesis']]
        for idx, row in top_5_worst.iterrows():
            f.write(f"### {row['file']}\n")
            f.write(f"- **WER:** {row['wer']:.2f}% | **CER:** {row['cer']:.2f}%\n")
            f.write(f"- **Reference:** {row['reference']}\n")
            f.write(f"- **Hypothesis:** {row['hypothesis']}\n\n")
        
        # Add section for all predictions with WER > 20%
        high_wer_samples = df[df['wer'] > 20.0].sort_values('wer', ascending=False)
        f.write(f"## All Predictions with WER > 20%\n\n")
        f.write(f"Total samples with WER > 20%: {len(high_wer_samples)}\n\n")
        
        for idx, row in high_wer_samples.iterrows():
            f.write(f"### {row['file']}\n")
            f.write(f"- **WER:** {row['wer']:.2f}% | **CER:** {row['cer']:.2f}%\n")
            f.write(f"- **Reference:** {row['reference']}\n")
            f.write(f"- **Hypothesis:** {row['hypothesis']}\n")
            f.write(f"- **Reference (normalized):** {row['reference_normalized']}\n")
            f.write(f"- **Hypothesis (normalized):** {row['hypothesis_normalized']}\n\n")
    
    print(f"✓ Evaluation report saved to: {report_path}")
    
    # Save high WER samples to separate CSV for detailed analysis
    high_wer_csv_path = os.path.join(OUTPUT_DIR, f"high_wer_samples_parakeet_{timestamp}.csv")
    high_wer_samples = df[df['wer'] > 20.0].sort_values('wer', ascending=False)
    high_wer_samples.to_csv(high_wer_csv_path, index=False)
    print(f"✓ High WER samples (>20%) saved to: {high_wer_csv_path}")
    
    # Print final summary
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"Model: NVIDIA Parakeet-TDT-0.6B-v2 (Fine-tuned)")
    print(f"Checkpoint: {MODEL_PATH}")
    print(f"Samples Processed: {successful_transcriptions}/{total_samples}")
    print(f"\nAverage Metrics:")
    print(f"  WER: {avg_wer:.2f}%")
    print(f"  CER: {avg_cer:.2f}%")
    print(f"  MER: {avg_mer:.2f}%")
    print(f"  WIL: {avg_wil:.2f}%")
    print(f"  WIP: {avg_wip:.2f}%")
    print(f"\nPerformance:")
    print(f"  Real-Time Factor: {rtf:.4f}")
    print(f"  Total Time: {total_transcription_time/60:.2f} minutes")
    print(f"  Avg per file: {df['transcription_time'].mean():.3f} seconds")
    print("="*80)
    
    # Print high WER samples summary
    high_wer_count = len(df[df['wer'] > 20.0])
    print(f"\n⚠ Samples with WER > 20%: {high_wer_count} ({high_wer_count/successful_transcriptions*100:.1f}%)")
    if high_wer_count > 0:
        print(f"  Check detailed report and high_wer_samples CSV for analysis")
    
    return summary

if __name__ == "__main__":
    print("\nNVIDIA Parakeet-TDT-0.6B-v2 Evaluation Script")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}\n")
    
    try:
        summary = evaluate_model()
        print("\n✓ Evaluation completed successfully!")
    except Exception as e:
        print(f"\n✗ Evaluation failed with error: {e}")
        import traceback
        traceback.print_exc()
