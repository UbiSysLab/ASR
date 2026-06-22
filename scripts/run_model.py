#!/usr/bin/env python3
"""
Gradio Interface for NVIDIA Parakeet-TDT-0.6B-v2 ASR Model
Upload audio files or record from microphone for transcription
"""
import os
import ssl
import certifi

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))

# Force Python to use certifi for default TLS validation on Windows.
# This avoids the broken Windows cert store path that triggers ASN1 errors.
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

import tempfile
import gradio as gr
import nemo.collections.asr as nemo_asr
import librosa
import soundfile as sf
import torch
import time
import subprocess

# Set Gradio temp directory
os.environ['GRADIO_TEMP_DIR'] = os.path.expanduser('~/tmp/gradio')
os.makedirs(os.path.expanduser('~/tmp/gradio'), exist_ok=True)

class ParakeetTranscriber:
    def __init__(self, model_path=None, model_name="parakeet-finetuned"):
        """Initialize NVIDIA Parakeet transcriber"""
        # Use fine-tuned model by default
        if model_path is None:
            model_path = os.path.join(
                REPO_ROOT,
                "nemo_experiments",
                "Speech_To_Text_Finetuning_parakeetv2",
                "2025-12-22_17-32-22",
                "checkpoints",
                "Speech_To_Text_Finetuning_parakeetv2.nemo",
            )
        elif not os.path.isabs(model_path):
            model_path = os.path.normpath(os.path.join(REPO_ROOT, model_path))

        self.model_path = model_path
        self.model_name = model_name
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_loading = False
        self.is_finetuned = True  # Flag to indicate fine-tuned model
        
    def load_model(self):
        """Load the NVIDIA Parakeet model (fine-tuned version)"""
        if self.model is None and not self.is_loading:
            self.is_loading = True
            print(f"Loading fine-tuned Parakeet model from: {self.model_path}")
            self.model = nemo_asr.models.ASRModel.restore_from(self.model_path)
            self.model.eval()
            if self.device == "cuda":
                self.model = self.model.to(self.device)
            self.is_loading = False
            print("Fine-tuned model loaded successfully!")
    
    def convert_to_mono(self, audio_path, target_sr=16000):
        """
        Convert audio to mono and resample to 16kHz
        NeMo models require mono audio at 16kHz
        """
        try:
            print(f"Converting audio file: {audio_path}")
            
            # Check if file exists
            if not os.path.exists(audio_path):
                print(f"ERROR: Audio file does not exist: {audio_path}")
                return None
            
            print(f"File exists, size: {os.path.getsize(audio_path)} bytes")
            
            # Check file extension
            file_ext = os.path.splitext(audio_path)[1].lower()
            print(f"File extension: {file_ext}")
            
            # For M4A/AAC files, try using ffmpeg directly first
            if file_ext in ['.m4a', '.aac', '.mp4']:
                print(f"Detected {file_ext} file, using ffmpeg for conversion...")
                temp_fd, temp_path = tempfile.mkstemp(suffix='.wav', dir=os.path.expanduser('~/tmp/gradio'))
                os.close(temp_fd)
                
                try:
                    # Use ffmpeg to convert to 16kHz mono WAV
                    cmd = [
                        'ffmpeg', '-i', audio_path,
                        '-ar', str(target_sr),
                        '-ac', '1',
                        '-y',  # Overwrite output file
                        temp_path
                    ]
                    print(f"Running ffmpeg command: {' '.join(cmd)}")
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                    
                    if result.returncode == 0:
                        print(f"Successfully converted with ffmpeg to {temp_path}")
                        return temp_path
                    else:
                        print(f"ffmpeg failed with return code {result.returncode}")
                        print(f"stderr: {result.stderr}")
                        # Fall through to librosa attempt
                        try:
                            os.remove(temp_path)
                        except:
                            pass
                        
                except FileNotFoundError:
                    print("WARNING: ffmpeg not found in PATH, falling back to librosa")
                except subprocess.TimeoutExpired:
                    print("ERROR: ffmpeg conversion timed out")
                    try:
                        os.remove(temp_path)
                    except:
                        pass
                    return None
                except Exception as e:
                    print(f"ERROR with ffmpeg: {e}")
                    try:
                        os.remove(temp_path)
                    except:
                        pass
            
            # Try librosa (works for WAV, MP3, FLAC, OGG if audioread/ffmpeg is available)
            print(f"Loading audio with librosa (target_sr={target_sr})...")
            audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
            print(f"Audio loaded: shape={audio.shape}, sr={sr}, dtype={audio.dtype}")
            
            # Create temporary file
            temp_fd, temp_path = tempfile.mkstemp(suffix='.wav', dir=os.path.expanduser('~/tmp/gradio'))
            os.close(temp_fd)
            print(f"Created temp file: {temp_path}")
            
            # Save as mono WAV file
            sf.write(temp_path, audio, target_sr)
            print(f"Successfully wrote mono audio to {temp_path}")
            
            return temp_path
            
        except Exception as e:
            import traceback
            print(f"ERROR converting audio: {e}")
            print(f"Full traceback:\n{traceback.format_exc()}")
            
            # Provide helpful error message
            if 'NoBackendError' in str(type(e).__name__) or 'Format not recognised' in str(e):
                print("\n" + "="*80)
                print("SOLUTION: Install ffmpeg to handle M4A/AAC/MP4 audio files:")
                print("  Ubuntu/Debian: sudo apt-get install ffmpeg")
                print("  macOS: brew install ffmpeg")
                print("  Or convert your audio to WAV/MP3 format first")
                print("="*80 + "\n")
            
            return None
    
    def transcribe_audio(self, audio_path):
        """
        Transcribe audio file using Parakeet model
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            transcription: Transcribed text
            duration: Audio duration in seconds
            transcription_time: Time taken to transcribe
        """
        if self.model is None:
            return "Model not loaded. Please wait...", 0, 0
        
        try:
            # Get audio duration before conversion
            try:
                audio_info = sf.info(audio_path)
                duration = audio_info.duration
            except:
                duration = 0
            
            # Convert to mono 16kHz (required for Parakeet)
            mono_audio_path = self.convert_to_mono(audio_path)
            
            if mono_audio_path is None:
                return "Error converting audio to mono format", duration, 0
            
            # Transcribe
            start_time = time.time()
            transcriptions = self.model.transcribe([mono_audio_path])
            transcription_time = time.time() - start_time
            
            # Clean up temporary file
            try:
                os.remove(mono_audio_path)
            except:
                pass
            
            # Extract text from Hypothesis object
            if transcriptions and len(transcriptions) > 0:
                result = transcriptions[0]
                if hasattr(result, 'text'):
                    text = result.text.strip()
                elif isinstance(result, str):
                    text = result.strip()
                else:
                    text = str(result).strip()
                
                return text, duration, transcription_time
            else:
                return "No transcription generated", duration, transcription_time
                
        except Exception as e:
            return f"Error during transcription: {str(e)}", 0, 0

def create_gradio_interface():
    """Create Gradio interface for Parakeet ASR"""
    
    transcriber = ParakeetTranscriber()
    
    # Load model in background to avoid blocking UI construction
    print("Initializing NVIDIA Parakeet model in background thread...")
    import threading
    threading.Thread(target=transcriber.load_model, daemon=True).start()
    
    def process_audio_file(audio_file):
        """Process uploaded audio file"""
        if audio_file is None:
            return "No audio file provided", "", ""
        
        try:
            transcription, duration, trans_time = transcriber.transcribe_audio(audio_file)
            
            # Calculate real-time factor
            rtf = trans_time / duration if duration > 0 else 0
            
            stats = f"Audio Duration: {duration:.2f}s | Transcription Time: {trans_time:.2f}s | RTF: {rtf:.3f}"
            
            return transcription, stats, f"✓ Transcription completed successfully"
            
        except Exception as e:
            return f"Error: {str(e)}", "", f"✗ Error during processing"
    
    def process_microphone(audio_data):
        """Process microphone audio input"""
        if audio_data is None:
            return "No audio recorded", "", ""
        
        try:
            # audio_data is tuple (sample_rate, audio_array) or path string
            if isinstance(audio_data, str):
                audio_path = audio_data
            else:
                # Save microphone input to temporary file
                sample_rate, audio_array = audio_data
                temp_fd, audio_path = tempfile.mkstemp(suffix='.wav')
                os.close(temp_fd)
                sf.write(audio_path, audio_array, sample_rate)
            
            transcription, duration, trans_time = transcriber.transcribe_audio(audio_path)
            
            # Clean up if we created a temp file
            if not isinstance(audio_data, str):
                try:
                    os.remove(audio_path)
                except:
                    pass
            
            # Calculate real-time factor
            rtf = trans_time / duration if duration > 0 else 0
            
            stats = f"Audio Duration: {duration:.2f}s | Transcription Time: {trans_time:.2f}s | RTF: {rtf:.3f}"
            
            return transcription, stats, f"✓ Transcription completed successfully"
            
        except Exception as e:
            return f"Error: {str(e)}", "", f"✗ Error during processing"
    
    def clear_all():
        """Clear all outputs"""
        return "", "", "", None
    
    # Create Gradio interface
    with gr.Blocks(title="Parakeet Fine-tuned ASR", theme=gr.themes.Soft()) as interface:
        gr.Markdown("# 🦜 NVIDIA Parakeet-TDT-0.6B-v2 Speech Recognition (Fine-tuned)")
        gr.Markdown("Upload audio files or record from microphone for transcription using fine-tuned Parakeet model optimized for military/DRDO audio")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📂 Model Information")
                gr.Markdown(f"""
                - **Model:** NVIDIA Parakeet-TDT-0.6B-v2 (Fine-tuned)
                - **Base Model:** 600 Million Parameters
                - **Fine-tuned on:** DRDO Military Audio Dataset
                - **Device:** {transcriber.device.upper()}
                - **Architecture:** Transducer-based ASR
                - **Required Format:** Mono, 16kHz
                - **Status:** ✓ Fine-tuned Model Loaded
                """)
        
        with gr.Tab("File Upload"):
            gr.Markdown("### Upload Audio File")
            gr.Markdown("Supports: WAV, MP3, FLAC, M4A, OGG")
            
            with gr.Row():
                with gr.Column():
                    audio_file_input = gr.Audio(
                        label="Upload Audio File",
                        type="filepath",
                        sources=["upload"]
                    )
                    transcribe_file_btn = gr.Button("🎯 Transcribe File", variant="primary", size="lg")
                
                with gr.Column():
                    file_transcription = gr.Textbox(
                        label="Transcription",
                        lines=8,
                        placeholder="Transcription will appear here...",
                    )
                    file_stats = gr.Textbox(
                        label="Statistics",
                        lines=1,
                    )
                    file_status = gr.Textbox(
                        label="Status",
                        lines=1,
                    )
            
            clear_file_btn = gr.Button("🗑️ Clear", variant="secondary")
            
            transcribe_file_btn.click(
                fn=process_audio_file,
                inputs=audio_file_input,
                outputs=[file_transcription, file_stats, file_status]
            )
            
            clear_file_btn.click(
                fn=lambda: ("", "", "", None),
                outputs=[file_transcription, file_stats, file_status, audio_file_input]
            )
        
        with gr.Tab("🎤 Microphone"):
            gr.Markdown("### Record from Microphone")
            gr.Markdown("Click the microphone button to start recording, click again to stop")
            
            with gr.Row():
                with gr.Column():
                    microphone_input = gr.Audio(
                        label="Record Audio",
                        type="filepath",
                        sources=["microphone"]
                    )
                    transcribe_mic_btn = gr.Button("🎯 Transcribe Recording", variant="primary", size="lg")
                
                with gr.Column():
                    mic_transcription = gr.Textbox(
                        label="Transcription",
                        lines=8,
                        placeholder="Transcription will appear here...",
                    )
                    mic_stats = gr.Textbox(
                        label="Statistics",
                        lines=1,
                    )
                    mic_status = gr.Textbox(
                        label="Status",
                        lines=1,
                    )
            
            clear_mic_btn = gr.Button("🗑️ Clear", variant="secondary")
            
            transcribe_mic_btn.click(
                fn=process_microphone,
                inputs=microphone_input,
                outputs=[mic_transcription, mic_stats, mic_status]
            )
            
            clear_mic_btn.click(
                fn=lambda: ("", "", "", None),
                outputs=[mic_transcription, mic_stats, mic_status, microphone_input]
            )
        
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
            ## About Fine-tuned NVIDIA Parakeet-TDT-0.6B-v2
            
            This is a fine-tuned version of NVIDIA's Parakeet-TDT-0.6B-v2 ASR model, specifically adapted for military and DRDO audio datasets.
            
            ### Fine-tuning Details
            - **Base Model:** NVIDIA Parakeet-TDT-0.6B-v2
            - **Fine-tuned on:** DRDO Military Audio Dataset
            - **Optimization:** Enhanced for military terminology and domain-specific vocabulary
            
            ### Features
            - **Transducer Architecture:** Fast and efficient streaming ASR
            - **600M Parameters:** Optimized for accuracy and speed
            - **Real-time Capable:** Low-latency transcription
            - **High Accuracy:** State-of-the-art performance on English speech
            - **Robust:** Handles various audio qualities and environments
            
            ### Use Cases
            - Live transcription services
            - Meeting and conference transcription
            - Voice assistants and chatbots
            - Accessibility tools (live captioning)
            - Content creation and video subtitling
            - Call center analytics
            
            ### Technical Specifications
            - **Architecture:** Token-and-Duration Transducer (TDT)
            - **Parameters:** ~600 million
            - **Audio Format:** 16kHz mono WAV
            - **Framework:** NVIDIA NeMo
            - **Training:** Trained on diverse English speech datasets
            
            ### Advantages of Transducer Models
            1. **Streaming Support:** Can process audio in real-time
            2. **Low Latency:** Faster than attention-based models
            3. **Memory Efficient:** Suitable for edge deployment
            4. **Stable:** Consistent performance across audio lengths
            
            ### Tips for Best Results
            1. Use clear audio with minimal background noise
            2. Speak at a natural, steady pace
            3. Ensure good microphone quality
            4. Audio is automatically converted to required format
            5. Works best with English language audio
            
            ### Performance
            - Real-Time Factor (RTF) < 0.05 on modern GPUs
            - Typical transcription speed: 20-40x faster than real-time
            - Supports audio files of any length
            - Low memory footprint
            
            ### Model Comparison
            | Model | Parameters | RTF | Use Case |
            |-------|-----------|-----|----------|
            | Parakeet-TDT-0.6B-v2 | 600M | ~0.05 | Balanced |
            | Parakeet-TDT-1.1B | 1.1B | ~0.08 | High Accuracy |
            | Canary-1B | 1B | ~0.10 | Multilingual |
            
            ### Model Details
            - **Source:** NVIDIA NeMo
            - **Model Card:** https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2
            - **Documentation:** https://docs.nvidia.com/nemo-framework/
            - **License:** Check model card for usage terms
            
            ### Transducer vs Attention Models
            - **Transducer:** Streaming, low-latency, faster inference
            - **Attention:** Higher accuracy on long-form audio, better punctuation
            - **Parakeet:** Combines benefits of both with TDT architecture
            """)
            
            gr.Markdown("---")
            gr.Markdown("**Note:** This interface automatically converts all audio to mono 16kHz format required by Parakeet.")
    
    return interface

if __name__ == "__main__":
    print("="*80)
    print("Starting Fine-tuned NVIDIA Parakeet-TDT-0.6B-v2 Gradio Interface")
    print("Fine-tuned Model: parakeet_finetuned.nemo")
    print("="*80)
    
    # Create and launch interface
    interface = create_gradio_interface()
    
    print("\n✓ Interface ready!")
    print("Access the application at: http://localhost:7861")
    print("="*80)
    
    interface.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7861,  # Different port to avoid conflict with Canary
        share=False,  # Set to True for public link
        inbrowser=True
    )
