import { useEffect, useState } from "react";
import Header from "./components/Header";
import SecondaryToolbar from "./components/SecondaryToolbar";
import MapContainer from "./features/map/MapContainer";
import AudioWidget from "./features/audio/AudioWidget";
import { useAudioRecorder } from "./features/audio/useAudioRecorder";
import { MapEditToolbar, MapBottomControls } from "./features/map/MapControls";

function App() {
  const [showAudioWidget, setShowAudioWidget] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [isLoadingTranscript, setIsLoadingTranscript] = useState(false);
  const [transcriptionError, setTranscriptionError] = useState(null);
  const [mode, setMode] = useState("dialogue");
  const [ttsText, setTtsText] = useState("");
  const [ttsAudioUrl, setTtsAudioUrl] = useState("");
  const [ttsError, setTtsError] = useState(null);
  const [isSynthesizingSpeech, setIsSynthesizingSpeech] = useState(false);
  const [transcriptAudioUrl, setTranscriptAudioUrl] = useState("");
  const [transcriptAudioError, setTranscriptAudioError] = useState(null);
  const [isSynthesizingTranscript, setIsSynthesizingTranscript] = useState(false);

  useEffect(() => {
    return () => {
      if (ttsAudioUrl) {
        URL.revokeObjectURL(ttsAudioUrl);
      }
      if (transcriptAudioUrl) {
        URL.revokeObjectURL(transcriptAudioUrl);
      }
    };
  }, [transcriptAudioUrl, ttsAudioUrl]);

  const handleTranscriptionComplete = async (audioBlob) => {
    setTranscript("");
    setTranscriptionError(null);
    setIsLoadingTranscript(true);

    try {
      const formData = new FormData();
      formData.append("audio_file", audioBlob, "recording.webm");
      formData.append("mode", mode);

      const response = await fetch("http://127.0.0.1:8000/transcribe", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(errorText || "Transcription request failed");
      }

      const data = await response.json();
      setTranscript(data.text || "No transcription returned.");
    } catch (error) {
      console.error("Transcription error:", error);
      setTranscriptionError(error.message || "Transcription failed.");
    } finally {
      setIsLoadingTranscript(false);
    }
  };

  const { isRecording, toggleRecording } = useAudioRecorder({
    onStop: handleTranscriptionComplete,
  });

  const synthesizeSpeech = async (text, onAudioUrlChange) => {
    if (!text) {
      return;
    }

    const formData = new FormData();
    formData.append("text", text);
    formData.append("voice", "af_heart");
    formData.append("lang_code", "a");

    const response = await fetch("http://127.0.0.1:8000/synthesize", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(errorText || "Speech synthesis request failed");
    }

    const audioBlob = await response.blob();
    const nextAudioUrl = URL.createObjectURL(audioBlob);
    onAudioUrlChange((previousUrl) => {
      if (previousUrl) {
        URL.revokeObjectURL(previousUrl);
      }
      return nextAudioUrl;
    });
  };

  const handleSynthesizeSpeech = async () => {
    setTtsError(null);
    setIsSynthesizingSpeech(true);

    try {
      await synthesizeSpeech(ttsText.trim(), setTtsAudioUrl);
    } catch (error) {
      console.error("Speech synthesis error:", error);
      setTtsError(error.message || "Speech synthesis failed.");
    } finally {
      setIsSynthesizingSpeech(false);
    }
  };

  const handlePlayTranscriptAudio = async () => {
    const text =
      typeof transcript === "string" ? transcript.trim() : JSON.stringify(transcript);
    if (!text) {
      return;
    }

    setTranscriptAudioError(null);
    setIsSynthesizingTranscript(true);

    try {
      await synthesizeSpeech(text, setTranscriptAudioUrl);
    } catch (error) {
      console.error("Transcript speech synthesis error:", error);
      setTranscriptAudioError(error.message || "Transcript audio failed.");
    } finally {
      setIsSynthesizingTranscript(false);
    }
  };

  return (
    <div className="flex flex-col h-screen w-screen overflow-hidden bg-white">
      {/* 1. Global Header */}
      <Header
        isRecording={isRecording}
        onToggleRecording={() => setShowAudioWidget(!showAudioWidget)}
      />

      {/* 2. Secondary Toolbar */}
      <SecondaryToolbar />

      {/* 3. Main Content Area */}
      <div className="flex-1 relative mt-[104px] z-0">
        {/* Map Background */}
        <div className="absolute inset-0 z-0">
          <MapContainer />
        </div>

        {/* Overlays */}
        {showAudioWidget && (
          <AudioWidget
            isRecording={isRecording}
            onToggleRecording={toggleRecording}
            transcript={transcript}
            transcriptAudioUrl={transcriptAudioUrl}
            transcriptAudioError={transcriptAudioError}
            isSynthesizingTranscript={isSynthesizingTranscript}
            onPlayTranscriptAudio={handlePlayTranscriptAudio}
            isLoadingTranscript={isLoadingTranscript}
            error={transcriptionError}
            mode={mode}
            onModeChange={setMode}
            ttsText={ttsText}
            onTtsTextChange={setTtsText}
            onSynthesizeSpeech={handleSynthesizeSpeech}
            isSynthesizingSpeech={isSynthesizingSpeech}
            ttsAudioUrl={ttsAudioUrl}
            ttsError={ttsError}
          />
        )}
        <MapEditToolbar />
        <MapBottomControls />
      </div>
    </div>
  );
}

export default App;
