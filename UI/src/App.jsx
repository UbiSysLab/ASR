import { useState } from "react";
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
            isLoadingTranscript={isLoadingTranscript}
            error={transcriptionError}
            mode={mode}
            onModeChange={setMode}
          />
        )}
        <MapEditToolbar />
        <MapBottomControls />
      </div>
    </div>
  );
}

export default App;
