import React from "react";
import { Activity, Loader2, Mic, Volume2 } from "lucide-react";
import clsx from "clsx";

const AudioWidget = ({
  isRecording,
  onToggleRecording,
  transcript,
  transcriptAudioUrl,
  transcriptAudioError,
  isSynthesizingTranscript,
  onPlayTranscriptAudio,
  isLoadingTranscript,
  error,
  mode,
  onModeChange,
  ttsText,
  onTtsTextChange,
  onSynthesizeSpeech,
  isSynthesizingSpeech,
  ttsAudioUrl,
  ttsError,
}) => {
  return (
    <div className="absolute top-24 right-1/2 translate-x-1/2 z-[1000] w-[400px]">
      {/* Floating Icon - Top Center */}
      <div className="absolute -top-10 left-1/2 -translate-x-1/2 bg-white rounded-full p-2 border border-blue-500 z-10">
        <div className="w-12 h-12 bg-emerald-500 rounded-full flex items-center justify-center text-white shadow-sm">
          <Mic className="w-6 h-6" />
          <Activity className="w-4 h-4 ml-[-4px] mt-2" />
        </div>
      </div>

      {/* Main Card */}
      <div className="bg-white rounded-lg border border-blue-400 shadow-xl overflow-hidden pt-10 pb-6 px-8 flex flex-col items-center">
        {/* Text Content */}
        <div className="text-center mb-6 mt-2">
          <p className="text-slate-600 text-sm">
            {isRecording
              ? "Listening active. Speak now..."
              : "Click on start listening to begin."}
          </p>
        </div>
        <div className="w-full grid grid-cols-2 gap-2 mb-4">
  <button
    type="button"
    onClick={() => onModeChange("dialogue")}
    className={clsx(
      "py-2 rounded-md border text-xs font-semibold",
      mode === "dialogue"
        ? "bg-blue-600 text-white border-blue-600"
        : "bg-white border-slate-300"
    )}
  >
    Dialogue
  </button>

  <button
    type="button"
    onClick={() => onModeChange("opord")}
    className={clsx(
      "py-2 rounded-md border text-xs font-semibold",
      mode === "opord"
        ? "bg-blue-600 text-white border-blue-600"
        : "bg-white border-slate-300"
    )}
  >
    OPORD
  </button>
</div>

        {isLoadingTranscript && (
          <div className="mb-4 text-sm text-slate-500">
            Transcribing audio, please wait...
          </div>
        )}

        {transcript && !isLoadingTranscript && (
          <div className="w-full bg-slate-50 border border-slate-200 rounded-md p-4 text-left mb-4 text-sm text-slate-800">
            <div className="mb-2 flex items-center justify-between gap-3">
              <div className="font-semibold text-slate-700">Transcript</div>
              <button
                type="button"
                onClick={onPlayTranscriptAudio}
                disabled={isSynthesizingTranscript}
                className={clsx(
                  "inline-flex h-8 items-center gap-2 rounded-md px-3 text-xs font-semibold transition-all duration-200",
                  "bg-emerald-600 text-white hover:bg-emerald-700",
                  isSynthesizingTranscript && "opacity-70 cursor-not-allowed",
                )}
              >
                {isSynthesizingTranscript ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Volume2 className="h-4 w-4" />
                )}
                Play Audio
              </button>
            </div>
            <p>
              {typeof transcript === "string"
                ? transcript
                : JSON.stringify(transcript)}
            </p>
            {transcriptAudioError && (
              <div className="mt-2 text-xs text-red-600">
                {transcriptAudioError}
              </div>
            )}
            {transcriptAudioUrl && (
              <audio
                controls
                src={transcriptAudioUrl}
                className="mt-3 h-9 w-full"
              >
                <track kind="captions" />
              </audio>
            )}
          </div>
        )}

        {error && (
          <div className="w-full bg-red-50 border border-red-200 rounded-md p-4 text-left mb-4 text-sm text-red-700">
            <div className="font-semibold mb-1">Error</div>
            <p>{error}</p>
          </div>
        )}

        <div className="w-full border-t border-slate-200 pt-4 mt-1">
          <label
            htmlFor="tts-text"
            className="block text-xs font-semibold text-slate-600 mb-2"
          >
            Text to Speech
          </label>
          <textarea
            id="tts-text"
            value={ttsText}
            onChange={(event) => onTtsTextChange(event.target.value)}
            rows={3}
            maxLength={5000}
            className="w-full resize-none rounded-md border border-slate-300 px-3 py-2 text-sm text-slate-800 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
            placeholder="Enter text to generate speech..."
          />
          {ttsError && (
            <div className="mt-2 text-left text-xs text-red-600">{ttsError}</div>
          )}
          <div className="mt-3 flex items-center gap-3">
            <button
              type="button"
              onClick={onSynthesizeSpeech}
              disabled={isSynthesizingSpeech || !ttsText.trim()}
              className={clsx(
                "inline-flex h-9 items-center gap-2 rounded-md px-3 text-sm font-semibold transition-all duration-200",
                "bg-emerald-100 text-emerald-700 hover:bg-emerald-200",
                (isSynthesizingSpeech || !ttsText.trim()) &&
                  "opacity-70 cursor-not-allowed",
              )}
            >
              {isSynthesizingSpeech ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Volume2 className="h-4 w-4" />
              )}
              Generate
            </button>
            {ttsAudioUrl && (
              <audio
                controls
                src={ttsAudioUrl}
                className="h-9 min-w-0 flex-1"
              >
                <track kind="captions" />
              </audio>
            )}
          </div>
        </div>

        {/* Action Button */}
        <button
          onClick={onToggleRecording}
          disabled={isLoadingTranscript}
          className={clsx(
            "w-48 py-2 rounded-md font-semibold text-sm transition-all duration-200",
            isRecording
              ? "bg-red-50 text-red-600 border border-red-200 hover:bg-red-100"
              : "bg-blue-100 text-blue-700 hover:bg-blue-200 translate-y-0",
            isLoadingTranscript && "opacity-70 cursor-not-allowed",
          )}
        >
          {isRecording ? "Stop Listening" : "Start Listening"}
        </button>
      </div>
    </div>
  );
};

export default AudioWidget;
