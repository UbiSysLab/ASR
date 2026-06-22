import React from "react";
import { Mic, Activity, StopCircle } from "lucide-react";
import clsx from "clsx";

const AudioWidget = ({
  isRecording,
  onToggleRecording,
  transcript,
  isLoadingTranscript,
  error,
  mode,
  onModeChange,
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
            <div className="font-semibold mb-2 text-slate-700">Transcript</div>
            <p>
              {typeof transcript === "string"
                ? transcript
                : JSON.stringify(transcript)}
            </p>
          </div>
        )}

        {error && (
          <div className="w-full bg-red-50 border border-red-200 rounded-md p-4 text-left mb-4 text-sm text-red-700">
            <div className="font-semibold mb-1">Error</div>
            <p>{error}</p>
          </div>
        )}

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
