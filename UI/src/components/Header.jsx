import React from 'react';
import { 
  Mic, 
  Mail, 
  LayoutGrid, 
  PenTool, 
  Image as ImageIcon, 
  History, 
  Share, 
  Share2, 
  ChevronDown 
} from 'lucide-react';
import clsx from 'clsx';

const Header = ({ isRecording, onToggleRecording }) => {
  return (
    <header className="fixed top-0 left-0 right-0 h-16 bg-blue-50/95 backdrop-blur-sm border-b border-blue-200 flex items-center justify-between pl-4 pr-40 z-50 text-slate-700">
      
      {/* Left Section: Red Time */}
      <div className="flex items-center space-x-4 w-auto shrink-0">
        <div className="flex items-center space-x-2 bg-white px-3 py-1.5 rounded border border-red-200 shadow-sm">
          <span className="text-defense-600 font-bold tracking-wider text-xs">RED TIME</span>
          <span className="text-red-600 font-mono font-bold text-lg">1230 HRS</span>
        </div>
      </div>

      {/* Center Section: Navigation Tabs - Left Aligned */}
      <nav className="flex items-center space-x-1 flex-1 justify-start ml-8">
        {['Exercise Settings', 'Situation', 'Intelligence', 'Operations', 'Analysis'].map((tab) => (
          <button
            key={tab}
            className={clsx(
              "px-6 py-2 rounded-t-lg text-sm font-medium transition-all duration-200 border-b-2",
              tab === 'Intelligence' 
                ? "bg-white text-blue-700 border-blue-600 shadow-sm font-bold" 
                : "text-slate-500 border-transparent hover:text-blue-600 hover:bg-blue-100/50"
            )}
          >
            {tab}
          </button>
        ))}
      </nav>

      {/* Right Section: Icons & Blue Time */}
      <div className="flex items-center justify-end space-x-3 w-auto shrink-0">
        
        {/* Action Icons Row */}
        <div className="flex items-center space-x-2">
            <button className="p-2 rounded-full border border-slate-400 hover:bg-white text-slate-600"><LayoutGrid className="w-4 h-4" /></button>
            <button className="p-2 rounded-full border border-slate-400 hover:bg-white text-slate-600"><PenTool className="w-4 h-4" /></button>
            <button className="p-2 rounded-full bg-slate-500 text-white hover:bg-slate-600"><ImageIcon className="w-4 h-4" /></button>
            <button className="p-2 rounded-full bg-slate-500 text-white hover:bg-slate-600"><History className="w-4 h-4" /></button>
            <button className="p-2 rounded-full border border-slate-400 hover:bg-white text-slate-600"><Mail className="w-4 h-4" /></button>
            
            {/* Mic Toggle */}
            <button 
              onClick={onToggleRecording}
              className={clsx(
                "p-2 rounded-full transition-all duration-300",
                isRecording 
                    ? "bg-red-500 text-white animate-pulse" 
                    : "bg-slate-500 text-white hover:bg-slate-600"
              )}
            >
              <Mic className="w-4 h-4" />
            </button>

            <button className="p-2 rounded-full border border-slate-400 hover:bg-white text-slate-600"><Share className="w-4 h-4" /></button>
        </div>

        {/* Divider */}
        <div className="h-8 w-px bg-slate-300 mx-2"></div>

        {/* Network Icon */}
        <button className="p-2 rounded-full border-2 border-blue-400 text-blue-600 hover:bg-blue-50">
            <Share2 className="w-5 h-5" />
        </button>

        {/* Blue Time Pill */}
        <div className="flex items-center bg-blue-100/80 px-2 py-1.5 rounded-md space-x-2 border border-blue-200">
            <span className="text-blue-700 font-bold text-sm">Blue Time :</span>
            
            <div className="flex items-center space-x-1 bg-blue-200/50 px-1.5 py-0.5 rounded text-blue-800 font-bold text-sm">
                <span>D</span>
                <ChevronDown className="w-3 h-3" />
            </div>
            
            <span className="text-blue-600 font-bold">+</span>
            
            <span className="bg-blue-200/50 px-1.5 py-0.5 rounded text-blue-800 font-bold text-sm">04</span>
            
            <div className="h-4 w-px bg-blue-300"></div>
            
            <span className="bg-blue-200/50 px-1.5 py-0.5 rounded text-blue-800 font-bold text-sm font-mono">13 : 00</span>
        </div>

        {/* Unit Label */}
        <div className="text-blue-700 font-bold text-sm whitespace-nowrap px-2">
            GCO-1, 2 INF BN
        </div>

      </div>
    </header>
  );
};

export default Header;
