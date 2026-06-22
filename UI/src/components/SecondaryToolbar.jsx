import React from 'react';
import { 
  MoreVertical, 
  FileText, 
  Database, 
  Layers, 
  Mountain, 
  Cloud, 
  ChevronDown 
} from 'lucide-react';

const SecondaryToolbar = () => {
  return (
    <div className="absolute top-16 left-0 right-0 h-12 bg-white border-b border-slate-200 flex items-center px-4 space-x-6 z-40 shadow-sm text-slate-600 text-sm font-medium">
      
      {/* Three Dots Menu */}
      <button className="p-1 hover:bg-slate-100 rounded text-slate-400">
        <MoreVertical className="w-5 h-5" />
      </button>

      {/* Left Group */}
      <div className="flex items-center space-x-6">
        <button className="flex items-center space-x-2 hover:text-blue-600 transition-colors">
          <FileText className="w-4 h-4" />
          <span>INT Collection Plan</span>
        </button>

        <button className="flex items-center space-x-2 hover:text-blue-600 transition-colors">
          <Database className="w-4 h-4" />
          <span>INT Summary</span>
        </button>

        <button className="flex items-center space-x-2 hover:text-blue-600 transition-colors">
          <Layers className="w-4 h-4" />
          <span>Intelligence Overlay</span>
        </button>
      </div>

      {/* Vertical Divider */}
      <div className="h-6 w-px bg-slate-300 mx-2"></div>

      {/* Right Group (Terrain/Weather) */}
      <div className="flex items-center space-x-6">
        <button className="flex items-center space-x-2 hover:text-blue-600 transition-colors">
          <Mountain className="w-4 h-4" />
          <span>Terrain</span>
          <ChevronDown className="w-3 h-3 ml-1 opacity-50" />
        </button>

        <button className="flex items-center space-x-2 hover:text-blue-600 transition-colors">
          <Cloud className="w-4 h-4" />
          <span>Weather</span>
        </button>
      </div>

    </div>
  );
};

export default SecondaryToolbar;
