import React from 'react';
import { 
    MousePointer2, 
    Ruler, 
    MapPin, 
    Divide, 
    Hexagon, 
    Pencil, 
    Type, 
    Download, 
    Scale,
    Layers,
    Box,
    ZoomIn,
    ZoomOut
} from 'lucide-react';

export const MapEditToolbar = () => {
    const tools = [
        { icon: MousePointer2, label: 'Map Edit' },
        { icon: Ruler, label: 'Ruler' },
        { icon: MapPin, label: 'Point' },
        { icon: Divide, label: 'Line' }, // Approx icon for line
        { icon: Hexagon, label: 'Polygon' },
        { icon: Pencil, label: 'Draw' },
        { icon: Type, label: 'Text Box' },
        { icon: Download, label: 'Exports' },
        { icon: Scale, label: 'Units' },
    ];

    return (
        <div className="absolute bottom-8 left-1/2 -translate-x-1/2 bg-white rounded-lg shadow-xl border border-slate-200 p-1 flex items-center space-x-1 z-[1000]">
            {tools.map((tool, idx) => (
                <button 
                  key={idx} 
                  className="flex flex-col items-center justify-center w-14 h-12 hover:bg-slate-50 rounded group space-y-0.5"
                >
                    <tool.icon className="w-4 h-4 text-slate-500 group-hover:text-blue-600" />
                    <span className="text-[9px] font-medium text-slate-500 group-hover:text-slate-800">{tool.label}</span>
                </button>
            ))}
        </div>
    );
};

export const MapBottomControls = () => {
    return (
        <div className="absolute bottom-6 right-6 z-[1000] flex items-center space-x-4">
             {/* Legend & 3D Toggle */}
             <div className="flex bg-white rounded-md shadow-md border border-slate-200 overflow-hidden divide-x divide-slate-100">
                <button className="flex items-center space-x-1.5 px-3 py-1.5 hover:bg-slate-50">
                    <Layers className="w-3.5 h-3.5 text-blue-600" />
                    <span className="text-xs font-semibold text-blue-700">Legend</span>
                </button>
                <button className="flex items-center space-x-1.5 px-3 py-1.5 hover:bg-slate-50">
                    <Box className="w-3.5 h-3.5 text-blue-600" />
                    <span className="text-xs font-semibold text-blue-700">3D</span>
                </button>
             </div>

             {/* Scale Dropdown */}
             <div className="bg-white px-3 py-1.5 rounded-md shadow-md border border-slate-200 text-xs font-mono font-medium text-slate-700">
                1:50000 v
             </div>

             {/* Zoom Controls */}
            <div className="flex space-x-1">
                 <button className="bg-white p-1.5 rounded shadow-sm border border-slate-200 hover:text-blue-600"><ZoomOut className="w-3.5 h-3.5" /></button>
                 <button className="bg-white p-1.5 rounded shadow-sm border border-slate-200 hover:text-blue-600"><ZoomIn className="w-3.5 h-3.5" /></button>
            </div>
            
            <div className="text-[10px] text-slate-400 font-mono">1km L__</div>
        </div>
    );
};
