import React, { useEffect } from 'react';
import { MapContainer, TileLayer, Marker, Popup, Polyline, useMap } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css'; // Import Leaflet CSS locally

// Fix Leaflet's default icon path issues in bundlers
import icon from 'leaflet/dist/images/marker-icon.png';
import iconShadow from 'leaflet/dist/images/marker-shadow.png';

let DefaultIcon = L.icon({
    iconUrl: icon,
    shadowUrl: iconShadow,
    iconSize: [25, 41],
    iconAnchor: [12, 41]
});
L.Marker.prototype.options.icon = DefaultIcon;

// Custom Dot Icons for Tactical Map
const createDotIcon = (color) => L.divIcon({
    className: 'custom-div-icon',
    html: `<div style="background-color: ${color}; width: 12px; height: 12px; border-radius: 50%; border: 2px solid white; box-shadow: 0 2px 4px rgba(0,0,0,0.3);"></div>`,
    iconSize: [12, 12],
    iconAnchor: [6, 6]
});

const redIcon = createDotIcon('#ef4444');  // Red-500
const blueIcon = createDotIcon('#3b82f6'); // Blue-500

// Mock Data
const center = [28.1, 76.5]; // Approx center

const redLocations = [
    { name: "Mohammadpur", pos: [28.05, 76.35] },
    { name: "Jaam", pos: [28.12, 76.45] },
    { name: "Khaithal", pos: [28.15, 76.52] },
    { name: "Rambas", pos: [28.18, 76.55] },
    { name: "Meer", pos: [28.08, 76.58] },
    { name: "Gulab", pos: [28.05, 76.60] },
    { name: "Mohammadpur Main", pos: [28.02, 76.62] }
];

const blueLocations = [
    { name: "Mandwar", pos: [28.14, 76.65] },
    { name: "Mandwar Base", pos: [28.16, 76.75] },
    { name: "Mandwar Outpost", pos: [28.06, 76.70] },
    { name: "Mandwar HQ", pos: [28.03, 76.72] }
];

// Red Route Logic: connect typical red points
const redRoute = [
    [28.05, 76.3], // Start off-screen
    [28.08, 76.40],
    [28.12, 76.45], // Jaam
    [28.15, 76.52], // Khaithal
    [28.14, 76.60],
    [28.13, 76.70], // Crossing line
    [28.16, 76.80]
];

// Vertical Border Logic
const borderLineGreen = [[28.30, 76.57], [28.10, 76.56]];
const borderLineOrange = [[28.10, 76.56], [27.90, 76.55]];

const TacticalMap = () => {
    return (
        <MapContainer 
            center={center} 
            zoom={11} 
            scrollWheelZoom={true} 
            zoomControl={false} // We have custom zoom controls
            className="w-full h-full z-0 bg-slate-100"
        >
            {/* Light tile layer for "Paper Map" feel */}
            <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
            />

            {/* Red Route Layer */}
            <Polyline positions={redRoute} pathOptions={{ color: '#ef4444', weight: 3 }} />

            {/* Border Lines */}
            <Polyline positions={borderLineGreen} pathOptions={{ color: '#22c55e', weight: 4 }} />
            <Polyline positions={borderLineOrange} pathOptions={{ color: '#f97316', weight: 4 }} />

            {/* Red Markers */}
            {redLocations.map((loc, idx) => (
                <Marker key={`r-${idx}`} position={loc.pos} icon={redIcon}>
                     <Popup className="font-semibold text-red-600">{loc.name}</Popup>
                     {/* For a real overlay look, we might use permanent Tooltips, but Popups are safer for now */}
                </Marker>
            ))}

            {/* Blue Markers */}
            {blueLocations.map((loc, idx) => (
                <Marker key={`b-${idx}`} position={loc.pos} icon={blueIcon}>
                    <Popup className="font-semibold text-blue-600">{loc.name}</Popup>
                </Marker>
            ))}

            {/* Always center on resize */}
            <ResizeHandler />
        </MapContainer>
    );
};

// Helper to handle window resize for Leaflet
const ResizeHandler = () => {
    const map = useMap();
    useEffect(() => {
        map.invalidateSize();
    }, [map]);
    return null;
}

export default TacticalMap;
