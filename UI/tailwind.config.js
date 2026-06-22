/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        defense: {
          950: '#0a0a0f', // Very dark background
          900: '#111827', // Dark panels
          800: '#1f2937', // Borders/Separators
          500: '#3b82f6', // Primary Blue (Friendly)
          600: '#ef4444', // Primary Red (Hostile)
        }
      }
    },
  },
  plugins: [],
}
