/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        background: "#050B14",
        foreground: "#f8fafc",
        card: "rgba(13, 22, 38, 0.6)",
        "card-border": "rgba(45, 212, 191, 0.15)",
        primary: {
          DEFAULT: "#0ea5e9", // neon blue
          foreground: "#f8fafc",
        },
        accent: {
          DEFAULT: "#8b5cf6", // purple
          foreground: "#f8fafc",
        },
        success: "#10b981",
        warning: "#f59e0b",
        danger: "#ef4444",
      },
      backgroundImage: {
        'gradient-radial': 'radial-gradient(var(--tw-gradient-stops))',
        'glass-gradient': 'linear-gradient(135deg, rgba(255, 255, 255, 0.05) 0%, rgba(255, 255, 255, 0.01) 100%)',
      },
      boxShadow: {
        'neon': '0 0 10px rgba(14, 165, 233, 0.3), 0 0 20px rgba(139, 92, 246, 0.2)',
        'glass': '0 8px 32px 0 rgba(0, 0, 0, 0.37)',
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
      }
    },
  },
  plugins: [],
}
