/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "Inter",
          '"SF Pro Display"',
          "-apple-system",
          "BlinkMacSystemFont",
          "system-ui",
          '"PingFang SC"',
          '"Microsoft YaHei"',
          "sans-serif",
        ],
        mono: [
          '"JetBrains Mono"',
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Monaco",
          "Consolas",
          "monospace",
        ],
      },
      colors: {
        obsidian: "#000000",
        surface: "rgba(255, 255, 255, 0.03)",
      },
      boxShadow: {
        "hairline-top": "inset 0 1px 0 0 rgba(255, 255, 255, 0.08)",
        "cta-glow": "0 0 32px rgba(255, 255, 255, 0.18)",
      },
    },
  },
  plugins: [],
};
