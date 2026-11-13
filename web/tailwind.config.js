export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          900: "#0b0e14",
          800: "#11151d",
          700: "#171c26",
          600: "#1f2532",
          500: "#2a3243",
        },
      },
      fontFamily: {
        mono: ["JetBrains Mono", "Consolas", "Menlo", "monospace"],
      },
    },
  },
  plugins: [],
};
