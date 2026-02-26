/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ['DM Sans', 'system-ui', 'sans-serif'],
      },
      colors: {
        sunmarke: {
          50: '#fef7ee',
          100: '#fdedd6',
          200: '#f9d7ad',
          300: '#f4ba79',
          400: '#ef9343',
          500: '#eb7620',
          600: '#dc5c16',
          700: '#b64414',
          800: '#913718',
          900: '#752f16',
        },
      },
    },
  },
  plugins: [],
}
