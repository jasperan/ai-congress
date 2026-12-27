/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: [
    "./index.html",
    "./src/**/*.{svelte,js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      // One warm neutral ramp (marble / parchment) and one brass accent.
      // Status colours exist for state only, never for chrome or decoration.
      colors: {
        capitol: {
          50: '#f7f4ec', 100: '#efeade', 200: '#e0d8c7', 300: '#c9bfa9',
          400: '#a89c83', 500: '#7d7361', 600: '#625a4b', 700: '#4b4438',
          800: '#35312a', 900: '#24211c', 950: '#171511',
        },
        gold: {
          100: '#f4eddf', 200: '#e6d8bb', 300: '#d3bf95', 400: '#c3a874',
          500: '#af925d', 600: '#8c7444', 700: '#6d5833', 800: '#4d3e24', 900: '#2f2616',
        },
        success: { 50: '#eef6f0', 100: '#d9ebde', 200: '#b3d7bd', 400: '#5f9d70', 500: '#3f7d52', 600: '#33643f', 700: '#2a5134' },
        warning: { 50: '#f8f1e4', 100: '#f0e3cb', 200: '#e0c79b', 400: '#b3863f', 500: '#96692b', 600: '#7a5522', 700: '#5f421b' },
        danger: { 50: '#f8eeec', 100: '#efd9d5', 200: '#ddb3ac', 400: '#b8544a', 500: '#9a3f36', 600: '#7f322b', 700: '#652721' },
      },
      borderColor: {
        DEFAULT: 'var(--line)',
      },
      borderRadius: {
        sm: '4px',
        DEFAULT: '8px',
        md: '8px',
        lg: '10px',
        xl: '12px',
        '2xl': '16px',
      },
      boxShadow: {
        DEFAULT: '0 1px 2px 0 rgba(36, 33, 28, 0.06)',
        none: 'none',
      },
      fontFamily: {
        sans: ['Geist Variable', 'Geist Fallback', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['Geist Mono Variable', 'ui-monospace', 'SFMono-Regular', 'monospace'],
        display: ['Cinzel', 'Georgia', 'serif'],
      },
      transitionTimingFunction: {
        out: 'cubic-bezier(0.22, 1, 0.36, 1)',
      },
      animation: {
        'fade-in': 'fadeIn 0.18s cubic-bezier(0.22, 1, 0.36, 1) forwards',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0', transform: 'translateY(6px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
      },
    },
  },
  plugins: [],
}
