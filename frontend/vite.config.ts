import {defineConfig} from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import * as path from "node:path";

// https://vite.dev/config/
export default defineConfig({
    plugins: [react(), tailwindcss()],
    server: {
        allowedHosts: ['art.saikia.me'],
        proxy: {'/api': {target: 'http://localhost:8000', changeOrigin: true}}
    },
    resolve: {
        alias: {
            "@": path.resolve(__dirname, "./src"),
        },
    },})
