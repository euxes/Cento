import { defineConfig, type Plugin } from 'vite'
import vue from '@vitejs/plugin-vue'
import { readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { extname, join, relative } from 'node:path'
import { brotliCompressSync, constants as zlibConstants, gzipSync } from 'node:zlib'

const MAX_GZIP_BUDGET_BYTES = 150 * 1024 // Hard redline: <= 150 KB gzipped (§8.4)
const COMPRESSIBLE_EXTS = new Set(['.js', '.css', '.html', '.svg', '.json'])

function collectFiles(dir: string): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    const st = statSync(full)
    if (st.isDirectory()) {
      out.push(...collectFiles(full))
    } else {
      out.push(full)
    }
  }
  return out
}

function precompressAndBudgetPlugin(): Plugin {
  let outDir = 'dist'
  return {
    name: 'cento-precompress-and-budget',
    apply: 'build',
    configResolved(cfg) {
      outDir = join(cfg.root, cfg.build.outDir)
    },
    closeBundle() {
      const files = collectFiles(outDir).filter(
        (f) => !f.endsWith('.gz') && !f.endsWith('.br')
      )
      let totalRawJsCss = 0
      let totalGzipJsCss = 0
      let totalBrotliJsCss = 0

      for (const file of files) {
        const ext = extname(file).toLowerCase()
        if (!COMPRESSIBLE_EXTS.has(ext)) continue
        const raw = readFileSync(file)
        const gz = gzipSync(raw, { level: 9 })
        const br = brotliCompressSync(raw, {
          params: {
            [zlibConstants.BROTLI_PARAM_QUALITY]: 11,
          },
        })
        writeFileSync(`${file}.gz`, gz)
        writeFileSync(`${file}.br`, br)

        if (ext === '.js' || ext === '.css') {
          totalRawJsCss += raw.byteLength
          totalGzipJsCss += gz.byteLength
          totalBrotliJsCss += br.byteLength
          const rel = relative(outDir, file)
          console.log(
            `  [asset] ${rel.padEnd(32)} raw=${(raw.byteLength / 1024).toFixed(2)}KB | gz=${(gz.byteLength / 1024).toFixed(2)}KB | br=${(br.byteLength / 1024).toFixed(2)}KB`
          )
        }
      }

      const gzKb = (totalGzipJsCss / 1024).toFixed(2)
      const brKb = (totalBrotliJsCss / 1024).toFixed(2)
      const rawKb = (totalRawJsCss / 1024).toFixed(2)
      console.log(
        `\n[Cento Bundle Budget] Total JS+CSS: raw=${rawKb}KB | gzip=${gzKb}KB (limit 150.00KB) | brotli=${brKb}KB`
      )
      if (totalGzipJsCss > MAX_GZIP_BUDGET_BYTES) {
        throw new Error(
          `Bundle budget exceeded! JS+CSS gzipped is ${gzKb}KB > 150KB redline.`
        )
      }
    },
  }
}

const apiTarget = process.env.CENTO_API_URL || 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [vue(), precompressAndBudgetPlugin()],
  build: {
    target: 'es2022',
    outDir: 'dist',
    emptyOutDir: true,
    cssCodeSplit: false,
    sourcemap: false,
    reportCompressedSize: false,
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: apiTarget,
        changeOrigin: true,
      },
      '/healthz': {
        target: apiTarget,
        changeOrigin: true,
      },
    },
  },
})
