// Compiles microbot/wasm/kernel.c twice into freestanding SIMD + scalar WASM kernels.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const SRC = path.join(HERE, 'kernel.c');
const DIST = path.join(ROOT, 'dist');

const CANDIDATES = [
  'C:\\Program Files\\LLVM\\bin\\clang.exe',
  'clang',
];

function findClang() {
  for (const bin of CANDIDATES) {
    if (bin === 'clang' || fs.existsSync(bin)) return bin;
  }
  throw new Error('clang not found. Install LLVM with wasm32 target support.');
}

function buildOne(clang, outFile, extraFlags) {
  const args = [
    '--target=wasm32',
    '-O3',
    '-fno-builtin',
    '-nostdlib',
    ...extraFlags,
    '-Wl,--no-entry',
    '-Wl,--export-dynamic',
    '-Wl,--strip-all',
    '-o',
    outFile,
    SRC,
  ];
  execFileSync(clang, args, { stdio: 'inherit' });
  const bytes = fs.readFileSync(outFile);
  const mod = new WebAssembly.Module(bytes);
  const exports = WebAssembly.Module.exports(mod).map((e) => e.name);
  console.log(`[build] ${path.basename(outFile)}: ${bytes.length} B | exports: ${exports.join(', ')}`);
}

fs.mkdirSync(DIST, { recursive: true });
const clang = findClang();
buildOne(clang, path.join(DIST, 'microbot-simd.wasm'), ['-msimd128']);
buildOne(clang, path.join(DIST, 'microbot-scalar.wasm'), []);
