// Builds the Fn-key helper (electron/fn_key.swift) as a universal macOS binary at build/bin/.
// Runs before `npm start` and `npm run dist`. electron-builder copies build/bin into the app
// bundle (Contents/Resources/bin), so the app only ever launches a binary that was built and
// signed with it. Nothing is compiled on the user's machine.
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

if (process.platform !== 'darwin') {
  console.log('compile-fn-helper: skipped (macOS only)');
  process.exit(0);
}

const root = path.join(__dirname, '..');
const source = path.join(root, 'electron', 'fn_key.swift');
const outDir = path.join(__dirname, 'bin');
const output = path.join(outDir, 'tinytracks-fn-key');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'tt-fn-'));

fs.mkdirSync(outDir, { recursive: true });
const parts = [];
for (const arch of ['arm64', 'x86_64']) {
  const out = path.join(tmp, `fn-${arch}`);
  execFileSync('swiftc', ['-O', '-target', `${arch}-apple-macos11`, source, '-o', out], { stdio: 'inherit' });
  parts.push(out);
}
execFileSync('lipo', ['-create', ...parts, '-output', output], { stdio: 'inherit' });
fs.chmodSync(output, 0o755);
fs.rmSync(tmp, { recursive: true, force: true });
console.log(`compile-fn-helper: wrote ${path.relative(root, output)}`);
