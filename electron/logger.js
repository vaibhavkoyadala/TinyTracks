// File logger for the Electron main process and, through IPC, the renderer.
//
// Writes one line per event to <dataDir>/logs/tinytracks.log and mirrors it to the terminal.
// The file is rotated to tinytracks.log.1 when it passes 5 MB, so it cannot grow without limit.
// Nothing logged here contains audio or chat text; only sizes, durations, ids and errors.

const fs = require('node:fs');
const path = require('node:path');

const MAX_BYTES = 5 * 1024 * 1024;

function createLogger(dataDir) {
  const dir = path.join(dataDir, 'logs');
  const file = path.join(dir, 'tinytracks.log');
  let ready = false;

  function ensureDir() {
    if (ready) return true;
    try {
      fs.mkdirSync(dir, { recursive: true });
      ready = true;
    } catch (err) {
      console.error('[log] cannot create log folder:', err.message);
    }
    return ready;
  }

  function rotateIfLarge() {
    try {
      if (fs.statSync(file).size > MAX_BYTES) fs.renameSync(file, `${file}.1`);
    } catch {
      // no file yet, or it cannot be rotated: keep appending
    }
  }

  function write(level, scope, message) {
    const line = `${new Date().toISOString()} ${level.padEnd(5)} [${scope}] ${message}`;
    (level === 'ERROR' || level === 'WARN' ? console.error : console.log)(line);
    if (!ensureDir()) return;
    try {
      rotateIfLarge();
      fs.appendFileSync(file, `${line}\n`);
    } catch (err) {
      console.error('[log] write failed:', err.message);
    }
  }

  return {
    file,
    info: (scope, message) => write('INFO', scope, message),
    warn: (scope, message) => write('WARN', scope, message),
    error: (scope, message) => write('ERROR', scope, message),
    debug: (scope, message) => write('DEBUG', scope, message),
  };
}

module.exports = { createLogger };
