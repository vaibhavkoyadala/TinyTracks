const { app, BrowserWindow, ipcMain, dialog, clipboard, screen } = require('electron');
const { spawn } = require('node:child_process');
const crypto = require('node:crypto');
const fs = require('node:fs');
const net = require('node:net');
const path = require('node:path');
const { startBrowserControl } = require('./browser_control');
const browserTabs = require('./browser_tabs');
const terminal = require('./terminal');
const torrents = require('./torrents');
const { createAssistant, watchFnKey, requestMicrophone } = require('./assistant');
const { createAgent } = require('./agent');
const computer = require('./window_driver');
const computerAgent = require('./computer_agent');
const { createLogger } = require('./logger');

const isPackaged = app.isPackaged;
// In dev, python/ sits next to electron/. When packaged, extraResources copies it to resources/python.
const pythonRoot = isPackaged
  ? path.join(process.resourcesPath, 'python')
  : path.join(__dirname, '..', 'python');

// Shared secret between Electron and the Python server. Only the main process knows it;
// the renderer reaches the API through IPC, so it never sees the token.
const apiToken = crypto.randomBytes(32).toString('hex');

// Where the database and model weights live. A packaged app's resources folder is read-only
// and replaced on update, so user data goes to the per-user app data folder instead.
function dataDir() {
  return isPackaged ? path.join(app.getPath('userData'), 'data') : path.join(pythonRoot, 'data');
}

let pyProc = null;
let apiBase = null;
let backendReady = false;
let backendError = null;
let quitting = false;
let browserControl = null;
let fnKey = null;
let mainWindow = null;
let overlay = null;
const log = createLogger(dataDir());

// Anything that escapes a handler lands in the log instead of vanishing.
process.on('uncaughtException', (err) => log.error('main', `uncaught exception: ${err.stack || err}`));
process.on('unhandledRejection', (reason) => log.error('main', `unhandled rejection: ${reason && reason.stack || reason}`));

function resolvePython() {
  const candidates =
    process.platform === 'win32'
      ? [path.join(pythonRoot, 'venv', 'Scripts', 'python.exe'), path.join(pythonRoot, 'python.exe')]
      : [path.join(pythonRoot, 'venv', 'bin', 'python3'), path.join(pythonRoot, 'bin', 'python3')];
  const found = candidates.find((p) => fs.existsSync(p));
  if (!found) {
    throw new Error(`Python runtime not found. Looked in:\n${candidates.join('\n')}`);
  }
  return found;
}

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

async function startBackend() {
  const port = await freePort();
  apiBase = `http://127.0.0.1:${port}`;
  const script = path.join(pythonRoot, 'scripts', 'worker.py');

  log.info('backend', `starting ${resolvePython()} on port ${port}`);
  pyProc = spawn(
    resolvePython(),
    [script, '--host', '127.0.0.1', '--port', String(port)],
    {
      env: {
        ...process.env,
        TINYTRACKS_TOKEN: apiToken,
        TINYTRACKS_DATA_DIR: dataDir(),
        PYTHONUNBUFFERED: '1',
        // The packaged app has no venv: its dependencies are shipped as python/site-packages.
        // Isolate from the user's own Python packages so only the bundled ones load.
        ...(isPackaged ? { PYTHONNOUSERSITE: '1', PYTHONPATH: path.join(pythonRoot, 'site-packages') } : {}),
      },
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );

  pyProc.stdout.on('data', (d) => process.stdout.write(`[python] ${d}`));
  pyProc.stderr.on('data', (d) => process.stderr.write(`[python] ${d}`));

  pyProc.on('exit', (code, signal) => {
    backendReady = false;
    pyProc = null;
    log.info('backend', `python exited (code ${code}, signal ${signal}, quitting ${quitting})`);
    if (quitting) return;
    backendError = `Python server exited (code ${code}, signal ${signal})`;
    dialog.showErrorBox('Backend stopped', backendError);
  });

  await waitForHealth(60_000);
  backendReady = true;
  log.info('backend', 'ready');
}

async function waitForHealth(timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!pyProc) throw new Error('Python server failed to start');
    try {
      const res = await fetch(`${apiBase}/api/health`, {
        headers: { 'X-TinyTracks-Token': apiToken },
      });
      if (res.ok) return;
    } catch {
      // not listening yet
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error('Timed out waiting for the Python server');
}

// Calls the Python server's internal /api routes. Only the main process can do this.
async function callBackend(method, apiPath, body) {
  if (!backendReady) throw new Error(backendError || 'Backend is not ready yet');
  if (typeof apiPath !== 'string' || !apiPath.startsWith('/api/')) {
    throw new Error('Only /api/* paths are allowed');
  }
  const started = Date.now();
  const timed = /^\/api\/models\/[^/]+\/(load|play)$/.test(apiPath);
  if (timed) log.info('timing', `${method} ${apiPath} request sent`);
  const res = await fetch(`${apiBase}${apiPath}`, {
    method: method || 'GET',
    headers: {
      'X-TinyTracks-Token': apiToken,
      ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = data && data.detail ? data.detail : res.statusText;
    throw new Error(`${res.status}: ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`);
  }
  if (timed) log.info('timing', `${method} ${apiPath} status=${res.status} server_ms=${Date.now() - started}`);
  return data;
}

const assistant = createAssistant({ callBackend, log });
const agent = createAgent({ callBackend, assistant, log });

const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const IMAGE_TYPES = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp' };

// The user picks an image; the agent can read it with the vision model. Returns a data URL.
async function pickImage() {
  const result = await dialog.showOpenDialog(mainWindow, {
    title: 'Attach an image',
    properties: ['openFile'],
    filters: [{ name: 'Images', extensions: Object.keys(IMAGE_TYPES) }],
  });
  if (result.canceled || result.filePaths.length === 0) return null;
  const file = result.filePaths[0];
  const ext = path.extname(file).slice(1).toLowerCase();
  const stat = fs.statSync(file);
  if (stat.size > MAX_IMAGE_BYTES) throw new Error('That image is larger than 8 MB.');
  const data = fs.readFileSync(file).toString('base64');
  log.info('chat', `image attached bytes=${stat.size} type=${IMAGE_TYPES[ext]}`);
  return { name: path.basename(file), dataUrl: `data:${IMAGE_TYPES[ext]};base64,${data}` };
}

function registerIpc() {
  ipcMain.handle('backend:status', () => ({
    ready: backendReady,
    error: backendError,
  }));

  ipcMain.handle('backend:request', (_event, { method, path: apiPath, body }) =>
    callBackend(method, apiPath, body),
  );

  // OpenAPI specs bundled with the app (renderer/openapi, written by python/scripts/export_openapi.py).
  // Only these names can be read.
  const OPENAPI_SPECS = ['internal', 'openai'];
  ipcMain.handle('openapi:get', (_event, name) => {
    if (!OPENAPI_SPECS.includes(name)) throw new Error(`Unknown API spec: ${name}`);
    const file = path.join(__dirname, '..', 'renderer', 'openapi', `${name}.json`);
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  });

  // Called on every refresh, including before the backend is up, so it reports instead of throwing.
  // The renderer's own log lines (recording, transcription, errors) go to the same file.
  ipcMain.on('log:write', (_event, { level, scope, message }) => {
    const text = String(message).slice(0, 2000);
    const s = `renderer:${String(scope).slice(0, 40)}`;
    if (level === 'error') log.error(s, text);
    else if (level === 'warn') log.warn(s, text);
    else log.info(s, text);
  });

  ipcMain.handle('dictation:deliver', (_event, { text }) => {
    const where = deliverDictation(String(text || ''));
    log.info('dictation', `delivered to ${where} chars=${String(text || '').length}`);
    return where;
  });
  ipcMain.handle('overlay:hide', () => hideOverlay());

  // Browser pane tabs: the renderer sends commands, and tab state comes back on 'browser:event'.
  ipcMain.on('browser:command', (event, message) => browserTabs.handleCommand(event, message));
  // Terminal tabs: keystrokes and sizes in, output on 'terminal:event'.
  ipcMain.on('terminal:command', (event, message) => terminal.handleCommand(event, message));

  // Torrents: share a folder or download one from a magnet link. See electron/torrents.js.
  ipcMain.handle('torrents:list', () => torrents.list());
  ipcMain.handle('torrents:share', () => torrents.share());
  ipcMain.handle('torrents:add', (_event, { magnet }) => torrents.add(magnet));
  ipcMain.handle('torrents:select', (_event, { infoHash, index, selected }) =>
    torrents.selectFile(infoHash, index, Boolean(selected)),
  );
  ipcMain.handle('torrents:remove', (_event, { infoHash }) => torrents.remove(infoHash));

  ipcMain.handle('assistant:status', async () => {
    try {
      return await assistant.status();
    } catch (err) {
      return { chat: null, transcription: null, error: err.message };
    }
  });
  // Runs the agent loop: the model may call tools on the server, then it answers.
  ipcMain.handle('assistant:chat', (_event, { messages, attachment, modelId }) => {
    if (!Array.isArray(messages) || messages.length === 0) throw new Error('No messages to send.');
    if (attachment !== null && attachment !== undefined && !(typeof attachment === 'string' && attachment.startsWith('data:image/'))) {
      throw new Error('The attachment must be an image.');
    }
    return agent.run({
      messages: messages.map((m) => ({ role: String(m.role), content: String(m.content) })),
      attachment: attachment || null,
      modelId: typeof modelId === 'string' && modelId ? modelId : null,
    });
  });
  // Computer use: the vision model drives the mouse and keyboard, after the user allows the run.
  let computerStop = false;
  // The image the vision model was last shown, for checking what it sees. Overwritten each step, kept in the
  // app's data folder only (it shows the TinyTracks window, nothing else).
  function saveLastScreenshot(dataUrl) {
    try {
      const dir = path.join(dataDir(), 'computer');
      fs.mkdirSync(dir, { recursive: true });
      fs.writeFileSync(path.join(dir, 'last-screenshot.png'), Buffer.from(dataUrl.split(',')[1], 'base64'));
    } catch (err) {
      log.warn('computer', `could not save the screenshot: ${err.message}`);
    }
  }
  // The agent only ever sees and drives the TinyTracks window.
  const targetWindow = () => {
    if (!mainWindow || mainWindow.isDestroyed()) throw new Error('The TinyTracks window is not open.');
    return mainWindow;
  };
  ipcMain.handle('assistant:computer', async (_event, { messages }) => {
    if (!Array.isArray(messages) || messages.length === 0) throw new Error('No messages to send.');
    computerStop = false;
    await computer.prepare(targetWindow());
    return computerAgent.run({
      messages: messages.map((m) => ({ role: String(m.role), content: String(m.content) })),
      screenshot: async () => {
        const shot = await computer.screenshot(targetWindow());
        saveLastScreenshot(shot.dataUrl);
        return shot;
      },
      vision: (msgs) => assistant.visionChat(msgs),
      progress: (text) => {
        const win = mainWindow;
        if (win && !win.isDestroyed()) win.webContents.send('computer:progress', text);
      },
      perform: (action, point) => computer.perform(targetWindow(), action, point),
      confirm: async (goal) => {
        const opts = {
          type: 'warning',
          buttons: ['Allow', 'Cancel'],
          defaultId: 1,
          cancelId: 1,
          message: 'Let TinyTracks control the mouse and keyboard?',
          detail: `Goal: ${goal}\n\nIt takes up to ${computerAgent.MAX_ACTIONS} actions inside the TinyTracks window. Press Stop in the chat to end it early.`,
        };
        const parent = mainWindow && !mainWindow.isDestroyed() ? mainWindow : null;
        const { response } = parent ? await dialog.showMessageBox(parent, opts) : await dialog.showMessageBox(opts);
        return response === 0;
      },
      isStopped: () => computerStop,
      log,
    });
  });
  ipcMain.handle('assistant:computer-stop', () => {
    computerStop = true;
  });
  // The Logs tab: returns the log text after `offset` (a byte position from the last read).
  // The first read starts near the end of the file. A read after rotation starts again from 0.
  ipcMain.handle('logs:read', (_event, { offset } = {}) => {
    const file = log.file;
    let size = 0;
    try {
      size = fs.statSync(file).size;
    } catch {
      return { text: '', offset: 0, reset: false };
    }
    const first = !Number.isInteger(offset) || offset < 0;
    let start = first ? Math.max(0, size - 64 * 1024) : offset;
    let reset = false;
    if (start > size) {
      start = 0;
      reset = true;
    }
    const len = Math.min(size - start, 512 * 1024);
    const buf = Buffer.alloc(len);
    if (len > 0) {
      const fd = fs.openSync(file, 'r');
      try {
        fs.readSync(fd, buf, 0, len, start);
      } finally {
        fs.closeSync(fd);
      }
    }
    // Only complete lines: a line still being written waits for the next read.
    let end = buf.lastIndexOf(0x0a) + 1;
    if (end === 0) return { text: '', offset: start, reset };
    let text = buf.subarray(0, end).toString('utf8');
    // The first read may begin mid-line; drop that fragment.
    if (first && start > 0) {
      const nl = text.indexOf('\n');
      text = nl >= 0 ? text.slice(nl + 1) : '';
    }
    return { text, offset: start + end, reset };
  });
  ipcMain.handle('chat:pick-image', () => pickImage());
  // The renderer sends the recorded WAV as an ArrayBuffer (structured clone).
  // Realtime transcription while Fn is held. Partial words go back to the sender (the overlay).
  ipcMain.handle('assistant:stream-start', (event) =>
    assistant.startStream((text) => {
      if (!event.sender.isDestroyed()) event.sender.send('dictation:partial', text);
    }),
  );
  ipcMain.on('assistant:stream-audio', (_event, pcm) => assistant.streamAudio(Buffer.from(pcm)));
  ipcMain.handle('assistant:stream-finish', () => assistant.finishStream());
  ipcMain.handle('assistant:stream-cancel', () => assistant.cancelStream());
  ipcMain.handle('assistant:transcribe', (_event, wav) => {
    if (!(wav instanceof ArrayBuffer) || wav.byteLength === 0) throw new Error('No audio was recorded.');
    return assistant.transcribe(wav);
  });
}

// Fn key → the overlay pill, which records. The overlay is shown for the whole press.
function startFnKeyWatch() {
  fnKey = watchFnKey({
    log,
    onEvent: (event) => {
      if (event.type === 'error') log.error('fn-key', event.message);
      else log.info('fn-key', event.type);
      if (event.type === 'down') showOverlay();
      if (overlay && !overlay.isDestroyed()) overlay.webContents.send('fn-key', event);
      if (event.type === 'error' && mainWindow && !mainWindow.isDestroyed()) {
        mainWindow.webContents.send('fn-key', event);
      }
    },
  });
}

// The pill at the bottom of the screen. It never takes focus, so the app you are typing in keeps it.
function createOverlay() {
  overlay = new BrowserWindow({
    width: 300,
    height: 64,
    frame: false,
    transparent: true,
    resizable: false,
    movable: false,
    focusable: false,
    skipTaskbar: true,
    hasShadow: false,
    alwaysOnTop: true,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      // Recording must keep running while another app is in front.
      backgroundThrottling: false,
    },
  });
  overlay.setAlwaysOnTop(true, 'screen-saver');
  overlay.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  overlay.loadFile(path.join(__dirname, '..', 'renderer', 'overlay.html'));
  watchProcesses(overlay);
}

function showOverlay() {
  if (!overlay || overlay.isDestroyed()) return;
  const area = screen.getPrimaryDisplay().workArea;
  const [w, h] = overlay.getSize();
  overlay.setBounds({
    x: Math.round(area.x + (area.width - w) / 2),
    y: Math.round(area.y + area.height - h - 36),
    width: w,
    height: h,
  });
  overlay.showInactive();
}

function hideOverlay() {
  if (overlay && !overlay.isDestroyed()) overlay.hide();
}

// Text from a finished dictation. If TinyTracks is the active app, it goes into the chat box.
// Otherwise it is pasted into whatever app has focus: the clipboard is set, Cmd+V is pressed,
// and the previous clipboard text is put back afterwards.
function deliverDictation(text) {
  const focused = BrowserWindow.getFocusedWindow();
  if (focused && focused === mainWindow) {
    mainWindow.webContents.send('dictation', text);
    return 'chat';
  }
  if (!fnKey) throw new Error('The Fn key helper is not running, so the text cannot be pasted.');
  const previous = clipboard.readText();
  clipboard.writeText(text);
  fnKey.paste();
  setTimeout(() => {
    if (clipboard.readText() === text) clipboard.writeText(previous);
  }, 600);
  return 'paste';
}

// Crashes and hangs of the window or its processes. A crash here is the most useful thing to find.
function watchProcesses(win) {
  const wc = win.webContents;
  wc.on('render-process-gone', (_e, details) =>
    log.error('window', `renderer process gone: reason=${details.reason} exitCode=${details.exitCode}`));
  wc.on('unresponsive', () => log.warn('window', 'renderer is unresponsive'));
  wc.on('responsive', () => log.info('window', 'renderer responsive again'));
  wc.on('did-fail-load', (_e, code, desc, url) => log.error('window', `load failed ${code} ${desc} ${url}`));
  wc.on('console-message', (event, ...args) => {
    // Electron 33 passes (event, level, message, line, sourceId); newer versions pass an object.
    const details = event && typeof event === 'object' && 'message' in event ? event : null;
    const level = details ? details.level : args[0];
    const message = details ? details.message : args[1];
    const source = details ? details.sourceId : args[3];
    const levelName = { 0: 'debug', 1: 'info', 2: 'warn', 3: 'error' }[level] || String(level);
    const scope = `console:${levelName}`;
    const text = `${message} (${source || ''})`;
    if (levelName === 'error') log.error(scope, text);
    else if (levelName === 'warn') log.warn(scope, text);
    else log.debug(scope, text);
  });
  app.on('child-process-gone', (_e, details) =>
    log.error('process', `${details.type} process gone: reason=${details.reason} exitCode=${details.exitCode} name=${details.name || ''}`));
}

function createWindow() {
  const win = (mainWindow = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 900,
    minHeight: 560,
    backgroundColor: '#141414',
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  }));
  browserTabs.init(win);
  terminal.init(win);
  // Show the window once it has content. A fallback timer shows it anyway, so a stalled page
  // cannot leave the app running with no visible window.
  let shown = false;
  const show = (why) => {
    if (shown || win.isDestroyed()) return;
    shown = true;
    log.info('window', `showing (${why})`);
    win.show();
    win.focus();
  };
  win.once('ready-to-show', () => show('ready-to-show'));
  setTimeout(() => show('fallback timer'), 3000);
  watchProcesses(win);
  win.loadFile(path.join(__dirname, '..', 'renderer', 'index.html'));
}

app.whenReady().then(async () => {
  log.info('app', `started ${app.getVersion()} packaged=${isPackaged} platform=${process.platform} electron=${process.versions.electron}`);
  log.info('app', `log file ${log.file}`);
  registerIpc();
  torrents.init({ downloadsPath: path.join(app.getPath('downloads'), 'TinyTracks'), logger: log });
  createWindow();
  createOverlay();
  requestMicrophone();
  startFnKeyWatch();
  try {
    browserControl = startBrowserControl(dataDir());
  } catch (err) {
    console.error('[browser-control] failed to start:', err);
  }
  try {
    await startBackend();
  } catch (err) {
    backendError = err.message;
    dialog.showErrorBox('Backend failed to start', backendError);
  }
});

app.on('window-all-closed', () => {
  app.quit();
});

app.on('before-quit', () => {
  quitting = true;
  if (browserControl) browserControl.stop();
  terminal.killAll();
  torrents.killAll();
  if (fnKey) fnKey.stop();
  if (pyProc) pyProc.kill();
});
