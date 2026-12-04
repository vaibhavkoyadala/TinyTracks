// Terminal tabs. Each tab is one shell (the user's $SHELL) run with node-pty in the main process.
// The renderer draws it with xterm.js: it sends keystrokes and sizes on 'terminal:command' and gets
// output on 'terminal:event'. Tab ids are chosen by the renderer. The shell runs as the user, with
// their environment, the same as any terminal app.

const os = require('os');
const pty = require('node-pty');

let win = null;
const sessions = new Map(); // renderer tab id -> pty process

function send(payload) {
  if (win && !win.isDestroyed()) win.webContents.send('terminal:event', payload);
}

function size(value, fallback) {
  const n = Math.round(Number(value));
  return Number.isFinite(n) && n >= 1 && n <= 500 ? n : fallback;
}

function create({ id, cols, rows }) {
  if (sessions.has(id)) return;
  const shell = process.env.SHELL || '/bin/zsh';
  const proc = pty.spawn(shell, ['-l'], {
    name: 'xterm-256color',
    cols: size(cols, 80),
    rows: size(rows, 24),
    cwd: os.homedir(),
    env: { ...process.env, TERM: 'xterm-256color' },
  });
  sessions.set(id, proc);
  proc.onData((data) => send({ id, type: 'data', data }));
  proc.onExit(({ exitCode }) => {
    if (sessions.get(id) === proc) sessions.delete(id);
    send({ id, type: 'exit', code: exitCode });
  });
}

const commands = {
  create,
  input: ({ id, data }) => {
    const proc = sessions.get(id);
    if (proc && typeof data === 'string') proc.write(data);
  },
  resize: ({ id, cols, rows }) => {
    const proc = sessions.get(id);
    if (proc) proc.resize(size(cols, 80), size(rows, 24));
  },
  close: ({ id }) => {
    const proc = sessions.get(id);
    if (!proc) return;
    sessions.delete(id);
    proc.kill();
  },
};

// Attaches to the main window. Must be called before the renderer sends commands.
function init(mainWindow) {
  win = mainWindow;
}

// Only the main window's own page may drive a shell. Unknown or malformed commands are ignored.
function handleCommand(event, message) {
  if (!win || win.isDestroyed() || event.sender !== win.webContents) return;
  if (!message || typeof message !== 'object') return;
  const run = commands[message.op];
  if (run) run(message);
}

function killAll() {
  for (const proc of sessions.values()) proc.kill();
  sessions.clear();
}

module.exports = { init, handleCommand, killAll };
