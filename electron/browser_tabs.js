// Browser pane tabs. Each tab is a WebContentsView owned by the main process. The view is a native
// layer placed over the renderer's browser area; the renderer reports where that area is, and this
// module keeps the active view on it. (A <webview> element never picked up the height of its
// container, so pages rendered at a fraction of the pane.)
//
// The renderer drives tabs with fire-and-forget commands on 'browser:command' and gets state back
// on 'browser:event'. Tab ids are chosen by the renderer.

const { WebContentsView } = require('electron');

const PARTITION = 'persist:browser'; // same cookie jar as before, so sign-ins survive a restart

// Same rule everywhere: http(s) and about:blank only.
function allowedUrl(url) {
  return typeof url === 'string' && (url === 'about:blank' || /^https?:\/\//i.test(url));
}

let win = null;
const tabs = new Map(); // renderer tab id -> { view, contents }
let activeId = null;
let bounds = null; // { x, y, width, height } in window content coordinates
let covered = false; // the Menu page covers the browser; native views draw above HTML, so hide them

function send(payload) {
  if (win && !win.isDestroyed()) win.webContents.send('browser:event', payload);
}

// Shows the active tab on the reported area, and removes every other view from the window.
function layout() {
  if (!win || win.isDestroyed()) return;
  const content = win.contentView;
  const attached = new Set(content.children);
  for (const [id, tab] of tabs) {
    const show = !covered && id === activeId && bounds;
    if (show) {
      if (!attached.has(tab.view)) content.addChildView(tab.view);
      tab.view.setBounds(bounds);
      // A static page does not repaint after its view is resized, so only its old top part stays
      // on screen. Ask for a new frame at the new size.
      tab.contents.invalidate();
    } else if (attached.has(tab.view)) {
      content.removeChildView(tab.view);
    }
  }
}

function create(id, url) {
  if (tabs.has(id)) return;
  const view = new WebContentsView({
    webPreferences: {
      partition: PARTITION,
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      // No preload: web pages get no bridge to the app.
    },
  });
  const contents = view.webContents;
  tabs.set(id, { view, contents });

  const history = contents.navigationHistory;
  const state = () => ({ canGoBack: history.canGoBack(), canGoForward: history.canGoForward() });
  const emit = (fields) => send({ id, ...state(), ...fields });

  contents.on('page-title-updated', (_event, title) => emit({ type: 'title', title: title || contents.getURL() }));
  contents.on('did-navigate', (_event, url) => emit({ type: 'navigate', url }));
  contents.on('did-navigate-in-page', (_event, url, isMainFrame) => {
    if (isMainFrame) emit({ type: 'navigate', url });
  });
  contents.on('did-start-loading', () => emit({ type: 'loading', loading: true }));
  contents.on('did-stop-loading', () => emit({ type: 'loading', loading: false }));
  contents.on('did-fail-load', (_event, errorCode, errorDescription, _url, isMainFrame) => {
    if (errorCode === -3 || !isMainFrame) return; // -3 = aborted, e.g. the user navigated away
    emit({ type: 'error', error: errorDescription });
  });

  // Only http(s) and about:blank may load, including redirects, the same as the address bar.
  const guard = (event, url) => {
    if (!allowedUrl(url)) event.preventDefault();
  };
  contents.on('will-navigate', guard);
  contents.on('will-redirect', guard);
  // Links that open a new window become new tabs in this pane.
  contents.setWindowOpenHandler(({ url }) => {
    if (allowedUrl(url)) send({ id, type: 'open', url });
    return { action: 'deny' };
  });

  if (url && url !== 'about:blank') contents.loadURL(url).catch(() => {});
}

function close(id) {
  const tab = tabs.get(id);
  if (!tab) return;
  if (activeId === id) activeId = null;
  tabs.delete(id);
  // layout() only sees tracked tabs, so take this view off the window here.
  if (win && !win.isDestroyed() && win.contentView.children.includes(tab.view)) {
    win.contentView.removeChildView(tab.view);
  }
  if (!tab.contents.isDestroyed()) tab.contents.close();
}

// Commands from the renderer. Unknown or malformed commands are ignored.
const commands = {
  create: ({ id, url }) => create(id, url),
  activate: ({ id }) => {
    if (!tabs.has(id)) return;
    activeId = id;
    layout();
  },
  close: ({ id }) => close(id),
  navigate: ({ id, url }) => {
    const tab = tabs.get(id);
    if (tab && allowedUrl(url)) tab.contents.loadURL(url).catch(() => {});
  },
  back: ({ id }) => {
    const tab = tabs.get(id);
    if (tab && tab.contents.navigationHistory.canGoBack()) tab.contents.navigationHistory.goBack();
  },
  forward: ({ id }) => {
    const tab = tabs.get(id);
    if (tab && tab.contents.navigationHistory.canGoForward()) tab.contents.navigationHistory.goForward();
  },
  reload: ({ id }) => {
    const tab = tabs.get(id);
    if (tab) tab.contents.reload();
  },
  bounds: ({ rect }) => {
    if (!rect || ![rect.x, rect.y, rect.width, rect.height].every(Number.isFinite)) return;
    bounds = {
      x: Math.round(rect.x),
      y: Math.round(rect.y),
      width: Math.max(0, Math.round(rect.width)),
      height: Math.max(0, Math.round(rect.height)),
    };
    layout();
  },
  covered: ({ covered: value }) => {
    covered = Boolean(value);
    layout();
  },
};

// Attaches the tab system to the main window. Must be called before the renderer sends commands.
function init(mainWindow) {
  win = mainWindow;
}

function handleCommand(event, message) {
  if (!win || win.isDestroyed() || event.sender !== win.webContents) return;
  if (!message || typeof message !== 'object') return;
  const run = commands[message.op];
  if (run) run(message);
}

// Every open tab's page, for the browser control endpoint.
function allContents() {
  return [...tabs.values()].map((t) => t.contents).filter((c) => !c.isDestroyed());
}

module.exports = { init, handleCommand, allContents };
