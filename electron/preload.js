const { contextBridge, ipcRenderer } = require('electron');

// The only surface the web page gets: the internal API, status, the chat and speech calls, and the Fn key.
// Nothing here exposes the API token or the model server's key.
// The browser pane's tabs are native views owned by the main process (electron/browser_tabs.js).
contextBridge.exposeInMainWorld('browser', {
  command: (message) => ipcRenderer.send('browser:command', message),
  onEvent: (onEvent) => {
    const listener = (_event, data) => onEvent(data);
    ipcRenderer.on('browser:event', listener);
    return () => ipcRenderer.removeListener('browser:event', listener);
  },
});

// Terminal tabs: one shell per tab, run by electron/terminal.js.
contextBridge.exposeInMainWorld('terminal', {
  command: (message) => ipcRenderer.send('terminal:command', message),
  onEvent: (onEvent) => {
    const listener = (_event, data) => onEvent(data);
    ipcRenderer.on('terminal:event', listener);
    return () => ipcRenderer.removeListener('terminal:event', listener);
  },
});

contextBridge.exposeInMainWorld('backend', {
  status: () => ipcRenderer.invoke('backend:status'),
  request: (method, path, body) => ipcRenderer.invoke('backend:request', { method, path, body }),
});

contextBridge.exposeInMainWorld('assistant', {
  status: () => ipcRenderer.invoke('assistant:status'),
  chat: (messages, attachment = null, modelId = null) => ipcRenderer.invoke('assistant:chat', { messages, attachment, modelId }),
  pickImage: () => ipcRenderer.invoke('chat:pick-image'),
  transcribe: (wav) => ipcRenderer.invoke('assistant:transcribe', wav),
  // Pasted or chat-bound transcript: deliver(text) sends it where the user is working.
  deliver: (text) => ipcRenderer.invoke('dictation:deliver', { text }),
  hideOverlay: () => ipcRenderer.invoke('overlay:hide'),
  onDictation: (onText) => {
    const listener = (_event, text) => onText(text);
    ipcRenderer.on('dictation', listener);
    return () => ipcRenderer.removeListener('dictation', listener);
  },
  // Calls onEvent({ type: 'down' | 'up' } | { type: 'error', message }) for the Fn key.
  onFnKey: (onEvent) => {
    const listener = (_event, data) => onEvent(data);
    ipcRenderer.on('fn-key', listener);
    return () => ipcRenderer.removeListener('fn-key', listener);
  },
});

// Renderer logs go to the app's log file (see electron/logger.js). Fire-and-forget.
contextBridge.exposeInMainWorld('logger', {
  write: (level, scope, message) => ipcRenderer.send('log:write', { level, scope, message }),
});
