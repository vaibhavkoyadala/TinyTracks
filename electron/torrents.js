// Torrent sharing: share a folder with a friend, or download a folder someone shared with you.
// Runs in the main process with webtorrent. The renderer sends only magnet links, info hashes and
// file indexes. Folders to share are chosen with a native dialog here, never taken from the page.
//
// Shares and downloads last only while the app is running. Files stay where they were saved.

const fs = require('node:fs');
const path = require('node:path');
const WebTorrent = require('webtorrent');

const INFO_HASH = /^[0-9a-f]{40}$/;
const MAGNET_HASH = /xt=urn:btih:([0-9a-fA-F]{40})\b/;

let client = null;
let downloadDir = null;
let log = null;
const shared = new Set(); // info hashes of folders this app is seeding
const deselected = new Map(); // info hash -> Set of file indexes the user turned off

// Called once from main.js. downloadDir is where magnet downloads are saved.
function init({ downloadsPath, logger }) {
  downloadDir = downloadsPath;
  log = logger;
}

function getClient() {
  if (!client) {
    client = new WebTorrent();
    client.on('error', (err) => log && log.error('torrent', `client error: ${err.message}`));
  }
  return client;
}

function findTorrent(infoHash) {
  if (typeof infoHash !== 'string' || !INFO_HASH.test(infoHash)) throw new Error('That is not a torrent id.');
  const t = getClient().torrents.find((x) => x.infoHash === infoHash);
  if (!t) throw new Error('That torrent is not open.');
  return t;
}

function describeFiles(t, off) {
  if (!t.ready || !t.files) return [];
  return t.files.map((f, index) => ({
    index,
    path: f.path,
    length: f.length,
    progress: f.progress,
    selected: !off.has(index),
  }));
}

function describe(t) {
  const off = deselected.get(t.infoHash) || new Set();
  let state;
  if (!t.ready) state = 'metadata';
  else if (t.done) state = shared.has(t.infoHash) ? 'sharing' : 'done';
  else state = 'downloading';
  return {
    infoHash: t.infoHash,
    name: t.name || '(fetching info)',
    magnet: t.magnetURI,
    state,
    progress: t.progress,
    length: t.length || 0,
    peers: t.numPeers,
    downloadSpeed: t.downloadSpeed,
    uploadSpeed: t.uploadSpeed,
    savePath: t.ready ? path.join(t.path, t.name) : null,
    files: describeFiles(t, off),
  };
}

function list() {
  return getClient().torrents.map(describe);
}

// Opens a folder the user picked, and seeds it. Resolves with the new torrent, or null if cancelled.
async function share() {
  const { dialog, BrowserWindow } = require('electron');
  const result = await dialog.showOpenDialog(BrowserWindow.getFocusedWindow(), {
    title: 'Choose a folder to share',
    properties: ['openDirectory'],
  });
  if (result.canceled || result.filePaths.length === 0) return null;
  const folder = result.filePaths[0];
  return new Promise((resolve, reject) => {
    try {
      getClient().seed(folder, {}, (t) => {
        shared.add(t.infoHash);
        log && log.info('torrent', `sharing folder infoHash=${t.infoHash} files=${t.files.length}`);
        resolve(describe(t));
      });
    } catch (err) {
      reject(err);
    }
  });
}

// Adds a magnet link. Metadata arrives from peers; all files download unless turned off.
function add(magnet) {
  if (typeof magnet !== 'string' || !magnet.trim().startsWith('magnet:?')) {
    throw new Error('Paste a magnet link (it starts with magnet:?).');
  }
  const text = magnet.trim();
  const match = MAGNET_HASH.exec(text);
  if (match) {
    const existing = getClient().torrents.find((x) => x.infoHash === match[1].toLowerCase());
    if (existing) return describe(existing);
  }
  fs.mkdirSync(downloadDir, { recursive: true });
  const t = getClient().add(text, { path: downloadDir });
  log && log.info('torrent', `added magnet infoHash=${match ? match[1].toLowerCase() : '?'}`);
  return describe(t);
}

// Turns one file on or off. A file that is off is not downloaded.
function selectFile(infoHash, index, selected) {
  const t = findTorrent(infoHash);
  if (!t.ready || !t.files || !Number.isInteger(index) || !t.files[index]) {
    throw new Error('That file is not available yet.');
  }
  const off = deselected.get(infoHash) || new Set();
  if (selected) {
    off.delete(index);
    t.files[index].select();
  } else {
    off.add(index);
    t.files[index].deselect();
  }
  deselected.set(infoHash, off);
  return describe(t);
}

// Stops the torrent. Files already saved are left in place.
function remove(infoHash) {
  const t = findTorrent(infoHash);
  shared.delete(infoHash);
  deselected.delete(infoHash);
  t.destroy();
  log && log.info('torrent', `removed infoHash=${infoHash}`);
}

function killAll() {
  if (client) client.destroy();
  client = null;
  shared.clear();
  deselected.clear();
}

module.exports = { init, list, share, add, selectFile, remove, killAll };
