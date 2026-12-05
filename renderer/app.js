const $ = (id) => document.getElementById(id);

// Small DOM helper. Server text always goes in via textContent, never innerHTML.
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'on') for (const [ev, fn] of Object.entries(v)) node.addEventListener(ev, fn);
    else if (k === 'disabled') node.disabled = Boolean(v);
    else if (k === 'value') node.value = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

const api = (method, path, body) => window.backend.request(method, path, body);

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  const units = ['KB', 'MB', 'GB'];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(v < 10 ? 2 : 1)} ${units[i]}`;
}

function formatWhen(epochSeconds) {
  return new Date(epochSeconds * 1000).toLocaleTimeString();
}

// ----- tabs ---------------------------------------------------------------------

let activeTab = 'models';

document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab;
    document.querySelectorAll('.tab').forEach((b) => {
      b.classList.toggle('active', b === btn);
      b.setAttribute('aria-selected', String(b === btn));
    });
    document.querySelectorAll('.tab-body').forEach((s) => {
      s.classList.toggle('active', s.id === `tab-${activeTab}`);
    });
    refreshActiveTab();
    if (activeTab === 'apispec') refreshApiSpec();
    if (activeTab === 'logs') startLogs(); else stopLogs();
    if (activeTab === 'torrents') startTorrents(); else stopTorrents();
  });
});

// ----- torrents -------------------------------------------------------------------------
// Share a folder with a friend, or download one from a magnet link (electron/torrents.js).
// Polls every second while the tab is open. Names and paths come from other people's peers,
// so they are only ever set as text.

const torrentClosed = new Set(); // info hashes whose file list is hidden; lists are open by default
let torrentTimer = null;

const TORRENT_STATES = { metadata: 'Getting file list', downloading: 'Downloading', done: 'Downloaded', sharing: 'Sharing' };

function startTorrents() {
  if (torrentTimer) return;
  refreshTorrents();
  torrentTimer = setInterval(refreshTorrents, 1000);
}

function stopTorrents() {
  if (torrentTimer) clearInterval(torrentTimer);
  torrentTimer = null;
}

function torrentMsg(text, isError = false) {
  const m = $('torrent-msg');
  m.textContent = text || '';
  m.className = isError ? 'msg error' : 'msg';
  m.hidden = !text;
}

async function refreshTorrents() {
  try {
    renderTorrents(await window.torrents.list());
  } catch (err) {
    torrentMsg(err.message, true);
  }
}

function renderTorrents(list) {
  $('torrent-empty').hidden = list.length > 0;
  $('torrent-list').replaceChildren(...list.map(torrentRow));
}

function torrentRow(t) {
  const open = !torrentClosed.has(t.infoHash);
  const stats = [
    TORRENT_STATES[t.state] || t.state,
    `${Math.round(t.progress * 100)}%`,
    `${t.peers} ${t.peers === 1 ? 'peer' : 'peers'}`,
    t.length ? formatBytes(t.length) : null,
  ].filter(Boolean).join(' · ');

  const copy = el('button', { type: 'button', class: 'text-btn', text: 'Copy link' });
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(t.magnet);
      copy.textContent = 'Copied';
    } catch {
      copy.textContent = 'Failed';
    }
    setTimeout(() => { copy.textContent = 'Copy link'; }, 1200);
  });

  const toggle = el('button', {
    type: 'button',
    class: 'text-btn',
    'aria-expanded': String(open),
    text: open ? '▾' : '▸',
    'aria-label': open ? 'Hide files' : 'Show files',
  });
  toggle.addEventListener('click', () => {
    if (open) torrentClosed.add(t.infoHash); else torrentClosed.delete(t.infoHash);
    refreshTorrents();
  });

  const remove = el('button', { type: 'button', class: 'text-btn', text: 'Remove' });
  remove.addEventListener('click', () => removeTorrent(t.infoHash));

  const children = [
    el('div', { class: 'torrent-head' },
      toggle,
      el('strong', { text: t.name }),
      el('span', { class: 'sub', text: stats }),
      el('span', { class: 'torrent-spacer' }),
      t.magnet ? copy : null,
      remove,
    ),
  ];
  if (t.savePath && (t.state === 'done' || t.state === 'sharing')) {
    children.push(el('p', { class: 'sub torrent-path', text: `Saved to ${t.savePath}` }));
  }
  if (open) {
    if (t.files.length) {
      children.push(el('ul', { class: 'torrent-files' }, ...t.files.map((f) => torrentFileRow(t, f))));
    } else {
      children.push(el('p', { class: 'sub', text: 'Waiting for the file list from peers…' }));
    }
  }
  return el('li', { class: 'torrent' }, ...children);
}

// One file in a torrent. Unchecking it stops that file from downloading.
function torrentFileRow(t, f) {
  const box = el('input', { type: 'checkbox', 'aria-label': `Download ${f.path}` });
  box.checked = f.selected;
  box.addEventListener('change', async () => {
    try {
      await window.torrents.selectFile(t.infoHash, f.index, box.checked);
      refreshTorrents();
    } catch (err) {
      torrentMsg(err.message, true);
      box.checked = !box.checked;
    }
  });
  const depth = f.path.split('/').length - 1;
  const li = el('li', { class: 'torrent-file' },
    box,
    el('span', { class: 'torrent-file-path', text: f.path.split('/').pop() }),
    el('span', { class: 'sub', text: `${formatBytes(f.length)} · ${Math.round(f.progress * 100)}%` }),
  );
  li.style.paddingLeft = `${depth * 18}px`;
  li.title = f.path;
  return li;
}

async function shareFolder() {
  try {
    const t = await window.torrents.share();
    if (t) torrentMsg(`Sharing ${t.name}. Send your friend the magnet link from the Copy link button.`);
    refreshTorrents();
  } catch (err) {
    torrentMsg(err.message, true);
  }
}

async function removeTorrent(infoHash) {
  try {
    await window.torrents.remove(infoHash);
    torrentClosed.delete(infoHash);
    torrentMsg('Stopped. Files already saved are still on disk.');
    refreshTorrents();
  } catch (err) {
    torrentMsg(err.message, true);
  }
}

$('torrent-share').addEventListener('click', shareFolder);
$('torrent-add-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const input = $('torrent-magnet');
  try {
    await window.torrents.add(input.value);
    input.value = '';
    torrentMsg('Downloading. Files appear once peers send the file list.');
    refreshTorrents();
  } catch (err) {
    torrentMsg(err.message, true);
  }
});

// ----- logs -----------------------------------------------------------------------------
// Reads the app log every second while the tab is open. Keeps the last 2000 lines.

const LOG_KEEP = 2000;
let logsOffset = null;   // byte position after the last read; null means "from near the end"
let logsLines = [];
let logsTimer = null;

function startLogs() {
  if (logsTimer) return;
  pollLogs();
  logsTimer = setInterval(pollLogs, 1000);
}

function stopLogs() {
  if (logsTimer) clearInterval(logsTimer);
  logsTimer = null;
}

async function pollLogs() {
  try {
    const r = await window.logs.read(logsOffset);
    if (r.reset) logsLines = [];
    logsOffset = r.offset;
    if (!r.text) return;
    logsLines.push(...r.text.split('\n').filter(Boolean));
    if (logsLines.length > LOG_KEEP) logsLines = logsLines.slice(-LOG_KEEP);
    renderLogs();
  } catch (err) {
    $('logs-out').textContent = `Could not read the log: ${err.message}`;
  }
}

function renderLogs() {
  const out = $('logs-out');
  const filter = $('logs-filter').value.trim().toLowerCase();
  const lines = filter ? logsLines.filter((l) => l.toLowerCase().includes(filter)) : logsLines;
  const atBottom = out.scrollTop + out.clientHeight >= out.scrollHeight - 24;
  out.textContent = lines.join('\n');
  $('logs-count').textContent = `${lines.length} line${lines.length === 1 ? '' : 's'}`;
  if (atBottom) out.scrollTop = out.scrollHeight;
}

$('logs-filter').addEventListener('input', renderLogs);

// ----- API spec -----------------------------------------------------------------------
// The OpenAPI documents are bundled with the app. They do not need the backend to be up.

let specName = 'internal';
const specCache = {};
const HTTP_METHODS = ['get', 'post', 'put', 'patch', 'delete'];

async function refreshApiSpec() {
  const out = $('apispec-out');
  try {
    if (!specCache[specName]) specCache[specName] = await window.openapi.get(specName);
    renderApiSpec(specCache[specName]);
  } catch (err) {
    out.replaceChildren(el('p', { class: 'msg error', text: `Could not read the API spec: ${err.message}` }));
  }
}

document.querySelectorAll('.spec-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    specName = btn.dataset.spec;
    document.querySelectorAll('.spec-btn').forEach((b) => b.classList.toggle('active', b === btn));
    refreshApiSpec();
  });
});

// Builds the readable reference: one collapsible card per operation.
function renderApiSpec(spec) {
  const out = $('apispec-out');
  const cards = [];
  for (const path of Object.keys(spec.paths || {})) {
    for (const method of HTTP_METHODS) {
      const op = spec.paths[path][method];
      if (op) cards.push(operationCard(method, path, op));
    }
  }
  out.replaceChildren(
    el('p', { class: 'sub spec-info', text: `${spec.info.title} · version ${spec.info.version} · OpenAPI ${spec.openapi} · ${cards.length} operations` }),
    el('p', { class: 'sub spec-info', text: spec.info.description || '' }),
    ...cards,
  );
}

function operationCard(method, path, op) {
  const parts = [];
  if (op.description) parts.push(el('p', { class: 'spec-text', text: op.description }));
  if (op.security && op.security.length) parts.push(el('p', { class: 'sub', text: 'Requires the API key.' }));

  const params = op.parameters || [];
  if (params.length) {
    parts.push(el('table', { class: 'grid spec-table' },
      el('thead', {}, el('tr', {}, el('th', { text: 'Name' }), el('th', { text: 'In' }), el('th', { text: 'Type' }), el('th', { text: 'Required' }))),
      el('tbody', {}, ...params.map((p) => el('tr', {},
        el('td', { class: 'mono', text: p.name }),
        el('td', { text: p.in }),
        el('td', { class: 'mono', text: schemaType(p.schema) }),
        el('td', { text: p.required ? 'yes' : 'no' }),
      ))),
    ));
  }

  for (const [media, body] of Object.entries((op.requestBody && op.requestBody.content) || {})) {
    parts.push(el('p', { class: 'sub', text: `Request body (${media})` }),
      el('pre', { class: 'output', text: JSON.stringify(body.schema || {}, null, 2) }));
  }

  const responses = Object.entries(op.responses || {});
  if (responses.length) {
    parts.push(el('ul', { class: 'spec-responses' }, ...responses.map(([code, r]) =>
      el('li', {}, el('span', { class: 'mono', text: code }), ' ', el('span', { text: r.description || '' })))));
  }

  return el('details', { class: 'op' },
    el('summary', {},
      el('span', { class: `verb verb-${method}`, text: method.toUpperCase() }),
      el('span', { class: 'mono', text: path }),
      op.summary ? el('span', { class: 'sub', text: op.summary }) : null,
    ),
    ...parts,
  );
}

function schemaType(schema) {
  if (!schema) return '';
  if (schema.$ref) return schema.$ref.split('/').pop();
  if (schema.anyOf) return schema.anyOf.map(schemaType).filter(Boolean).join(' | ');
  if (schema.type === 'array') return `${schemaType(schema.items)}[]`;
  return schema.type || '';
}

// ----- backend status ---------------------------------------------------------------

async function refreshStatus() {
  const s = await window.backend.status();
  const statusEl = $('status');
  if (s.ready) {
    statusEl.textContent = 'Ready';
    statusEl.className = 'status ok';
  } else if (s.error) {
    statusEl.textContent = `Error: ${s.error}`;
    statusEl.className = 'status err';
  } else {
    statusEl.textContent = 'Starting backend…';
    statusEl.className = 'status';
  }
  return s.ready;
}

// ----- compute & health -------------------------------------------------------------

async function loadHealth() {
  try {
    const data = await api('GET', '/api/health');
    $('health-out').textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    $('health-out').textContent = err.message;
  }
}

$('compute-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const out = $('compute-out');
  const values = $('values').value
    .split(',')
    .map((v) => v.trim())
    .filter(Boolean)
    .map(Number);
  out.textContent = 'Running…';
  try {
    const data = await api('POST', '/api/compute', { values });
    out.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    out.textContent = err.message;
  }
});

// ----- models -------------------------------------------------------------------------

const DOWNLOAD_LABEL = {
  not_downloaded: 'NOT DOWNLOADED',
  downloading: 'DOWNLOADING',
  paused: 'PAUSED',
  verifying: 'CHECKING SHA-256',
  ready: 'READY',
  failed: 'FAILED',
};

const SERVING_LABEL = { downloaded: 'OFF', loaded: 'LOADED · PAUSED', live: 'LIVE' };

const rows = new Map();     // model id -> row refs
const samples = new Map();  // model id -> { bytes, time } for speed
let modelList = [];         // latest /api/models payload

function setMsg(text, isError = false) {
  const m = $('models-msg');
  m.textContent = text;
  m.className = isError ? 'msg error' : 'msg';
}

function buildModelRow(model) {
  const bar = el('div', { class: 'bar' }, el('div', { class: 'fill' }));
  const dlBtn = el('button', { type: 'button', on: { click: () => row.onDownload && row.onDownload() } });
  const delBtn = el('button', {
    type: 'button', text: 'DELETE', on: { click: () => onDeleteFiles(model.id, model.name) },
  });
  const transport = [
    // PLAY loads the model first when it is not in memory, so one button covers both.
    el('button', { type: 'button', text: 'PLAY', on: { click: () => call('POST', `/api/models/${model.id}/play`, 'Starting…') } }),
    el('button', { type: 'button', text: 'PAUSE', on: { click: () => call('POST', `/api/models/${model.id}/pause`, 'Pausing…') } }),
    el('button', { type: 'button', text: 'EJECT', on: { click: () => onEject(model.id, model.name) } }),
  ];
  const row = {
    tr: el('tr', { 'data-id': model.id },
      el('td', {},
        el('div', { class: 'model-name', text: model.name }),
        el('div', { class: 'sub', text: `${model.description} (${model.file_count} file${model.file_count === 1 ? '' : 's'})` }),
        el('div', { class: 'sub mono', text: model.architecture }),
      ),
      el('td', { class: 'mono', text: formatBytes(model.size_bytes) }),
      el('td', {},
        el('div', { class: 'mono st' }),
        bar,
        el('div', { class: 'mono sub progress-line' }),
        el('div', { class: 'err-text' }),
        el('div', { class: 'btn-row' }, dlBtn, delBtn),
      ),
      el('td', {},
        el('div', { class: 'mono st serving-state' }),
        el('div', { class: 'sub serving-reason' }),
      ),
      el('td', {}, el('div', { class: 'btn-row' }, ...transport)),
    ),
    fill: bar.firstChild,
    statusEl: null,
    errEl: null,
    progressEl: null,
    servingEl: null,
    reasonEl: null,
    dlBtn,
    delBtn,
    transport,
    onDownload: null,
  };
  row.statusEl = row.tr.querySelector('.st');
  row.errEl = row.tr.querySelector('.err-text');
  row.progressEl = row.tr.querySelector('.progress-line');
  row.servingEl = row.tr.querySelector('.serving-state');
  row.reasonEl = row.tr.querySelector('.serving-reason');
  return row;
}

// The table refreshes once a second. Each write below is skipped when the value has not changed,
// so an idle row does no DOM work and nothing repaints while another row downloads.
function setText(node, value) {
  if (node.textContent !== value) node.textContent = value;
}
function setClass(node, value) {
  if (node.className !== value) node.className = value;
}
function setAttr(node, name, value) {
  if (node.getAttribute(name) !== value) node.setAttribute(name, value);
}
function setWidth(node, percent) {
  const value = `${percent}%`;
  if (node.style.width !== value) node.style.width = value;
}

function updateModelRow(row, m) {
  // Download column
  setText(row.statusEl, DOWNLOAD_LABEL[m.status] || m.status.toUpperCase());
  setClass(row.statusEl, `mono st st-${m.status}`);
  const errorText = m.error && m.status !== "ready" ? m.error : "";
  setText(row.errEl, errorText);
  setAttr(row.errEl, "title", m.error || "");
  setWidth(row.fill, m.percent);

  let speed = "";
  const now = Date.now();
  const prev = samples.get(m.id);
  if (m.status === "downloading" && prev && now > prev.time && m.bytes_done >= prev.bytes) {
    speed = ` · ${formatBytes(((m.bytes_done - prev.bytes) * 1000) / (now - prev.time))}/s`;
  }
  samples.set(m.id, { bytes: m.bytes_done, time: now });
  setText(row.progressEl, `${m.percent.toFixed(1)}%  ${formatBytes(m.bytes_done)} / ${formatBytes(m.size_bytes)}${speed}`);

  const busy = m.status === "verifying";
  setDisabled(row.dlBtn, busy || m.status === "ready");
  if (m.status === "downloading") {
    setText(row.dlBtn, "PAUSE");
    row.onDownload = () => call("POST", `/api/models/${m.id}/download/pause`, "Pausing download…");
  } else if (m.status === "verifying") {
    setText(row.dlBtn, "CHECKING…");
    row.onDownload = null;
  } else if (m.status === "ready") {
    setText(row.dlBtn, "DOWNLOADED");
    row.onDownload = null;
  } else {
    setText(row.dlBtn, m.status === "failed" ? "RETRY" : m.bytes_done > 0 ? "RESUME" : "DOWNLOAD");
    row.onDownload = () => call("POST", `/api/models/${m.id}/download`, "Starting download…");
  }
  // Files can only be deleted while the model is not loaded (eject first) and no transfer is running.
  const transferring = m.status === "downloading" || m.status === "verifying";
  setDisabled(row.delBtn, transferring || m.state !== "downloaded" || (m.status !== "ready" && m.bytes_done === 0));

  // Serving column and transport buttons
  setText(row.servingEl, SERVING_LABEL[m.state] || m.state.toUpperCase());
  setClass(row.servingEl, `mono st serving-${m.state}`);
  setText(row.reasonEl, m.servable ? "" : `Not servable yet (${m.architecture})`);
  const [playBtn, pauseBtn, ejectBtn] = row.transport;
  const canServe = m.status === "ready" && m.servable;
  setDisabled(playBtn, !canServe || m.state === "live");
  setDisabled(pauseBtn, m.state !== "live");
  setDisabled(ejectBtn, m.state === "downloaded");
  const hint = canServe ? "" : m.servable
    ? "Download the model first."
    : `This architecture (${m.architecture}) cannot be served yet.`;
  for (const b of row.transport) setAttr(b, "title", hint);
}

function setDisabled(button, disabled) {
  if (button.disabled !== disabled) button.disabled = disabled;
}

async function onDeleteFiles(id, name) {
  if (!window.confirm(`Delete the downloaded files for "${name}"?`)) return;
  await call('DELETE', `/api/models/${id}`, 'Deleting…');
}

async function onEject(id, name) {
  if (!window.confirm(`Eject "${name}" from memory? It stops serving until loaded again.`)) return;
  await call('POST', `/api/models/${id}/eject`, 'Ejecting…');
}

// Run an action, show the outcome, then refresh.
async function call(method, path, label) {
  setMsg(label);
  const started = performance.now();
  const timed = /\/(load|play)$/.test(path);
  try {
    await api(method, path);
    setMsg('');
  } catch (err) {
    setMsg(err.message, true);
    if (timed) window.logger.write('error', 'timing', `${path} failed after ${(performance.now() - started).toFixed(0)} ms: ${err.message}`);
  }
  if (timed) {
    const ms = (performance.now() - started).toFixed(0);
    window.logger.write('info', 'timing', `${path} click to response ${ms} ms`);
  }
  await refreshModels();
}

async function refreshModels() {
  let data;
  try {
    data = await api('GET', '/api/models');
  } catch (err) {
    setMsg(err.message, true);
    return;
  }
  modelList = data.models;

  const body = $('models-body');
  const seen = new Set();
  for (const m of data.models) {
    seen.add(m.id);
    let row = rows.get(m.id);
    if (!row) {
      row = buildModelRow(m);
      rows.set(m.id, row);
      body.append(row.tr);
    }
    updateModelRow(row, m);
  }
  for (const [id, row] of rows) {
    if (!seen.has(id)) {
      row.tr.remove();
      rows.delete(id);
    }
  }

  const installed = data.models.filter((m) => m.status === 'ready').length;
  const live = data.models.filter((m) => m.state === 'live').length;
  const active = data.models.filter((m) => m.status === 'downloading' || m.status === 'verifying').length;
  $('models-foot').textContent =
    `${data.models.length} MODELS  ·  ${installed} DOWNLOADED  ·  ${live} LIVE  ·  ${active} DOWNLOADING`;

  populateModelSelects();
}

let optionSignature = '';

// Rebuild the dropdowns only when the set of choices changes, so an open dropdown is not reset every second.
function populateModelSelects() {
  // Beam search runs on language and vision models. Speech models are left out of the Beam dropdown.
  const servable = modelList.filter((m) => m.status === 'ready' && m.servable && ['language', 'vision'].includes(m.family));
  const signature = `${servable.map((m) => m.id).join(',')}|${modelList.map((m) => m.id).join(',')}`;
  if (signature === optionSignature) return;
  optionSignature = signature;

  const beamSelect = $('beam-model');
  const previousBeam = beamSelect.value;
  beamSelect.replaceChildren(...servable.map((m) => el('option', { value: m.id, text: m.name })));
  if (servable.some((m) => m.id === previousBeam)) beamSelect.value = previousBeam;

  const kernelSelect = $('kernel-model');
  const previousKernel = kernelSelect.value;
  kernelSelect.replaceChildren(...modelList.map((m) => el('option', { value: m.id, text: m.name })));
  if (modelList.some((m) => m.id === previousKernel)) kernelSelect.value = previousKernel;
}

// ----- dashboard ----------------------------------------------------------------------

const liveCards = new Map(); // model id -> refs

function buildLiveCard(model) {
  const copy = el('button', { type: 'button', text: 'COPY' });
  const pre = el('pre', { class: 'curl' });
  const stats = el('div', { class: 'mono sub stats' });
  const card = el('div', { class: 'live-card' },
    el('div', { class: 'live-head' },
      el('span', { class: 'model-name', text: model.name }),
      el('span', { class: 'mono sub', text: model.id }),
    ),
    el('div', { class: 'kv' }, el('span', { text: 'Endpoint' }), el('code', { class: 'url', text: model.url })),
    el('div', { class: 'curl-head' }, el('span', { class: 'sub', text: 'Sample request' }), copy),
    pre,
    stats,
  );
  const refs = { card, pre, stats, copy, curl: '' };
  copy.addEventListener('click', () => copyText(refs.curl, copy));
  return refs;
}

async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = 'COPIED';
  } catch {
    button.textContent = 'FAILED';
  }
  setTimeout(() => { button.textContent = 'COPY'; }, 1200);
}

async function refreshDashboard() {
  let data;
  try {
    data = await api('GET', '/api/serving');
  } catch (err) {
    $('api-listener').textContent = err.message;
    return;
  }
  $('api-base').textContent = data.base_url;
  $('api-key').textContent = data.api_key;
  $('api-listener').textContent = data.openai.running
    ? `Listening on ${data.base_url.replace('/v1', '')}`
    : `Not running: ${data.openai.error}`;
  $('api-listener').className = data.openai.running ? 'st-ready' : 'st-failed';

  const live = data.models.filter((m) => m.live);
  $('live-empty').hidden = live.length > 0;
  const list = $('live-list');
  const liveIds = new Set(live.map((m) => m.id));

  for (const model of live) {
    let refs = liveCards.get(model.id);
    if (!refs) {
      refs = buildLiveCard(model);
      liveCards.set(model.id, refs);
      list.append(refs.card);
    }
    refs.card.querySelector('.url').textContent = model.url;
    if (refs.curl !== model.curl) {
      refs.curl = model.curl;
      refs.pre.textContent = model.curl;
    }
    const s = model.stats;
    const tps = s.last_tok_s ? `${s.last_tok_s.toFixed(1)} tok/s` : '—';
    refs.stats.textContent = `requests ${s.requests}  ·  completion tokens ${s.completion_tokens}  ·  last ${tps}`;
  }
  for (const [id, refs] of liveCards) {
    if (!liveIds.has(id)) {
      refs.card.remove();
      liveCards.delete(id);
    }
  }
}

$('rotate-key').addEventListener('click', async () => {
  if (!window.confirm('Create a new API key? Existing curl commands and apps will stop working until updated.')) return;
  try {
    await api('POST', '/api/serving/rotate-key');
  } catch (err) {
    window.alert(err.message);
  }
  refreshDashboard();
});

// ----- beam search ---------------------------------------------------------------------

let selectedJob = null;
const jobRows = new Map();

function parseWidths(text) {
  return text.split(',').map((v) => v.trim()).filter(Boolean).map(Number);
}

async function startBenchmark(auto) {
  const msg = $('beam-msg');
  msg.textContent = 'Starting…';
  msg.className = 'msg';
  const body = {
    model_id: $('beam-model').value,
    widths: parseWidths($('beam-widths').value),
    gen_tokens: Number($('beam-tokens').value),
    prompt: $('beam-prompt').value.trim() || null,
    auto,
  };
  try {
    const job = await api('POST', '/api/benchmarks', body);
    selectedJob = job.id;
    msg.textContent = `Started ${job.id}${auto ? ' (auto-optimize on)' : ''}`;
    refreshBenchmarks();
  } catch (err) {
    msg.textContent = err.message;
    msg.className = 'msg error';
  }
}

$('beam-form').addEventListener('submit', (e) => {
  e.preventDefault();
  startBenchmark(false);
});
$('beam-auto').addEventListener('click', () => startBenchmark(true));

function jobControls(job) {
  const controls = el('div', { class: 'btn-row' });
  const add = (label, run) => controls.append(el('button', {
    type: 'button',
    text: label,
    on: {
      click: async (ev) => {
        ev.stopPropagation();
        try {
          await run();
        } catch (err) {
          window.alert(err.message);
        }
        refreshBenchmarks();
      },
    },
  }));
  const post = (action, body) => () => api('POST', `/api/benchmarks/${job.id}/${action}`, body);
  const active = ['queued', 'running', 'pausing'].includes(job.status);
  if (job.status === 'running') add('PAUSE', post('pause'));
  if (job.status === 'paused') add('PLAY', post('resume'));
  if (job.auto) {
    add('STOP AUTO', post('auto', { enabled: false }));
  } else if (!active) {
    add('AUTO-OPTIMIZE', post('auto', { enabled: true }));
  }
  if (['queued', 'running', 'pausing', 'paused'].includes(job.status) || job.auto) {
    add('CANCEL', post('cancel'));
  }
  return controls;
}

function jobStatusText(job) {
  const auto = job.auto ? ' · AUTO' : '';
  if (job.status === 'running') return `RUNNING · width ${job.current_width ?? '…'}${auto}`;
  if (job.status === 'pausing') return `PAUSING after width ${job.current_width ?? '…'}${auto}`;
  return `${job.status.toUpperCase()}${auto}`;
}

async function refreshBenchmarks() {
  let data;
  try {
    data = await api('GET', '/api/benchmarks');
  } catch {
    return;
  }
  const body = $('jobs-body');
  const seen = new Set();
  const names = new Map(modelList.map((m) => [m.id, m.name]));
  for (const job of data.jobs) {
    seen.add(job.id);
    let row = jobRows.get(job.id);
    if (!row) {
      row = { tr: el('tr', { class: 'clickable', 'data-id': job.id }) };
      row.tr.addEventListener('click', () => {
        selectedJob = job.id;
        refreshBenchmarks();
      });
      jobRows.set(job.id, row);
      body.append(row.tr);
    }
    row.tr.className = `clickable${job.id === selectedJob ? ' selected' : ''}`;
    row.tr.replaceChildren(
      el('td', { class: 'mono', text: job.id }),
      el('td', { text: names.get(job.model_id) || job.model_id }),
      el('td', { class: 'mono', text: job.widths.join(', ') }),
      el('td', {},
        el('div', { class: `mono st st-${job.status === 'pausing' ? 'downloading' : job.status}`, text: jobStatusText(job) }),
        el('div', { class: 'sub', text: `${job.results.length}/${job.widths.length} widths done · ${formatWhen(job.updated_at)}` }),
        job.error ? el('div', { class: 'err-text', text: job.error }) : el('span'),
      ),
      el('td', {}, jobControls(job)),
    );
  }
  for (const [id, row] of jobRows) {
    if (!seen.has(id)) {
      row.tr.remove();
      jobRows.delete(id);
    }
  }
  if (!selectedJob && data.jobs.length) selectedJob = data.jobs[0].id;
  renderResults(data.jobs.find((j) => j.id === selectedJob));
}

function renderResults(job) {
  const body = $('results-body');
  if (!job) {
    body.replaceChildren();
    $('results-empty').hidden = false;
    $('results-title').textContent = 'Results';
    return;
  }
  $('results-empty').hidden = true;
  $('results-title').textContent = `Results · ${job.id}`;
  const lines = job.results.map((r) => el('tr', { class: r.best ? 'best' : '' },
    el('td', { class: 'mono', text: r.beam === 0 ? '0 (baseline)' : String(r.beam) }),
    el('td', { class: 'mono', text: r.search_s != null ? `${r.search_s.toFixed(1)} s` : '—' }),
    el('td', { class: 'mono', text: r.prefill_ms != null ? `${r.prefill_ms.toFixed(1)} ms` : '—' }),
    el('td', { class: 'mono', text: r.decode_ms_per_token != null ? r.decode_ms_per_token.toFixed(2) : '—' }),
    el('td', { class: 'mono', text: r.decode_tok_s != null ? r.decode_tok_s.toFixed(1) : '—' }),
    el('td', { class: 'mono', text: r.best ? '★ BEST' : '' }),
  ));
  if (job.status === 'running' || job.status === 'pausing') {
    lines.push(el('tr', {},
      el('td', { class: 'mono', text: `${job.current_width ?? '…'}` }),
      el('td', { class: 'sub', colspan: '5', text: 'measuring…' })));
  }
  body.replaceChildren(...lines);
}

// ----- kernels --------------------------------------------------------------------------

async function refreshKernels() {
  const modelId = $('kernel-model').value;
  if (!modelId) return;
  let kernelData;
  let benchData;
  try {
    [kernelData, benchData] = await Promise.all([
      api('GET', `/api/kernels?model_id=${encodeURIComponent(modelId)}`),
      api('GET', '/api/benchmarks'),
    ]);
  } catch (err) {
    $('best-run').textContent = err.message;
    return;
  }

  // Best run: lowest decode ms/token among all finished measurements for this model.
  let best = null;
  let bestJob = null;
  for (const job of benchData.jobs) {
    if (job.model_id !== modelId) continue;
    for (const r of job.results) {
      if (r.decode_ms_per_token == null) continue;
      if (!best || r.decode_ms_per_token < best.decode_ms_per_token) {
        best = r;
        bestJob = job.id;
      }
    }
  }
  const bestEl = $('best-run');
  if (!best) {
    bestEl.textContent = 'No benchmark results for this model yet.';
  } else {
    const kcount = kernelData.kernels.filter((k) => k.beam === best.beam && k.job_id === bestJob).length;
    bestEl.textContent =
      `Beam ${best.beam === 0 ? '0 (baseline)' : best.beam}: ${best.decode_ms_per_token.toFixed(2)} ms/token ` +
      `(${best.decode_tok_s.toFixed(1)} tok/s) · search ${best.search_s.toFixed(1)} s · ${kcount} kernels · job ${bestJob}`;
  }

  const kernels = kernelData.kernels;
  $('kernels-empty').hidden = kernels.length > 0;
  $('kernels-body').replaceChildren(...kernels.map((k) => el('tr', {},
    el('td', { class: 'mono', text: String(k.beam) }),
    el('td', { class: 'mono', text: k.ast_hash }),
    el('td', { class: 'mono opts', text: k.opts, title: k.opts }),
    el('td', { class: 'mono sub', text: k.job_id }),
  )));
}

$('kernel-model').addEventListener('change', refreshKernels);

// ----- scheduling -----------------------------------------------------------------------

let backendReady = false;
let tickCount = 0;

// Only the open menu page does work; the main view (browser and chat) needs none of these panels.
function refreshActiveTab() {
  if (!backendReady || !menuOpen) return;
  if (activeTab === 'dashboard') refreshDashboard();
  if (activeTab === 'beam') refreshBenchmarks();
  if (activeTab === 'kernels') refreshKernels();
  if (activeTab === 'requests') refreshRequests();
  if (activeTab === 'monitor') drawGpu();
  if (activeTab === 'voice') refreshVoicePanel();
}

function startPolling() {
  refreshModels();
  refreshActiveTab();
  setInterval(() => {
    tickCount++;
    refreshModels();
    refreshGpu();  // sampled every second, so the chart has history when the tab opens
    if (activeTab === 'kernels') {
      if (tickCount % 3 === 0) refreshKernels();
    } else {
      refreshActiveTab();
    }
  }, 1000);
}

// Poll until the backend is up, then load health info once.
async function init() {
  const poll = setInterval(async () => {
    const ready = await refreshStatus();
    if (ready) {
      clearInterval(poll);
      backendReady = true;
      loadHealth();
      startPolling();
    }
  }, 500);
  await refreshStatus();
}

// ----- requests ------------------------------------------------------------------------

const requestTimes = (ts) => new Date(ts * 1000).toLocaleTimeString();

async function refreshRequests() {
  const params = new URLSearchParams({ limit: '200' });
  if ($('req-server').value) params.set('server', $('req-server').value);
  if ($('req-errors').checked) params.set('errors_only', 'true');
  let data;
  let summary;
  try {
    [data, summary] = await Promise.all([
      api('GET', `/api/requests?${params}`),
      api('GET', '/api/requests/summary'),
    ]);
  } catch (err) {
    $('req-summary').textContent = err.message;
    return;
  }
  $('req-summary').textContent =
    `last hour: ${summary.total} requests · ${summary.openai} via OpenAI API · ${summary.errors} errors · ` +
    `average ${summary.avg_ms ?? '—'} ms`;
  $('req-empty').hidden = data.requests.length > 0;
  $('req-body').replaceChildren(...data.requests.map((r) => el('tr', {},
    el('td', { class: 'mono', text: requestTimes(r.ts) }),
    el('td', { class: 'mono', text: r.server }),
    el('td', { class: 'mono', text: r.method }),
    el('td', { class: 'mono', text: r.path, title: r.path }),
    el('td', { class: 'mono', text: r.model_id || '' }),
    el('td', { class: `mono ${r.status >= 400 ? 'st-err' : 'st-ok'}`, text: String(r.status) }),
    el('td', { class: 'mono', text: r.duration_ms != null ? r.duration_ms.toFixed(1) : '' }),
    el('td', { class: 'mono', text: formatBytes(r.request_bytes || 0) }),
    el('td', { class: 'mono', text: formatBytes(r.response_bytes || 0) }),
  )));
}

$('req-server').addEventListener('change', refreshRequests);
$('req-errors').addEventListener('change', refreshRequests);

// ----- monitor ---------------------------------------------------------------------------

const GPU_SAMPLES = 60;
const gpuHistory = [];
let chartBuilt = false;

function buildChart() {
  if (chartBuilt) return;
  chartBuilt = true;
  $('gpu-chart').replaceChildren(...Array.from({ length: GPU_SAMPLES }, () => el('div', { class: 'col' })));
}

function drawGpu() {
  buildChart();
  const cols = $('gpu-chart').children;
  const offset = GPU_SAMPLES - gpuHistory.length;
  for (let i = 0; i < GPU_SAMPLES; i++) {
    const v = i < offset ? 0 : gpuHistory[i - offset];
    cols[i].style.height = `${v}%`;
  }
}

async function refreshGpu() {
  let g;
  try {
    g = await api('GET', '/api/gpu');
  } catch (err) {
    $('gpu-status').textContent = err.message;
    return;
  }
  if (!g.available) {
    $('gpu-status').textContent = `GPU counters are not available: ${g.reason}`;
    return;
  }
  $('gpu-status').textContent = `Source: ${g.source} (Metal) · sampled every second`;
  gpuHistory.push(g.device_pct);
  if (gpuHistory.length > GPU_SAMPLES) gpuHistory.shift();
  $('gpu-device').textContent = `${g.device_pct}%`;
  $('gpu-renderer').textContent = `${g.renderer_pct}%`;
  $('gpu-tiler').textContent = `${g.tiler_pct}%`;
  const total = g.memory_total || 0;
  const used = g.memory_in_use || 0;
  $('gpu-memory').textContent = `${formatBytes(used)} of ${formatBytes(total)}`;
  $('gpu-memory-bar').style.width = total ? `${Math.min(100, (100 * used) / total)}%` : '0%';
  $('gpu-alloc').textContent = `Allocated by Metal: ${formatBytes(g.memory_allocated || 0)}`;
  if (activeTab === 'monitor') drawGpu();
}

init();

// ----- browser pane ---------------------------------------------------------------
// Each tab is a native page view owned by the main process (electron/browser_tabs.js). This file
// keeps the tab strip and address bar, sends commands, and reports where the browser area is so the
// active page is drawn on it. Cookies live in the persist:browser partition, so sign-ins survive a restart.

const BROWSER_HOME = 'about:blank';
const browserPane = { tabs: [], activeId: null, nextId: 1 };
let menuOpen = false; // the menu page covers the main view (see the menu section below)

// Native page views draw above HTML, so the main process hides them while the menu or a terminal tab is shown.
function syncNativeVisibility() {
  const tab = activeBrowserTab();
  sendBrowser({ op: 'covered', covered: menuOpen || Boolean(tab && tab.kind === 'terminal') });
}

function setBrowserMsg(text) {
  $('b-msg').textContent = text || '';
  $('b-msg').className = text ? 'msg error' : 'msg';
}

// Turns what the user typed into a URL. Bare words go to a search; hosts get https (http for localhost).
// Returns null for schemes other than http(s) and about:blank (javascript:, file:, data:, ...).
function normalizeUrl(raw) {
  const text = raw.trim();
  if (!text) return null;
  if (/^about:blank$/i.test(text)) return BROWSER_HOME;
  if (/^https?:\/\//i.test(text)) return text;
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(text) || /^(javascript|data|file|vbscript|blob):/i.test(text)) return null;
  const local = /^(localhost|127\.0\.0\.1)(:|\/|$)/i.test(text);
  if (/\s/.test(text) || (!text.includes('.') && !local)) {
    return `https://duckduckgo.com/?q=${encodeURIComponent(text)}`;
  }
  return `${local ? 'http' : 'https'}://${text}`;
}

function activeBrowserTab() {
  return browserPane.tabs.find((t) => t.id === browserPane.activeId) || null;
}

function sendBrowser(message) {
  window.browser.command(message);
}

function newBrowserTab(url = BROWSER_HOME) {
  const tab = { id: browserPane.nextId++, kind: 'web', title: 'New tab', url, loading: false, canGoBack: false, canGoForward: false };
  browserPane.tabs.push(tab);
  sendBrowser({ op: 'create', id: tab.id, url });
  return tab;
}

function activateBrowserTab(id) {
  browserPane.activeId = id;
  setBrowserMsg('');
  const tab = activeBrowserTab();
  if (tab && tab.kind === 'terminal') {
    showTerminal(tab.id);
  } else {
    hideTerminals();
    sendBrowser({ op: 'activate', id });
    reportBrowserBounds();
  }
  syncNativeVisibility();
  renderBrowserTabs();
  syncAddressBar();
}

function closeBrowserTab(id) {
  const i = browserPane.tabs.findIndex((t) => t.id === id);
  if (i < 0) return;
  const [tab] = browserPane.tabs.splice(i, 1);
  if (tab.kind === 'terminal') disposeTerminal(tab.id);
  else sendBrowser({ op: 'close', id: tab.id });
  if (browserPane.activeId === id) {
    const next = browserPane.tabs[i] || browserPane.tabs[i - 1] || null;
    browserPane.activeId = null;
    if (next) activateBrowserTab(next.id);
    else {
      renderBrowserTabs();
      syncAddressBar();
    }
  } else {
    renderBrowserTabs();
  }
}

// State from the main process: titles, URLs, loading, history, and pages that open new windows.
function onBrowserEvent(e) {
  if (e.type === 'open') {
    activateBrowserTab(newBrowserTab(e.url).id);
    return;
  }
  const tab = browserPane.tabs.find((t) => t.id === e.id);
  if (!tab) return;
  if (e.type === 'title') tab.title = e.title || tab.url;
  if (e.type === 'navigate') {
    tab.url = e.url;
    if (tab.id === browserPane.activeId && document.activeElement !== $('b-url')) syncAddressBar();
  }
  if (e.type === 'loading') tab.loading = e.loading;
  if (e.type === 'error') tab.title = `Failed to load (${e.error})`;
  tab.canGoBack = Boolean(e.canGoBack);
  tab.canGoForward = Boolean(e.canGoForward);
  renderBrowserTabs();
}

function renderBrowserTabs() {
  const list = $('btab-list');
  list.replaceChildren(
    ...browserPane.tabs.map((t) => {
      const active = t.id === browserPane.activeId;
      const title = t.loading ? `Loading… ${t.title}` : t.title;
      return el(
        'div',
        {
          class: `btab${active ? ' active' : ''}`,
          role: 'tab',
          'aria-selected': String(active),
          title: t.url,
          on: { click: () => activateBrowserTab(t.id) },
        },
        el('span', { class: 'btab-title', text: title }),
        el('button', {
          type: 'button',
          class: 'btab-close',
          text: '×',
          'aria-label': 'Close tab',
          title: 'Close tab',
          on: {
            click: (e) => {
              e.stopPropagation();
              closeBrowserTab(t.id);
            },
          },
        })
      );
    })
  );
  $('b-empty').hidden = browserPane.tabs.length > 0;
  const tab = activeBrowserTab();
  $('b-back').disabled = !(tab && tab.canGoBack);
  $('b-fwd').disabled = !(tab && tab.canGoForward);
  $('b-reload').disabled = !tab || tab.kind === 'terminal';
}

function syncAddressBar() {
  const tab = activeBrowserTab();
  $('b-url').value = tab && tab.url !== BROWSER_HOME ? tab.url : '';
  $('b-url').disabled = Boolean(tab && tab.kind === 'terminal');
}

// Tells the main process where the browser area is, so the active page is drawn exactly on it.
function reportBrowserBounds() {
  const r = $('b-views').getBoundingClientRect();
  sendBrowser({ op: 'bounds', rect: { x: r.left, y: r.top, width: r.width, height: r.height } });
}

// ----- terminal tabs ---------------------------------------------------------------
// A terminal tab is one shell in the main process (electron/terminal.js), drawn by xterm.js in its own
// element inside #term-host. #term-host covers the place where the web views are.
const terminals = new Map(); // tab id -> { term, fit, host }

function sendTerminal(message) {
  window.terminal.command(message);
}

function newTerminalTab() {
  const tab = { id: browserPane.nextId++, kind: 'terminal', title: 'Terminal', url: '', loading: false, canGoBack: false, canGoForward: false };
  browserPane.tabs.push(tab);
  const host = el('div', { class: 'term-tab', hidden: true });
  $('term-host').append(host);
  const term = new Terminal({
    fontFamily: 'Menlo, Monaco, monospace',
    fontSize: 13,
    cursorBlink: true,
    scrollback: 5000,
    theme: { background: '#141414', foreground: '#e6e6e6' },
  });
  const fit = new FitAddon.FitAddon();
  term.loadAddon(fit);
  term.open(host);
  term.onData((data) => sendTerminal({ op: 'input', id: tab.id, data }));
  term.onResize(({ cols, rows }) => sendTerminal({ op: 'resize', id: tab.id, cols, rows }));
  terminals.set(tab.id, { term, fit, host });
  host.hidden = false;
  fit.fit();
  host.hidden = true;
  sendTerminal({ op: 'create', id: tab.id, cols: term.cols, rows: term.rows });
  return tab;
}

function showTerminal(id) {
  $('b-views').hidden = true;
  $('term-host').hidden = false;
  for (const [tid, t] of terminals) t.host.hidden = tid !== id;
  const t = terminals.get(id);
  if (t) {
    t.fit.fit();
    t.term.focus();
  }
}

function hideTerminals() {
  $('b-views').hidden = false;
  $('term-host').hidden = true;
}

function disposeTerminal(id) {
  sendTerminal({ op: 'close', id });
  const t = terminals.get(id);
  if (!t) return;
  terminals.delete(id);
  t.term.dispose();
  t.host.remove();
}

function onTerminalEvent(e) {
  const t = terminals.get(e.id);
  if (!t) return;
  if (e.type === 'data') t.term.write(e.data);
  if (e.type === 'exit') t.term.write(`\r\n[process exited${e.code == null ? '' : ` with code ${e.code}`}]\r\n`);
}

// The browser area changed size: move the native page and refit the terminal, if one is showing.
function onBrowserAreaResize() {
  reportBrowserBounds();
  const tab = activeBrowserTab();
  const t = tab && tab.kind === 'terminal' ? terminals.get(tab.id) : null;
  if (t) t.fit.fit();
}

function initBrowser() {
  window.browser.onEvent(onBrowserEvent);
  window.terminal.onEvent(onTerminalEvent);
  new ResizeObserver(onBrowserAreaResize).observe(document.querySelector('.bviews'));
  window.addEventListener('resize', onBrowserAreaResize);

  $('btab-new').addEventListener('click', () => {
    const tab = newBrowserTab();
    activateBrowserTab(tab.id);
    $('b-url').focus();
  });
  $('btab-term').addEventListener('click', () => activateBrowserTab(newTerminalTab().id));

  $('b-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const url = normalizeUrl($('b-url').value);
    if (!url) {
      setBrowserMsg('Only http and https addresses can be opened.');
      return;
    }
    setBrowserMsg('');
    const tab = activeBrowserTab();
    if (!tab) {
      activateBrowserTab(newBrowserTab(url).id);
      return;
    }
    tab.url = url;
    sendBrowser({ op: 'navigate', id: tab.id, url });
    renderBrowserTabs();
  });

  const withActive = (op) => {
    const tab = activeBrowserTab();
    if (tab) sendBrowser({ op, id: tab.id });
  };
  $('b-back').addEventListener('click', () => withActive('back'));
  $('b-fwd').addEventListener('click', () => withActive('forward'));
  $('b-reload').addEventListener('click', () => withActive('reload'));

  activateBrowserTab(newBrowserTab().id);
}

initBrowser();

// ----- menu page --------------------------------------------------------------------
// The menu covers the main view. Its panels poll only while it is open.

function setMenuOpen(open) {
  menuOpen = open;
  $('settings').hidden = !open;
  // The main view keeps its layout while the menu is open (visibility, not display: none).
  $('workspace').classList.toggle('covered', open);
  // Page views are native and draw above HTML, so the main process hides them while the menu is open.
  syncNativeVisibility();
  if (open) refreshActiveTab();
}

$('menu-open').addEventListener('click', () => setMenuOpen(true));
$('menu-close').addEventListener('click', () => setMenuOpen(false));
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && menuOpen) setMenuOpen(false);
});

// ----- layout: drag the divider to resize the chat panel ----------------------------

const CHAT_WIDTH_KEY = 'tinytracks.chatWidth';

function initSplit() {
  const chat = document.querySelector('.pane-chat');
  const split = $('split');
  const saved = Number(localStorage.getItem(CHAT_WIDTH_KEY));
  if (Number.isFinite(saved) && saved > 0) chat.style.width = `${saved}px`;

  split.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = chat.getBoundingClientRect().width;
    split.classList.add('dragging');
    const move = (ev) => {
      const next = startW - (ev.clientX - startX);
      const max = Math.max(280, window.innerWidth * 0.6);
      chat.style.width = `${Math.round(Math.max(280, Math.min(next, max)))}px`;
    };
    const up = () => {
      split.classList.remove('dragging');
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      try {
        localStorage.setItem(CHAT_WIDTH_KEY, String(Math.round(chat.getBoundingClientRect().width)));
      } catch {
        // storage unavailable: the width just resets next launch
      }
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  });
}

initSplit();
