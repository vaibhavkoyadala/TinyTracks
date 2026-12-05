// Main-process side of the chat and voice features.
//
// Chat and speech both go through the OpenAI-compatible API that the Python server exposes for
// live models (/v1/chat/completions and /v1/audio/transcriptions). The renderer never sees the
// API key: it calls these functions over IPC, and they add the key here.
//
// The Fn key is watched by a small Swift helper (fn_key.swift). Electron's shortcut API cannot
// see Fn on macOS, so the helper runs a listen-only event tap and prints "down" / "up".

const { systemPreferences } = require('electron');
const { spawn } = require('node:child_process');
const { TranscriptionStream } = require('./transcription_stream');
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');

const TRANSCRIBE_TIMEOUT_MS = 120_000;

// callBackend(method, path, body) reaches the Python server's internal /api routes with the token.
// Model id prefixes for external upstreams (Photon Tap, OpenAI, Inkling 2), as the local API lists them.
const EXTERNAL_PREFIXES = ['photon-tap/', 'openai/', 'inkling/'];
const isExternal = (id) => EXTERNAL_PREFIXES.some((p) => id.startsWith(p));

function createAssistant({ callBackend, log }) {
  // The live model of the given kind. With modelId, that exact model (it must be live).
  // External models are not in the local catalog. The local API forwards them, so they need no live check.
  async function liveModel(kind, modelId) {
    const serving = await callBackend('GET', '/api/serving');
    if (modelId && kind === 'chat' && isExternal(modelId)) return { serving, model: { id: modelId, name: modelId } };
    const live = serving.models.filter((m) => m.live && m.kind === kind);
    const model = modelId ? live.find((m) => m.id === modelId) : live[0];
    if (modelId && !model) throw new Error('The selected model is no longer live. Pick another one above the chat.');
    return { serving, model };
  }

  // Chat models from the external upstreams that are configured (Photon Tap, OpenAI). Errors give none.
  async function externalChats() {
    try {
      const data = await callBackend('GET', '/api/external-models');
      for (const [label, message] of Object.entries(data.errors || {})) log.warn('assistant', `${label} models unavailable: ${message}`);
      return (data.models || []).map((m) => ({ id: m.id, name: m.name }));
    } catch (err) {
      log.warn('assistant', `external models unavailable: ${err.message}`);
      return [];
    }
  }

  async function status() {
    const serving = await callBackend('GET', '/api/serving');
    const local = serving.models.filter((m) => m.live && m.kind === 'chat').map((m) => ({ id: m.id, name: m.name }));
    const chats = [...local, ...(await externalChats())];
    const stt = serving.models.find((m) => m.live && m.kind === 'transcription');
    return { chats, chat: chats[0] || null, transcription: stt ? { id: stt.id, name: stt.name } : null };
  }

  // messages: [{ role: 'user' | 'assistant' | 'system', content: string }]
  // No time limit: a reasoning model can take minutes before its reply is complete.
  async function chat(messages, modelId = null) {
    const started = Date.now();
    const { serving, model } = await liveModel('chat', modelId);
    if (!model) throw new Error('No chat model is live. Open Menu › Models and press PLAY on one.');
    const res = await postJson(`${serving.base_url}/chat/completions`, { Authorization: `Bearer ${serving.api_key}` }, { model: model.id, messages, stream: false });
    const data = readResult(res);
    const text = data.choices?.[0]?.message?.content;
    if (typeof text !== 'string') throw new Error('The model returned no text.');
    log.info('assistant', `chat model=${model.id} messages=${messages.length} reply_chars=${text.length} ms=${Date.now() - started}`);
    return text.trim();
  }

  // wav: an ArrayBuffer of PCM WAV (16 kHz mono works best).
  async function transcribe(wav) {
    const started = Date.now();
    log.info('assistant', `transcribe request bytes=${wav.byteLength}`);
    const { serving, model } = await liveModel('transcription');
    if (!model) {
      throw new Error('No Whisper model is live. Open Menu › Models and press PLAY on a Whisper model.');
    }
    const form = new FormData();
    form.append('model', model.id);
    form.append('response_format', 'json');
    form.append('file', new Blob([wav], { type: 'audio/wav' }), 'speech.wav');
    const res = await fetchWithTimeout(
      `${serving.base_url}/audio/transcriptions`,
      { method: 'POST', headers: { Authorization: `Bearer ${serving.api_key}` }, body: form },
      TRANSCRIBE_TIMEOUT_MS,
    );
    const data = await readOpenAI(res);
    const text = String(data.text || '').trim();
    log.info('assistant', `transcribe model=${model.id} chars=${text.length} ms=${Date.now() - started}`);
    return text;
  }

  // Reads text from an image with the live vision model (Qwen VL). dataUrl: a data: image URL.
  async function visionRead(dataUrl, prompt) {
    const started = Date.now();
    const [serving, models] = await Promise.all([callBackend('GET', '/api/serving'), callBackend('GET', '/api/models')]);
    const vision = models.models.find((m) => m.family === 'vision' && m.state === 'live');
    if (!vision) throw new Error('No vision model is live. Load Qwen VL in Menu › Models and press PLAY.');
    const res = await postJson(`${serving.base_url}/chat/completions`, { Authorization: `Bearer ${serving.api_key}` }, {
      model: vision.id,
      stream: false,
      max_tokens: 1024,
      messages: [{
        role: 'user',
        content: [
          { type: 'text', text: prompt },
          { type: 'image_url', image_url: { url: dataUrl } },
        ],
      }],
    });
    const data = readResult(res);
    const text = String(data.choices?.[0]?.message?.content ?? '').trim();
    log.info('assistant', `vision model=${vision.id} chars=${text.length} ms=${Date.now() - started}`);
    return text;
  }

  // ----- realtime transcription (push to talk) -----
  // One session at a time. onDelta(text) gets the words as they are recognized.
  let stream = null;

  async function startStream(onDelta) {
    cancelStream();
    const { serving, model } = await liveModel('transcription');
    if (!model) throw new Error('No Whisper model is live. Open Menu › Models and press PLAY on a Whisper model.');
    const url = new URL(`${serving.base_url}/realtime`);
    url.protocol = 'ws:';
    // English: naming the language skips Whisper's per-decode language detection, which is most of the latency.
    const session = new TranscriptionStream({ url: url.toString(), key: serving.api_key, model: model.id, language: 'en', onDelta, log });
    stream = session;
    try {
      await session.start();
    } catch (err) {
      if (stream === session) stream = null;
      throw err;
    }
    log.info('assistant', `stream started model=${model.id}`);
  }

  // pcm: 16-bit little-endian mono samples at 24 kHz.
  function streamAudio(pcm) {
    if (stream) stream.append(pcm);
  }

  // Commits the audio and resolves with the final transcript.
  async function finishStream() {
    const session = stream;
    stream = null;
    if (!session) throw new Error('No transcription session is open.');
    const text = await session.finish();
    log.info('assistant', `stream finished chars=${text.length}`);
    return text;
  }

  function cancelStream() {
    if (stream) stream.close();
    stream = null;
  }

  // Chat with the live vision model. messages may carry image parts. Returns the reply text.
  async function visionChat(messages) {
    const started = Date.now();
    const [serving, models] = await Promise.all([callBackend('GET', '/api/serving'), callBackend('GET', '/api/models')]);
    const vision = models.models.find((m) => m.family === 'vision' && m.state === 'live');
    if (!vision) throw new Error('No vision model is live. Load Qwen VL in Menu › Models and press PLAY.');
    const res = await postJson(`${serving.base_url}/chat/completions`, { Authorization: `Bearer ${serving.api_key}` }, {
      model: vision.id,
      stream: false,
      max_tokens: 512,
      messages,
    });
    const data = readResult(res);
    const text = data.choices?.[0]?.message?.content;
    if (typeof text !== 'string') throw new Error('The vision model returned no text.');
    log.info('assistant', `vision chat model=${vision.id} ms=${Date.now() - started} status=${res.status}`);
    return text;
  }

  return { status, chat, transcribe, visionRead, visionChat, startStream, streamAudio, finishStream, cancelStream };
}

// POST JSON with Node's http module. Unlike fetch(), it sets no timeout, so a long reply can finish.
function postJson(url, headers, payload) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const body = JSON.stringify(payload);
    const req = http.request(
      {
        protocol: u.protocol,
        hostname: u.hostname,
        port: u.port,
        path: `${u.pathname}${u.search}`,
        method: 'POST',
        headers: { ...headers, 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) },
      },
      (res) => {
        let text = '';
        res.setEncoding('utf8');
        res.on('data', (chunk) => { text += chunk; });
        res.on('end', () => {
          let json = null;
          try { json = JSON.parse(text); } catch { /* not JSON: reported below */ }
          resolve({ status: res.statusCode, statusText: res.statusMessage, json });
        });
      },
    );
    req.on('error', (err) => reject(new Error(`Could not reach the model server: ${err.message}`)));
    req.end(body);
  });
}

// Turns a postJson result into the parsed reply, or throws with the server's message.
function readResult(res) {
  if (res.status < 200 || res.status >= 300) {
    const message = res.json?.error?.message || res.statusText || 'Request failed';
    throw new Error(`${res.status}: ${message}`);
  }
  return res.json || {};
}

async function fetchWithTimeout(url, init, ms) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (err.name === 'AbortError') throw new Error('The request timed out.');
    throw new Error(`Could not reach the model server: ${err.message}`);
  } finally {
    clearTimeout(timer);
  }
}

async function readOpenAI(res) {
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const message = data?.error?.message || res.statusText || 'Request failed';
    throw new Error(`${res.status}: ${message}`);
  }
  return data || {};
}

// ----- Fn key -------------------------------------------------------------------------

// The helper is built ahead of time (build/compile-fn-helper.js) and shipped inside the app
// bundle. This only finds it. Nothing is compiled or written at runtime.
function findFnHelper() {
  const candidates = [
    path.join(process.resourcesPath || '', 'bin', 'tinytracks-fn-key'), // packaged app
    path.join(__dirname, '..', 'build', 'bin', 'tinytracks-fn-key'), // npm start
  ];
  return candidates.find((p) => fs.existsSync(p)) || null;
}

// onEvent({ type: 'down' | 'up' } | { type: 'error', message })
// Returns { stop(), paste() }. paste() presses Cmd+V in the frontmost app.
function watchFnKey({ onEvent, log }) {
  if (process.platform !== 'darwin') {
    onEvent({ type: 'error', message: 'The Fn key is only supported on macOS.' });
    return { stop() {}, paste() {} };
  }
  const binary = findFnHelper();
  if (!binary) {
    const message = 'The Fn key helper is missing from the app. Rebuild with npm run dist.';
    log.error('fn-key', message);
    onEvent({ type: 'error', message });
    return { stop() {}, paste() {} };
  }

  let child = null;
  let stopped = false;
  child = spawn(binary, [], { stdio: ['pipe', 'pipe', 'pipe'] });
  log.info('fn-key', `helper started pid=${child.pid} binary=${binary}`);
  let buffer = '';
  child.stdout.on('data', (chunk) => {
    buffer += chunk.toString();
    let i;
    while ((i = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, i).trim();
      buffer = buffer.slice(i + 1);
      log.debug('fn-key', `helper stdout: ${JSON.stringify(line)}`);
      if (line === 'down' || line === 'up') onEvent({ type: line });
      else if (line === 'pasted') log.info('fn-key', 'pasted into the frontmost app');
    }
  });
  child.stderr.on('data', (chunk) => {
    const text = chunk.toString().trim();
    log.warn('fn-key', `helper stderr: ${text}`);
    if (text.includes('monitor-failed')) {
      onEvent({ type: 'error', message: 'The Fn key listener could not start. Restart the app.' });
    }
    if (text.includes('accessibility-denied')) {
      onEvent({
        type: 'error',
        message: 'To paste dictated text into other apps, allow TinyTracks in System Settings › Privacy & Security › Accessibility.',
      });
    }
  });
  child.on('exit', (code, signal) => {
    child = null;
    log.warn('fn-key', `helper exited code=${code} signal=${signal} stopped=${stopped}`);
    if (!stopped) onEvent({ type: 'error', message: 'The Fn key helper stopped.' });
  });

  return {
    stop() {
      stopped = true;
      if (child) child.kill();
    },
    paste() {
      if (child && child.stdin.writable) child.stdin.write('paste\n');
      else log.warn('fn-key', 'paste requested but the helper is not running');
    },
  };
}

// Asks for microphone access up front so macOS shows the prompt once, at launch.
async function requestMicrophone() {
  if (process.platform !== 'darwin') return true;
  try {
    return await systemPreferences.askForMediaAccess('microphone');
  } catch {
    return false;
  }
}

module.exports = { createAssistant, watchFnKey, requestMicrophone };
