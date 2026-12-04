// One realtime transcription session over the local WebSocket (python/scripts/realtime.py).
// It runs in the main process, so the API key stays out of the renderer. The events are the ones
// OpenAI's Realtime API uses for transcription: session update, audio append, commit, and the
// delta and completed events back.

const WebSocket = require('ws');

const OPEN_TIMEOUT_MS = 10000;
const FINISH_TIMEOUT_MS = 60000;

class TranscriptionStream {
  // url: ws:// URL of /v1/realtime. key: the API key. model: a live transcription model id.
  constructor({ url, key, model, language, onDelta, log }) {
    this.url = url;
    this.key = key;
    this.model = model;
    this.language = language || null;
    this.onDelta = onDelta;
    this.log = log;
    this.ws = null;
    this.pending = null; // the request waiting for a server event: { resolve, reject, timer }
    this.closed = false;
  }

  // Connects, and resolves once the session is updated with our model and pcm16 audio.
  start() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(`${this.url}?intent=transcription`, {
        headers: { Authorization: `Bearer ${this.key}` },
        handshakeTimeout: OPEN_TIMEOUT_MS,
      });
      this.ws = ws;
      this.waiting(resolve, reject, OPEN_TIMEOUT_MS, 'connect timed out');
      ws.on('message', (raw) => this.receive(raw));
      ws.on('error', (err) => this.fail(new Error(`transcription socket: ${err.message}`)));
      ws.on('close', () => this.fail(new Error('transcription socket closed')));
      // The server sends transcription_session.created first; then we configure the session.
      this.startupResolve = () => {
        this.send({
          type: 'transcription_session.update',
          session: {
            input_audio_format: 'pcm16',
            input_audio_transcription: { model: this.model, language: this.language },
            turn_detection: null,
          },
        });
        this.waiting(resolve, reject, OPEN_TIMEOUT_MS, 'session update timed out');
      };
    });
  }

  // pcm: a Buffer of 16-bit little-endian mono samples at 24 kHz.
  append(pcm) {
    if (this.closed || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.send({ type: 'input_audio_buffer.append', audio: Buffer.from(pcm).toString('base64') });
  }

  // Commits the audio and resolves with the final transcript.
  finish() {
    return new Promise((resolve, reject) => {
      if (this.closed) return reject(new Error('transcription already closed'));
      this.waiting(resolve, reject, FINISH_TIMEOUT_MS, 'transcription timed out');
      this.send({ type: 'input_audio_buffer.commit' });
    }).finally(() => this.close());
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    this.clearPending();
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.close(1000);
    else if (this.ws) this.ws.terminate();
  }

  // ----- internals

  send(event) {
    this.ws.send(JSON.stringify(event));
  }

  waiting(resolve, reject, ms, what) {
    this.clearPending();
    const timer = setTimeout(() => this.fail(new Error(what)), ms);
    this.pending = { resolve, reject, timer };
  }

  clearPending() {
    if (this.pending) clearTimeout(this.pending.timer);
    this.pending = null;
  }

  fail(err) {
    if (this.closed && !this.pending) return;
    this.log && this.log.warn('stream', err.message);
    const pending = this.pending;
    this.clearPending();
    this.closed = true;
    if (this.ws && this.ws.readyState !== WebSocket.CLOSED) this.ws.terminate();
    if (pending) pending.reject(err);
  }

  receive(raw) {
    let event;
    try {
      event = JSON.parse(raw.toString());
    } catch {
      return;
    }
    switch (event.type) {
      case 'transcription_session.created':
        if (this.startupResolve) {
          const go = this.startupResolve;
          this.startupResolve = null;
          this.clearPending();
          go();
        }
        break;
      case 'transcription_session.updated':
        this.resolvePending(undefined);
        break;
      case 'conversation.item.input_audio_transcription.delta':
        if (typeof event.delta === 'string') this.onDelta(event.delta);
        break;
      case 'conversation.item.input_audio_transcription.completed':
        this.resolvePending(String(event.transcript || '').trim());
        break;
      case 'error': {
        const message = event.error && event.error.message ? event.error.message : 'transcription failed';
        this.fail(new Error(message));
        break;
      }
      default:
        break;
    }
  }

  resolvePending(value) {
    const pending = this.pending;
    this.clearPending();
    if (pending) pending.resolve(value);
  }
}

module.exports = { TranscriptionStream };
