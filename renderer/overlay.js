// The push-to-talk pill. It runs in its own window, which stays alive and is never throttled, so
// recording works while another app has focus. Hold Fn: record. Release: transcribe, then deliver.
//
// Delivery is decided by the main process: the chat box if TinyTracks is active, otherwise the
// frontmost app (paste).

const SAMPLE_RATE = 16000;
const LIVE_RATE = 24000; // the realtime socket takes 16-bit PCM at 24 kHz
const MAX_RECORD_SECONDS = 120; // keeps the WAV well under the server's 25 MB limit
const MIN_RECORD_SECONDS = 0.3; // shorter presses are ignored (accidental taps)
const BARS = 9;

// Logs go to the app log file through the main process. Never throws.
function log(level, scope, message) {
  try {
    window.logger.write(level, scope, message);
  } catch {
    // logger unavailable: skip
  }
}

window.addEventListener('error', (e) => log('error', 'overlay', `uncaught: ${e.message} at ${e.filename}:${e.lineno}`));
window.addEventListener('unhandledrejection', (e) => log('error', 'overlay', `unhandled rejection: ${e.reason && e.reason.stack || e.reason}`));

// ----- pill ------------------------------------------------------------------------------

const pill = document.getElementById('pill');
const label = document.getElementById('label');
const bars = [...document.querySelectorAll('#bars span')];
let level = 0; // 0..1, set by the audio callback while recording
let meterTimer = null;

function setState(state, text) {
  pill.dataset.state = state;
  label.textContent = text;
}

// Redraws the bars about 30 times a second. Idle bars sit at a low baseline.
function startMeter() {
  stopMeter();
  meterTimer = setInterval(() => {
    const shape = [0.5, 0.75, 0.95, 1, 0.85, 1, 0.95, 0.75, 0.5];
    bars.forEach((bar, i) => {
      const h = 0.15 + Math.min(1, level * 4) * shape[i];
      bar.style.transform = `scaleY(${Math.min(1, h).toFixed(3)})`;
    });
  }, 33);
}

function stopMeter() {
  if (meterTimer) clearInterval(meterTimer);
  meterTimer = null;
  level = 0;
  bars.forEach((bar) => { bar.style.transform = 'scaleY(0.15)'; });
}

// The overlay hides itself after a short message, unless a new press has started.
let hideTimer = null;
function finish(text, ms, state = 'done') {
  setState(state, text);
  if (hideTimer) clearTimeout(hideTimer);
  hideTimer = setTimeout(() => {
    if (rec.state === 'idle') {
      window.assistant.hideOverlay();
      setState('idle', '');
    }
  }, ms);
}

// ----- recording -------------------------------------------------------------------------

// state: idle → starting (waiting for the mic) → recording → transcribing → idle
const rec = {
  state: 'idle',
  pendingStop: false,
  stream: null,
  ctx: null,
  source: null,
  proc: null,
  chunks: [],
  length: 0,
  live: null,        // promise: true once the realtime session is open, false if it could not start
  liveReady: false,
  early: [],         // PCM sent before the session opened; flushed when it does
  partial: '',       // words recognized so far, shown while recording
};

// 16-bit little-endian PCM from float samples.
function toPcm16(samples) {
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    out[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
  }
  return new Uint8Array(out.buffer);
}

async function startRecording() {
  if (rec.state !== 'idle') return;
  if (hideTimer) clearTimeout(hideTimer);
  log('info', 'voice', 'record start');
  rec.state = 'starting';
  rec.pendingStop = false;
  rec.chunks = [];
  rec.length = 0;
  rec.liveReady = false;
  rec.early = [];
  rec.partial = '';
  setState('listening', 'Listening…');
  startMeter();
  // Open the realtime session now; the microphone takes a moment to start too.
  rec.live = window.assistant.streamStart().then(
    () => {
      rec.liveReady = true;
      for (const pcm of rec.early) window.assistant.streamAudio(pcm);
      rec.early = [];
      return true;
    },
    (err) => {
      log('warn', 'voice', `live transcription unavailable, transcribing on release: ${err.message}`);
      return false;
    },
  );

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    log('error', 'voice', `microphone unavailable: ${err.name} ${err.message}`);
    window.assistant.streamCancel();
    rec.state = 'idle';
    stopMeter();
    finish('Microphone unavailable. Check Privacy › Microphone.', 4000, 'error');
    return;
  }
  if (rec.pendingStop) {
    log('info', 'voice', 'released before the microphone started: discarded');
    stream.getTracks().forEach((t) => t.stop());
    window.assistant.streamCancel();
    rec.state = 'idle';
    stopMeter();
    window.assistant.hideOverlay();
    setState('idle', '');
    return;
  }

  const ctx = new AudioContext({ sampleRate: LIVE_RATE });
  log('info', 'voice', `microphone ready, context rate=${ctx.sampleRate} track=${stream.getAudioTracks()[0]?.label || '?'}`);
  const source = ctx.createMediaStreamSource(stream);
  // ScriptProcessor is deprecated but works in Electron's Chromium; an AudioWorklet would need a second file.
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const maxSamples = MAX_RECORD_SECONDS * ctx.sampleRate;
  proc.onaudioprocess = (e) => {
    if (rec.state !== 'recording' || rec.length >= maxSamples) return;
    const data = e.inputBuffer.getChannelData(0);
    rec.chunks.push(new Float32Array(data));
    rec.length += data.length;
    const pcm = toPcm16(data);
    if (rec.liveReady) window.assistant.streamAudio(pcm);
    else rec.early.push(pcm);
    let sum = 0;
    for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    level = Math.sqrt(sum / data.length);
  };
  source.connect(proc);
  proc.connect(ctx.destination); // required for the processor to run; its output is silent
  Object.assign(rec, { stream, ctx, source, proc, state: 'recording' });
}

async function stopRecording() {
  if (rec.state === 'starting') {
    rec.pendingStop = true;
    return;
  }
  if (rec.state !== 'recording') return;

  const { stream, ctx, source, proc } = rec;
  const rate = ctx.sampleRate;
  const chunks = rec.chunks;
  const length = rec.length;
  rec.state = 'transcribing';
  rec.chunks = [];
  rec.length = 0;
  proc.disconnect();
  source.disconnect();
  stream.getTracks().forEach((t) => t.stop());
  await ctx.close();
  stopMeter();

  log('info', 'voice', `record stop seconds=${(length / rate).toFixed(2)} samples=${length} rate=${rate}`);
  if (length < rate * MIN_RECORD_SECONDS) {
    log('info', 'voice', 'too short: ignored');
    window.assistant.streamCancel();
    rec.state = 'idle';
    window.assistant.hideOverlay();
    setState('idle', '');
    return;
  }

  setState('transcribing', 'Transcribing…');
  try {
    // The words came in while Fn was held. If the live session failed, transcribe the whole recording instead.
    let text = null;
    if (await rec.live) {
      try {
        text = await window.assistant.streamFinish();
      } catch (err) {
        log('warn', 'voice', `live transcript failed, transcribing the recording: ${err.message}`);
      }
    }
    if (text === null) {
      const pcm = resample(concat(chunks, length), rate, SAMPLE_RATE);
      text = await window.assistant.transcribe(encodeWav(pcm, SAMPLE_RATE));
    }
    log('info', 'voice', `transcribed chars=${text.length}`);
    rec.state = 'idle';
    if (!text) {
      finish('Nothing was heard', 1200);
      return;
    }
    const where = await window.assistant.deliver(text);
    finish(where === 'chat' ? 'Added to chat' : 'Pasted', 700);
  } catch (err) {
    log('error', 'voice', `failed: ${err.message}`);
    rec.state = 'idle';
    finish(err.message, 4000, 'error');
  }
}

function concat(chunks, length) {
  const out = new Float32Array(length);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

// Linear resampling. Only used when the audio device did not give us 16 kHz.
function resample(input, from, to) {
  if (from === to) return input;
  const ratio = from / to;
  const len = Math.floor(input.length / ratio);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, input.length - 1);
    const frac = pos - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

// 16-bit PCM WAV, mono.
function encodeWav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeText = (offset, text) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeText(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeText(8, 'WAVE');
  writeText(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM header size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeText(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}

// Words recognized while Fn is held: show them in the pill.
window.assistant.onStreamDelta((text) => {
  if (rec.state !== 'recording') return;
  rec.partial += text;
  setState('listening', rec.partial.trim() || 'Listening…');
});

// The Fn key, from the main process.
window.assistant.onFnKey((event) => {
  if (event.type === 'down') {
    startRecording();
  } else if (event.type === 'up') {
    stopRecording();
  } else if (event.type === 'error') {
    log('error', 'voice', event.message);
    finish(event.message, 6000, 'error');
  }
});

setState('idle', '');
