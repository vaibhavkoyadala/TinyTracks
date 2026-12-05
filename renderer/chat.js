// Chat panel and push-to-talk. Loaded after app.js, so `$`, `el` and `refreshVoicePanel` (defined there) are available.
//
// Push to talk: hold Fn to record, release to transcribe. The main process reports the Fn key;
// this file records the microphone at 16 kHz mono and sends the WAV to the live Whisper model.
// The transcript is added to the chat box, so the user can edit it before sending.


// Logs go to the app log file through the main process. Never throws, so logging cannot break the UI.
function log(level, scope, message) {
  try {
    window.logger.write(level, scope, message);
  } catch {
    // logger unavailable (e.g. preload failed): skip
  }
}

window.addEventListener('error', (e) => log('error', 'page', `uncaught: ${e.message} at ${e.filename}:${e.lineno}`));
window.addEventListener('unhandledrejection', (e) => log('error', 'page', `unhandled rejection: ${e.reason && e.reason.stack || e.reason}`));

// ----- chat ------------------------------------------------------------------------------

const history = []; // [{ role, content }], sent to the model with each request
let chatBusy = false;

function setChatMsg(text, isError = false) {
  const m = $('chat-msg');
  m.textContent = text || '';
  m.className = text ? (isError ? 'msg error' : 'msg') : 'msg';
}

function scrollChatToEnd() {
  const log = $('chat-log');
  log.scrollTop = log.scrollHeight;
}

// Adds one message to the log. Text always goes in via textContent.
function addBubble(role, text) {
  $('chat-empty').hidden = true;
  const bubble = el('div', { class: `bubble ${role}` }, el('div', { class: 'bubble-text', text }));
  $('chat-log').append(bubble);
  scrollChatToEnd();
  return bubble;
}

async function sendChat(raw) {
  const content = raw.trim();
  if (!content || chatBusy) return;
  chatBusy = true;
  updateSendButton();
  setChatMsg('');
  $('chat-input').value = '';

  log('info', 'chat', `send chars=${content.length} history=${history.length}`);
  addBubble('user', content);
  history.push({ role: 'user', content });
  const pending = addBubble('assistant pending', 'Thinking…');
  const image = pendingImage;
  pendingImage = null;
  renderAttachment();
  try {
    // Computer use works from the screen, so an attached image is not sent in that mode.
    const computerUse = $('chat-computer').checked;
    if (computerUse) $('chat-computer-stop').hidden = false;
    let reply;
    // Each computer-use step reports here, so the pending bubble shows progress instead of "Thinking…".
    const stopProgress = computerUse
      ? window.assistant.onComputerProgress((text) => {
        pending.querySelector('.bubble-text').textContent = text;
        log('info', 'computer', text);
      })
      : () => {};
    try {
      reply = computerUse
        ? await window.assistant.computer(history)
        : await window.assistant.chat(history, image ? image.dataUrl : null, selectedChatModel());
    } finally {
      stopProgress();
      $('chat-computer-stop').hidden = true;
    }
    for (const step of reply.steps) addStepBubble(step, pending);
    pending.className = 'bubble assistant';
    pending.querySelector('.bubble-text').textContent = reply.answer;
    history.push({ role: 'assistant', content: reply.answer });
  } catch (err) {
    pending.remove();
    log('error', 'chat', `failed: ${err.message}`);
    history.pop(); // drop the message that got no answer, so the next try starts clean
    setChatMsg(err.message, true);
    $('chat-input').value = content;
  } finally {
    chatBusy = false;
    updateSendButton();
    scrollChatToEnd();
  }
}

// A tool call the agent made, shown above its answer. Only the name, arguments and outcome are shown.
function addStepBubble(step, before) {
  const args = Object.keys(step.args || {}).length ? JSON.stringify(step.args) : '';
  const outcome = step.result && step.result.error ? `error: ${step.result.error}` : 'ok';
  const node = el('div', { class: 'bubble step' },
    el('div', { class: 'bubble-text', text: `⚙ ${step.name}${args ? ` ${args}` : ''} · ${outcome}` }));
  before.before(node);
}

// The image the user attached for the next message. Sent with that message only.
let pendingImage = null;

function renderAttachment() {
  const chip = $('chat-attachment');
  chip.hidden = !pendingImage;
  if (pendingImage) $('chat-attachment-name').textContent = pendingImage.name;
}

async function attachImage() {
  setChatMsg('');
  try {
    const image = await window.assistant.pickImage();
    if (image) {
      pendingImage = image;
      renderAttachment();
    }
  } catch (err) {
    setChatMsg(err.message, true);
  }
}

function updateSendButton() {
  $('chat-send').disabled = chatBusy;
}

function clearChat() {
  if (chatBusy) return;
  history.length = 0;
  $('chat-log').replaceChildren($('chat-empty'));
  $('chat-empty').hidden = false;
  setChatMsg('');
}

// The model picker: every live chat model. The choice is remembered across launches.
const CHAT_MODEL_KEY = 'tinytracks.chatModel';
let chatModelSignature = null;

function savedChatModel() {
  try {
    return localStorage.getItem(CHAT_MODEL_KEY);
  } catch {
    return null;
  }
}

function selectedChatModel() {
  return $('chat-model-select').value || null;
}

function populateChatModels(chats) {
  const select = $('chat-model-select');
  const signature = chats.map((m) => m.id).join(',');
  if (signature !== chatModelSignature) {
    chatModelSignature = signature;
    if (chats.length === 0) {
      select.replaceChildren(el('option', { value: '', text: 'No chat model live' }));
    } else {
      const previous = select.value || savedChatModel();
      select.replaceChildren(...chats.map((m) => el('option', { value: m.id, text: m.name })));
      if (chats.some((m) => m.id === previous)) select.value = previous;
    }
  }
  select.disabled = chats.length === 0;
}

// Shows which live chat models exist and the transcription model, or what is missing.
async function refreshChatStatus() {
  try {
    const s = await window.assistant.status();
    $('voice-stt').textContent = s.transcription ? s.transcription.name : 'No Whisper model is live';
    populateChatModels(s.chats);
    $('voice-chat').textContent = s.chats.length ? s.chats.map((m) => m.name).join(', ') : 'No chat model is live';
  } catch {
    $('chat-model-select').replaceChildren(el('option', { value: '', text: 'Waiting for backend…' }));
  }
}

$('chat-model-select').addEventListener('change', () => {
  try {
    localStorage.setItem(CHAT_MODEL_KEY, selectedChatModel() || '');
  } catch {
    // storage unavailable: the choice is not remembered
  }
});

$('chat-form').addEventListener('submit', (e) => {
  e.preventDefault();
  sendChat($('chat-input').value);
});
$('chat-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendChat($('chat-input').value);
  }
});
$('chat-clear').addEventListener('click', clearChat);
$('chat-attach').addEventListener('click', attachImage);
$('chat-computer-stop').addEventListener('click', () => {
  window.assistant.computerStop();
  log('info', 'chat', 'computer use: stop pressed');
});
$('chat-attachment-remove').addEventListener('click', () => {
  pendingImage = null;
  renderAttachment();
});

// Text dictated while TinyTracks is active goes into the chat box, for the user to edit before sending.
function appendToChatInput(text) {
  const input = $('chat-input');
  const current = input.value.replace(/\s+$/, '');
  input.value = current ? `${current} ${text}` : text;
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
}

window.assistant.onDictation((text) => {
  log('info', 'chat', `dictation chars=${text.length}`);
  appendToChatInput(text);
  $('voice-last').textContent = text;
});

// Settings › Push to talk: the parts of the voice feature, and the Fn helper's state.
function refreshVoicePanel() {
  refreshChatStatus();
  if ($('voice-helper').className !== 'err-text') {
    $('voice-helper').textContent = 'Listening';
  }
}

setInterval(refreshChatStatus, 3000);
refreshChatStatus();
updateSendButton();
