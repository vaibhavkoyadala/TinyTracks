// Dedicated driver for the TinyTracks window. Computer use works inside this window only, and it never
// takes focus: no call here raises, shows, focuses or activates the window, so the user can keep working in
// other apps while the agent runs.
//
// - Screenshots come from the window's own capture (win.capturePage).
// - Mouse and key input go to the window's web contents (webContents.sendInputEvent). That does not move the
//   system cursor and does not type into other apps.
// - Text is inserted only into a field that already has focus inside this page.
// Nothing here needs Screen Recording or Accessibility permission.

const { KEY_CODES } = require('./computer_actions');

const SHOT_WIDTH = 800;  // the model sees this width; a smaller image means far fewer tokens to read
const SETTLE_MS = 300;   // give the UI a moment to react before the next screenshot
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Keys that produce a character in a text field. Enter needs the carriage-return character as well, or
// forms may not submit.
const CHAR_FOR_KEY = { 'Return': '\r', 'Space': ' ', 'Tab': '\t' };

// Chrome DevTools Protocol key descriptions for the allowlisted keys (Electron key name -> CDP key event).
const CDP_KEYS = {
  Return: { key: 'Enter', code: 'Enter', keyCode: 13, text: '\r' },
  Tab: { key: 'Tab', code: 'Tab', keyCode: 9, text: '' },
  Escape: { key: 'Escape', code: 'Escape', keyCode: 27, text: '' },
  Backspace: { key: 'Backspace', code: 'Backspace', keyCode: 8, text: '' },
  Space: { key: ' ', code: 'Space', keyCode: 32, text: ' ' },
  Left: { key: 'ArrowLeft', code: 'ArrowLeft', keyCode: 37, text: '' },
  Up: { key: 'ArrowUp', code: 'ArrowUp', keyCode: 38, text: '' },
  Right: { key: 'ArrowRight', code: 'ArrowRight', keyCode: 39, text: '' },
  Down: { key: 'ArrowDown', code: 'ArrowDown', keyCode: 40, text: '' },
};
const CDP_MODIFIER = { meta: 4, ctrl: 2, alt: 1, shift: 8 };

// The page is driven through its own debugger session. Input sent this way reaches the page without the
// window being focused, the same way browser automation tools type into background pages.
function debuggerFor(wc) {
  if (!wc.debugger.isAttached()) wc.debugger.attach('1.3');
  return wc.debugger;
}

async function cdp(wc, method, params) {
  return debuggerFor(wc).sendCommand(method, params);
}

async function cdpClick(wc, x, y) {
  const base = { x, y, button: 'left', clickCount: 1 };
  await cdp(wc, 'Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
  await cdp(wc, 'Input.dispatchMouseEvent', { type: 'mousePressed', ...base });
  await cdp(wc, 'Input.dispatchMouseEvent', { type: 'mouseReleased', ...base });
}

async function cdpKey(wc, electronKey, modifiers) {
  const spec = CDP_KEYS[electronKey];
  const modifierBits = modifiers.reduce((bits, m) => bits | (CDP_MODIFIER[m] || 0), 0);
  if (spec) {
    const text = modifiers.length ? '' : spec.text;
    await cdp(wc, 'Input.dispatchKeyEvent', { type: text ? 'keyDown' : 'rawKeyDown', modifiers: modifierBits, ...spec, text });
    await cdp(wc, 'Input.dispatchKeyEvent', { type: 'keyUp', modifiers: modifierBits, ...spec, text: '' });
    return;
  }
  // Letter shortcuts such as cmd+a: the key is the letter itself.
  const letter = electronKey.toUpperCase();
  const keyCode = letter.charCodeAt(0);
  const desc = { key: electronKey, code: `Key${letter}`, keyCode, windowsVirtualKeyCode: keyCode };
  await cdp(wc, 'Input.dispatchKeyEvent', { type: 'rawKeyDown', modifiers: modifierBits, ...desc });
  await cdp(wc, 'Input.dispatchKeyEvent', { type: 'keyUp', modifiers: modifierBits, ...desc });
}

function requireWindow(win) {
  if (!win || win.isDestroyed()) throw new Error('The TinyTracks window is not open.');
  return win;
}

// Captures the TinyTracks window, scaled to SHOT_WIDTH. Returns the PNG as a data URL plus the sizes
// needed to map model coordinates to window points.
async function screenshot(win) {
  requireWindow(win);
  const full = (await win.capturePage()).resize({ width: SHOT_WIDTH });
  if (full.isEmpty()) throw new Error('The window could not be captured.');
  const { width, height } = full.getSize();
  const [pointWidth, pointHeight] = win.getContentSize();
  return {
    dataUrl: `data:image/png;base64,${full.toPNG().toString('base64')}`,
    width,
    height,
    pointWidth,
    pointHeight,
  };
}

// Called once at the start of a run. Moves focus off the chat box inside the page, which has it right after
// the user sends a goal. Otherwise the first typed text would go into the chat. The window itself is not raised.
async function prepare(win) {
  requireWindow(win);
  await win.webContents.executeJavaScript(
    "(() => { const el = document.activeElement; if (el && el.id === 'chat-input') el.blur(); })()",
  );
}

// What is under a point, so the agent (and the log) can see whether a click hit a field or a button.
async function hitTest(wc, x, y) {
  return wc.executeJavaScript(`(() => {
    const el = document.elementFromPoint(${Number(x)}, ${Number(y)});
    if (!el) return 'nothing';
    const id = el.id ? '#' + el.id : '';
    return el.tagName.toLowerCase() + id;
  })()`);
}

// Runs the protocol version; if the debugger session is unavailable, falls back to the input-event version.
async function withFallback(primary, fallback) {
  try {
    await primary();
  } catch (err) {
    fallback();
  }
}

// Runs one validated action inside the window. point: { x, y } in window points (click only).
// Returns { ok: true, ... } or throws with a message the agent can act on.
async function perform(win, action, point) {
  requireWindow(win);
  const wc = win.webContents;
  switch (action.action) {
    case 'click': {
      const x = Math.round(point.x);
      const y = Math.round(point.y);
      const hit = await hitTest(wc, x, y);
      await withFallback(
        () => cdpClick(wc, x, y),
        () => {
          wc.sendInputEvent({ type: 'mouseMove', x, y });
          wc.sendInputEvent({ type: 'mouseDown', x, y, button: 'left', clickCount: 1 });
          wc.sendInputEvent({ type: 'mouseUp', x, y, button: 'left', clickCount: 1 });
        },
      );
      await sleep(SETTLE_MS);
      return { ok: true, hit };
    }
    case 'type': {
      // Text only goes into a real field, and never into the chat box.
      const focus = await wc.executeJavaScript(`(() => {
        const el = document.activeElement;
        if (!el) return 'none';
        if (el.id === 'chat-input') return 'chat';
        const editable = el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable;
        return editable ? 'field' : 'none';
      })()`);
      if (focus === 'chat') throw new Error('The chat box has focus. Click the text field you want first.');
      if (focus !== 'field') throw new Error('No text field has focus. Click the field first, then type.');
      await withFallback(
        () => cdp(wc, 'Input.insertText', { text: action.text }),
        () => wc.insertText(action.text),
      );
      await sleep(SETTLE_MS);
      return { ok: true };
    }
    case 'key': {
      const spec = KEY_CODES[action.key];
      const modifiers = spec.modifiers || [];
      await withFallback(
        () => cdpKey(wc, spec.key, modifiers),
        () => {
          wc.sendInputEvent({ type: 'keyDown', keyCode: spec.key, modifiers });
          const ch = CHAR_FOR_KEY[spec.key];
          if (ch !== undefined && modifiers.length === 0) wc.sendInputEvent({ type: 'char', keyCode: ch });
          wc.sendInputEvent({ type: 'keyUp', keyCode: spec.key, modifiers });
        },
      );
      await sleep(SETTLE_MS);
      return { ok: true };
    }
    case 'scroll': {
      const [w, h] = win.getContentSize();
      // Positive dy scrolls the page down.
      wc.sendInputEvent({ type: 'mouseWheel', x: Math.round(w / 2), y: Math.round(h / 2), deltaX: 0, deltaY: -action.dy * 40 });
      await sleep(SETTLE_MS);
      return { ok: true };
    }
    default:
      return { ok: true };
  }
}

module.exports = { screenshot, prepare, perform, hitTest, CHAR_FOR_KEY };
