// Computer use, limited to TinyTracks' own window. Screenshots use the window's own capture and input
// goes to its web contents, so macOS asks for no Screen Recording or Accessibility permission.
// Only the TinyTracks window is captured or driven; other apps and the desktop are never touched.

const { nativeImage } = require('electron');
const { KEY_CODES } = require('./computer_actions');

const SHOT_WIDTH = 800;  // the model sees this width; a smaller image means far fewer tokens to read
const SETTLE_MS = 300;   // give the UI a moment to react before the next screenshot
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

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

// Called once at the start of a run. Takes focus away from the chat box, which has it right after the user
// sends a goal. Otherwise the first typed text would go into the chat.
async function prepare(win) {
  requireWindow(win);
  await win.webContents.executeJavaScript(
    "(() => { const el = document.activeElement; if (el && el.id === 'chat-input') el.blur(); })()",
  );
}

// Runs one validated action inside the window. point: { x, y } in window points (click only).
async function perform(win, action, point) {
  requireWindow(win);
  const wc = win.webContents;
  win.focus();
  switch (action.action) {
    case 'click': {
      const x = Math.round(point.x);
      const y = Math.round(point.y);
      wc.sendInputEvent({ type: 'mouseMove', x, y });
      wc.sendInputEvent({ type: 'mouseDown', x, y, button: 'left', clickCount: 1 });
      wc.sendInputEvent({ type: 'mouseUp', x, y, button: 'left', clickCount: 1 });
      break;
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
      await wc.insertText(action.text);
      break;
    }
    case 'key': {
      const spec = KEY_CODES[action.key];
      const modifiers = spec.modifiers || [];
      wc.sendInputEvent({ type: 'keyDown', keyCode: spec.key, modifiers });
      wc.sendInputEvent({ type: 'keyUp', keyCode: spec.key, modifiers });
      break;
    }
    case 'scroll': {
      const [w, h] = win.getContentSize();
      // Positive dy scrolls the page down.
      wc.sendInputEvent({ type: 'mouseWheel', x: Math.round(w / 2), y: Math.round(h / 2), deltaX: 0, deltaY: -action.dy * 40 });
      break;
    }
    default:
      break;
  }
  await sleep(SETTLE_MS);
  return { ok: true };
}

module.exports = { screenshot, prepare, perform };
