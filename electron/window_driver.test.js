// Run with: node --test electron/window_driver.test.js
// A fake window records every call, so the tests can check that the driver never raises or focuses the window.
const test = require('node:test');
const assert = require('node:assert/strict');
const driver = require('./window_driver');

function fakeWindow({ hit = 'button#btab-new', focused = 'INPUT#b-url', debuggerFails = false } = {}) {
  const calls = [];
  const events = [];
  const cdpCalls = [];
  const record = (name) => (...args) => calls.push([name, ...args]);
  const wc = {
    sendInputEvent: (e) => events.push(e),
    insertText: async (text) => calls.push(['insertText', text]),
    debugger: {
      attached: false,
      isAttached() { return this.attached; },
      attach() {
        if (debuggerFails) throw new Error('debugger unavailable');
        this.attached = true;
      },
      async sendCommand(method, params) {
        cdpCalls.push([method, params]);
        return {};
      },
    },
    executeJavaScript: async (script) => {
      if (script.includes('elementFromPoint')) return hit;
      if (script.includes('activeElement')) return focused === 'chat-input' ? 'chat' : 'field';
      return undefined;
    },
  };
  const win = {
    webContents: wc,
    isDestroyed: () => false,
    getContentSize: () => [1440, 900],
    focus: record('focus'),
    show: record('show'),
    showInactive: record('showInactive'),
    moveTop: record('moveTop'),
    setAlwaysOnTop: record('setAlwaysOnTop'),
    capturePage: async () => ({ resize: () => ({ isEmpty: () => false, getSize: () => ({ width: 800, height: 500 }), toPNG: () => Buffer.from('png') }) }),
  };
  return { win, calls, events, cdpCalls };
}

const NEVER_RAISES = ['focus', 'show', 'showInactive', 'moveTop', 'setAlwaysOnTop'];

test('a click goes through the page debugger at the given point and never raises the window', async () => {
  const { win, calls, events, cdpCalls } = fakeWindow();
  const result = await driver.perform(win, { action: 'click', x: 1, y: 2 }, { x: 100, y: 60 });
  assert.equal(result.ok, true);
  assert.equal(result.hit, 'button#btab-new');
  const mouse = cdpCalls.filter(([m]) => m === 'Input.dispatchMouseEvent').map(([, p]) => p.type);
  assert.deepEqual(mouse, ['mouseMoved', 'mousePressed', 'mouseReleased']);
  assert.ok(cdpCalls.every(([, p]) => p.x === 100 && p.y === 60));
  assert.equal(events.length, 0, 'no OS-style input events when the debugger works');
  for (const name of NEVER_RAISES) assert.ok(!calls.some(([n]) => n === name), `${name} must not be called`);
});

test('every action leaves the window alone, including keys, scroll and screenshot', async () => {
  const { win, calls } = fakeWindow();
  await driver.perform(win, { action: 'key', key: 'enter' }, null);
  await driver.perform(win, { action: 'scroll', dy: 1 }, null);
  await driver.screenshot(win);
  for (const name of NEVER_RAISES) assert.ok(!calls.some(([n]) => n === name), `${name} must not be called`);
});

test('enter is a keyDown with the carriage-return text, then keyUp', async () => {
  const { win, cdpCalls } = fakeWindow();
  await driver.perform(win, { action: 'key', key: 'enter' }, null);
  const keys = cdpCalls.filter(([m]) => m === 'Input.dispatchKeyEvent').map(([, p]) => [p.type, p.key, p.text]);
  assert.deepEqual(keys, [['keyDown', 'Enter', '\r'], ['keyUp', 'Enter', '']]);
});

test('cmd shortcuts send the Meta modifier and no text', async () => {
  const { win, cdpCalls } = fakeWindow();
  await driver.perform(win, { action: 'key', key: 'cmd+a' }, null);
  const [down] = cdpCalls.filter(([m]) => m === 'Input.dispatchKeyEvent');
  assert.equal(down[1].modifiers, 4);
  assert.equal(down[1].text, undefined);
});

test('type inserts text through the debugger into a focused field', async () => {
  const { win, cdpCalls } = fakeWindow({ focused: 'INPUT#b-url' });
  await driver.perform(win, { action: 'type', text: 'hello' }, null);
  assert.deepEqual(cdpCalls.find(([m]) => m === 'Input.insertText'), ['Input.insertText', { text: 'hello' }]);
});

test('type refuses the chat box', async () => {
  const { win, cdpCalls } = fakeWindow({ focused: 'chat-input' });
  await assert.rejects(driver.perform(win, { action: 'type', text: 'x' }, null), /chat box has focus/);
  assert.equal(cdpCalls.length, 0);
});

test('when the debugger cannot attach, a click falls back to input events and still does not raise the window', async () => {
  const { win, calls, events } = fakeWindow({ debuggerFails: true });
  await driver.perform(win, { action: 'click', x: 1, y: 1 }, { x: 10, y: 20 });
  assert.deepEqual(events.map((e) => e.type), ['mouseMove', 'mouseDown', 'mouseUp']);
  for (const name of NEVER_RAISES) assert.ok(!calls.some(([n]) => n === name), `${name} must not be called`);
});

test('a closed window is reported, not driven', async () => {
  const { win } = fakeWindow();
  win.isDestroyed = () => true;
  await assert.rejects(driver.perform(win, { action: 'click', x: 1, y: 1 }, { x: 1, y: 1 }), /not open/);
});
