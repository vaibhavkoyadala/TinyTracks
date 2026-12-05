// Run with: node --test electron/computer.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const { parseAction, normalizeAction, validateAction, toPoints, KEY_CODES } = require('./computer_actions');
const agent = require('./computer_agent');

const IMAGE = { width: 1280, height: 800, pointWidth: 1440, pointHeight: 900 };

test('parseAction reads the first action block', () => {
  assert.deepEqual(parseAction('ok <action>{"action":"click","x":5,"y":6}</action>').action, { action: 'click', x: 5, y: 6 });
  assert.equal(parseAction('no block here').none, true);
  assert.match(parseAction('<action>{nope</action>').error, /not valid JSON/);
});

test('a bare JSON action without tags is accepted', () => {
  assert.deepEqual(parseAction('{"action": "type", "text": "google.com"}').action, { action: 'type', text: 'google.com' });
  assert.deepEqual(parseAction('```json\n{"action": "scroll", "dy": 2}\n```').action, { action: 'scroll', dy: 2 });
  assert.match(parseAction('{"x": 1}').error, /"action" name/);
  assert.equal(parseAction('I will click the button now.').none, true);
});

test('validateAction checks bounds, text length, key allowlist and scroll range', () => {
  assert.equal(validateAction({ action: 'click', x: 10, y: 20 }, IMAGE), null);
  assert.match(validateAction({ action: 'click', x: 1280, y: 1 }, IMAGE), /outside/);
  assert.match(validateAction({ action: 'click', x: '3', y: 1 }, IMAGE), /numeric/);
  assert.equal(validateAction({ action: 'type', text: 'hi' }, IMAGE), null);
  assert.match(validateAction({ action: 'type', text: 'x'.repeat(501) }, IMAGE), /limited/);
  assert.equal(validateAction({ action: 'key', key: 'return' }, IMAGE), null);
  assert.match(validateAction({ action: 'key', key: 'cmd+q' }, IMAGE), /not allowed/);
  assert.match(validateAction({ action: 'key', key: 'constructor' }, IMAGE), /not allowed/);
  assert.equal(validateAction({ action: 'scroll', dy: -3 }, IMAGE), null);
  assert.match(validateAction({ action: 'scroll', dy: 50 }, IMAGE), /whole number/);
  assert.match(validateAction({ action: 'launch' }, IMAGE), /Unknown action/);
});

test('no destructive quit or close shortcut is allowed', () => {
  for (const k of Object.keys(KEY_CODES)) assert.ok(!/cmd\+(q|w|delete)/.test(k), k);
});

test('common key names are accepted', () => {
  assert.equal(validateAction({ action: 'key', key: 'enter' }, IMAGE), null);
  assert.equal(validateAction({ action: 'key', key: 'esc' }, IMAGE), null);
  assert.equal(validateAction({ action: 'key', key: 'backspace' }, IMAGE), null);
});

test('a click with the coordinates in one array is normalized', () => {
  assert.deepEqual(normalizeAction({ action: 'click', x: [219, 113] }), { action: 'click', x: 219, y: 113 });
  assert.equal(validateAction(normalizeAction({ action: 'click', x: [219, 113] }), IMAGE), null);
  assert.deepEqual(normalizeAction({ action: 'click', x: 5, y: 6 }), { action: 'click', x: 5, y: 6 });
});

test('toPoints scales screenshot pixels to screen points', () => {
  assert.equal(toPoints(640, 1280, 1440), 720);
});

function fakeDeps(replies, extra = {}) {
  const performed = [];
  return {
    performed,
    deps: {
      screenshot: async () => ({ dataUrl: 'data:image/png;base64,AAA', ...IMAGE }),
      vision: async () => replies.shift(),
      perform: async (action, point) => { performed.push({ action, point }); return { ok: true }; },
      confirm: async () => true,
      isStopped: () => false,
      ...extra,
    },
  };
}

test('the loop clicks, then finishes with done', async () => {
  const { deps, performed } = fakeDeps([
    '<action>{"action":"click","x":640,"y":400}</action>',
    '<action>{"action":"done","answer":"Opened it."}</action>',
  ]);
  const out = await agent.run({ messages: [{ role: 'user', content: 'open the file' }], ...deps });
  assert.equal(out.answer, 'Opened it.');
  assert.equal(out.steps.length, 1);
  assert.deepEqual(performed[0].point, { x: 720, y: 450 });
});

test('a bad action is reported back and the loop goes on', async () => {
  const { deps } = fakeDeps([
    '<action>{"action":"key","key":"cmd+q"}</action>',
    'no action here',
    '<action>{"action":"done","answer":"done"}</action>',
  ]);
  const out = await agent.run({ messages: [{ role: 'user', content: 'x' }], ...deps });
  assert.equal(out.answer, 'done');
  assert.match(out.steps[0].result.error, /not allowed/);
  assert.match(out.steps[1].result.error, /exactly one/);
});

test('when the user declines, nothing runs', async () => {
  const { deps, performed } = fakeDeps([]);
  const out = await agent.run({ messages: [{ role: 'user', content: 'x' }], ...deps, confirm: async () => false });
  assert.match(out.answer, /not allowed/);
  assert.equal(performed.length, 0);
});

test('Stop ends the run before the next action', async () => {
  let stopped = false;
  const { deps, performed } = fakeDeps(['<action>{"action":"click","x":1,"y":1}</action>'], {
    perform: async (action, point) => { performed.push(action); stopped = true; return { ok: true }; },
    isStopped: () => stopped,
  });
  const out = await agent.run({ messages: [{ role: 'user', content: 'x' }], ...deps });
  assert.equal(out.answer, 'Stopped.');
  assert.equal(performed.length, 1);
});

test('the run has a step limit', async () => {
  const { deps } = fakeDeps(Array(agent.MAX_ACTIONS + 2).fill('<action>{"action":"scroll","dy":1}</action>'));
  const out = await agent.run({ messages: [{ role: 'user', content: 'x' }], ...deps });
  assert.match(out.answer, /stopped after 15 actions/);
  assert.equal(out.steps.length, agent.MAX_ACTIONS);
});

test('a run needs a goal', async () => {
  const { deps } = fakeDeps([]);
  await assert.rejects(agent.run({ messages: [{ role: 'assistant', content: 'hi' }], ...deps }), /Say what to do/);
});

test('the first complete action object is read even with stray text or braces', () => {
  assert.deepEqual(parseAction('{"action": "click", "x": 227, "y": 61}}').action, { action: 'click', x: 227, y: 61 });
  assert.deepEqual(parseAction('every other click\n{"action": "type", "text": "lossfunk.com"}').action, { action: 'type', text: 'lossfunk.com' });
  assert.deepEqual(parseAction('{"action": "type", "text": "a {b} \\"c\\""}').action, { action: 'type', text: 'a {b} "c"' });
});

test('a Qwen computer_use tool call is read and its grid click is converted to pixels', () => {
  const { gridToPixels } = require('./computer_actions');
  const parsed = parseAction('<tool_call>{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 250]}}</tool_call>');
  assert.equal(parsed.action.action, 'click');
  assert.equal(parsed.action.grid, true);
  const px = gridToPixels(parsed.action, IMAGE);
  assert.equal(px.grid, undefined);
  assert.equal(px.x, Math.round(500 * (IMAGE.width - 1) / 999));
  assert.equal(px.y, Math.round(250 * (IMAGE.height - 1) / 999));
  assert.equal(validateAction(px, IMAGE), null);
});

test('terminate, key, type and scroll tool calls map to the internal actions', () => {
  const call = (args) => parseAction(`<tool_call>${JSON.stringify({ name: 'computer_use', arguments: args })}</tool_call>`).action;
  assert.deepEqual(call({ action: 'terminate', status: 'success', answer: 'Opened it.' }), { action: 'done', answer: 'Opened it.' });
  assert.deepEqual(call({ action: 'key', keys: 'enter' }), { action: 'key', key: 'enter' });
  assert.deepEqual(call({ action: 'type', text: 'hi' }), { action: 'type', text: 'hi' });
  assert.deepEqual(call({ action: 'scroll', pixels: 120 }), { action: 'scroll', dy: 3 });
  assert.deepEqual(call({ action: 'scroll', pixels: -800 }), { action: 'scroll', dy: -10 });
});

test('a tool call with an unknown action or a bad coordinate is reported', () => {
  assert.match(parseAction('<tool_call>{"name": "computer_use", "arguments": {"action": "launch"}}</tool_call>').error, /Unknown computer_use action/);
  assert.match(parseAction('<tool_call>{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": 5}}</tool_call>').error, /coordinate \[x, y\]/);
  assert.match(parseAction('<tool_call>{"name": "other", "arguments": {}}</tool_call>').error, /computer_use/);
});
