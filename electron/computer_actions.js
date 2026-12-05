// Computer use: the actions the vision model may take inside TinyTracks, and how each one is checked.
//
// The model replies with one block:  <action>{"action": "click", "x": 412, "y": 230}</action>
// Coordinates are pixels of the screenshot it was shown; the caller scales them to window points.
// Keys are an allowlist of names, never free key codes. Typing is capped in length.
// Actions go to TinyTracks' own window only (see computer.js), so no OS permission is needed.

const ACTION_BLOCK = /<action>([\s\S]*?)<\/action>/;
const TOOL_BLOCK = /<tool_call>([\s\S]*?)<\/tool_call>/;
const GRID = 999; // Qwen's coordinates run 0..999 over the whole screenshot
// Qwen's computer_use tool names, mapped to the actions above.
const TOOL_ACTIONS = { left_click: 'click', type: 'type', key: 'key', scroll: 'scroll', wait: 'screenshot', terminate: 'done' };
const MAX_TEXT = 500;
const MAX_SCROLL = 10;

// Keys the model can press, as Electron key names. Combinations that quit, close or erase are left out.
const KEY_CODES = {
  return: { key: 'Return' },
  enter: { key: 'Return' },
  esc: { key: 'Escape' },
  backspace: { key: 'Backspace' },
  tab: { key: 'Tab' },
  escape: { key: 'Escape' },
  space: { key: 'Space' },
  delete: { key: 'Backspace' },
  left: { key: 'Left' },
  right: { key: 'Right' },
  down: { key: 'Down' },
  up: { key: 'Up' },
  'cmd+a': { key: 'a', modifiers: ['meta'] },
  'cmd+c': { key: 'c', modifiers: ['meta'] },
  'cmd+v': { key: 'v', modifiers: ['meta'] },
  'cmd+z': { key: 'z', modifiers: ['meta'] },
  'cmd+s': { key: 's', modifiers: ['meta'] },
};

const ACTIONS = ['click', 'type', 'key', 'scroll', 'screenshot', 'done'];

// Returns { action } for the action in the reply, or { error }. No action: { none: true }.
// The tagged form is preferred. A reply that is only the JSON object is accepted too, because small
// vision models often leave the tags out. Either way the action is still checked by validateAction.
function parseAction(reply) {
  const text = reply || '';
  const tool = TOOL_BLOCK.exec(text);
  if (tool) return parseToolCall(tool[1]);
  const match = ACTION_BLOCK.exec(text);
  const raw = match ? match[1] : bareJson(text);
  if (raw === null) return { none: true };
  try {
    const action = JSON.parse(raw);
    if (!action || typeof action !== 'object' || typeof action.action !== 'string') {
      return { error: 'The action must be a JSON object with an "action" name.' };
    }
    return { action };
  } catch {
    return { error: 'The action was not valid JSON.' };
  }
}

// A Qwen computer_use call: {"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [x, y]}}.
// Clicks come back on the 0..999 grid (grid: true); gridToPixels turns them into screenshot pixels.
function parseToolCall(raw) {
  let call;
  try {
    call = JSON.parse(raw);
  } catch {
    return { error: 'The tool call was not valid JSON.' };
  }
  if (!call || call.name !== 'computer_use' || !call.arguments || typeof call.arguments !== 'object') {
    return { error: 'The tool call must be {"name": "computer_use", "arguments": {...}}.' };
  }
  const args = call.arguments;
  const name = TOOL_ACTIONS[args.action];
  if (!name) return { error: `Unknown computer_use action "${args.action}".` };
  switch (name) {
    case 'click': {
      const c = args.coordinate;
      if (!Array.isArray(c) || c.length !== 2) return { error: 'left_click needs coordinate [x, y].' };
      return { action: { action: 'click', x: c[0], y: c[1], grid: true } };
    }
    case 'type':
      return { action: { action: 'type', text: args.text } };
    case 'key': {
      const keys = Array.isArray(args.keys) ? args.keys.join('+') : args.keys;
      return { action: { action: 'key', key: String(keys || '').toLowerCase() } };
    }
    case 'scroll':
      // pixels: positive scrolls down. One scroll step is about 40 pixels.
      return { action: { action: 'scroll', dy: Math.sign(args.pixels || 0) * Math.min(MAX_SCROLL, Math.ceil(Math.abs(args.pixels || 0) / 40)) } };
    case 'done':
      return { action: { action: 'done', answer: String(args.answer || args.status || 'done') } };
    default:
      return { action: { action: name } };
  }
}

// Turns a grid click into screenshot pixels. Other actions pass through.
function gridToPixels(action, image) {
  if (!action.grid) return action;
  const { grid, ...rest } = action;
  return { ...rest, x: Math.round((action.x * (image.width - 1)) / GRID), y: Math.round((action.y * (image.height - 1)) / GRID) };
}

// The first complete {...} object in the reply, or null. Text around it, such as a stray word or an extra
// closing brace, is ignored. Strings are skipped, so braces inside a typed text do not end the object early.
function bareJson(text) {
  const start = text.indexOf('{');
  if (start < 0) return null;
  let depth = 0;
  let inString = false;
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (ch === '\\') i++;
      else if (ch === '"') inString = false;
    } else if (ch === '"') {
      inString = true;
    } else if (ch === '{') {
      depth++;
    } else if (ch === '}') {
      depth--;
      if (depth === 0) return text.slice(start, i + 1);
    }
  }
  return null;
}

// Small models often write a coordinate pair as one array. Turn "x": [x, y] into separate x and y.
function normalizeAction(action) {
  if (action && action.action === 'click' && Array.isArray(action.x) && action.x.length === 2 && action.y === undefined) {
    return { action: 'click', x: action.x[0], y: action.x[1] };
  }
  return action;
}

// Checks one action against the screenshot size. Returns null when it is fine, else a message.
function validateAction(action, image) {
  if (!ACTIONS.includes(action.action)) return `Unknown action "${action.action}". Use one of: ${ACTIONS.join(', ')}.`;
  switch (action.action) {
    case 'click': {
      const { x, y } = action;
      if (!Number.isFinite(x) || !Number.isFinite(y)) return 'click needs numeric x and y.';
      if (x < 0 || y < 0 || x >= image.width || y >= image.height) return `click (${x}, ${y}) is outside the ${image.width}x${image.height} screenshot.`;
      return null;
    }
    case 'type':
      if (typeof action.text !== 'string' || action.text.length === 0) return 'type needs a non-empty text.';
      if (action.text.length > MAX_TEXT) return `type is limited to ${MAX_TEXT} characters.`;
      return null;
    case 'key':
      if (!Object.prototype.hasOwnProperty.call(KEY_CODES, action.key)) {
        return `key "${action.key}" is not allowed. Allowed: ${Object.keys(KEY_CODES).join(', ')}.`;
      }
      return null;
    case 'scroll':
      if (!Number.isInteger(action.dy) || Math.abs(action.dy) > MAX_SCROLL) return `scroll dy must be a whole number from -${MAX_SCROLL} to ${MAX_SCROLL}.`;
      return null;
    case 'done':
      if (typeof action.answer !== 'string') return 'done needs an answer string.';
      return null;
    default:
      return null; // screenshot needs no arguments
  }
}

// Screenshot pixels to window points.
function toPoints(px, imageSize, pointSize) {
  return px * (pointSize / imageSize);
}

module.exports = { parseAction, normalizeAction, gridToPixels, validateAction, toPoints, KEY_CODES, ACTIONS, MAX_SCROLL, GRID };
