// Computer use loop. Each step: take a screenshot, show it to the live vision model (Qwen VL) with the
// goal and what happened so far, then run the one action it chooses. Ends with a "done" action, when the
// step limit is reached, or when the user presses Stop.
//
// Dependencies are passed in so the loop can be tested without Electron:
//   screenshot()          -> { dataUrl, width, height, pointWidth, pointHeight }  (the TinyTracks window)
//   vision(messages)      -> the model's reply text
//   perform(action, pt)   -> runs a validated action
//   confirm(goal)         -> Promise<boolean>, the user's go-ahead for this run
//   isStopped()           -> true when the user pressed Stop

const { parseAction, normalizeAction, gridToPixels, validateAction, toPoints } = require('./computer_actions');

const MAX_ACTIONS = 15;
const MAX_ANSWER_CHARS = 4000;

function describe(action) {
  switch (action.action) {
    case 'click': return `clicking (${action.x}, ${action.y})`;
    case 'type': return `typing ${action.text.length} characters`;
    case 'key': return `pressing ${action.key}`;
    case 'scroll': return `scrolling ${action.dy > 0 ? 'down' : 'up'}`;
    default: return action.action;
  }
}

function systemPrompt(image) {
  return [
    'You operate this Mac for the user. You see a screenshot each turn and do one step toward the goal.',
    `The screenshot shows the TinyTracks window only. Points are on a 0 to 999 grid over the whole screenshot: [0, 0] is the top-left corner and [999, 999] the bottom-right. Its size is ${image.width} x ${image.height} pixels.`,
    'Reply with exactly one tool call and nothing else:',
    '<tool_call>{"name": "computer_use", "arguments": {"action": "<action>", ...}}</tool_call>',
    'Actions:',
    '- {"action": "left_click", "coordinate": [x, y]}  click at a point on the 0 to 999 grid',
    '- {"action": "type", "text": "<text>"}  type text into the focused field (max 500 characters)',
    '- {"action": "key", "keys": "<name>"}  press a key: enter, tab, esc, space, backspace, left, right, up, down, cmd+a, cmd+c, cmd+v, cmd+z, cmd+s',
    '- {"action": "scroll", "pixels": <int>}  scroll the page; positive scrolls down, at most 400',
    '- {"action": "terminate", "status": "success" or "failure", "answer": "<what you found or did>"}  when the goal is met or cannot be met',
    'If a result says no text field has focus, your next action is a left_click on the field you want, then the type.',
    'You can only act inside TinyTracks. Do not enter passwords, payment details or personal data, and do not delete or send anything unless the user asked for exactly that.',
  ].join('\n');
}

// messages: the chat so far. The goal is the last user message.
async function run({ messages, screenshot, vision, perform, confirm, isStopped, progress, log }) {
  const goal = [...messages].reverse().find((m) => m.role === 'user')?.content || '';
  if (!goal.trim()) throw new Error('Say what to do first.');

  if (!(await confirm(goal))) return { answer: 'Computer use was not allowed.', steps: [] };

  const steps = [];
  const history = []; // text turns: the model's actions and their results
  for (let n = 1; n <= MAX_ACTIONS; n++) {
    if (isStopped()) return { answer: 'Stopped.', steps };

    progress?.(`Step ${n} of ${MAX_ACTIONS}: reading the window…`);
    const shot = await screenshot();
    const last = steps.length ? `Result of the last action: ${JSON.stringify(steps[steps.length - 1].result)}` : 'No actions yet.';
    const turn = {
      role: 'user',
      content: [
        { type: 'text', text: `Goal: ${goal}\nStep ${n} of ${MAX_ACTIONS}. ${last}` },
        { type: 'image_url', image_url: { url: shot.dataUrl } },
      ],
    };
    progress?.(`Step ${n} of ${MAX_ACTIONS}: the vision model is thinking…`);
    const started = Date.now();
    const reply = await vision([{ role: 'system', content: systemPrompt(shot) }, ...history, turn]);
    const ms = Date.now() - started;
    const hasBlock = /<action>/.test(reply);
    log?.info('computer', `step=${n} vision_ms=${ms} reply_chars=${reply.length} action_block=${hasBlock} prefix=${JSON.stringify(reply.slice(0, 60))}`);
    history.push({ role: 'user', content: `Goal: ${goal}\nStep ${n}. ${last}` }, { role: 'assistant', content: reply });

    const parsed = parseAction(reply);
    if (parsed.none || parsed.error) {
      const error = parsed.error || 'Reply with exactly one <action> block.';
      log?.warn('computer', `bad reply at step ${n}: ${error}`);
      steps.push({ name: 'action', args: {}, result: { error } });
      continue;
    }
    const action = gridToPixels(normalizeAction(parsed.action), shot);
    const problem = validateAction(action, shot);
    if (problem) {
      steps.push({ name: action.action ?? 'action', args: action, result: { error: problem } });
      progress?.(`Step ${n} of ${MAX_ACTIONS}: ${problem}`);
      continue;
    }
    progress?.(`Step ${n} of ${MAX_ACTIONS}: ${describe(action)}`);
    if (action.action === 'done') {
      log?.info('computer', `done steps=${steps.length + 1}`);
      return { answer: String(action.answer).slice(0, MAX_ANSWER_CHARS), steps };
    }

    const point = action.action === 'click'
      ? { x: toPoints(action.x, shot.width, shot.pointWidth), y: toPoints(action.y, shot.height, shot.pointHeight) }
      : null;
    let result;
    try {
      result = await perform(action, point);
    } catch (err) {
      result = { error: err.message };
    }
    log?.info('computer', `action=${action.action} ok=${!result?.error}`);
    steps.push({ name: action.action, args: action, result });
  }
  log?.warn('computer', `stopped after ${MAX_ACTIONS} actions`);
  return { answer: `I stopped after ${MAX_ACTIONS} actions without finishing. Ask again with a narrower goal.`, steps };
}

module.exports = { run, MAX_ACTIONS };
