// The chat agent: a loop that lets the live chat model call tools on the inference server.
//
// The OpenAI-compatible API has no native tool calling, so the protocol is text. The model writes
// one block and stops:
//     <tool_call>{"name": "load_model", "arguments": {"model_id": "qwen2.5-0.5b-instruct"}}</tool_call>
// The app runs the tool and sends the result back as a <tool_result> message. The loop ends when
// the model answers without a tool block, or after MAX_STEPS.
//
// Safety: tools only reach the server's own routes. Model ids are checked against the catalog, the
// image comes from the user's own attachment, and tools that delete files or rotate the API key
// are not exposed.

const MAX_STEPS = 6;
const MAX_RESULT_CHARS = 8000;
const TOOL_BLOCK = /<tool_call>([\s\S]*?)<\/tool_call>/;

function createAgent({ callBackend, assistant, log }) {
  // Returns the catalog entry for an id, or throws. Ids are never used in a URL unchecked.
  async function knownModel(id) {
    if (typeof id !== 'string' || !/^[a-z0-9._-]{1,100}$/i.test(id)) throw new Error('model_id is not valid');
    const data = await callBackend('GET', '/api/models');
    const model = data.models.find((m) => m.id === id);
    if (!model) throw new Error(`Unknown model "${id}". Call list_models for the valid ids.`);
    return model;
  }

  const lifecycle = (action) => async (args) => {
    const model = await knownModel(args.model_id);
    await callBackend('POST', `/api/models/${model.id}/${action}`);
    return { ok: true, model: model.name, action };
  };

  const TOOLS = {
    list_models: {
      description: 'List every model with its download and serving state.',
      arguments: {},
      run: async () => {
        const data = await callBackend('GET', '/api/models');
        return data.models.map((m) => ({
          id: m.id,
          name: m.name,
          family: m.family,
          downloaded: m.status === 'ready',
          state: m.state, // downloaded | loaded | live
        }));
      },
    },
    serving_status: {
      description: 'Show which models are live now, with their endpoints.',
      arguments: {},
      run: async () => {
        const s = await callBackend('GET', '/api/serving');
        return s.models.filter((m) => m.live).map((m) => ({ id: m.id, name: m.name, kind: m.kind, url: m.url }));
      },
    },
    load_model: {
      description: 'Load a downloaded model into memory (it stays paused).',
      arguments: { model_id: 'string' },
      run: lifecycle('load'),
    },
    play_model: {
      description: 'Load a downloaded model if needed and start serving it.',
      arguments: { model_id: 'string' },
      run: lifecycle('play'),
    },
    pause_model: {
      description: 'Stop serving a model. It stays loaded.',
      arguments: { model_id: 'string' },
      run: lifecycle('pause'),
    },
    eject_model: {
      description: 'Unload a model from memory.',
      arguments: { model_id: 'string' },
      run: lifecycle('eject'),
    },
    read_image_text: {
      description:
        'Read the text in the image the user attached, using the live vision model (Qwen VL). Use it when the user asks what an image says or to transcribe text from it.',
      arguments: {},
      run: async (_args, ctx) => {
        if (!ctx.attachment) throw new Error('The user has not attached an image.');
        const text = await assistant.visionRead(
          ctx.attachment,
          'Transcribe all of the text in this image exactly as written. Output only the text.',
        );
        return { text };
      },
    },
  };

  function systemPrompt(hasImage) {
    const tools = Object.entries(TOOLS)
      .map(([name, t]) => `- ${name}(${JSON.stringify(t.arguments)}): ${t.description}`)
      .join('\n');
    return [
      'You are the assistant inside TinyTracks, an app that runs models on this Mac.',
      'To use a tool, reply with exactly one block and nothing after it:',
      '<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>',
      'You will receive the result in a <tool_result> message. Then continue.',
      'When you have the answer, reply in plain text with no tool block. Use a tool only when it is needed.',
      hasImage ? 'The user has attached an image. Use read_image_text when they ask about it.' : '',
      'Tools:',
      tools,
    ].filter(Boolean).join('\n');
  }

  function parseToolCall(reply) {
    const match = TOOL_BLOCK.exec(reply);
    if (!match) return null;
    try {
      const call = JSON.parse(match[1]);
      if (typeof call.name !== 'string' || !TOOLS[call.name]) return { error: `Unknown tool "${call.name}".` };
      return { name: call.name, args: call.arguments && typeof call.arguments === 'object' ? call.arguments : {} };
    } catch {
      return { error: 'The tool call was not valid JSON.' };
    }
  }

  // messages: [{ role, content }] from the chat. attachment: optional image data URL.
  // Returns { answer, steps: [{ name, args, result }] }.
  async function run({ messages, attachment = null, modelId = null }) {
    const convo = [{ role: 'system', content: systemPrompt(Boolean(attachment)) }, ...messages];
    const steps = [];

    for (let i = 0; i < MAX_STEPS; i++) {
      const reply = await assistant.chat(convo, modelId);
      const call = parseToolCall(reply);
      if (!call) {
        const answer = reply.replace(TOOL_BLOCK, '').trim();
        log.info('agent', `answer steps=${steps.length} chars=${answer.length}`);
        return { answer, steps };
      }
      convo.push({ role: 'assistant', content: reply });

      if (call.error) {
        log.warn('agent', `bad tool call: ${call.error}`);
        steps.push({ name: 'tool_call', args: {}, result: { error: call.error } });
        convo.push({ role: 'user', content: `<tool_result>${JSON.stringify({ error: call.error })}</tool_result>` });
        continue;
      }

      const started = Date.now();
      let result;
      try {
        result = await TOOLS[call.name].run(call.args, { attachment });
      } catch (err) {
        result = { error: err.message };
      }
      log.info('agent', `tool=${call.name} ok=${!result?.error} ms=${Date.now() - started}`);
      steps.push({ name: call.name, args: call.args, result });
      const body = JSON.stringify(result).slice(0, MAX_RESULT_CHARS);
      convo.push({ role: 'user', content: `<tool_result>${body}</tool_result>` });
    }

    log.warn('agent', `stopped after ${MAX_STEPS} steps`);
    return {
      answer: `I stopped after ${MAX_STEPS} tool steps without a final answer. Ask again with a narrower request.`,
      steps,
    };
  }

  return { run, toolNames: Object.keys(TOOLS) };
}

module.exports = { createAgent };
