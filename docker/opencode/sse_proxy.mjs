// Tiny local proxy inside the opencode container.
// OpenCode always sends `stream: true`, while NSL's OpenAI shim only accepts
// `stream: false`. This proxy forwards non-streaming requests to the shim and
// wraps the JSON response as standard OpenAI SSE chunks.

import http from "node:http";
import fs from "node:fs";

const UPSTREAM = fs.readFileSync("/work/upstream_url.txt", "utf8").trim().replace(/\/+$/, "");
const PORT = Number(process.env.SSE_PROXY_PORT || 18080);

function toSseChunks(data) {
  const choice = data.choices?.[0];
  const msg = choice?.message || {};
  const base = {
    id: data.id || "chatcmpl-nsl",
    object: "chat.completion.chunk",
    created: data.created || Math.floor(Date.now() / 1000),
    model: data.model || "nsl",
  };

  const delta = { role: "assistant" };
  if (msg.content) delta.content = msg.content;
  if (Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
    delta.tool_calls = msg.tool_calls.map((tc, index) => ({
      index,
      id: tc.id,
      type: tc.type || "function",
      function: {
        name: tc.function?.name || "",
        arguments: tc.function?.arguments || "",
      },
    }));
  }

  const chunk1 = { ...base, choices: [{ index: 0, delta, finish_reason: null }] };
  const chunk2 = {
    ...base,
    choices: [{ index: 0, delta: {}, finish_reason: choice?.finish_reason || "stop" }],
    ...(data.usage ? { usage: data.usage } : {}),
  };

  return `data: ${JSON.stringify(chunk1)}\n\ndata: ${JSON.stringify(chunk2)}\n\ndata: [DONE]\n\n`;
}

const server = http.createServer(async (req, res) => {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const rawBody = Buffer.concat(chunks).toString("utf8");

  const path = (req.url || "").replace(/^\/v1/, "");
  const target = `${UPSTREAM}${path}`;
  const headers = { "content-type": "application/json" };
  if (req.headers.authorization) headers.authorization = req.headers.authorization;

  let wantStream = false;
  let forwardBody = rawBody;
  if (rawBody) {
    try {
      const parsed = JSON.parse(rawBody);
      if (parsed.stream) {
        wantStream = true;
        parsed.stream = false;
        delete parsed.stream_options;
        forwardBody = JSON.stringify(parsed);
      }
    } catch {
      // Forward non-JSON bodies unchanged.
    }
  }

  const upstream = await fetch(target, {
    method: req.method,
    headers,
    body: req.method === "GET" || req.method === "HEAD" ? undefined : forwardBody,
  });

  const text = await upstream.text();
  if (!upstream.ok || !wantStream) {
    res.writeHead(upstream.status, {
      "content-type": upstream.headers.get("content-type") || "application/json",
    });
    res.end(text);
    return;
  }

  const sse = toSseChunks(JSON.parse(text));
  res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
  res.end(sse);
});

server.listen(PORT, "127.0.0.1");
