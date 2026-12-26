import assert from "node:assert/strict";
import test from "node:test";

import {
  consumeNdjsonStream,
  isComposerBusy,
  runStreamedTurn,
  statusAfterStream,
  streamErrorMessage,
  textResponseError,
  tryAcquireFlag,
} from "../src/streaming.js";

function streamResponse(chunks, { keepOpen = false } = {}) {
  const encoder = new TextEncoder();
  let index = 0;
  let cancelled = false;
  const body = new ReadableStream({
    pull(controller) {
      if (index < chunks.length) {
        controller.enqueue(encoder.encode(chunks[index]));
        index += 1;
        return;
      }
      if (!keepOpen) controller.close();
    },
    cancel() {
      cancelled = true;
    },
  });
  return {
    response: new Response(body, {
      status: 200,
      headers: { "Content-Type": "application/x-ndjson" },
    }),
    wasCancelled: () => cancelled,
  };
}

test("successful stream parses split NDJSON, closes reader, and resets loading", async () => {
  const { response, wasCancelled } = streamResponse(
    ['{"type":"text","te', 'xt":"Hello"}\n{"type":"done"}\n'],
    { keepOpen: true },
  );
  const events = [];

  const result = await runStreamedTurn({
    perform: async () => response,
    onEvent: (event) => events.push(event),
  });

  assert.equal(result.ok, true);
  assert.deepEqual(events, [
    { type: "text", text: "Hello" },
    { type: "done" },
  ]);
  assert.equal(wasCancelled(), true);
  assert.equal(
    statusAfterStream({ turnActive: true, failed: !result.ok, playingAudio: false }),
    "ready",
  );
});

test("disconnect without done event shows an error and allows retry", async () => {
  const { response } = streamResponse([
    '{"type":"text","text":"Partial answer"}\n',
  ]);
  const events = [];
  const errors = [];

  const first = await runStreamedTurn({
    perform: async () => response,
    onEvent: (event) => events.push(event),
    onError: (error) => errors.push(streamErrorMessage(error)),
  });

  assert.equal(first.ok, false);
  assert.equal(first.aborted, false);
  assert.equal(events.length, 1);
  assert.match(errors[0], /interrupted/i);
  assert.equal(
    statusAfterStream({ turnActive: true, failed: !first.ok, playingAudio: false }),
    "error",
  );
  assert.equal(isComposerBusy("error"), false);

  const retryEvents = [];
  const second = await runStreamedTurn({
    perform: async () =>
      streamResponse([
        '{"type":"text","text":"Recovered"}\n',
        '{"type":"done"}\n',
      ]).response,
    onEvent: (event) => retryEvents.push(event),
  });

  assert.equal(second.ok, true);
  assert.deepEqual(retryEvents, [
    { type: "text", text: "Recovered" },
    { type: "done" },
  ]);
  assert.equal(
    statusAfterStream({ turnActive: true, failed: !second.ok, playingAudio: false }),
    "ready",
  );
});

test("network failure displays a useful message and does not leave thinking", async () => {
  const errors = [];
  const result = await runStreamedTurn({
    perform: async () => {
      throw new TypeError("Failed to fetch");
    },
    onError: (error) => errors.push(streamErrorMessage(error)),
  });

  assert.equal(result.ok, false);
  assert.equal(result.aborted, false);
  assert.match(errors[0], /could not reach the voice service/i);
  assert.equal(
    statusAfterStream({ turnActive: true, failed: !result.ok, playingAudio: false }),
    "error",
  );
  assert.equal(isComposerBusy("error"), false);
});

test("backend error event is surfaced to the user and marks the turn failed", async () => {
  const { response, wasCancelled } = streamResponse(
    [
      '{"type":"error","category":"temporary_outage","detail":"The assistant is temporarily unavailable. Please try again."}\n',
      '{"type":"done"}\n',
    ],
    { keepOpen: true },
  );
  const events = [];
  const errorEvents = [];

  const result = await runStreamedTurn({
    perform: async () => response,
    onEvent: (event) => events.push(event),
    onErrorEvent: (event) => errorEvents.push(event),
  });

  assert.equal(result.ok, false);
  assert.equal(errorEvents.length, 1);
  assert.match(errorEvents[0].detail, /temporarily unavailable/i);
  assert.equal(wasCancelled(), true);
  assert.deepEqual(
    events.map((event) => event.type),
    ["error", "done"],
  );
  assert.equal(
    statusAfterStream({ turnActive: true, failed: !result.ok, playingAudio: false }),
    "error",
  );
});

test("aborted stream does not display an error or overwrite stopped status", async () => {
  const errors = [];
  const result = await runStreamedTurn({
    perform: async () => {
      throw new DOMException("Aborted", "AbortError");
    },
    onError: (error) => errors.push(error),
  });

  assert.equal(result.aborted, true);
  assert.equal(errors.length, 0);
  assert.equal(
    statusAfterStream({
      turnActive: false,
      failed: !result.ok,
      playingAudio: false,
    }),
    null,
  );
});

test("stream read failure reports failure after partial event", async () => {
  let step = 0;
  const body = new ReadableStream({
    pull(controller) {
      if (step === 0) {
        step = 1;
        controller.enqueue(
          new TextEncoder().encode('{"type":"text","text":"Partial"}\n'),
        );
        return;
      }
      controller.error(new TypeError("network dropped"));
    },
  });
  const events = [];
  const errors = [];
  const result = await runStreamedTurn({
    perform: async () => new Response(body, { status: 200 }),
    onEvent: (event) => events.push(event),
    onError: (error) => errors.push(streamErrorMessage(error)),
  });

  assert.equal(result.ok, false);
  assert.equal(result.aborted, false);
  assert.equal(events.length, 1);
  assert.match(errors[0], /could not reach the voice service/i);
});

test("consumeNdjsonStream handles trailing line without newline", async () => {
  const { response } = streamResponse(['{"type":"done"}']);
  const result = await consumeNdjsonStream(response, { onEvent: () => {} });
  assert.equal(result.done, true);
  assert.equal(result.errorEvent, null);
});

test("naturally closed stream is not cancelled after completion", async () => {
  let cancelled = false;
  const encoder = new TextEncoder();
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode('{"type":"text","text":"Hello"}\n{"type":"done"}\n'));
      controller.close();
    },
    cancel() {
      cancelled = true;
    },
  });
  const response = new Response(body, {
    status: 200,
    headers: { "Content-Type": "application/x-ndjson" },
  });
  const events = [];
  const result = await runStreamedTurn({
    perform: async () => response,
    onEvent: (event) => events.push(event),
  });
  assert.equal(result.ok, true);
  assert.equal(cancelled, false);
  assert.deepEqual(events.map((event) => event.type), ["text", "done"]);
});

test("rapid duplicate submits are single-flight and allow a later legitimate retry", async () => {
  const busyFlag = { current: false };
  let requests = 0;
  let sent = 0;
  let releaseFirst;
  const firstGate = new Promise((resolve) => {
    releaseFirst = resolve;
  });

  async function send(message) {
    if (!message || !tryAcquireFlag(busyFlag)) return;
    requests += 1;
    sent += 1;
    try {
      await firstGate;
    } finally {
      busyFlag.current = false;
    }
  }

  const first = send("Hello");
  const duplicateClick = send("Hello");
  const duplicateEnter = send("Hello");
  await Promise.all([duplicateClick, duplicateEnter]);
  assert.equal(requests, 1);
  assert.equal(sent, 1);

  releaseFirst();
  await first;

  // Once the turn has finished, a new Send is allowed again.
  await send("Next question");
  assert.equal(requests, 2);
  assert.equal(sent, 2);
});

test("textResponseError separates rate limits, outages and timeouts", async () => {
  const quota = await textResponseError(new Response(JSON.stringify({ detail: "Quota exceeded" }), { status: 429 }), "fallback");
  assert.equal(quota, "Quota exceeded");
  assert.match(await textResponseError(new Response(null, { status: 429 }), "fallback"), /usage limit/);
  assert.match(await textResponseError(new Response(null, { status: 503 }), "fallback"), /temporarily unavailable/);
  assert.match(await textResponseError(new Response(null, { status: 504 }), "fallback"), /too long/);
  assert.equal(await textResponseError(new Response(null, { status: 400 }), "fallback"), "fallback");
});
