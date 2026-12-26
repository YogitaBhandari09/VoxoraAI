import assert from "node:assert/strict";
import test from "node:test";

import {
  conversationReducer,
  createConversationState,
} from "../src/conversationState.js";

const GREETING = "Good afternoon! Welcome to The Palm Grove Resort. How may I assist you today?";
const LIVE_DISABLED_NOTICE =
  "Live voice is not enabled on the server. You can still use the classic microphone or text.";

function apply(state, ...actions) {
  return actions.reduce((current, action) => conversationReducer(current, action), state);
}

test("a session starts with exactly one greeting bubble", () => {
  const state = createConversationState(GREETING);
  assert.equal(state.messages.length, 1);
  assert.deepEqual(state.messages[0], { role: "assistant", content: GREETING });
  assert.equal(state.liveNotice, "");
});

test("one Send adds exactly one user message and one assistant bubble per turn", () => {
  const signedIn = conversationReducer(createConversationState(GREETING), { type: "reset", greeting: GREETING });
  const afterUser = conversationReducer(signedIn, { type: "user_message", content: "Hello, I want to check in." });
  assert.equal(afterUser.messages.filter((message) => message.role === "user").length, 1);
  assert.equal(afterUser.messages[0].content, GREETING);

  const streamed = apply(
    afterUser,
    { type: "assistant_delta", turnId: 2, delta: "Welcome back, " },
    { type: "assistant_delta", turnId: 2, delta: "I can help with check-in." },
    { type: "assistant_done", turnId: 2 },
  );

  // Greeting must stay untouched and the streamed reply must be its own bubble.
  assert.equal(streamed.messages.length, 3);
  assert.equal(streamed.messages[0].content, GREETING);
  assert.equal(streamed.messages[1].content, "Hello, I want to check in.");
  assert.equal(streamed.messages[2].content, "Welcome back, I can help with check-in.");
  assert.equal(streamed.messages[2].streaming, false);
  assert.equal(streamed.messages.filter((message) => message.role === "assistant").length, 2);

  // A second turn gets a third, separate bubble and never appends to turn 2.
  const nextTurn = apply(
    streamed,
    { type: "user_message", content: "What time is breakfast?" },
    { type: "assistant_delta", turnId: 3, delta: "Breakfast is served from 7 AM." },
    { type: "assistant_done", turnId: 3 },
  );
  assert.equal(nextTurn.messages.length, 5);
  assert.equal(nextTurn.messages[2].content, "Welcome back, I can help with check-in.");
  assert.equal(nextTurn.messages[4].content, "Breakfast is served from 7 AM.");
});

test("conversation reducer stays pure under StrictMode double invocation", () => {
  const before = createConversationState(GREETING);
  const snapshot = structuredClone(before);
  const action = { type: "assistant_delta", turnId: 1, delta: "First token" };

  const first = conversationReducer(before, action);
  const second = conversationReducer(before, action);

  assert.deepEqual(first, second);
  assert.deepEqual(before, snapshot);
  assert.equal(first.messages.length, 2);
  assert.equal(first.messages[0].content, GREETING);
  assert.equal(first.messages[1].content, "First token");
});

test("Live-disabled warning is a status notice and never enters conversation history", () => {
  const state = apply(
    createConversationState(GREETING),
    { type: "live_notice", message: LIVE_DISABLED_NOTICE },
  );
  assert.equal(state.liveNotice, LIVE_DISABLED_NOTICE);
  assert.equal(state.messages.length, 1);
  assert.equal(state.messages[0].content, GREETING);
  assert.ok(state.messages.every((message) => !message.content.includes("not enabled")));

  // Disabled Live does not block normal text chat.
  const afterText = apply(
    state,
    { type: "user_message", content: "Hello, I want to check in." },
    { type: "assistant_delta", turnId: 2, delta: "Happy to help with check-in." },
    { type: "assistant_done", turnId: 2 },
  );
  assert.equal(afterText.messages.length, 3);
  assert.equal(afterText.messages[1].content, "Hello, I want to check in.");
  assert.equal(afterText.messages[2].content, "Happy to help with check-in.");
  assert.equal(afterText.liveNotice, LIVE_DISABLED_NOTICE);

  const cleared = conversationReducer(afterText, { type: "clear_live_notice" });
  assert.equal(cleared.liveNotice, "");
  assert.equal(cleared.messages.length, 3);
});

test("failed stream is recoverable and retry keeps a single user message", () => {
  const failed = apply(
    createConversationState(GREETING),
    { type: "user_message", content: "Hello, I want to check in." },
    {
      type: "assistant_error",
      turnId: 2,
      retryable: true,
      content: "The online assistant is temporarily unavailable. Please try again or ask our front desk.",
    },
  );
  assert.equal(failed.messages.length, 3);
  assert.equal(failed.messages[1].content, "Hello, I want to check in.");
  assert.equal(failed.messages[2].isError, true);
  assert.equal(failed.messages[2].retryable, true);

  // Retry: remove the retryable error, do not append the user message again.
  const retried = apply(
    failed,
    { type: "clear_retryable_error" },
    { type: "assistant_delta", turnId: 3, delta: "Welcome to The Palm Grove Resort." },
    { type: "assistant_done", turnId: 3 },
  );
  assert.equal(retried.messages.filter((message) => message.role === "user").length, 1);
  assert.equal(retried.messages.filter((message) => message.isError).length, 0);
  assert.equal(retried.messages.at(-1).content, "Welcome to The Palm Grove Resort.");
});

test("retry after partial output replaces the failed partial bubble cleanly", () => {
  const failed = apply(
    createConversationState(GREETING),
    { type: "user_message", content: "Hello" },
    { type: "assistant_delta", turnId: 2, delta: "Partial" },
    { type: "assistant_error", turnId: 2, retryable: true, content: "Connection interrupted." },
  );
  assert.equal(failed.messages.length, 4);
  assert.equal(failed.messages[2].content, "Partial");
  assert.equal(failed.messages[2].failed, true);

  const retried = apply(
    failed,
    { type: "clear_retryable_error" },
    { type: "assistant_delta", turnId: 3, delta: "Complete answer." },
    { type: "assistant_done", turnId: 3 },
  );
  assert.deepEqual(
    retried.messages.map((message) => message.content),
    [GREETING, "Hello", "Complete answer."],
  );
});

test("repeated error events for one turn are not duplicated", () => {
  const state = apply(
    createConversationState(GREETING),
    { type: "user_message", content: "Hello" },
    { type: "assistant_error", turnId: 2, retryable: true, content: "Temporary outage." },
    { type: "assistant_error", turnId: 2, retryable: true, content: "Temporary outage." },
  );
  assert.equal(state.messages.length, 3);
  assert.equal(state.messages.filter((message) => message.isError).length, 1);
});

test("Live transcripts update in place by transcript id without duplicating bubbles", () => {
  let state = createConversationState(GREETING);
  state = apply(
    state,
    { type: "transcript", transcriptId: "t1", role: "user", content: "Hi", final: false },
    { type: "transcript", transcriptId: "t1", role: "user", content: "Hi there", final: true },
    { type: "transcript", transcriptId: "t2", role: "assistant", content: "Hello!", final: true },
  );
  assert.deepEqual(
    state.messages.map((message) => [message.role, message.content, message.pending]),
    [
      ["assistant", GREETING, undefined],
      ["user", "Hi there", false],
      ["assistant", "Hello!", false],
    ],
  );
});
