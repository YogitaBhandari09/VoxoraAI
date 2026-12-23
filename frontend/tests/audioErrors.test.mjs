import assert from "node:assert/strict";
import test from "node:test";

import { microphoneErrorMessage, responseError } from "../src/audioErrors.js";

test("response error preserves backend transcription details", async () => {
  const response = new Response(
    JSON.stringify({ detail: "Speech transcription quota is exhausted." }),
    { status: 429, headers: { "Content-Type": "application/json" } },
  );

  assert.equal(
    await responseError(response, "Voice request failed."),
    "Speech transcription quota is exhausted.",
  );
});

test("response error maps timeout when the server has no detail", async () => {
  const response = new Response("not-json", { status: 504 });

  assert.equal(
    await responseError(response, "Voice request failed."),
    "Speech processing timed out. Please try a shorter recording or continue by text.",
  );
});

test("microphone errors identify denied permission and missing devices", () => {
  assert.match(
    microphoneErrorMessage(new DOMException("denied", "NotAllowedError")),
    /permission was denied/i,
  );
  assert.match(
    microphoneErrorMessage(new DOMException("missing", "NotFoundError")),
    /no microphone was found/i,
  );
});
