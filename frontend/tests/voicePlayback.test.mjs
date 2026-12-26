import assert from "node:assert/strict";
import test from "node:test";

import { audioDataUrl, decodeAudioBase64 } from "../src/audioPipeline.js";
import { playbackErrorDetails } from "../src/audioErrors.js";
import { runStreamedTurn } from "../src/streaming.js";
import {
  browserSpeechLanguage,
  createAudioPlayback,
  resolveVoiceOutputFailure,
  selectBrowserVoice,
  speakWithBrowserSpeech,
  voiceOutputErrorMessage,
} from "../src/voicePlayback.js";

function fakeSpeech(voices = []) {
  const calls = { cancel: 0, speak: [] };
  class FakeUtterance {
    constructor(text) {
      this.text = text;
      this.lang = "";
      this.voice = null;
    }
  }
  const speechSynthesis = {
    cancel() {
      calls.cancel += 1;
    },
    speak(utterance) {
      calls.speak.push(utterance);
    },
    getVoices() {
      return voices;
    },
  };
  return { calls, speechSynthesis, SpeechSynthesisUtterance: FakeUtterance };
}

test("browser speech language respects English and Hindi selection", () => {
  assert.equal(browserSpeechLanguage("en"), "en-US");
  assert.equal(browserSpeechLanguage("hi"), "hi-IN");
  const voices = [
    { name: "English US", lang: "en-US" },
    { name: "Hindi India", lang: "hi-IN" },
  ];
  assert.equal(selectBrowserVoice(voices, "hi")?.name, "Hindi India");
  assert.equal(selectBrowserVoice(voices, "en")?.name, "English US");
});

test("browser speech fallback speaks the written reply in the selected voice", () => {
  const deps = fakeSpeech([
    { name: "English US", lang: "en-US" },
    { name: "Hindi India", lang: "hi-IN" },
  ]);

  const result = speakWithBrowserSpeech("Welcome to the resort.", "en", deps);

  assert.equal(result.spoken, true);
  assert.equal(result.lang, "en-US");
  assert.equal(result.voiceName, "English US");
  assert.equal(deps.calls.cancel, 1);
  assert.equal(deps.calls.speak.length, 1);
  const utterance = deps.calls.speak[0];
  assert.equal(utterance.text, "Welcome to the resort.");
  assert.equal(utterance.lang, "en-US");
  assert.equal(utterance.voice.name, "English US");
});

test("TTS 429 quota exhaustion is reported and uses a clearly labelled browser fallback", () => {
  const deps = fakeSpeech([{ name: "English US", lang: "en-US" }]);
  const { fallback, notice } = resolveVoiceOutputFailure({
    failure: { category: "quota", detail: "Speech generation quota is exhausted." },
    text: "Breakfast starts at seven.",
    language: "en",
    speechDeps: deps,
  });

  assert.equal(fallback.spoken, true);
  assert.match(notice, /Gemini TTS quota is exhausted/i);
  assert.match(notice, /browser's built-in speech voice/i);
  assert.match(notice, /written reply is still shown above/i);
  assert.doesNotMatch(notice, /Gemini TTS succeeded/i);
  assert.equal(deps.calls.speak.length, 1);
  assert.equal(deps.calls.speak[0].text, "Breakfast starts at seven.");
});

test("TTS 503 outage reports an error without pretending playback succeeded", () => {
  const deps = fakeSpeech([]);
  const { fallback, notice } = resolveVoiceOutputFailure({
    failure: { category: "temporary_outage", detail: "Speech generation is temporarily unavailable." },
    text: "The pool is open until nine.",
    language: "hi",
    speechDeps: deps,
  });

  assert.equal(fallback.spoken, true);
  assert.equal(fallback.lang, "hi-IN");
  assert.equal(deps.calls.speak[0].lang, "hi-IN");
  assert.match(notice, /Gemini TTS is temporarily unavailable/i);
  assert.match(notice, /spoken audio may be missing|browser's built-in speech voice/i);
  assert.match(notice, /written reply is still shown above/i);
});

test("unsupported browser speech fallback produces a clear voice-output error", () => {
  const { fallback, notice } = resolveVoiceOutputFailure({
    failure: { category: "quota" },
    text: "Hello",
    language: "en",
    speechDeps: { speechSynthesis: null, SpeechSynthesisUtterance: null },
  });

  assert.equal(fallback.spoken, false);
  assert.equal(fallback.reason, "unsupported");
  assert.match(notice, /quota is exhausted/i);
  assert.match(notice, /fallback is unavailable/i);
  assert.match(notice, /written reply is still shown above/i);
});

test("partial audio chunk failure does not re-speak the entire reply", () => {
  const deps = fakeSpeech([{ name: "English US", lang: "en-US" }]);
  const { fallback, notice } = resolveVoiceOutputFailure({
    failure: { category: "quota" },
    text: "First sentence. Second sentence.",
    language: "en",
    canFallback: false,
    speechDeps: deps,
  });

  assert.equal(fallback.spoken, false);
  assert.equal(fallback.reason, "partial_audio");
  assert.equal(deps.calls.speak.length, 0);
  assert.match(notice, /Some spoken audio may be missing/i);
  assert.match(notice, /written reply is still shown above/i);
});

test("voiceOutputErrorMessage distinguishes timeout and empty audio failures", () => {
  assert.match(voiceOutputErrorMessage({ category: "timeout" }), /timed out/i);
  assert.match(voiceOutputErrorMessage({ category: "empty_audio" }), /returned no audio/i);
  assert.match(voiceOutputErrorMessage({ category: "authentication" }), /not configured/i);
});

test("classic audio NDJSON stream delivers audio events and decodes the payload", async () => {
  const audioBase64 = Buffer.from("RIFFdemo").toString("base64");
  const ndjson = [
    JSON.stringify({ type: "transcript", transcript: "What time is breakfast?" }),
    JSON.stringify({ type: "text", text: "Breakfast starts at seven." }),
    JSON.stringify({ type: "audio", audio_base64: audioBase64, mime_type: "audio/wav" }),
    JSON.stringify({ type: "done", response: "Breakfast starts at seven." }),
  ].join("\n") + "\n";
  const events = [];

  const result = await runStreamedTurn({
    perform: async () => new Response(ndjson, { status: 200 }),
    onEvent: (event) => events.push(event),
  });

  assert.equal(result.ok, true);
  assert.deepEqual(events.map((event) => event.type), ["transcript", "text", "audio", "done"]);
  const audioEvent = events.find((event) => event.type === "audio");
  assert.equal(Buffer.from(decodeAudioBase64(audioEvent.audio_base64)).toString("utf8"), "RIFFdemo");
  assert.equal(
    audioDataUrl(audioEvent),
    `data:audio/wav;base64,${audioBase64}`,
  );
  assert.equal(events.find((event) => event.type === "text").text, "Breakfast starts at seven.");
});

test("audio playback starts the element and reports play/ended callbacks", async () => {
  const calls = [];
  const fakeAudio = {
    play() {
      calls.push("play");
      return Promise.resolve();
    },
  };
  const audio = createAudioPlayback(
    "data:audio/wav;base64,UklGRmRlbW8=",
    {
      onPlay: () => calls.push("onplay"),
      onEnded: () => calls.push("onended"),
      onError: () => calls.push("onerror"),
    },
    (url) => {
      calls.push(`factory:${url}`);
      return fakeAudio;
    },
  );
  assert.equal(audio, fakeAudio);
  audio.onplay();
  audio.onended();
  assert.deepEqual(calls, [
    "factory:data:audio/wav;base64,UklGRmRlbW8=",
    "play",
    "onplay",
    "onended",
  ]);
});

test("autoplay rejection surfaces a user-gesture playback error", async () => {
  const rejected = [];
  const blocked = new DOMException("play() blocked by autoplay policy", "NotAllowedError");
  const fakeAudio = {
    play() {
      return Promise.reject(blocked);
    },
  };

  createAudioPlayback(
    "data:audio/wav;base64,UklGRmRlbW8=",
    {
      onPlaybackError: (error) => rejected.push(error),
    },
    () => fakeAudio,
  );
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(rejected.length, 1);
  assert.equal(playbackErrorDetails(rejected[0]).needsUserGesture, true);
  assert.match(playbackErrorDetails(rejected[0]).message, /audio playback was blocked/i);
});
