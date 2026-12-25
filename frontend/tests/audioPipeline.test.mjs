import assert from "node:assert/strict";
import test from "node:test";

import {
  audioDataUrl,
  createAudioUploadForm,
  encodePcm16Wav,
} from "../src/audioPipeline.js";

test("browser recording is normalized to a valid PCM16 WAV upload", async () => {
  const wav = encodePcm16Wav(new Float32Array([0, 0.5, -0.5]), 16000);
  const bytes = new Uint8Array(await wav.arrayBuffer());

  assert.equal(wav.type, "audio/wav");
  assert.equal(wav.size, 44 + 3 * 2);
  assert.equal(String.fromCharCode(...bytes.slice(0, 4)), "RIFF");
  assert.equal(String.fromCharCode(...bytes.slice(8, 12)), "WAVE");

  const form = createAudioUploadForm("session-123", "en", wav, wav.type);
  const uploadedAudio = form.get("audio");
  assert.equal(uploadedAudio.name, "guest-recording.wav");
  assert.equal(uploadedAudio.type, "audio/wav");
});

test("audio upload form includes the conversation, language, and recorded blob", () => {
  const blob = new Blob(["recorded audio"], { type: "audio/webm;codecs=opus" });
  const form = createAudioUploadForm("session-123", "hi", blob, blob.type);
  const uploadedAudio = form.get("audio");

  assert.equal(form.get("session_id"), "session-123");
  assert.equal(form.get("language"), "hi");
  assert.equal(uploadedAudio.name, "guest-recording.webm");
  assert.equal(uploadedAudio.type, blob.type);
  assert.equal(uploadedAudio.size, blob.size);
});

test("empty recording is rejected before upload", () => {
  assert.throws(
    () => createAudioUploadForm("session-123", "en", new Blob([]), "audio/webm"),
    /No audio was captured/,
  );
});

test("TTS response produces an audio data URL and rejects empty payloads", () => {
  assert.equal(
    audioDataUrl({ audio_base64: "YXVkaW8=", mime_type: "audio/wav" }),
    "data:audio/wav;base64,YXVkaW8=",
  );
  assert.throws(() => audioDataUrl({ audio_base64: "" }), /empty audio response/i);
});
