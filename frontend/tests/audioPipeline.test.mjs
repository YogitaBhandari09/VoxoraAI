import assert from "node:assert/strict";
import test from "node:test";

import {
  audioDataUrl,
  createAudioUploadForm,
  decodeAudioBase64,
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
  assert.equal(form.get("voice_mode"), "true");
  assert.equal(uploadedAudio.name, "guest-recording.webm");
  assert.equal(uploadedAudio.type, blob.type);
  assert.equal(uploadedAudio.size, blob.size);
});

test("classic voice upload explicitly enables voice responses and supports opting out", () => {
  const blob = new Blob(["recorded audio"], { type: "audio/wav" });
  const classic = createAudioUploadForm("session-123", "en", blob, "audio/wav", {
    voiceMode: true,
  });
  assert.equal(classic.get("voice_mode"), "true");

  const textOnly = createAudioUploadForm("session-123", "en", blob, "audio/wav", {
    voiceMode: false,
  });
  assert.equal(textOnly.get("voice_mode"), "false");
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

test("audio event base64 decodes to the original bytes with the provider MIME type", () => {
  const bytes = decodeAudioBase64("UklGRmRlbW8=" ); // "RIFFdemo"
  assert.equal(Buffer.from(bytes).toString("utf8"), "RIFFdemo");
  assert.equal(
    audioDataUrl({ audio_base64: "UklGRmRlbW8=", mime_type: "audio/wav" }),
    "data:audio/wav;base64,UklGRmRlbW8=",
  );
  assert.equal(
    audioDataUrl({ audio_base64: "UklG\nRmRlbW8=", mime_type: "audio/wav" }),
    "data:audio/wav;base64,UklGRmRlbW8=",
  );
  assert.throws(() => decodeAudioBase64("not-base64!!"), /invalid audio data/i);
  assert.throws(
    () => audioDataUrl({ audio_base64: "UklGRmRlbW8=", mime_type: "text/plain" }),
    /unsupported audio format/i,
  );
});
