export function createAudioUploadForm(
  sessionId,
  language,
  blob,
  recordingType,
  { voiceMode = true } = {},
) {
  if (!blob.size) {
    throw new Error("No audio was captured. Please try recording again.");
  }

  const normalizedType = recordingType.toLowerCase();
  const extension = normalizedType.includes("mp4") ? "m4a"
    : normalizedType.includes("ogg") ? "ogg"
      : normalizedType.includes("mpeg") ? "mp3"
        : normalizedType.includes("wav") ? "wav"
          : "webm";
  const form = new FormData();
  form.append("session_id", sessionId);
  form.append("language", language);
  form.set("voice_mode", voiceMode ? "true" : "false");
  form.append("audio", blob, `guest-recording.${extension}`);
  return form;
}

const TARGET_SAMPLE_RATE = 16000;

function writeAscii(view, offset, text) {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

export function encodePcm16Wav(samples, sampleRate = TARGET_SAMPLE_RATE) {
  const dataBytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export async function recordingToWavBlob(blob) {
  if (!blob.size) {
    throw new Error("No audio was captured. Please try recording again.");
  }
  const OfflineCtx = globalThis.OfflineAudioContext || globalThis.webkitOfflineAudioContext;
  if (typeof OfflineCtx !== "function") {
    throw new Error("Audio conversion is not supported in this browser.");
  }
  let decoded;
  try {
    const decodeContext = new OfflineCtx(1, 1, TARGET_SAMPLE_RATE);
    decoded = await decodeContext.decodeAudioData(await blob.arrayBuffer());
  } catch {
    throw new Error("The recording could not be processed in this browser. Please try recording again.");
  }
  const frameCount = Math.max(1, Math.ceil(decoded.duration * TARGET_SAMPLE_RATE));
  const renderContext = new OfflineCtx(1, frameCount, TARGET_SAMPLE_RATE);
  const source = renderContext.createBufferSource();
  source.buffer = decoded;
  source.connect(renderContext.destination);
  source.start();
  const rendered = await renderContext.startRendering();
  const samples = rendered.getChannelData(0);
  if (!samples.length) {
    throw new Error("No audio was captured. Please try recording again.");
  }
  return encodePcm16Wav(samples, TARGET_SAMPLE_RATE);
}

export function decodeAudioBase64(audioBase64) {
  if (typeof audioBase64 !== "string" || !audioBase64.trim()) {
    throw new Error("Speech service returned an empty audio response.");
  }
  const normalized = audioBase64.replace(/\s+/g, "");
  if (normalized.length % 4 !== 0 || !/^[A-Za-z0-9+/]*={0,2}$/.test(normalized)) {
    throw new Error("Speech service returned invalid audio data.");
  }
  let binary;
  try {
    binary = globalThis.atob(normalized);
  } catch {
    throw new Error("Speech service returned invalid audio data.");
  }
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  if (!bytes.length) {
    throw new Error("Speech service returned an empty audio response.");
  }
  return bytes;
}

export function audioDataUrl(data) {
  if (!data || typeof data.audio_base64 !== "string" || !data.audio_base64.trim()) {
    throw new Error("Speech service returned an empty audio response.");
  }
  const mimeType = data.mime_type || "audio/wav";
  if (typeof mimeType !== "string" || !mimeType.toLowerCase().startsWith("audio/")) {
    throw new Error("Speech service returned an unsupported audio format.");
  }
  decodeAudioBase64(data.audio_base64);
  const base64 = data.audio_base64.replace(/\s+/g, "");
  return `data:${mimeType};base64,${base64}`;
}
