export function createAudioUploadForm(sessionId, language, blob, recordingType) {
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
  form.append("audio", blob, `guest-recording.${extension}`);
  return form;
}

export function audioDataUrl(data) {
  if (!data || typeof data.audio_base64 !== "string" || !data.audio_base64.trim()) {
    throw new Error("Speech service returned an empty audio response.");
  }
  const mimeType = data.mime_type || "audio/wav";
  if (typeof mimeType !== "string" || !mimeType.toLowerCase().startsWith("audio/")) {
    throw new Error("Speech service returned an unsupported audio format.");
  }
  return `data:${mimeType};base64,${data.audio_base64}`;
}
