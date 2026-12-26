/**
 * Classic voice playback helpers.
 *
 * Gemini TTS audio is delivered as base64 data URLs and played with an HTML
 * Audio element. When Gemini TTS fails (for example HTTP 429 quota exhaustion)
 * the demo can explicitly fall back to the browser's built-in speech synthesis
 * without claiming that Gemini TTS succeeded.
 */

export function browserSpeechLanguage(language) {
  const normalized = String(language ?? "").trim().toLowerCase();
  return normalized.startsWith("hi") ? "hi-IN" : "en-US";
}

export function selectBrowserVoice(voices, language) {
  const list = Array.isArray(voices) ? voices : [];
  const target = browserSpeechLanguage(language).toLowerCase();
  const prefix = target.split("-")[0];
  return (
    list.find((voice) => String(voice?.lang ?? "").toLowerCase() === target) ||
    list.find((voice) => String(voice?.lang ?? "").toLowerCase().startsWith(prefix)) ||
    null
  );
}

export function speakWithBrowserSpeech(text, language, deps = {}) {
  const cleaned = String(text ?? "").trim();
  const lang = browserSpeechLanguage(language);
  if (!cleaned) {
    return { spoken: false, reason: "empty_text", lang, voiceName: null };
  }
  const speechSynthesis = deps.speechSynthesis ?? globalThis.speechSynthesis;
  const Utterance = deps.SpeechSynthesisUtterance ?? globalThis.SpeechSynthesisUtterance;
  if (
    !speechSynthesis ||
    typeof speechSynthesis.speak !== "function" ||
    typeof Utterance !== "function"
  ) {
    return { spoken: false, reason: "unsupported", lang, voiceName: null };
  }

  try {
    if (typeof speechSynthesis.cancel === "function") speechSynthesis.cancel();
    const utterance = new Utterance(cleaned);
    utterance.lang = lang;
    const voices =
      typeof speechSynthesis.getVoices === "function" ? speechSynthesis.getVoices() : [];
    const voice = selectBrowserVoice(voices, language);
    if (voice) {
      try {
        utterance.voice = voice;
      } catch {
        // Some browsers use read-only voice objects; lang alone still selects a voice.
      }
    }
    speechSynthesis.speak(utterance);
    return { spoken: true, reason: null, lang, voiceName: voice?.name ?? null };
  } catch (error) {
    return { spoken: false, reason: "error", lang, voiceName: null, error };
  }
}

export function voiceFailureSummary(failure) {
  const category = typeof failure?.category === "string" ? failure.category : "";
  switch (category) {
    case "quota":
      return "Gemini TTS quota is exhausted.";
    case "temporary_outage":
      return "Gemini TTS is temporarily unavailable.";
    case "timeout":
      return "Gemini TTS timed out.";
    case "authentication":
      return "Gemini TTS is not configured on the server.";
    case "empty_audio":
    case "missing_audio":
      return "Gemini TTS returned no audio.";
    default:
      return "Gemini TTS could not generate speech.";
  }
}

export function voiceOutputErrorMessage(failure, { fallbackSpoken = false, partial = false } = {}) {
  const parts = [voiceFailureSummary(failure)];
  if (partial) {
    parts.push("Some spoken audio may be missing.");
  } else if (fallbackSpoken) {
    parts.push("The demo is using your browser's built-in speech voice instead.");
  } else {
    parts.push("Browser speech fallback is unavailable.");
  }
  parts.push("The written reply is still shown above.");
  return parts.join(" ");
}

export function resolveVoiceOutputFailure({
  failure,
  text,
  language,
  canFallback = true,
  speechDeps,
} = {}) {
  const cleaned = String(text ?? "").trim();
  const fallback =
    canFallback && cleaned
      ? speakWithBrowserSpeech(cleaned, language, speechDeps)
      : {
          spoken: false,
          reason: canFallback ? "empty_text" : "partial_audio",
          lang: browserSpeechLanguage(language),
          voiceName: null,
        };
  return {
    fallback,
    notice: voiceOutputErrorMessage(failure, {
      fallbackSpoken: fallback.spoken,
      partial: !canFallback,
    }),
  };
}

export function createAudioPlayback(url, handlers = {}, audioFactory) {
  const factory =
    audioFactory || ((source) => new globalThis.Audio(source));
  const audio = factory(url);
  if (typeof handlers.onPlay === "function") {
    audio.onplay = () => handlers.onPlay(audio);
  }
  if (typeof handlers.onEnded === "function") {
    audio.onended = () => handlers.onEnded(audio);
  }
  if (typeof handlers.onError === "function") {
    audio.onerror = () => handlers.onError(audio);
  }
  let playResult;
  try {
    playResult = audio.play();
  } catch (error) {
    handlers.onPlaybackError?.(error, audio);
    return audio;
  }
  if (playResult && typeof playResult.catch === "function") {
    playResult.catch((error) => handlers.onPlaybackError?.(error, audio));
  }
  return audio;
}
