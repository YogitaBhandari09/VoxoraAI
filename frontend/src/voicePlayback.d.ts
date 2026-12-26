export type BrowserSpeechResult = {
  spoken: boolean;
  reason: string | null;
  lang: string;
  voiceName: string | null;
  error?: unknown;
};

export type BrowserSpeechDeps = {
  speechSynthesis?: any;
  SpeechSynthesisUtterance?: any;
};

export declare function browserSpeechLanguage(language?: string): string;
export declare function selectBrowserVoice(
  voices: Array<{ lang?: string; name?: string }>,
  language?: string,
): { lang?: string; name?: string } | null;
export declare function speakWithBrowserSpeech(
  text: string,
  language?: string,
  deps?: BrowserSpeechDeps,
): BrowserSpeechResult;
export declare function voiceFailureSummary(failure: unknown): string;
export declare function voiceOutputErrorMessage(
  failure: unknown,
  options?: { fallbackSpoken?: boolean; partial?: boolean },
): string;
export declare function resolveVoiceOutputFailure(input: {
  failure: unknown;
  text: string;
  language?: string;
  canFallback?: boolean;
  speechDeps?: BrowserSpeechDeps;
}): { fallback: BrowserSpeechResult; notice: string };
export declare function createAudioPlayback(
  url: string,
  handlers?: {
    onPlay?: (audio: any) => void;
    onEnded?: (audio: any) => void;
    onError?: (audio: any) => void;
    onPlaybackError?: (error: unknown, audio: any) => void;
  },
  audioFactory?: (url: string) => any,
): any;
