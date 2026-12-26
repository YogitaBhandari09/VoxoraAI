export declare const DEFAULT_TEXT_VOICE_MODE: boolean;
export declare const LIVE_CONNECT_TIMEOUT_MS: number;

export type LiveCallStatus =
  | "idle"
  | "connecting"
  | "listening"
  | "thinking"
  | "speaking"
  | "interrupted"
  | "reconnecting"
  | "ended"
  | "error";

export type LiveCallInfo = {
  call_id: string;
  call_token: string;
  interaction_id: string;
  auth_token: string;
  expires_at: string | null;
  max_call_seconds: number;
  language: string;
  session_id: string;
};

export type LiveTranscriptEvent = {
  transcript_id: string;
  role: "user" | "assistant";
  content: string;
  final: boolean;
  turn_id?: string;
};

export type LiveEndedEvent = {
  reason: string;
  message?: string;
  error: boolean;
  wasActive: boolean;
};

export type LiveVoiceControllerOptions = {
  apiUrl: string;
  fetchImpl?: typeof fetch;
  sdkFactory: (options: { apiKey: string; apiVersion: string }) => any;
  transportFactory: (options: any) => any;
  getUserMedia?: (constraints: MediaStreamConstraints) => Promise<MediaStream>;
  audioElement?: HTMLAudioElement | null;
  createAudioElement?: () => HTMLAudioElement;
  now?: () => number;
  dateNow?: () => number;
  setTimeoutFn?: (handler: () => void, timeout: number) => number;
  clearTimeoutFn?: (id: number) => void;
  maxReconnects?: number;
  connectTimeoutMs?: number;
  onStatus?: (status: LiveCallStatus) => void;
  onTranscript?: (event: LiveTranscriptEvent) => void;
  onError?: (message: string) => void;
  onNotice?: (message: string) => void;
  onEnded?: (event: LiveEndedEvent) => void;
};

export type LiveVoiceController = {
  start(input: { sessionId: string; language?: "en" | "hi" }): Promise<LiveCallInfo>;
  endCall(): Promise<void>;
  stopPlayback(): void;
  isActive(): boolean;
  getCallId(): string | null;
};

export declare class LiveVoiceError extends Error {
  code: string;
  status: number;
  constructor(message: string, code?: string, status?: number);
}

export declare function buildTextMessagePayload(input: {
  sessionId: string;
  message: string;
  language: "en" | "hi";
  voiceMode?: boolean;
}): { session_id: string; message: string; language: "en" | "hi"; voice_mode: boolean };
export declare function liveErrorMessage(error: unknown, fallback?: string): string;
export declare function fetchLiveStatus(options: {
  apiUrl: string;
  fetchImpl?: typeof fetch;
}): Promise<{
  enabled: boolean;
  provider_configured: boolean;
  transport: string;
  model: string;
  [key: string]: unknown;
}>;
export declare function createLiveVoiceController(
  options: LiveVoiceControllerOptions,
): LiveVoiceController;
