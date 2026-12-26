export declare function isAbortError(error: unknown): boolean;
export declare function streamErrorMessage(error: unknown): string;
export declare function textResponseError(
  response: Response,
  fallback: string,
): Promise<string>;
export declare function tryAcquireFlag(flag: { current: boolean }): boolean;
export declare function isComposerBusy(status: string): boolean;
export declare function statusAfterStream(input: {
  turnActive: boolean;
  failed: boolean;
  playingAudio: boolean;
}): "error" | "ready" | "speaking" | null;
export declare function consumeNdjsonStream(
  response: Response,
  options?: {
    onEvent?: (event: any) => void;
    signal?: AbortSignal;
  },
): Promise<{ done: boolean; errorEvent: any | null }>;
export declare function runStreamedTurn(input: {
  perform: (signal?: AbortSignal) => Promise<Response>;
  onEvent?: (event: any) => void;
  onErrorEvent?: (event: any) => void;
  onError?: (error: unknown) => void;
  signal?: AbortSignal;
  isActive?: () => boolean;
}): Promise<{
  ok: boolean;
  aborted: boolean;
  errorEvent?: any;
  error?: unknown;
}>;
