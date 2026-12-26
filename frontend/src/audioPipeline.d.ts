export declare function createAudioUploadForm(
  sessionId: string,
  language: "en" | "hi",
  blob: Blob,
  recordingType: string,
  options?: { voiceMode?: boolean },
): FormData;
export declare function encodePcm16Wav(samples: Float32Array, sampleRate?: number): Blob;
export declare function recordingToWavBlob(blob: Blob): Promise<Blob>;
export declare function decodeAudioBase64(audioBase64: string): Uint8Array;
export declare function audioDataUrl(data: unknown): string;
