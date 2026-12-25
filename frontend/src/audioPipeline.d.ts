export declare function createAudioUploadForm(
  sessionId: string,
  language: "en" | "hi",
  blob: Blob,
  recordingType: string,
): FormData;
export declare function encodePcm16Wav(samples: Float32Array, sampleRate?: number): Blob;
export declare function recordingToWavBlob(blob: Blob): Promise<Blob>;
export declare function audioDataUrl(data: unknown): string;
