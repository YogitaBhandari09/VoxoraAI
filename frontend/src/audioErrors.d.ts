export declare function responseError(response: Response, fallback: string): Promise<string>;
export declare function microphoneErrorMessage(error: unknown): string;
export declare function playbackErrorDetails(error: unknown): {
  needsUserGesture: boolean;
  message: string;
};
