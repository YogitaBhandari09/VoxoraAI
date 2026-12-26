export type ConversationMessage = {
  role: "assistant" | "user";
  content: string;
  isError?: boolean;
  transcriptId?: string;
  pending?: boolean;
  turnId?: number;
  streaming?: boolean;
  failed?: boolean;
  retryable?: boolean;
};

export type ConversationState = {
  messages: ConversationMessage[];
  liveNotice: string;
};

export declare function createConversationState(
  greeting?: string,
): ConversationState;
export declare function conversationReducer(
  state: ConversationState,
  action: any,
): ConversationState;
