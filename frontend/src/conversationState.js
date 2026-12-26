/**
 * Pure conversation state transitions.
 *
 * Keeping every update pure matters because React StrictMode invokes reducer /
 * updater functions twice in development with the same previous state. An
 * impure updater (for example one that mutates a closure flag) would write the
 * first streamed assistant delta into the previous assistant message (usually
 * the initial greeting) instead of a new bubble.
 */

export function createConversationState(greeting = "") {
  const text = String(greeting ?? "");
  return {
    messages: text ? [{ role: "assistant", content: text }] : [],
    liveNotice: "",
  };
}

export function conversationReducer(state, action) {
  if (!state) return createConversationState();
  switch (action?.type) {
    case "reset":
      return createConversationState(action.greeting);
    case "user_message": {
      const content = String(action.content ?? "").trim();
      if (!content) return state;
      return {
        ...state,
        messages: [...state.messages, { role: "user", content }],
      };
    }
    case "assistant_delta": {
      const delta = String(action.delta ?? "");
      if (!delta || action.turnId === undefined || action.turnId === null) return state;
      const index = state.messages.findIndex(
        (message) => message.role === "assistant" && message.turnId === action.turnId,
      );
      if (index === -1) {
        return {
          ...state,
          messages: [
            ...state.messages,
            {
              role: "assistant",
              content: delta,
              turnId: action.turnId,
              streaming: true,
            },
          ],
        };
      }
      const messages = state.messages.slice();
      messages[index] = {
        ...messages[index],
        content: `${messages[index].content}${delta}`,
        streaming: true,
      };
      return { ...state, messages };
    }
    case "assistant_done": {
      const index = state.messages.findIndex(
        (message) =>
          message.role === "assistant" &&
          message.turnId === action.turnId &&
          message.streaming,
      );
      if (index === -1) return state;
      const messages = state.messages.slice();
      messages[index] = { ...messages[index], streaming: false };
      return { ...state, messages };
    }
    case "assistant_error": {
      const content = String(action.content ?? "").trim();
      if (!content) return state;
      const hasTurnId = action.turnId !== undefined && action.turnId !== null;
      if (
        hasTurnId &&
        state.messages.some(
          (message) =>
            message.role === "assistant" &&
            message.isError &&
            message.turnId === action.turnId,
        )
      ) {
        return state;
      }
      const messages = state.messages.map((message) =>
        hasTurnId &&
        message.role === "assistant" &&
        message.turnId === action.turnId &&
        message.streaming
          ? { ...message, streaming: false, failed: true }
          : message,
      );
      return {
        ...state,
        messages: [
          ...messages,
          {
            role: "assistant",
            content,
            isError: action.isError !== false,
            retryable: Boolean(action.retryable),
            ...(hasTurnId ? { turnId: action.turnId } : {}),
          },
        ],
      };
    }
    case "transcript": {
      const content = String(action.content ?? "").trim();
      if (!content || !action.transcriptId) return state;
      const update = {
        role: action.role === "user" ? "user" : "assistant",
        content,
        transcriptId: action.transcriptId,
        pending: !action.final,
      };
      const index = state.messages.findIndex(
        (message) => message.transcriptId === action.transcriptId,
      );
      if (index === -1) {
        return { ...state, messages: [...state.messages, update] };
      }
      const messages = state.messages.slice();
      messages[index] = { ...messages[index], ...update };
      return { ...state, messages };
    }
    case "clear_retryable_error": {
      const lastIndex = state.messages.length - 1;
      if (lastIndex < 0) return state;
      const last = state.messages[lastIndex];
      if (!last.isError || !last.retryable) return state;
      const failedTurnId = last.turnId;
      const remaining = state.messages.slice(0, lastIndex);
      const messages =
        failedTurnId === undefined || failedTurnId === null
          ? remaining
          : remaining.filter(
              (message) =>
                !(
                  message.role === "assistant" &&
                  message.turnId === failedTurnId &&
                  message.failed
                ),
            );
      return { ...state, messages };
    }
    case "live_notice":
      return { ...state, liveNotice: String(action.message ?? "") };
    case "clear_live_notice":
      return state.liveNotice ? { ...state, liveNotice: "" } : state;
    default:
      return state;
  }
}
