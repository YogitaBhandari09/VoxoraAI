import re

_ABBREVIATIONS = (
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.",
    "a.m.", "p.m.", "e.g.", "i.e.", "etc.", "vs.", "no.", "rs.", "inr.",
)
_BOUNDARY_RE = re.compile(r"([.!?।]+)(\s+|$)")


class SentenceBuffer:
    """Incrementally extracts speakable sentences from streamed LLM text."""

    def __init__(self, min_chars: int = 18):
        self.min_chars = min_chars
        self._buffer = ""

    def push(self, text: str) -> list[str]:
        if not text:
            return []
        self._buffer += text
        ready: list[str] = []
        search_from = 0

        while True:
            match = _BOUNDARY_RE.search(self._buffer, search_from)
            if match is None:
                break

            punct = match.group(1)
            end = match.end()
            # Keep decimal numbers and times intact (e.g., 6.5, 7:30 p.m.)
            if punct == "." and match.end(1) < len(self._buffer):
                next_char = self._buffer[match.end(1)]
                if next_char.isdigit():
                    search_from = match.end(1) + 1
                    continue

            candidate = self._buffer[:match.end(1)].strip()
            lower_candidate = candidate.lower()
            if any(lower_candidate.endswith(abbr) for abbr in _ABBREVIATIONS):
                search_from = end
                continue

            # If still waiting on more text for a tiny fragment (e.g. "Yes."), keep buffering
            if len(candidate) < self.min_chars and end >= len(self._buffer):
                break
            if len(candidate) < self.min_chars:
                search_from = end
                continue

            # Avoid splitting right at the end when next token might continue the sentence
            if end == len(self._buffer) and not match.group(2):
                break

            ready.append(candidate)
            self._buffer = self._buffer[end:].lstrip()
            search_from = 0

        return ready

    def flush(self) -> str:
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining
