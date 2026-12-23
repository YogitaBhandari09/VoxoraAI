MAX_AUDIO_BYTES = 8 * 1024 * 1024
MIN_AUDIO_BYTES = 100
AUDIO_SUFFIXES = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/ogg": ".ogg",
}


def validate_audio(audio: bytes, mime_type: str) -> str:
    normalized_type = mime_type.split(";", 1)[0].strip().lower()
    if normalized_type not in AUDIO_SUFFIXES:
        raise ValueError("Unsupported audio format.")
    if len(audio) < MIN_AUDIO_BYTES:
        raise ValueError("The recording is empty or too short.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise ValueError("The recording exceeds the 8 MB size limit.")

    signatures = {
        "audio/wav": lambda content: content[:4] == b"RIFF" and content[8:12] == b"WAVE",
        "audio/x-wav": lambda content: content[:4] == b"RIFF" and content[8:12] == b"WAVE",
        "audio/webm": lambda content: content.startswith(b"\x1aE\xdf\xa3"),
        "audio/mpeg": lambda content: content.startswith(b"ID3") or content[:1] == b"\xff",
        "audio/mp3": lambda content: content.startswith(b"ID3") or content[:1] == b"\xff",
        "audio/mp4": lambda content: b"ftyp" in content[:16],
        "audio/ogg": lambda content: content.startswith(b"OggS"),
    }
    if not signatures[normalized_type](audio):
        raise ValueError("Audio content does not match the declared format.")
    return AUDIO_SUFFIXES[normalized_type]
