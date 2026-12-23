import importlib


def test_gemini_text_model_uses_default_and_environment_override(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)

    config = importlib.import_module("backend.app.core.config")
    importlib.reload(config)
    assert config.GEMINI_TEXT_MODEL == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_TEXT_MODEL", "custom-text-model")
    importlib.reload(config)
    assert config.GEMINI_TEXT_MODEL == "custom-text-model"
