"""Listen: narration scripts and chunked synthesis (docs/LIBRARY.md#listen)."""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from pawn_agent.utils.config import LibraryConfig, TtsConfig
from pawn_core import tts_engines as te
from pawn_core.vault import parse_frontmatter
from pawn_server.core import library, narration
from tests.test_library import _read, env  # noqa: F401 — fixture


def _wav(seconds: float = 0.1, rate: int = 24000) -> bytes:
    out = io.BytesIO()
    sf.write(out, np.zeros(int(rate * seconds), dtype="float32"), rate, format="WAV")
    return out.getvalue()


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def synthesize(self, text: str, *, language_id: str, voice: str, **_: Any) -> bytes:
        self.calls.append((text, language_id, voice))
        return _wav()


SCRIPT = (
    "```\nFrom Example Blog, by Ada Writer: a piece about moving to new cryptography.\n\n"
    "## First\n\nThe agency wants a fast move. See https://x.example for more. "
    + "It says many things about keys and curves and why they matter now. " * 6
    + "\n\n- So what does this mean? It means **inventory** everything.\n\n"
    "The takeaway: start the migration this year.\n```"
)


def test_target_words_scale_and_clamp() -> None:
    cfg = SimpleNamespace(library=LibraryConfig())
    assert narration.target_words(500, cfg) == 300
    assert narration.target_words(4000, cfg) == 600
    assert narration.target_words(20000, cfg) == 900


def test_prompt_rules_and_cleaning() -> None:
    prompt = narration.build_narration_prompt(
        {"title": "T", "site": "Schneier", "author": "B. S."}, "body", words=450, lang="it"
    )
    assert "about 450 words" in prompt and "Language: Italian" in prompt
    assert "(Schneier) and the author (B. S.)" in prompt and "No Markdown" in prompt
    cleaned = narration.clean_script(SCRIPT)
    assert "```" not in cleaned and "https://" not in cleaned and "**" not in cleaned
    assert "## " not in cleaned and not cleaned.splitlines()[0].startswith("-")
    assert "So what does this mean?" in cleaned


def test_split_for_tts_respects_paragraphs_and_limits() -> None:
    long_para = " ".join(["This is a sentence with several words in it."] * 40)
    parts = narration.split_for_tts(f"Short one.\n\n{long_para}", limit=200)
    assert parts[0] == ["Short one."]
    assert len(parts[1]) > 1 and all(len(c) <= 200 for c in parts[1])


def test_voice_for_language(env: SimpleNamespace) -> None:  # noqa: F811
    cfg = SimpleNamespace(
        tts_language="en", tts_voice="am_adam", library=LibraryConfig(voices={"fr": "ff_x"})
    )
    assert narration.voice_for(cfg, "en-US") == ("en", "am_adam")
    assert narration.voice_for(cfg, "it") == ("it", "if_sara")
    assert narration.voice_for(cfg, "fr") == ("fr", "ff_x")
    assert narration.voice_for(cfg, "xx") == ("en", "am_adam")


def test_narrate_item_stores_audio_and_script(env: SimpleNamespace) -> None:  # noqa: F811
    env.cfg.tts_language = "en"
    env.cfg.tts_voice = "af_heart"
    item, _ = library.save(env.cfg, _read(markdown="Words about curves and keys. " * 60))
    engine = FakeEngine()
    out = narration.narrate_item(
        env.cfg,
        item["id"],
        complete=lambda *a, **k: SCRIPT,
        engine=engine,
        encode=lambda wav: b"ID3fake-mp3",
    )
    assert out["narration_status"] == "done" and out["audio_path"].endswith(
        f"audio/{item['id']}.mp3"
    )
    assert out["audio_seconds"] and out["audio_seconds"] > 0.3
    assert env.store.read_bytes(out["audio_path"]) == b"ID3fake-mp3"
    assert {c[1:] for c in engine.calls} == {("en", "af_heart")}
    meta, body = parse_frontmatter(env.store.read(item["note_path"]))
    assert meta["audio"] == out["audio_path"]
    assert "## Listen" in body and "start the migration this year" in body
    note = library.read_note(env.cfg, item["id"])
    assert note["narration"].startswith("From Example Blog")
    assert any("[listen]" in line for line in out["enrich_log"])


def test_narration_lang_precedence() -> None:
    cfg = SimpleNamespace(tts_language="en", library=LibraryConfig(), tts=TtsConfig())
    assert narration.narration_lang(cfg, "it-IT") == "it"
    assert narration.narration_lang(cfg, "de") == "en"  # Kokoro has no German voice
    assert narration.narration_lang(cfg, "it", "fr") == "fr"
    cfg.library.narration_language = "es"
    assert narration.narration_lang(cfg, "it") == "es"
    assert narration.narration_lang(cfg, "it", "ja") == "ja"
    assert narration.check_lang("") == "" and narration.check_lang("pt-BR") == "pt"
    with pytest.raises(narration.NarrationError):
        narration.check_lang("de")


def test_narration_prompt_asks_to_translate() -> None:
    item = {"title": "T", "site": "x.example"}
    same = narration.build_narration_prompt(item, "a", words=300, lang="en", article_lang="en")
    other = narration.build_narration_prompt(item, "a", words=300, lang="it", article_lang="en")
    assert "translate" not in same and "Italian (translate" in other
    # repeated after the article, where the model still follows it
    assert "entirely in Italian" in other.split("Article:")[1]


def test_narrate_item_in_requested_language(env: SimpleNamespace) -> None:  # noqa: F811
    env.cfg.tts_language = "en"
    env.cfg.tts_voice = "af_heart"
    item, _ = library.save(env.cfg, _read(markdown="Words about curves and keys. " * 60))
    prompts: list[str] = []

    def complete(cfg: object, messages: list[dict], **_: object) -> str:
        prompts.append(messages[0]["content"])
        return SCRIPT

    engine = FakeEngine()
    out = narration.narrate_item(
        env.cfg, item["id"], complete=complete, engine=engine, encode=lambda w: b"x", lang="it"
    )
    assert out["narration_status"] == "done"
    assert "Language: Italian" in prompts[0]
    assert {c[1:] for c in engine.calls} == {("it", "if_sara")}
    assert any("Italian" in line for line in out["enrich_log"])


def test_narrate_item_records_failures(env: SimpleNamespace) -> None:  # noqa: F811
    item, _ = library.save(env.cfg, _read(markdown="Words about curves and keys. " * 60))
    out = narration.narrate_item(
        env.cfg, item["id"], complete=lambda *a, **k: "too short", engine=FakeEngine()
    )
    assert out["narration_status"] == "failed" and not out["audio_path"]
    assert "only 2 words" in out["enrich_log"][-1]
    short, _ = library.save(env.cfg, _read("https://s.example/x", markdown="Tiny."))
    out = narration.narrate_item(
        env.cfg, short["id"], complete=lambda *a, **k: SCRIPT, engine=FakeEngine()
    )
    assert out["narration_status"] == "failed"
    assert "too short" in out["enrich_log"][-1]


@pytest.mark.parametrize("model", ["", "fake@m"])
def test_script_call_is_capped_without_reasoning(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, model: str  # noqa: F811
) -> None:
    """Both model paths turn reasoning off, and a cut-off reply is an error."""
    calls: list[dict[str, Any]] = []
    reply = {"content": SCRIPT, "finish_reason": "stop"}

    def fake(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return reply

    selection = SimpleNamespace(
        litellm_model="openai/m", api_base="http://x", api_key="", catalog_id="fake@m"
    )
    monkeypatch.setattr("sallm.llm.complete", fake)
    monkeypatch.setattr(
        "pawn_server.core.background_llm.background_selection", lambda *a, **k: selection
    )
    monkeypatch.setattr(
        "pawn_agent.utils.model_catalog.apply_model_selection", lambda *a, **k: selection
    )
    monkeypatch.setattr("pawn_agent.utils.model_catalog.completion_headers", lambda *a, **k: {})
    env.cfg.library.model = model
    item, _ = library.save(env.cfg, _read(markdown="Words about curves and keys. " * 60))
    narration.write_script(env.cfg, item["id"], lang="it")
    assert calls[-1]["think"] is False and calls[-1]["max_tokens"] >= 4096
    reply["finish_reason"] = "length"
    with pytest.raises(RuntimeError, match="output limit"):
        narration.write_script(env.cfg, item["id"], lang="it")


@pytest.mark.skipif(not narration.shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_to_mp3_encodes() -> None:
    mp3 = narration.to_mp3(_wav(0.5))
    assert mp3 and len(mp3) > 100


def _xtts_cfg(**library: Any) -> SimpleNamespace:
    tts = TtsConfig()
    tts.xtts.enabled = True
    return SimpleNamespace(
        tts_language="en", tts_voice="af_heart", library=LibraryConfig(**library), tts=tts
    )


def test_parse_voice() -> None:
    assert te.parse_voice("xtts:davide") == ("xtts", "davide")
    assert te.parse_voice("kokoro:if_sara") == ("kokoro", "if_sara")
    assert te.parse_voice("af_heart") == ("kokoro", "af_heart")
    assert te.parse_voice("") == ("", "")
    assert te.parse_voice("xtts:@Ana Florence") == ("xtts", "@Ana Florence")


def test_plan_voice_order() -> None:
    off = SimpleNamespace(
        tts_language="en",
        tts_voice="af_heart",
        library=LibraryConfig(voices={"it": "xtts:davide"}),
        tts=TtsConfig(),
    )
    # XTTS off: the per-language XTTS voice is skipped, Kokoro speaks.
    assert narration.plan_voice(off, "it") == ("kokoro", "it", "if_sara")
    with pytest.raises(narration.NarrationError):
        narration.plan_voice(off, "it", voice="xtts:davide")
    cfg = _xtts_cfg(voices={"it": "xtts:davide", "en": "am_adam"}, default_voice="xtts:")
    assert narration.plan_voice(cfg, "it") == ("xtts", "it", "davide")
    assert narration.plan_voice(cfg, "en") == ("kokoro", "en", "am_adam")
    assert narration.plan_voice(cfg, "fr") == ("xtts", "fr", "")  # default_voice
    assert narration.plan_voice(cfg, "it", voice="kokoro:im_nicola") == (
        "kokoro",
        "it",
        "im_nicola",
    )
    # German: only XTTS speaks it; a Kokoro pick falls back to a Kokoro language.
    assert narration.plan_voice(_xtts_cfg(), "de") == ("xtts", "de", "")
    assert narration.plan_voice(_xtts_cfg(), "de", voice="kokoro:af_heart")[1] == "en"
    assert narration.check_lang("de", _xtts_cfg()) == "de"
    assert narration.check_voice(_xtts_cfg(), "xtts:@Ana Florence", "it") == "xtts:@Ana Florence"
    with pytest.raises(narration.NarrationError):
        narration.check_voice(_xtts_cfg(), "kokoro:af_heart", "de")


def test_narrate_item_through_worker(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: F811
    env.cfg.tts_language = "en"
    env.cfg.tts_voice = "af_heart"
    env.cfg.tts = TtsConfig()
    env.cfg.tts.xtts.enabled = True
    env.cfg.library.voices = {"en": "xtts:"}
    jobs: list[dict] = []

    class Spy(te.SubprocessTTS):
        def run(self, chunks: list[str], **kw: Any) -> te.WorkerResult:  # type: ignore[override]
            jobs.append({"chunks": chunks, **kw})
            return super().run(chunks, **kw)

    monkeypatch.setattr(te, "worker_for", lambda cfg, engine: Spy("fake"))
    item, _ = library.save(env.cfg, _read(markdown="Words about curves and keys. " * 60))
    out = narration.narrate_item(
        env.cfg, item["id"], complete=lambda *a, **k: SCRIPT, encode=lambda w: b"mp3"
    )
    assert out["narration_status"] == "done", out["enrich_log"]
    assert jobs and jobs[0]["speaker"] == "Ana Florence" and jobs[0]["lang"] == "en"
    assert all(len(c) <= te.XTTS_CHUNK_CHARS for c in jobs[0]["chunks"])
    assert any("xtts:@Ana Florence" in line for line in out["enrich_log"])
    assert out["audio_seconds"] > 0.3
