"""Voice profile (/v1/pawn/voice): tool gating, speech text, endpoint."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from pawn_agent.core import sallm_session
from pawn_agent.core.sallm_skills import build_pawn_skills
from pawn_agent.core.voice_profile import (
    CHAT_TOOLS,
    VoiceProfile,
    extract_controls,
    parse_access,
    to_speech_text,
)
from pawn_server.core import api_server
from tests.test_api_jobs import AUTH, _events, env  # noqa: F401  (fixture re-export)


def test_chat_profile_exposes_only_playback_tools() -> None:
    voice = VoiceProfile(access="chat")
    assert sorted(t.name for t in voice.tools()) == sorted(CHAT_TOOLS)
    skills = voice.skills()
    stock = build_pawn_skills()
    # Every skill name stays resolvable (persisted skill stacks must not KeyError).
    assert skills.names() == stock.names()
    fake_tools = {"sessions_list": object(), "session_delete": object()}
    for name in skills.names():
        assert set(skills.get(name).tools) <= set(CHAT_TOOLS)
        assert skills.resolve_tools(name, fake_tools) == {}
    assert "media_play" in skills.get("library").tools
    assert skills.get("sessions").tools == ()


def test_full_profile_matches_stock_surface() -> None:
    voice = VoiceProfile(access="full")
    assert voice.skills().names() == build_pawn_skills().names()
    assert voice.skills().get("sessions").tools == build_pawn_skills().get("sessions").tools
    assert len(voice.tools()) > 0


def test_system_prompt_mentions_lock_state() -> None:
    locked = VoiceProfile(access="chat").system_extra()
    assert "LOCKED" in locked
    # Asked to save or download: point to the unlock, never "I can't do that".
    assert "downloading" in locked and "sblocca le sessioni" in locked
    assert "unlocked" in VoiceProfile(access="full").system_extra()


def test_parse_access_defaults_to_chat() -> None:
    assert parse_access(None) == "chat"
    assert parse_access("FULL") == "full"
    assert parse_access("admin") == "chat"


def test_access_change_rebuilds_agent(monkeypatch: Any) -> None:
    built: list[Any] = []

    def fake_rebuild(agent: Any, cfg: Any, voice: Any = None) -> Any:
        built.append(voice)
        return SimpleNamespace(session_id=agent.session_id, trace=None)

    monkeypatch.setattr(sallm_session, "rebuild_agent_for_config", fake_rebuild)
    monkeypatch.setattr(sallm_session, "_agent_fingerprint", lambda cfg, voice=None: (
        voice.fingerprint() if voice is not None else None
    ))
    agent = SimpleNamespace(session_id="voice:x", trace=None)
    chat = VoiceProfile(access="chat")
    session = sallm_session.SallmChatSession(agent, cfg=object(), voice=chat)  # type: ignore[arg-type]
    session.apply_config(object(), chat)  # type: ignore[arg-type]
    assert built == []
    session.apply_config(object(), VoiceProfile(access="full"))  # type: ignore[arg-type]
    assert [v.access for v in built] == ["full"]
    assert session.conversation_id == "voice:x"


def test_to_speech_text_flattens_markdown() -> None:
    raw = (
        "## Sessioni\n\n- **Riunione Acme** del 3 marzo\n- `standup` [link](http://x.y)\n\n"
        "Vuoi il riassunto? Posso anche altro. E altro ancora. E basta."
    )
    out = to_speech_text(raw, max_sentences=3)
    assert "#" not in out and "*" not in out and "`" not in out and "http" not in out
    assert out.startswith("Sessioni. Riunione Acme del 3 marzo. standup link.")
    assert out.count(".") + out.count("?") <= 4


def test_to_speech_text_caps_length() -> None:
    out = to_speech_text("parola " * 200, max_chars=80)
    assert len(out) <= 81 and out.endswith("…")


def test_voice_endpoint_streams_and_passes_profile(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        resp = client.post(
            "/v1/pawn/voice",
            headers=AUTH,
            json={"conversation": "voice:abc", "message": "ciao", "access": "full"},
        )
        events = _events(resp.text)
        names = [e[0] for e in events]
        assert "answer" in names and names[-1] == "done"
        answer = dict(events)["answer"]
        assert answer == {"content": "the answer.", "access": "full", "controls": []}
        call = env.prompts[0]
        assert call["session_id"] == "voice:abc"
        assert call["source"] == "voice"
        assert call["voice"].access == "full"


def test_voice_endpoint_rejects_foreign_conversation(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        resp = client.post(
            "/v1/pawn/voice",
            headers=AUTH,
            json={"conversation": "note:Projects/Roadmap.md", "message": "ciao"},
        )
        assert resp.status_code == 400
        assert env.prompts == []


def test_voice_endpoint_requires_token(env: SimpleNamespace) -> None:  # noqa: F811
    with TestClient(api_server.create_app(env.cfg)) as client:
        resp = client.post("/v1/pawn/voice", json={"conversation": "voice:a", "message": "x"})
        assert resp.status_code == 401


def test_extract_controls() -> None:
    assert extract_controls("Ok, a dopo. [[END]]") == ("Ok, a dopo.", ["end"])
    assert extract_controls("Fatto [[ lock ]] e chiudo [[END]] [[END]]") == (
        "Fatto  e chiudo",
        ["lock", "end"],
    )
    assert extract_controls("Niente da fare.") == ("Niente da fare.", [])
    assert "[[END]]" in VoiceProfile().system_extra()


def test_control_tags_are_the_exception_in_both_access_modes() -> None:
    # The old wording made models end ordinary answers ("thanks", "remember that…") with [[END]].
    for access in ("chat", "full"):
        text = VoiceProfile(access=access).system_extra()
        assert "an ordinary reply carries no control tag" in text
        assert "latest message" in text
        assert "[[END]]" in text and "[[LOCK]]" in text


def test_voice_answer_body_never_returns_the_tool_trail() -> None:
    from pawn_agent.core.voice_profile import voice_answer_body

    trail = "[tool] sessions_list → Found 3 session(s): sean-demo-1124 segments: 540"
    assert voice_answer_body(trail) == ""
    assert voice_answer_body(trail + "\n\nHai tre sessioni.") == "Hai tre sessioni."
    assert voice_answer_body("Ciao.") == "Ciao."


def test_split_voice_reply_separates_speech_screen_and_controls() -> None:
    from pawn_agent.core.voice_profile import split_voice_reply

    speech, screen, controls = split_voice_reply(
        "L'ultima sessione è la demo con Sean, circa un'ora. [[SCREEN]]\n- **Durata**: 1h 02m\n- 540 segmenti [[END]]"
    )
    assert speech == "L'ultima sessione è la demo con Sean, circa un'ora."
    assert screen.startswith("- **Durata**") and "[[END]]" not in screen
    assert controls == ["end"]
    # Screen only: the spoken part points there instead of staying silent.
    speech, screen, _ = split_voice_reply("[[SCREEN]]\n| a | b |", "it")
    assert speech == "Ti ho messo i dettagli sullo schermo." and screen == "| a | b |"


def test_voice_prompt_is_voice_first() -> None:
    extra = VoiceProfile(access="full").system_extra()
    assert "[[SCREEN]]" in extra and "not to recite" in extra


def test_voice_endpoint_nudges_once_when_only_tools_ran(
    tmp_path: Any, monkeypatch: Any, env: SimpleNamespace  # noqa: F811
) -> None:
    from pawn_agent.core.agent_runner import AgentRunResult

    replies = iter([
        "[tool] sessions_list → Found 3 session(s): sean-demo-1124 segments: 540",
        "Hai tre sessioni, l'ultima è la demo con Sean. [[SCREEN]]\n- sean-demo-1124: 1h 02m",
    ])
    prompts: list[str] = []

    async def fake_turn(**kwargs: Any) -> AgentRunResult:
        prompts.append(kwargs["prompt"])
        return AgentRunResult(run_id="run-x", response=next(replies))

    monkeypatch.setattr(api_server, "run_agent_turn", fake_turn)
    with TestClient(api_server.create_app(env.cfg)) as client:
        resp = client.post(
            "/v1/pawn/voice",
            headers=AUTH,
            json={"conversation": "voice:n", "message": "analizza l'ultima sessione", "access": "full"},
        )
    answer = dict(_events(resp.text))["answer"]
    assert len(prompts) == 2 and "Promemoria" in prompts[1]
    assert answer["content"] == "Hai tre sessioni, l'ultima è la demo con Sean."
    assert answer["display"] == "- sean-demo-1124: 1h 02m"
    assert "[tool]" not in answer["content"]


def test_long_answer_goes_to_screen_instead_of_being_cut() -> None:
    from pawn_agent.core.voice_profile import split_voice_reply

    body = " ".join(f"Frase numero {i}." for i in range(1, 10)) + " [[SCREEN]]\n- dettaglio"
    speech, screen, _ = split_voice_reply(body, "it", max_sentences=3)
    assert speech == "Frase numero 1. Frase numero 2. Frase numero 3. Il resto è sullo schermo."
    assert screen.startswith("Frase numero 1.") and "Frase numero 9." in screen
    assert screen.endswith("- dettaglio")


def test_char_budget_cuts_at_sentence_boundary() -> None:
    from pawn_agent.core.voice_profile import fit_speech

    text = "Prima frase abbastanza lunga. " + "Seconda frase " * 20 + "."
    speech, cut = fit_speech(text, max_sentences=6, max_chars=120)
    assert speech == "Prima frase abbastanza lunga." and cut
    assert fit_speech("Breve.", max_chars=120) == ("Breve.", False)


def test_short_answer_is_untouched() -> None:
    from pawn_agent.core.voice_profile import split_voice_reply

    assert split_voice_reply("Sono le nove. Hai la riunione alle dieci.", "it") == (
        "Sono le nove. Hai la riunione alle dieci.",
        "",
        [],
    )


def test_voice_prompt_budget_follows_setting() -> None:
    extra = VoiceProfile(max_sentences=4).system_extra()
    assert "up to about 4 sentences" in extra and "dimmi di più" in extra
    assert VoiceProfile(max_sentences=4).fingerprint() != VoiceProfile().fingerprint()


def test_full_access_prompt_explains_run_blocks_are_not_spoken() -> None:
    extra = VoiceProfile(access="full").system_extra()
    assert "```run" in extra
    assert "Never write a tool command as plain text" in extra
    assert "```run" not in VoiceProfile(access="chat").system_extra()


def test_bare_tool_call_detects_commands_written_as_prose() -> None:
    from pawn_agent.core.voice_profile import bare_tool_call

    names = VoiceProfile(access="full").tools()
    assert bare_tool_call("session_analyze --session-id amb-261203-1801-work.", names)
    assert bare_tool_call("`sessions_list --limit 1`", names)
    assert bare_tool_call("Let me check.\nsessions_list", names)
    assert bare_tool_call("session_transcript amb-1", names)
    assert not bare_tool_call("You had three sessions this week.", names)
    assert not bare_tool_call("```run\nsessions_list\n```", names)
    assert not bare_tool_call("session_analyze --session-id x", [])


def test_map_block_in_spoken_part_goes_to_screen() -> None:
    from pawn_agent.core.voice_profile import split_voice_reply

    block = '```pawn-block\n{"type":"map","points":[{"lat":45,"lon":7}]}\n```'
    # Only the block: speech says "on the screen", the block is shown.
    speech, screen, _ = split_voice_reply(block, "it")
    assert screen == block and speech == "Ti ho messo i dettagli sullo schermo."
    # Text plus block, no [[SCREEN]]: text is spoken, block shown.
    speech, screen, _ = split_voice_reply(f"La macchina è in Via Roma.\n\n{block}", "it")
    assert speech == "La macchina è in Via Roma." and screen == block
    # Block after [[SCREEN]] stays where it is, next to the other details.
    speech, screen, _ = split_voice_reply(f"Eccola. [[SCREEN]] Via Roma 1\n{block}", "it")
    assert speech == "Eccola." and screen == f"Via Roma 1\n{block}"


def test_split_voice_reply_never_speaks_tool_markup() -> None:
    from sallm.prompt import MALFORMED_TOOL_ANSWER

    from pawn_agent.core.voice_profile import split_voice_reply

    leaked = "<tool_call>\n<function=phone_places>\n</function>\n</tool_call>"
    speech, screen, _ = split_voice_reply(leaked, "it")
    assert "tool_call" not in speech and "phone_places" not in speech and speech
    assert not screen
    speech, _, _ = split_voice_reply(MALFORMED_TOOL_ANSWER, "it")
    assert speech.startswith("Non sono riuscito")
    speech, _, _ = split_voice_reply("Hai parcheggiato in via Roma.\n<tool_call>x", "it")
    assert speech == "Hai parcheggiato in via Roma."
