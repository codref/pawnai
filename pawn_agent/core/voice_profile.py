"""Voice-assistant profile for sallm agents (``/v1/pawn/voice``).

Owns: the spoken-reply system prompt, the per-access skill/tool surface, and
the ``to_speech_text`` post-processor.

``access="chat"`` keeps every skill *name* (so a skill stack persisted from an
unlocked turn still resolves) but strips their tools down to
:data:`CHAT_TOOLS` (library playback only), so nothing else is executable.
``access="full"`` is the stock pawn surface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Literal

from sallm import SkillRegistry

from pawn_agent.core.sallm_skills import build_pawn_skills
from pawn_agent.core.sallm_tools import build_pawn_clitools

Access = Literal["chat", "full"]

_LANG_NAMES = {"it": "Italian", "en": "English"}

# Spoken-answer budget (devices.voice_max_sentences / voice_max_chars). What does not
# fit is never dropped: split_voice_reply moves it to the screen.
DEFAULT_MAX_SENTENCES = 6
DEFAULT_MAX_CHARS = 800

#: Tools a locked (``chat``) voice conversation may still run: finding and
#: playing library audio. They touch no sessions, notes or calendars.
CHAT_TOOLS = ("library_search", "media_play", "media_find", "media_control", "media_now")


@dataclass(frozen=True)
class VoiceProfile:
    access: Access = "chat"
    lang: str = "it"
    # Spoken-answer budget (devices.voice_max_sentences); the rest goes to the screen.
    max_sentences: int = DEFAULT_MAX_SENTENCES

    def fingerprint(self) -> tuple:
        return ("voice", self.access, self.lang, self.max_sentences)

    def system_extra(self) -> str:
        lang = _LANG_NAMES.get(self.lang, self.lang)
        lines = [
            "VOICE MODE: your answer is spoken aloud by a home voice assistant. Voice comes first: "
            "the user is listening, maybe not looking at a screen.",
            f"- Reply in {lang} unless the user clearly speaks another language.",
            "- Talk the way a person would in a conversation: usually one to three sentences. When "
            "the user asks you to explain, tell, compare or go deeper, say as much as the answer "
            f"needs, up to about {self.max_sentences} sentences. Never use lists, tables, markdown, "
            "emoji, code, file paths or URLs in the spoken part.",
            "- If the user says \"tell me more\", \"go on\", \"dimmi di più\" or \"continua\", "
            "carry on from where you stopped without repeating yourself.",
            "- Tool results are for you to read, not to recite: interpret them and say what they "
            "mean. Never read out ids, slugs, segment counts, durations lists, timestamps or raw "
            "numbers; round and summarise (\"about an hour\", \"three sessions this week\").",
            "- After using tools you must always end with a spoken answer, never with tool output.",
            "- Say numbers, dates and times the way a person would say them aloud.",
            "- Ask at most one short question, only if you really need it.",
            "- If there are details worth seeing (names, a list, figures, steps, a longer analysis), "
            "add the complete version AFTER a line containing only [[SCREEN]], as markdown for the "
            "device's screen. The spoken part before it must still answer on its own; you may say "
            "the details are on the screen. Never put the answer only on the screen.",
        ]
        if self.access == "chat":
            lines.append(
                "- Tools are LOCKED in this conversation. Only the library skill's playback "
                "tools work (find and play articles and music on this assistant). Everything "
                "else needs full access: sessions, notes, calendars and other stored data, "
                "searching or reading the web, and saving or downloading a page, a podcast or "
                "a file. You can do all of that once the user unlocks, even if an earlier "
                "reply said you cannot. So when they ask for any of it, never say you are "
                "unable to: say briefly that full access is locked and that they can say "
                "\"sblocca le sessioni\" (English: \"unlock the sessions\") and ask again."
            )
        else:
            lines.append(
                "- Full access is unlocked: you may use tools. Summarise results in a few "
                "spoken sentences; never read out raw listings (they belong on the screen)."
            )
            lines.append(
                "- To use a tool, reply with only a ```run block, exactly as described above. "
                "The block is never spoken: the device runs it and gives you the result. The "
                "no-markdown, no-code rule is only for your final spoken answer. Never write a "
                "tool command as plain text: it would be read aloud and nothing would run."
            )
        lines.append(
            "- The conversation stays open by itself, so an ordinary reply carries no control tag: "
            "not after an answer, a confirmation, a noted fact or a thank-you. There are two "
            "exceptions, decided only by what the user's latest message asks for. If it says "
            "goodbye, or asks to stop talking, stop listening or end the conversation, say a short "
            "goodbye followed by [[END]]. If it asks to lock, revoke or close full access again, "
            "confirm it followed by [[LOCK]]. Never claim you cannot do these: the tag does it. "
            "Thanks alone, stopping the music or changing the subject does not end the "
            "conversation. If you offer more help or ask something, there is no [[END]]. A tag in "
            "one of your earlier replies was for that moment: do not repeat it."
        )
        return "\n".join(lines)

    def skills(self) -> SkillRegistry:
        registry = build_pawn_skills(voice=True)
        if self.access == "full":
            return registry
        locked = SkillRegistry(
            [
                replace(
                    registry.get(name),
                    tools=tuple(t for t in (registry.get(name).tools or ()) if t in CHAT_TOOLS),
                )
                for name in registry.names()
            ]
        )
        return locked

    def tools(self) -> list:
        if self.access == "full":
            return build_pawn_clitools()
        tools = build_pawn_clitools()
        return [tools[name] for name in CHAT_TOOLS if name in tools]


def parse_access(raw: str | None) -> Access:
    return "full" if (raw or "").strip().lower() == "full" else "chat"


CONTROLS = ("end", "lock")
_SCREEN_RE = re.compile(r"\[\[\s*SCREEN\s*\]\]", re.I)
# Screen-only blocks (a map from phone_places, a table…): never spoken, always shown.
_BLOCK_FENCE_RE = re.compile(r"```pawn-block[ \t]*\n.*?\n```", re.S)

# Asked once when a voice turn ended on tool results with no answer to speak.
VOICE_NUDGE = {
    "it": "(Promemoria del dispositivo vocale) Rispondi ora alla mia ultima richiesta in una o due "
    "frasi da dire a voce, interpretando i risultati degli strumenti che hai già ottenuto. Metti "
    "eventuali dettagli dopo [[SCREEN]].",
    "en": "(Voice device reminder) Answer my last request now in one or two sentences to be spoken "
    "aloud, interpreting the tool results you already have. Put any details after [[SCREEN]].",
}
# Asked once when the answer is a tool command written as prose (nothing ran).
VOICE_TOOL_NUDGE = {
    "it": "(Promemoria del dispositivo vocale) Hai scritto un comando come testo normale, quindi "
    "non è stato eseguito. Per usare lo strumento rispondi solo con un blocco ```run, poi "
    "rispondi a voce con il risultato.",
    "en": "(Voice device reminder) You wrote a tool command as plain text, so nothing ran. To use "
    "the tool, reply with only a ```run block, then answer aloud with the result.",
}
# sallm's answer when a reply was still only tool markup after its nudge (English).
_TOOL_FAILED = {
    "it": "Non sono riuscito a usare lo strumento che serviva. Prova a chiedermelo di nuovo.",
    "en": "I couldn't use the tool I needed. Please ask me again.",
}
_ON_SCREEN = {"it": "Ti ho messo i dettagli sullo schermo.", "en": "I've put the details on the screen."}
_REST_ON_SCREEN = {"it": "Il resto è sullo schermo.", "en": "The rest is on the screen."}


def voice_answer_body(response: str) -> str:
    """The agent's answer without the ``[tool] …`` trail; empty when there is only the trail.

    Unlike ``strip_tool_trail`` this never falls back to the trail: tool output must not be spoken.
    """
    text = (response or "").strip()
    if not text.startswith("[tool]"):
        return text
    parts = text.split("\n\n", 1)
    if len(parts) == 2:
        return parts[1].strip()
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith("[tool]")).strip()


def split_voice_reply(
    body: str,
    lang: str = "it",
    *,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> tuple[str, str, list[str]]:
    """Split an answer into (speech, screen markdown, controls).

    The speech is flattened by :func:`fit_speech`; the screen part is what came after
    ``[[SCREEN]]``. Nothing is thrown away: when the spoken part is over budget, the
    speech stops at a sentence boundary and says the rest is on the screen, and the
    complete spoken text is put on the screen ahead of any ``[[SCREEN]]`` part.
    Control tags are honoured wherever they appear.
    """
    body = clean_tool_markup(body, lang)
    m = _SCREEN_RE.search(body or "")
    spoken, screen = (body[: m.start()], body[m.end():]) if m else (body or "", "")
    # A pawn-block written in the spoken part would be dropped by fit_speech: move it.
    blocks = _BLOCK_FENCE_RE.findall(spoken)
    if blocks:
        spoken = _BLOCK_FENCE_RE.sub("", spoken)
        screen = "\n\n".join([screen.strip(), *blocks]).strip()
    spoken, c1 = extract_controls(spoken)
    screen, c2 = extract_controls(screen)
    controls = list(dict.fromkeys(c1 + c2))
    speech, cut = fit_speech(spoken, max_sentences=max_sentences, max_chars=max_chars)
    screen = screen.strip()
    if cut:
        screen = spoken.strip() + (f"\n\n{screen}" if screen else "")
        speech = f"{speech} {_REST_ON_SCREEN.get(lang, _REST_ON_SCREEN['en'])}".strip()
    if not speech and screen:
        speech = _ON_SCREEN.get(lang, _ON_SCREEN["en"])
    return speech, screen, controls
def clean_tool_markup(body: str, lang: str = "it") -> str:
    """Drop native ``<tool_call>`` markup a model left in its answer (it must never be spoken)
    and say sallm's malformed-call fallback in the conversation's language."""
    from sallm.prompt import MALFORMED_TOOL_ANSWER  # noqa: PLC0415
    from sallm.tools.runner import strip_tool_call_markup  # noqa: PLC0415

    text = (body or "").strip()
    lowered = text.lower()
    if "<tool_call>" in lowered or "<function=" in lowered:
        text = strip_tool_call_markup(text)
        if not text:
            return _TOOL_FAILED.get(lang, _TOOL_FAILED["en"])
    if text == MALFORMED_TOOL_ANSWER:
        return _TOOL_FAILED.get(lang, _TOOL_FAILED["en"])
    return text


_CONTROL_RE = re.compile(r"\[\[\s*(END|LOCK)\s*\]\]", re.I)


def extract_controls(text: str) -> tuple[str, list[str]]:
    """Strip ``[[END]]`` / ``[[LOCK]]`` tags; return (clean text, controls in order)."""
    found: list[str] = []
    for m in _CONTROL_RE.finditer(text or ""):
        name = m.group(1).lower()
        if name not in found:
            found.append(name)
    return _CONTROL_RE.sub("", text or "").strip(), found


_FENCE_RE = re.compile(r"```.*?```", re.S)
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]")
_URL_RE = re.compile(r"https?://\S+")
_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.M)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s*", re.M)
_EMPH_RE = re.compile(r"(\*\*|__|\*|_|~~)(?=\S)(.+?)(?<=\S)\1")
_SENT_RE = re.compile(r"(?<=[.!?…])\s+")


def to_speech_text(
    text: str, *, max_sentences: int = DEFAULT_MAX_SENTENCES, max_chars: int = DEFAULT_MAX_CHARS
) -> str:
    """Flatten markdown-ish agent output into a short speakable string."""
    return fit_speech(text, max_sentences=max_sentences, max_chars=max_chars)[0]


def fit_speech(
    text: str, *, max_sentences: int = DEFAULT_MAX_SENTENCES, max_chars: int = DEFAULT_MAX_CHARS
) -> tuple[str, bool]:
    """Flatten ``text`` for speech and fit it to the budget; True when something was left out.

    Cuts at sentence boundaries; only a single over-long first sentence is cut mid-way.
    """
    sentences = _speech_sentences(text)
    out: list[str] = []
    for sentence in sentences[: max(1, max_sentences)]:
        if out and len(" ".join([*out, sentence])) > max_chars:
            break
        out.append(sentence)
    spoken = " ".join(out)
    cut = len(out) < len(sentences)
    if len(spoken) > max_chars:
        spoken = spoken[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "…"
        cut = True
    return spoken, cut


def _speech_sentences(text: str) -> list[str]:
    s = text or ""
    s = _FENCE_RE.sub(" ", s)
    s = _WIKI_LINK_RE.sub(r"\1", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _URL_RE.sub("", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    s = _HEADING_RE.sub("", s)
    s = _BULLET_RE.sub("", s)
    s = _EMPH_RE.sub(r"\2", s)
    s = s.replace("|", " ")
    # Lines without terminal punctuation (ex-list items) become sentences.
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    lines = [ln if ln[-1] in ".!?…:;," else ln + "." for ln in lines]
    s = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return [p for p in _SENT_RE.split(s) if p]


def bare_tool_call(body: str, tool_names) -> bool:
    """True when the answer is a tool command written as prose instead of a ```run block.

    E.g. ``session_analyze --session-id amb-1`` or ``\`sessions_list\```: the agent meant to
    call the tool but nothing ran, and the command must not be spoken.
    """
    names = {n for n in tool_names if n}
    if not names:
        return False
    for line in _FENCE_RE.sub("", body or "").strip().splitlines():
        line = line.strip().strip("`").strip()
        if not line or line.startswith("```"):
            continue
        head, _, rest = line.partition(" ")
        if head.rstrip(":") in names and (not rest or rest.lstrip().startswith("-") or len(rest.split()) == 1):
            return True
    return False
