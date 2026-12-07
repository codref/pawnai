"""Shifts: Pawn works a board (docs/plans/BOARDS_V2.md, phase 3).

A shift is one bounded working session on one board. It always runs the same
protocol, so a board gets tidier and closer to an answer instead of bigger:

1. **Investigate** (not after a drop): recent observations near the question
   and the last shift's gaps, saved Library articles tied to them, and (phase
   4) pages from a web research turn on the top gap go into the tray, marked
   as found by the shift. Candidates the board ranker (phase 5,
   :mod:`board_learn`) expects the user to reject are left out.
2. **Sort the tray**: each card is placed on the wall, merged into a card that
   makes the same point, or discarded with a reason (one model call per batch).
3. **Score**: every card on the wall is rated against every claim (for /
   against / settles / neutral) where it has no rating or string yet.
4. **Verdict**: the leading claim, a confidence, what changed and the 1-3 gaps
   that would move it most; claims that lost their footing are retired and new
   ones proposed (up to ``boards.max_open_claims``).
5. **Convergence**: high confidence and ``settle_shifts`` shifts with nothing
   that tells the claims apart concludes the board (the verdict goes into the
   question's note). After ``stall_shifts`` shifts with no change Pawn first
   narrows the question or splits it into new boards (logged, undoable); if
   that does not help either, the board stalls and Pawn asks the user one
   question.
6. **Report**: one message in the board chat, kept on the shift row.

A **draft** (no question) is sorted the same way, then grouped into themes;
when one candidate question covers ``draft.promote_coverage`` of the board,
Pawn sets it and the board becomes an open question board.

Autonomy (``portal_boards.autonomy`` or ``boards.autonomy``): ``full`` acts,
``propose`` leaves placements as pin proposals and new claims as hunches, and
``off`` runs no shift. Every change is a ``portal_board_log`` row with the
shift id, so one action or the whole shift (:func:`undo_shift`) can be undone.

Shifts start after a drop (debounced, :func:`on_drop`), from **Work this
board** (:func:`start`), and at night (:func:`night`). In the server they run
as ``board_shift`` jobs, so they show in the job list and can be cancelled
(:func:`stop`).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import select

from pawn_agent.core.emergence import labels
from pawn_agent.core.emergence import subjects as subj
from pawn_agent.core.emergence.llm import Budget, BudgetExhausted, ask_json
from pawn_server.core import board_ledger as ledger
from pawn_server.core import boards
from pawn_server.core.brainmap import BrainmapError

logger = logging.getLogger(__name__)

TRIGGERS = ("drop", "manual", "night")
ACTIVE = ("queued", "running")
EVIDENCE_KINDS = ("item", "scrap", "wire", "note", "web", "article")
TRIGGER_LABEL = {"drop": "after a drop", "manual": "you asked", "night": "night shift"}
CONFIDENCE = ("low", "medium", "high")


# ── config ───────────────────────────────────────────────────────────────────


def _bc(cfg: Any) -> Any:
    from pawn_agent.utils.config import BoardsConfig  # noqa: PLC0415

    return getattr(cfg, "boards", None) or BoardsConfig()


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


LIMIT_KEYS = ("max_llm_calls", "max_minutes", "max_pages", "max_steps")


def limits(cfg: Any, board: dict[str, Any]) -> dict[str, float]:
    """The shift limits for *board*: the global ones, then the board's own."""
    shift = _bc(cfg).shift
    out = {k: float(getattr(shift, k)) for k in LIMIT_KEYS}
    for k, v in (board.get("budget") or {}).items():
        if k in out and isinstance(v, (int, float)) and v >= 0:
            out[k] = float(v)
    return out


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


class _Budgets:
    """The shift's own budget and, at night, the shared one: both must allow a call."""

    def __init__(self, own: Budget, outer: Optional[Budget] = None) -> None:
        self.own = own
        self.outer = outer

    @property
    def exhausted(self) -> bool:
        return self.own.exhausted or bool(self.outer and self.outer.exhausted)

    def spend(self) -> None:
        if self.outer is not None:
            self.outer.spend()
        self.own.spend()

    @property
    def calls(self) -> int:
        return self.own.calls


# ── shift rows ───────────────────────────────────────────────────────────────


def _models() -> Any:
    from pawn_server.core import portal_models  # noqa: PLC0415

    return portal_models


def shift_out(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "board": row.board,
        "trigger": row.trigger,
        "status": row.status,
        "progress": row.progress,
        "job_id": row.job_id,
        "started_at": _iso(row.started_at),
        "ended_at": _iso(row.ended_at),
        "budget_used": row.budget_used or {},
        "stats": row.stats or {},
        "report_md": row.report_md,
        "verdict_before": row.verdict_before,
        "verdict_after": row.verdict_after,
        "state_before": row.state_before,
        "state_after": row.state_after,
        "error": row.error,
    }


def create_shift(dsn: str, board: str, trigger: str, *, job_id: Optional[str] = None) -> str:
    if trigger not in TRIGGERS:
        raise BrainmapError(f"trigger must be one of {', '.join(TRIGGERS)}")
    m = _models()
    sid = uuid.uuid4().hex[:12]
    with ledger._session(dsn) as db:
        db.add(
            m.PortalBoardShift(
                id=sid,
                board=board,
                trigger=trigger,
                status="queued",
                job_id=job_id,
                started_at=_now(),
            )
        )
    return sid


def _update(dsn: str, sid: str, **fields: Any) -> None:
    m = _models()
    with ledger._session(dsn) as db:
        row = db.get(m.PortalBoardShift, sid)
        if row is not None:
            for k, v in fields.items():
                setattr(row, k, v)


def get_shift(dsn: str, board: str, sid: str) -> dict[str, Any]:
    m = _models()
    with ledger._session(dsn) as db:
        row = db.get(m.PortalBoardShift, sid)
        if row is None or row.board != board:
            raise BrainmapError("No such shift on this board.", 404)
        return shift_out(row)


def list_shifts(dsn: str, board: str, *, limit: int = 20) -> list[dict[str, Any]]:
    m = _models()
    S = m.PortalBoardShift
    with ledger._session(dsn) as db:
        rows = db.scalars(
            select(S).where(S.board == board).order_by(S.started_at.desc()).limit(limit)
        ).all()
        return [shift_out(r) for r in rows]


def active_shift(dsn: str, board: str, *, stale_after: timedelta) -> Optional[dict[str, Any]]:
    """The board's queued or running shift; older ones (a restart) are marked failed."""
    m = _models()
    S = m.PortalBoardShift
    now = _now()
    with ledger._session(dsn) as db:
        rows = db.scalars(select(S).where(S.board == board, S.status.in_(ACTIVE))).all()
        live = None
        for r in rows:
            if r.started_at and now - r.started_at > stale_after:
                r.status, r.error, r.ended_at = "failed", "abandoned (server restart?)", now
            else:
                live = shift_out(r)
        return live


# ── prompts ──────────────────────────────────────────────────────────────────

_SORT_PROMPT = """\
You keep a manager's investigation board.
{question}
{claims}
Facts already on the wall:
{facts}

Cards waiting in the tray:
{cards}

For each tray card decide:
- "place": it is new and bears on the board;
- "merge": it makes the same point as a fact on the wall (give "into": "F3");
- "discard": off topic, noise, or too vague to use (give the reason).
{corrections}Return JSON:
{{"cards": [{{"n": 1, "action": "place", "into": null, "why": "one line"}}]}}
"""

_SCORE_PROMPT = """\
An investigation board asks: {question}

Claims (candidate answers):
{claims}

Evidence:
{facts}

For each piece of evidence, say how it bears on each claim: "for" (fits it),
"against" (does not fit it), "resolves" (settles it), or "neutral".
Evidence that fits every claim equally is neutral on all of them.
Return JSON: {{"ratings": [{{"f": 1, "claim": "C1", "rating": "for", "why": "one line"}}]}}
List every evidence × claim pair you were given.
"""

_VERDICT_PROMPT = """\
You keep a manager's investigation board and reason like an analyst: a claim
is weakened by evidence against it, not saved by evidence for it.

Question: {question}

Claims and their evidence:
{claims}

Last verdict: {last}

Give the current verdict. Name the 1-3 checks that would best tell the
leading claims apart (gaps). Retire claims the evidence rules out. Propose a
new claim only if the evidence points somewhere no claim covers (at most
{room} new; none if {room} is 0). With no claims at all, propose 2-3.
Return JSON:
{{"leading": "C1" or null, "confidence": "low|medium|high",
  "summary": "2-3 sentences", "changed": "one line: what moved since the last verdict",
  "gaps": ["..."], "retire": [{{"claim": "C2", "why": "..."}}],
  "new_claims": [{{"text": "...", "why": "..."}}]}}
"""

_RESHAPE_PROMPT = """\
An investigation board has not moved for {stale} shifts.
Question: {question}

Claims and their evidence:
{claims}

Open gaps: {gaps}

Cards on the board:
{cards}

The question may be too broad to answer, or mix two questions. Choose one:
- "narrow": a narrower question the evidence on the board can answer;
- "split": 2-3 smaller questions, each with the cards it would use (they become
  boards of their own; this board keeps its question);
- "none": the question is fine, it just needs new evidence.
Return JSON: {{"action": "narrow|split|none", "question": "...",
  "parts": [{{"question": "...", "cards": [1, 2]}}], "why": "one line"}}
"""

_DRAFT_PROMPT = """\
A manager collected these cards on a board that has no question yet:
{cards}

Group them into 2-5 themes, then propose 1-3 questions the board could be
trying to answer, each with the cards it would use. A good question is
specific and answerable ("Will the vendor renewal slip past March?").
Return JSON:
{{"themes": [{{"name": "...", "cards": [1, 2]}}],
  "questions": [{{"question": "...", "cards": [1, 3]}}]}}
"""


def _card_text(n: dict[str, Any], limit: int = 260) -> str:
    meta = n.get("meta") or {}
    bits = [str(n.get("title") or "")[:limit]]
    quote = n.get("quote")
    if quote and quote not in bits[0]:
        bits.append(f"“{str(quote)[:160]}”")
    who = meta.get("speaker") or meta.get("owner") or meta.get("host")
    when = str(meta.get("at") or "")[:10]
    tail = ", ".join(x for x in (n.get("kind"), who, when) if x)
    return f"{' '.join(bits)} ({tail})"


def _chunks(items: list[Any], size: int) -> list[list[Any]]:
    size = max(1, size)
    return [items[i : i + size] for i in range(0, len(items), size)]


# ── the shift ────────────────────────────────────────────────────────────────


class Shift:
    """One run of the protocol on one board."""

    def __init__(
        self,
        cfg: Any,
        name: str,
        sid: str,
        *,
        trigger: str,
        autonomy: str,
        budget: _Budgets,
        store: Any = None,
    ) -> None:
        self.cfg = cfg
        self.dsn = cfg.db_dsn
        self.name = name
        self.sid = sid
        self.trigger = trigger
        self.autonomy = autonomy
        self.budget = budget
        self.store = store
        self.bc = _bc(cfg)
        self.stats: dict[str, Any] = {
            "placed": 0,
            "merged": 0,
            "discarded": 0,
            "proposed": 0,
            "found": 0,
            "rated": 0,
            "diagnostic": 0,
            "claims_added": [],
            "claims_retired": [],
            "pages": 0,
            "web_found": 0,
            "library_found": 0,
            "refused": 0,
            "learned_skips": 0,
            "dreamed": 0,
        }
        self.notes: list[str] = []
        self.limits: dict[str, float] = {}
        self.new_refs: set[str] = set()
        self.verdict: dict[str, Any] = {}

    # ── helpers ──
    @property
    def full(self) -> bool:
        return self.autonomy == "full"

    def progress(self, text: str) -> None:
        _update(self.dsn, self.sid, progress=text[:200])

    def board(self) -> dict[str, Any]:
        return boards.get_board(self.dsn, self.name)

    def graph(self) -> dict[str, Any]:
        return boards.build(self.cfg, self.name)

    async def ask(self, prompt: str) -> Any:
        return await ask_json(self.cfg, prompt, budget=self.budget)

    @staticmethod
    def claims_of(graph: dict[str, Any]) -> list[dict[str, Any]]:
        return boards.case_claims(graph)

    @staticmethod
    def facts_of(graph: dict[str, Any]) -> list[dict[str, Any]]:
        return [n for n in graph["nodes"] if n["kind"] in EVIDENCE_KINDS and not n.get("proposed")]

    @staticmethod
    def question_of(graph: dict[str, Any]) -> Optional[dict[str, Any]]:
        sid = (graph.get("meta") or {}).get("subject_id")
        if not sid:
            return None
        return next((n for n in graph["nodes"] if n["id"] == f"subject:{sid}"), None)

    # ── the protocol ──
    async def run(self) -> None:
        board = self.board()
        self.limits = self.limits or limits(self.cfg, board)
        self.verdict = dict(board.get("verdict") or {})
        if board["subject_id"] and self.trigger != "drop":
            self.progress("looking for evidence")
            await self.investigate(board)
        elif not board["subject_id"] and self.trigger != "drop":
            # A draft investigates lightly, on its best candidate question.
            best = (self.verdict.get("candidates") or [None])[0]
            if best:
                await self.read_web(
                    board,
                    question=best["question"],
                    claims=[],
                    gaps=[],
                    max_pages=min(
                        int(self.bc.draft.max_pages), int(self.limits.get("max_pages", 0))
                    ),
                )
        await self.sort_tray()
        board = self.board()
        if board["subject_id"]:
            await self.score()
            await self.judge()
            await self.converge()
        else:
            await self.draft()

    async def investigate(self, board: dict[str, Any]) -> None:
        """Recent observations near the question and the open gaps go to the tray."""
        s = subj.get_subject(self.dsn, board["subject_id"])
        if s is None:
            return
        em = getattr(self.cfg, "emergence", None)
        days = int(getattr(em, "board_backfill_days", 30) or 30)
        max_d = float(getattr(em, "route_ambiguous_distance", 0.45) or 0.45)
        cap = int(self.bc.shift.investigate_candidates)
        if self.trigger == "drop":
            cap //= 4
        graph = self.graph()
        known: set[str] = set()
        for n in graph["nodes"]:
            meta = n.get("meta") or {}
            if meta.get("observation_id"):
                known.add(str(meta["observation_id"]))
            for st in meta.get("stack") or []:
                known.add(str(st.get("id") or "").removeprefix("obs:"))
        for e in ledger.entries(self.dsn, self.name):
            if e["ref"].startswith("obs:"):
                known.add(e["ref"][4:])
        pool = [
            o
            for o in subj.recent_observations(self.dsn, days=days, limit=3000)
            if o["id"] not in known and o.get("embedding") is not None
        ]
        if not pool:
            return
        rejected = labels.rejected_link_keys(self.dsn)
        targets: list[tuple[str, Any]] = []
        if s.get("centroid") is not None:
            targets.append((s["title"], s["centroid"]))
        gaps = [g for g in self.verdict.get("gaps") or [] if g][:3]
        if gaps:
            vectors = labels.embed_many(self.cfg, gaps) or []
            targets += [(g, v) for g, v in zip(gaps, vectors) if v is not None]
        found: dict[str, str] = {}
        model = self.ranker()
        for label, vector in targets:
            for d, o in subj.nearest(vector, pool, key="embedding"):
                if len(found) >= cap or d > max_d:
                    break
                if o["id"] in found or labels.link_rejected(rejected, s["id"], o["text"]):
                    continue
                if self.learned_no(model, o.get("embedding"), "find"):
                    continue
                found[o["id"]] = label
        for oid, label in found.items():
            rows = ledger.set_state(
                self.dsn,
                self.name,
                [f"obs:{oid}"],
                "tray",
                actor="pawn",
                added_by="shift",
                why=f"found looking into: {label[:160]}",
                shift_id=self.sid,
                keep_placed=True,
                keep_discarded=True,
            )
            self.stats["found"] += len(rows)
        claims = self.claims_of(graph)
        self.find_library(
            [s["id"], *[c["id"].removeprefix("subject:") for c in claims]],
            [s["title"], *gaps],
        )
        if self.trigger != "drop":
            await self.read_web(
                board,
                question=s["title"],
                claims=[c["title"] for c in claims],
                gaps=gaps,
                max_pages=int(self.limits.get("max_pages", 0)),
            )

    # ── phase 5: what the user taught ──
    def ranker(self) -> Optional[dict[str, Any]]:
        if not getattr(self.bc, "learn", True):
            return None
        from pawn_server.core import board_learn  # noqa: PLC0415

        model = board_learn.load(self.cfg)
        return model if model and model.get("status") == "trained" else None

    def learned_no(self, model: Optional[dict[str, Any]], embedding: Any, kind: str) -> bool:
        """The ranker expects the user to undo this: leave it out (and count it)."""
        if model is None:
            return False
        from pawn_server.core import board_learn  # noqa: PLC0415

        p = board_learn.score(model, embedding, kind)
        if p is not None and p < float(self.bc.learn_floor):
            self.stats["learned_skips"] += 1
            return True
        return False

    # ── phase 4: the Library and the web ──
    def find_library(self, subject_ids: list[str], texts: list[str]) -> None:
        from pawn_server.core import board_web  # noqa: PLC0415

        known = {
            e["ref"][4:] for e in ledger.entries(self.dsn, self.name) if e["ref"].startswith("lib:")
        }
        cap = int(getattr(self.bc.shift, "library_candidates", 6))
        if self.trigger == "drop":
            cap //= 3
        try:
            picks = board_web.library_candidates(
                self.cfg, subject_ids=subject_ids, texts=texts, known=known, cap=cap
            )
        except Exception as exc:  # the Library is optional
            logger.info("no library candidates for %s: %s", self.name, exc)
            return
        for lid, why in picks:
            rows = ledger.set_state(
                self.dsn,
                self.name,
                [f"lib:{lid}"],
                "tray",
                actor="pawn",
                added_by="shift",
                why=why,
                shift_id=self.sid,
                keep_placed=True,
                keep_discarded=True,
            )
            self.stats["library_found"] += len(rows)

    async def read_web(
        self,
        board: dict[str, Any],
        *,
        question: str,
        claims: list[str],
        gaps: list[str],
        max_pages: int,
    ) -> None:
        """One research turn on the top gap; cited pages go into the tray."""
        if not getattr(self.bc.shift, "web", True) or max_pages <= 0 or self.budget.exhausted:
            return
        browse = getattr(self.cfg, "browse", None)
        if browse is None or not getattr(getattr(browse, "server", None), "enabled", True):
            return
        from pawn_server.core import board_web  # noqa: PLC0415

        self.progress(f"reading the web: {(gaps or [question])[0][:120]}")
        self.budget.spend()  # the research turn counts as one call
        try:
            out = await board_web.investigate_web(
                self.cfg,
                board,
                question=question,
                claims=claims,
                gaps=gaps,
                max_pages=max_pages,
                shift_id=self.sid,
                store=self.store,
            )
        except (BudgetExhausted, asyncio.CancelledError):
            raise
        except Exception as exc:  # the web is a bonus: the shift goes on without it
            logger.warning("web reading failed on %s: %s", self.name, exc)
            self.notes.append(f"Reading the web failed: {str(exc)[:160]}")
            return
        self.stats["pages"] += len(out["pages"])
        self.stats["refused"] += len(out["refused"])
        if out.get("note_key"):
            self.stats["brief"] = out["note_key"]
        for ref, why, _claim, _side in out["cards"]:
            rows = ledger.set_state(
                self.dsn,
                self.name,
                [ref],
                "tray",
                actor="pawn",
                added_by="shift",
                why=why,
                shift_id=self.sid,
            )
            self.stats["web_found"] += len(rows)

    async def sort_tray(self) -> None:
        tray = boards.tray_cards(self.cfg, self.name)
        if not tray:
            return
        gone = [t["ref"] for t in tray if t["node"] is None]
        if gone and self.full:
            rows = ledger.set_state(
                self.dsn,
                self.name,
                gone,
                "discarded",
                actor="pawn",
                why="its source is gone",
                shift_id=self.sid,
            )
            self.stats["discarded"] += len(rows)
        cards = [t for t in tray if t["node"] is not None]
        graph = self.graph()
        q = self.question_of(graph)
        claims = self.claims_of(graph)
        facts = self.facts_of(graph)[:40]
        fnum = {f"F{i}": f["id"] for i, f in enumerate(facts, 1)}
        corrections = ""
        if getattr(self.bc, "learn", True):
            try:
                from pawn_server.core import board_learn  # noqa: PLC0415

                past = board_learn.corrections(self.dsn, board=self.name, limit=6)
            except Exception:  # noqa: BLE001 — the label table may be missing
                past = []
            if past:
                verb = {
                    "find": "brought in",
                    "place": "placed",
                    "merge": "merged",
                    "discard": "discarded",
                }
                corrections = (
                    "The user undid these calls before; do not repeat them:\n"
                    + "\n".join(
                        f"- Pawn {verb.get(c['action'], c['action'])} “{c['text'][:140]}”"
                        + (f" ({c['why'][:80]})" if c["why"] else "")
                        for c in past
                    )
                    + "\n\n"
                )
        for batch in _chunks(cards, int(self.bc.shift.sort_batch)):
            self.progress(f"sorting {len(batch)} card(s) from the tray")
            data = await self.ask(
                _SORT_PROMPT.format(
                    question=(
                        f"The board asks: {q['title']}"
                        if q
                        else "The board has no question yet (a draft)."
                    ),
                    claims=(
                        "Claims (candidate answers):\n"
                        + "\n".join(f"- {c['title'][:200]}" for c in claims)
                        if claims
                        else ""
                    ),
                    facts="\n".join(f"F{i}. {_card_text(f, 200)}" for i, f in enumerate(facts, 1))
                    or "(none yet)",
                    cards="\n".join(
                        f"{i}. {_card_text(t['node'])}"
                        + (f" [why here: {t['why'][:120]}]" if t.get("why") else "")
                        for i, t in enumerate(batch, 1)
                    ),
                    corrections=corrections,
                )
            )
            for d in (data or {}).get("cards", []) if isinstance(data, dict) else []:
                try:
                    t = batch[int(d.get("n")) - 1]
                except (TypeError, ValueError, IndexError):
                    continue
                self.apply_sort(t, d, fnum)

    def apply_sort(self, t: dict[str, Any], d: dict[str, Any], fnum: dict[str, str]) -> None:
        ref = t["ref"]
        action = str(d.get("action") or "").lower()
        why = str(d.get("why") or "").strip()[:300] or None
        into = fnum.get(str(d.get("into") or "").strip().upper())
        if action == "merge" and not into:
            action = "place"
        if not self.full:
            if action == "place":
                boards.propose(
                    self.dsn,
                    self.name,
                    "pin",
                    {"node": ref, "reason": why or "sorted by the shift"},
                    origin="shift",
                )
                self.stats["proposed"] += 1
            return
        if action == "place":
            n = ledger.set_state(
                self.dsn, self.name, [ref], "placed", actor="pawn", why=why, shift_id=self.sid
            )
            self.stats["placed"] += len(n)
            self.new_refs.add(ref)
        elif action == "merge":
            n = ledger.set_state(
                self.dsn,
                self.name,
                [ref],
                "merged",
                actor="pawn",
                why=why,
                fact_ref=into,
                shift_id=self.sid,
            )
            self.stats["merged"] += len(n)
        elif action == "discard":
            n = ledger.set_state(
                self.dsn,
                self.name,
                [ref],
                "discarded",
                actor="pawn",
                why=why or "not useful here",
                shift_id=self.sid,
            )
            self.stats["discarded"] += len(n)

    async def score(self) -> None:
        """Rate the cells of the evidence × claims matrix that nobody has judged."""
        if not self.full:
            return
        graph = self.graph()
        q = self.question_of(graph)
        claims = [c for c in self.claims_of(graph) if not c["proposed"]] or self.claims_of(graph)
        if not q or not claims:
            return
        tied = {(e["from"], e["to"]) for e in graph["edges"]} | {
            (e["to"], e["from"]) for e in graph["edges"]
        }
        judged = {(r["ref"], r["claim_ref"]) for r in ledger.ratings(self.dsn, self.name)}
        todo = [
            f
            for f in self.facts_of(graph)
            if any(
                (f["id"], c["id"]) not in tied and (f["id"], c["id"]) not in judged for c in claims
            )
        ]
        # The cards this shift placed first, then the rest of the wall.
        todo.sort(key=lambda f: f["id"] not in self.new_refs)
        cnum = {f"C{i}": c["id"] for i, c in enumerate(claims, 1)}
        batches = _chunks(todo, int(self.bc.shift.sort_batch))[: 2 if self.trigger != "drop" else 1]
        for batch in batches:
            self.progress(f"rating {len(batch)} card(s) against {len(claims)} claim(s)")
            data = await self.ask(
                _SCORE_PROMPT.format(
                    question=q["title"],
                    claims="\n".join(f"C{i}. {c['title'][:200]}" for i, c in enumerate(claims, 1)),
                    facts="\n".join(f"{i}. {_card_text(f)}" for i, f in enumerate(batch, 1)),
                )
            )
            seen: dict[str, set[str]] = {}
            for r in (data or {}).get("ratings", []) if isinstance(data, dict) else []:
                try:
                    f = batch[int(r.get("f")) - 1]
                except (TypeError, ValueError, IndexError):
                    continue
                claim = cnum.get(str(r.get("claim") or "").strip().upper())
                rating = str(r.get("rating") or "").lower()
                if not claim or rating not in ledger.RATINGS:
                    continue
                if (f["id"], claim) in tied or (f["id"], claim) in judged:
                    continue
                row = ledger.rate(
                    self.dsn,
                    self.name,
                    f["id"],
                    claim,
                    rating,
                    actor="pawn",
                    why=str(r.get("why") or "").strip()[:300] or None,
                    shift_id=self.sid,
                )
                if row is not None:
                    self.stats["rated"] += 1
                    seen.setdefault(f["id"], set()).add(rating)
            # A card that fits one claim and not another tells them apart.
            self.stats["diagnostic"] += sum(
                1 for r in seen.values() if {"for", "resolves"} & r and "against" in r
            )

    def evidence_lines(self, graph: dict[str, Any], claims: list[dict[str, Any]]) -> str:
        nodes = {n["id"]: n for n in graph["nodes"]}
        out = []
        for i, c in enumerate(claims, 1):
            fr, ag = [], []
            for e in graph["edges"]:
                other = (
                    e["from"] if e["to"] == c["id"] else e["to"] if e["from"] == c["id"] else None
                )
                n = nodes.get(other or "")
                if n is None or n["kind"] not in EVIDENCE_KINDS:
                    continue
                side = boards.EVIDENCE_SIDE.get(e["role"])
                line = f"    - {_card_text(n, 160)}" + (
                    f" [{e['why'][:100]}]" if e.get("why") else ""
                )
                if side in ("for", "resolves"):
                    fr.append(line)
                elif side == "against":
                    ag.append(line)
            out.append(
                f"C{i}. {c['title'][:200]}"
                + (" (a hunch)" if c["proposed"] else "")
                + f"\n  for ({len(fr)}):\n"
                + ("\n".join(fr[:6]) or "    (none)")
                + f"\n  against ({len(ag)}):\n"
                + ("\n".join(ag[:6]) or "    (none)")
            )
        return "\n".join(out) or "(no claims yet)"

    async def judge(self) -> None:
        """Step 4: the verdict, the gaps, retired and new claims."""
        graph = self.graph()
        q = self.question_of(graph)
        if q is None:
            return
        claims = self.claims_of(graph)
        if len(claims) < 2 and self.trigger != "drop" and await self.dream(q):
            graph = self.graph()
            claims = self.claims_of(graph)
        cnum = {f"C{i}": c for i, c in enumerate(claims, 1)}
        open_claims = len([c for c in claims if not c["proposed"]])
        room = max(0, int(self.bc.max_open_claims) - len(claims))
        before = dict(self.verdict)
        last = (
            f"{before.get('summary') or ''} (leaning: {before.get('leading_title') or 'none'}, "
            f"confidence {before.get('confidence') or 'none'})"
            if before.get("summary")
            else "none yet"
        )
        self.progress("weighing the claims")
        data = await self.ask(
            _VERDICT_PROMPT.format(
                question=q["title"],
                claims=self.evidence_lines(graph, claims),
                last=last,
                room=room,
            )
        )
        data = data if isinstance(data, dict) else {}
        lead = cnum.get(str(data.get("leading") or "").strip().upper())
        confidence = str(data.get("confidence") or "low").lower()
        if confidence not in CONFIDENCE:
            confidence = "low"
        # Retire what the evidence rules out (only with full autonomy).
        idle = dict(before.get("idle") or {})
        for c in claims:
            evidence = c["for"] + c["against"]
            idle[c["id"]] = 0 if evidence else int(idle.get(c["id"], 0)) + 1
        retire: dict[str, str] = {}
        for r in data.get("retire") or []:
            c = cnum.get(str((r or {}).get("claim") or "").strip().upper())
            if c and c is not lead:
                retire[c["id"]] = str(r.get("why") or "the evidence rules it out")[:300]
        for c in claims:
            if idle.get(c["id"], 0) >= int(self.bc.retire_after_shifts) and c is not lead:
                retire.setdefault(c["id"], f"no evidence after {idle[c['id']]} shifts")
        if self.full and len(claims) - len(retire) >= 1:
            for cid, why in retire.items():
                self.retire_claim(cid, why)
        # New claims, up to the cap.
        added = 0
        for nc in data.get("new_claims") or []:
            text = str((nc or {}).get("text") or "").strip()
            if not text or added >= room:
                continue
            out = boards.add_claim(
                self.cfg,
                self.name,
                text,
                actor="pawn",
                status="active" if self.full and open_claims < 2 else "proposed",
                why=str(nc.get("why") or "")[:300] or None,
                shift_id=self.sid,
            )
            self.stats["claims_added"].append(out["claim"]["title"])
            added += 1
        gaps = [str(g).strip()[:240] for g in data.get("gaps") or [] if str(g).strip()][:3]
        lead_id = lead["id"].removeprefix("subject:") if lead else None
        self.verdict = {
            **before,
            "claim_id": lead_id,
            "leading_title": lead["title"] if lead else None,
            "confidence": confidence,
            "summary": str(data.get("summary") or before.get("summary") or "").strip()[:1200],
            "changed": str(data.get("changed") or "").strip()[:300],
            "gaps": gaps or list(before.get("gaps") or []),
            "idle": {k: v for k, v in idle.items() if k not in retire},
            "updated_shift": self.sid,
        }
        self.stats["lead_changed"] = lead_id != before.get("claim_id")
        self.stats["confidence_changed"] = confidence != before.get("confidence")

    async def dream(self, q: dict[str, Any]) -> int:
        """Few claims: let board dreaming pair the evidence into hunches (logged)."""
        try:
            from pawn_agent.core.emergence import dream as dreaming  # noqa: PLC0415

            self.progress("dreaming up claims")
            made = await dreaming.dream_board(
                self.cfg, self.store, q["id"].removeprefix("subject:"), budget=self.budget
            )
        except BudgetExhausted:
            raise
        except Exception as exc:  # dreaming is optional
            logger.info("no dreaming on %s: %s", self.name, exc)
            return 0
        for h in made or []:
            ledger.log(
                self.dsn,
                self.name,
                "claim_add",
                actor="pawn",
                target_ref=f"subject:{h['id']}",
                before={"status": None},
                after={"status": h.get("status"), "title": h.get("title")},
                why="dreamt from two pieces of evidence",
                shift_id=self.sid,
            )
            self.stats["claims_added"].append(str(h.get("title") or ""))
        self.stats["dreamed"] += len(made or [])
        return len(made or [])

    def retire_claim(self, cid: str, why: str) -> None:
        sid = cid.removeprefix("subject:")
        s = subj.get_subject(self.dsn, sid)
        if s is None or s.get("status") in ("dismissed", "expired"):
            return
        before = s.get("status")
        subj.set_status(self.dsn, sid, "dismissed", reason=f"retired by a board shift: {why}")
        ledger.log(
            self.dsn,
            self.name,
            "claim_retire",
            actor="pawn",
            target_ref=cid,
            before={"status": before},
            after={"status": "dismissed", "title": s.get("title")},
            why=why,
            shift_id=self.sid,
        )
        self.stats["claims_retired"].append(str(s.get("title") or ""))

    def moved(self) -> bool:
        st = self.stats
        return bool(
            st["placed"]
            or st["merged"]
            or st["rated"]
            or st["claims_added"]
            or st["claims_retired"]
            or st.get("lead_changed")
            or st.get("confidence_changed")
        )

    async def converge(self) -> None:
        """Step 5: conclude, stall or reopen; then save the verdict."""
        board = self.board()
        st = self.stats
        diagnostic = bool(
            st["diagnostic"] or st.get("lead_changed") or st["claims_added"] or st["claims_retired"]
        )
        v = self.verdict
        v["quiet"] = 0 if diagnostic else int(v.get("quiet", 0)) + 1
        v["stale"] = 0 if self.moved() else int(v.get("stale", 0)) + 1
        state = board["state"]
        if state in ("stalled", "concluded") and self.trigger != "night":
            reopen = state == "stalled" and self.moved()
            if state == "concluded":
                # New evidence against the answer breaks the verdict.
                lead = f"subject:{v.get('claim_id')}" if v.get("claim_id") else None
                against = [
                    r
                    for r in ledger.ratings(self.dsn, self.name)
                    if r["shift_id"] == self.sid
                    and r["rating"] == "against"
                    and r["claim_ref"] == lead
                ]
                reopen = bool(against) or bool(st.get("lead_changed"))
            if reopen and self.full:
                boards.set_state(
                    self.dsn,
                    self.name,
                    "open",
                    action="reopen",
                    actor="pawn",
                    why="new evidence moved the board",
                    shift_id=self.sid,
                )
                state = "open"
                v["quiet"] = v["stale"] = 0
                self.notes.append("New evidence moved the board, so Pawn reopened it.")
        if state == "open" and self.full:
            if (
                v.get("confidence") == "high"
                and v["quiet"] >= int(self.bc.settle_shifts)
                and v.get("claim_id")
            ):
                self.conclude(board)
            elif (
                v["stale"] >= int(self.bc.stall_shifts)
                and not v.get("reshaped")
                and await self.reshape(board)
            ):
                v["reshaped"], v["stale"] = True, 0
            elif v["stale"] >= int(self.bc.stall_shifts):
                v["reshaped"] = False  # after the user steps in, Pawn may reshape again
                v["ask"] = (v.get("gaps") or ["What would settle this question?"])[0]
                boards.set_state(
                    self.dsn,
                    self.name,
                    "stalled",
                    action="stall",
                    actor="pawn",
                    why=f"no change in {v['stale']} shifts",
                    shift_id=self.sid,
                )
                self.notes.append(
                    f"The board stalled: nothing changed in {v['stale']} shifts. "
                    f"**Can you help with this?** {v['ask']} "
                    "Night shifts skip it until something moves (a drop, or Work this board)."
                )
                self._provoke(board, f"stalled and needs you: {v['ask']}")
        self.save_verdict()

    async def reshape(self, board: dict[str, Any]) -> bool:
        """A stuck board: narrow its question or split it into new boards."""
        graph = self.graph()
        q = self.question_of(graph)
        if q is None:
            return False
        claims = self.claims_of(graph)
        cards = self.facts_of(graph)[:40]
        self.progress("rethinking the question")
        data = await self.ask(
            _RESHAPE_PROMPT.format(
                stale=self.verdict.get("stale"),
                question=q["title"],
                claims=self.evidence_lines(graph, claims),
                gaps="; ".join(self.verdict.get("gaps") or []) or "none named",
                cards="\n".join(f"{i}. {_card_text(n, 160)}" for i, n in enumerate(cards, 1)),
            )
        )
        data = data if isinstance(data, dict) else {}
        action = str(data.get("action") or "none").lower()
        why = str(data.get("why") or "").strip()[:300] or None
        if action == "narrow":
            text = str(data.get("question") or "").strip()[:300]
            if not text or text == q["title"]:
                return False
            boards.set_question(
                self.cfg,
                self.name,
                text,
                store=self.store,
                actor="pawn",
                why=why or "narrowed: nothing moved",
                shift_id=self.sid,
            )
            self.stats["narrowed"] = text
            self.notes.append(
                f"Nothing moved, so Pawn **narrowed the question** to: {text}. Undo it in the log."
            )
            return True
        if action != "split":
            return False
        made: list[dict[str, Any]] = []
        for part in (data.get("parts") or [])[:3]:
            if not isinstance(part, dict) or not str(part.get("question") or "").strip():
                continue
            refs = []
            for x in part.get("cards") or []:
                try:
                    refs.append(cards[int(x) - 1]["id"])
                except (TypeError, ValueError, IndexError):
                    continue
            text = str(part["question"]).strip()[:300]
            try:
                b = boards.create_board(
                    self.cfg,
                    title=text,
                    kind="question",
                    question=text,
                    nodes=refs,
                    store=self.store,
                )
            except BrainmapError:
                b = boards.create_board(self.cfg, title=text, kind="manual", nodes=refs)
            made.append(b)
        if len(made) < 2:
            for b in made:  # one part is not a split
                boards.patch_board(self.dsn, b["name"], archived=True)
            return False
        ledger.log(
            self.dsn,
            self.name,
            "split",
            actor="pawn",
            target_ref="board",
            before={"state": board["state"]},
            after={"boards": [b["name"] for b in made], "titles": [b["title"] for b in made]},
            why=why or "split: nothing moved",
            shift_id=self.sid,
        )
        self.stats["split"] = [b["title"] for b in made]
        self.notes.append(
            "Nothing moved, so Pawn **split the question** into new boards: "
            + "; ".join(f"“{b['title']}”" for b in made)
            + ". Undo it in the log to archive them."
        )
        return True

    def conclude(self, board: dict[str, Any]) -> None:
        v = self.verdict
        boards.set_state(
            self.dsn,
            self.name,
            "concluded",
            action="conclude",
            actor="pawn",
            why=f"{v.get('leading_title')} ({v.get('confidence')} confidence)",
            shift_id=self.sid,
        )
        qid = board["subject_id"]
        s = subj.get_subject(self.dsn, qid) if qid else None
        if s is not None:
            fields = dict(s.get("fields") or {})
            fields["verdict"] = {
                "answer": v.get("leading_title"),
                "confidence": v.get("confidence"),
                "summary": v.get("summary"),
                "board": self.name,
                "at": _now().date().isoformat(),
            }
            body = (s.get("state_md") or "").split("\n## Verdict")[0].rstrip()
            state_md = (
                f"{body}\n\n## Verdict\n\n**{v.get('leading_title')}** "
                f"({v.get('confidence')} confidence). {v.get('summary') or ''}\n"
            ).lstrip()
            subj.update_subject(self.dsn, qid, fields=fields, state_md=state_md)
            if self.store is not None:
                try:
                    from pawn_agent.core.emergence import vault_notes  # noqa: PLC0415

                    vault_notes.render_subject(
                        self.cfg, self.store, subj.get_subject(self.dsn, qid)
                    )
                except Exception as exc:
                    logger.warning("verdict not written to the question note: %s", exc)
        self.notes.append(
            f"Pawn **concluded** the board: {v.get('leading_title')}. "
            "Reopen it from the board header if you disagree."
        )
        self._provoke(board, f"is concluded: {v.get('leading_title')}")

    def _provoke(self, board: dict[str, Any], what: str) -> None:
        try:
            from pawn_agent.core.emergence import provocations  # noqa: PLC0415

            provocations.add(
                self.cfg,
                kind="board_update",
                subject_id=board.get("subject_id"),
                key=f"board:{self.name}:{self.sid}",
                text=f"Your board **{board['title'][:120]}** {what[:300]}",
                features={"novelty": 1.0},
            )
        except Exception as exc:  # the emergence tables may be missing
            logger.info("no provocation for board %s: %s", self.name, exc)

    def save_verdict(self) -> None:
        m = _models()
        with ledger._session(self.dsn) as db:
            row = db.scalar(select(m.PortalBoard).where(m.PortalBoard.name == self.name))
            if row is None:
                return
            before = row.verdict
            row.verdict = dict(self.verdict)
            ledger.log(
                self.dsn,
                self.name,
                "verdict",
                actor="pawn",
                target_ref="board",
                before={"verdict": before} if before else None,
                after={"verdict": self.verdict},
                why=self.verdict.get("changed") or self.verdict.get("summary"),
                shift_id=self.sid,
                db=db,
            )

    async def draft(self) -> None:
        """A board without a question: themes, candidate questions, maybe the question."""
        graph = self.graph()
        cards = self.facts_of(graph)
        if len(cards) < 2:
            return
        cards = cards[:40]
        self.progress("looking for the board's question")
        data = await self.ask(
            _DRAFT_PROMPT.format(
                cards="\n".join(f"{i}. {_card_text(n, 200)}" for i, n in enumerate(cards, 1))
            )
        )
        data = data if isinstance(data, dict) else {}

        def refs(nums: Any) -> list[str]:
            out = []
            for x in nums or []:
                try:
                    out.append(cards[int(x) - 1]["id"])
                except (TypeError, ValueError, IndexError):
                    continue
            return list(dict.fromkeys(out))

        themes = [
            {"name": str(t.get("name") or "")[:80], "cards": refs(t.get("cards"))}
            for t in data.get("themes") or []
            if isinstance(t, dict) and t.get("name")
        ]
        candidates = []
        for c in data.get("questions") or []:
            if not isinstance(c, dict) or not str(c.get("question") or "").strip():
                continue
            covered = refs(c.get("cards"))
            candidates.append(
                {
                    "question": str(c["question"]).strip()[:300],
                    "cards": covered,
                    "coverage": round(len(covered) / len(cards), 2),
                }
            )
        candidates.sort(key=lambda c: -c["coverage"])
        self.verdict = {
            **self.verdict,
            "themes": themes,
            "candidates": candidates[:3],
            "updated_shift": self.sid,
        }
        best = candidates[0] if candidates else None
        if (
            best
            and self.full
            and best["coverage"] >= float(self.bc.draft.promote_coverage)
            and len(cards) >= int(self.bc.draft.min_cards)
        ):
            boards.set_question(
                self.cfg,
                self.name,
                best["question"],
                store=self.store,
                actor="pawn",
                why=f"it covers {round(best['coverage'] * 100)}% of the board",
                shift_id=self.sid,
            )
            self.verdict["candidates"] = []
            self.notes.append(
                f"Pawn set the board's question: **{best['question']}** "
                f"(it covers {round(best['coverage'] * 100)}% of the cards). Undo it in the log."
            )
        self.save_verdict()

    # ── the report ──
    def report(self, status: str) -> str:
        st = self.stats
        lines = [f"**Shift** ({TRIGGER_LABEL.get(self.trigger, self.trigger)}) · {status}"]
        sorted_ = st["placed"] + st["merged"] + st["discarded"]
        if st["found"]:
            lines.append(
                f"- Found {st['found']} card(s) in recent meetings; they went through the tray."
            )
        if st["library_found"]:
            lines.append(f"- Brought in {st['library_found']} saved article(s) from your Library.")
        if st["pages"]:
            brief = f" Brief: [[{st['brief']}]]." if st.get("brief") else ""
            lines.append(
                f"- Read {st['pages']} web page(s); {st['web_found']} became evidence."
                + (f" {st['refused']} not used (Sources)." if st["refused"] else "")
                + brief
            )
        if st["learned_skips"]:
            lines.append(
                f"- Left out {st['learned_skips']} candidate(s) like ones you undid before."
            )
        if st["dreamed"]:
            lines.append(f"- Dreamt {st['dreamed']} hunch(es) from pairs of evidence.")
        if sorted_:
            lines.append(
                f"- Sorted {sorted_} card(s): {st['placed']} placed, {st['merged']} merged "
                f"into existing facts, {st['discarded']} discarded."
            )
        if st["proposed"]:
            lines.append(f"- Proposed {st['proposed']} card(s) for the wall (autonomy: propose).")
        if st["rated"]:
            lines.append(
                f"- Rated {st['rated']} evidence × claim cell(s); "
                f"{st['diagnostic']} card(s) tell the claims apart."
            )
        for t in st["claims_added"]:
            lines.append(f"- New claim: “{t[:160]}”")
        for t in st["claims_retired"]:
            lines.append(f"- Retired: “{t[:160]}”")
        v = self.verdict
        if v.get("leading_title"):
            lines.append(
                f"- Leaning: **{v['leading_title'][:200]}** "
                f"({v.get('confidence') or 'low'} confidence)."
            )
        if v.get("summary") and (
            st.get("lead_changed") or st.get("confidence_changed") or self.trigger != "drop"
        ):
            lines.append(f"- {v['summary'][:600]}")
        if v.get("changed"):
            lines.append(f"- Changed: {v['changed'][:300]}")
        if v.get("gaps"):
            lines.append("- Gaps: " + " ".join(f"{i}. {g}" for i, g in enumerate(v["gaps"], 1)))
        for c in v.get("candidates") or []:
            lines.append(
                f"- Could be asking: “{c['question']}” ({round(c['coverage'] * 100)}% of cards)"
            )
        tip = self.sources_tip()
        if tip:
            self.notes.append(tip)
        if len(lines) == 1:
            lines.append("- Nothing new to sort or weigh.")
        lines += [f"- {n}" for n in self.notes]
        return "\n".join(lines)

    def sources_tip(self) -> Optional[str]:
        """Many web cards thrown out lately: suggest Only these sources (never switches)."""
        if not self.stats["web_found"]:
            return None
        try:
            board = self.board()
        except BrainmapError:
            return None
        if (board.get("sources") or {}).get("mode") == "allow_only":
            return None
        recent = {x["id"] for x in list_shifts(self.dsn, self.name, limit=3)} | {self.sid}
        web = [
            e
            for e in ledger.entries(self.dsn, self.name)
            if e["ref"].startswith("read:") and e.get("shift_id") in recent
        ]
        thrown = [e for e in web if e["state"] == "discarded"]
        if len(thrown) >= 6 and len(thrown) * 2 > len(web):
            return (
                f"{len(thrown)} of the last {len(web)} web cards were thrown out. "
                "**Only these sources from now on** (board menu → Sources) would keep "
                "Pawn to the sites that helped."
            )
        return None


# ── running ──────────────────────────────────────────────────────────────────


async def run_shift(
    cfg: Any,
    name: str,
    *,
    trigger: str = "manual",
    store: Any = None,
    outer_budget: Optional[Budget] = None,
    shift_id: Optional[str] = None,
) -> dict[str, Any]:
    """Run one shift on board *name* and return the finished shift row."""
    dsn = cfg.db_dsn
    board = boards.get_board(dsn, name)
    if board["kind"] == "items":
        raise BrainmapError("The Items board has no shifts.")
    sid = shift_id or create_shift(dsn, name, trigger)
    autonomy = boards.autonomy_of(cfg, board)
    if autonomy == "off":
        _update(
            dsn, sid, status="skipped", ended_at=_now(), report_md="Autonomy is off on this board."
        )
        return get_shift(dsn, name, sid)
    _update(
        dsn,
        sid,
        status="running",
        started_at=_now(),
        progress="reading the board",
        verdict_before=board.get("verdict"),
        state_before=board["state"],
    )
    scale = 0.25 if trigger == "drop" else 1.0
    lim = limits(cfg, board)
    own = Budget(
        max_calls=max(min(3, int(lim["max_llm_calls"])), int(lim["max_llm_calls"] * scale)),
        max_seconds=lim["max_minutes"] * 60 * scale,
    )
    shift = Shift(
        cfg,
        name,
        sid,
        trigger=trigger,
        autonomy=autonomy,
        budget=_Budgets(own, outer_budget),
        store=store,
    )
    shift.limits = {**lim, "max_pages": int(lim["max_pages"] * scale)}
    status, error = "done", None
    try:
        await shift.run()
    except BudgetExhausted:
        status = "stopped"
        shift.notes.append("Stopped at the budget; the next shift starts from what is left.")
        shift.save_verdict() if shift.verdict else None
    except asyncio.CancelledError:
        _finish(dsn, name, shift, "stopped", "Paused by you.", own)
        raise
    except Exception as exc:
        logger.error("board shift %s on %s failed: %s", sid, name, exc, exc_info=True)
        status, error = "failed", str(exc)[:1000]
        shift.notes.append(f"The shift failed: {str(exc)[:200]}")
    _finish(dsn, name, shift, status, error, own)
    return get_shift(dsn, name, sid)


def _finish(
    dsn: str, name: str, shift: Shift, status: str, error: Optional[str], own: Budget
) -> None:
    if status == "stopped" and error:
        shift.notes.append(error)
    report = shift.report(status)
    after = boards.get_board(dsn, name)
    _update(
        dsn,
        shift.sid,
        status=status,
        ended_at=_now(),
        progress=None,
        error=error if status == "failed" else None,
        report_md=report,
        stats=shift.stats,
        verdict_after=after.get("verdict"),
        state_after=after["state"],
        budget_used={"llm_calls": own.calls},
    )
    quiet_drop = shift.trigger == "drop" and not shift.moved() and not shift.stats["discarded"]
    if not quiet_drop:
        try:
            boards.post_board_message(
                dsn, name, report, context={"shift_id": shift.sid}, log_action="shift_report"
            )
        except Exception as exc:  # the chat must not fail the shift
            logger.info("shift report not posted on %s: %s", name, exc)


def undo_shift(cfg: Any, name: str, sid: str) -> dict[str, Any]:
    """Undo everything one shift did, newest first, and put the verdict back."""
    dsn = cfg.db_dsn
    shift = get_shift(dsn, name, sid)
    if shift["status"] in ACTIVE:
        raise BrainmapError("The shift is still running: pause it first.", 409)
    if shift["status"] == "undone":
        raise BrainmapError("This shift is already undone.", 409)
    rows = [
        e
        for e in ledger.list_log(dsn, name, limit=500, shift_id=sid)
        if e["undoable"] and e["undone_at"] is None
    ]
    undone, kept = 0, []
    for e in rows:  # newest first
        try:
            ledger.undo(cfg, name, e["id"])
            undone += 1
        except BrainmapError as exc:
            kept.append(f"{e['action']} {e['target_ref'] or ''}: {exc}")
    m = _models()
    with ledger._session(dsn) as db:
        row = db.scalar(select(m.PortalBoard).where(m.PortalBoard.name == name))
        if row is not None:
            row.verdict = shift["verdict_before"]
            if shift["state_before"] and not any(
                e["action"] == "question_set" for e in rows if e["undone_at"] is None
            ):
                row.state = shift["state_before"]
        ledger.log(
            dsn,
            name,
            "shift_undo",
            target_ref="board",
            why=f"undid {undone} action(s)" + (f", kept {len(kept)}" if kept else ""),
            shift_id=sid,
            db=db,
        )
    _update(dsn, sid, status="undone")
    return {"undone": undone, "kept": kept, "shift": get_shift(dsn, name, sid)}


# ── triggers: drops, Work this board, the night ──────────────────────────────

_TASKS: dict[str, asyncio.Task] = {}
_TIMERS: dict[str, asyncio.TimerHandle] = {}
_AGAIN: set[str] = set()


def _stale(cfg: Any) -> timedelta:
    return timedelta(minutes=float(_bc(cfg).shift.max_minutes) * 3)


def running(name: str) -> bool:
    task = _TASKS.get(name)
    return task is not None and not task.done()


async def _job(cfg: Any, name: str, trigger: str, sid: str, job_id: str, store: Any) -> None:
    from pawn_server.core import jobs  # noqa: PLC0415

    conv = f"board:{name}"
    jobs.update_vault_task(cfg.db_dsn, job_id, status="running")
    jobs.publish_job_event(job_id, "running", kind="board_shift", conversation=conv)
    try:
        out = await run_shift(cfg, name, trigger=trigger, store=store, shift_id=sid)
    except asyncio.CancelledError:
        jobs._finish(cfg, job_id, "blocked", "board_shift", conv, "Paused.", "cancelled")
        raise
    except Exception as exc:
        jobs._finish(cfg, job_id, "blocked", "board_shift", conv, str(exc)[:2000], "shift_failed")
        return
    finally:
        _TASKS.pop(name, None)
    status = "done" if out["status"] in ("done", "skipped") else "blocked"
    jobs._finish(cfg, job_id, status, "board_shift", conv, (out.get("report_md") or "")[:4000])
    if name in _AGAIN:
        _AGAIN.discard(name)
        start(cfg, name, "drop", store=store)


def start(cfg: Any, name: str, trigger: str = "manual", *, store: Any = None) -> dict[str, Any]:
    """Start a shift now as a ``board_shift`` job (needs a running event loop)."""
    from pawn_server.core import jobs  # noqa: PLC0415

    dsn = cfg.db_dsn
    board = boards.get_board(dsn, name)
    if boards.autonomy_of(cfg, board) == "off":
        raise BrainmapError("Autonomy is off on this board: turn it on to let Pawn work it.", 409)
    live = active_shift(dsn, name, stale_after=_stale(cfg))
    if live is not None or running(name):
        if trigger == "drop":
            _AGAIN.add(name)
        if live is not None:
            return live
        raise BrainmapError("Pawn is already working this board.", 409)
    timer = _TIMERS.pop(name, None)
    if timer is not None:
        timer.cancel()
    job_id = uuid.uuid4().hex[:12]
    sid = create_shift(dsn, name, trigger, job_id=job_id)
    job_id = jobs._new_side_job(
        cfg,
        job_id=job_id,
        kind="board_shift",
        title=f"Work the board “{board['title'][:80]}” ({TRIGGER_LABEL.get(trigger, trigger)})",
        conversation=f"board:{name}",
        note_path=None,
        payload={"board": name, "trigger": trigger, "shift_id": sid},
    )
    _update(dsn, sid, job_id=job_id)
    task = asyncio.get_running_loop().create_task(
        _job(cfg, name, trigger, sid, job_id, store), name=f"pawn-board-shift-{name}"
    )
    jobs.track_background_task(job_id, task)
    _TASKS[name] = task
    return get_shift(dsn, name, sid)


def on_drop(cfg: Any, name: str, *, store: Any = None) -> bool:
    """Cards were dropped on *name*: start an intake shift after the debounce.

    Drops within ``boards.shift.drop_debounce_s`` join one shift; a drop while
    a shift runs is picked up by one more intake shift right after it.
    """
    try:
        board = boards.get_board(cfg.db_dsn, name)
    except BrainmapError:
        return False
    if board["kind"] == "items" or boards.autonomy_of(cfg, board) == "off":
        return False
    if running(name):
        _AGAIN.add(name)
        return True
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    timer = _TIMERS.pop(name, None)
    if timer is not None:
        timer.cancel()

    def fire() -> None:
        _TIMERS.pop(name, None)
        try:
            start(cfg, name, "drop", store=store)
        except BrainmapError as exc:
            logger.info("intake shift on %s not started: %s", name, exc)

    _TIMERS[name] = loop.call_later(float(_bc(cfg).shift.drop_debounce_s), fire)
    return True


async def stop(cfg: Any, name: str) -> dict[str, Any]:
    """Pause: cancel the running shift, keeping what it did so far."""
    from pawn_server.core import jobs  # noqa: PLC0415

    timer = _TIMERS.pop(name, None)
    if timer is not None:
        timer.cancel()
    _AGAIN.discard(name)
    live = active_shift(cfg.db_dsn, name, stale_after=_stale(cfg))
    if live is None:
        raise BrainmapError("Pawn is not working this board.", 409)
    task = _TASKS.get(name)
    if live.get("job_id"):
        try:
            await jobs.cancel_job(cfg, live["job_id"])
        except jobs.JobError:
            pass
    elif task is not None:
        task.cancel()
    if task is not None:
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
            pass
    shift = get_shift(cfg.db_dsn, name, live["id"])
    if shift["status"] in ACTIVE:
        _update(cfg.db_dsn, live["id"], status="stopped", ended_at=_now(), progress=None)
    return get_shift(cfg.db_dsn, name, live["id"])


async def night(cfg: Any, store: Any = None) -> dict[str, Any]:
    """One shift on every open or draft board, within ``boards.night_*``."""
    bc = _bc(cfg)
    budget = Budget(max_calls=int(bc.night_max_calls), max_seconds=float(bc.night_max_minutes) * 60)
    dsn = cfg.db_dsn
    candidates = [
        b
        for b in boards.list_boards(dsn)
        if b["kind"] != "items"
        and b["state"] in ("open", "draft")
        and boards.autonomy_of(cfg, b) != "off"
    ]
    # Boards dropped on or opened lately go first.
    candidates.sort(
        key=lambda b: max(b.get("updated_at") or "", b.get("seen_at") or ""), reverse=True
    )
    out: dict[str, Any] = {}
    if getattr(bc, "learn", True):
        # Phase 5: yesterday's work that stood is a quiet yes; then retrain.
        try:
            from pawn_server.core import board_learn  # noqa: PLC0415

            out["_labels"] = await asyncio.to_thread(board_learn.sweep, cfg)
            out["_ranker"] = (await asyncio.to_thread(board_learn.train, cfg)).get("status")
        except Exception as exc:  # noqa: BLE001 — learning never blocks the shifts
            logger.info("board learning skipped: %s", exc)
    for b in candidates:
        if budget.exhausted:
            out[b["name"]] = "budget"
            continue
        if active_shift(dsn, b["name"], stale_after=_stale(cfg)) is not None:
            out[b["name"]] = "busy"
            continue
        shift = await run_shift(cfg, b["name"], trigger="night", store=store, outer_budget=budget)
        out[b["name"]] = shift["status"]
    return out
