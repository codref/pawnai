"""User boards API (``/v1/portal/boards/*``) — see docs/PORTAL.md "Boards".

CRUD, membership (drops into the tray, sorting, remove), the activity log and
undo, the board chat and proposals. The graph
itself and the gestures stay on ``/v1/portal/brainmaps/{board}*``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from pawn_server.core import board_ledger as ledger
from pawn_server.core import board_learn, board_shift, board_sources, board_web, boards
from pawn_server.core.brainmap import BrainmapError
from pawn_server.core.brainmap_api import _call, _store


class BoardCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = ""
    kind: str = "manual"
    spec: dict[str, Any] = Field(default_factory=dict)
    nodes: list[str] = Field(default_factory=list)
    folder_id: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    chat_id: Optional[str] = None
    question: str = ""
    subject_id: Optional[str] = None


class BoardPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = None
    folder_id: Optional[str] = None
    unfile: bool = False
    tags: Optional[list[str]] = None
    pinned: Optional[bool] = None
    archived: Optional[bool] = None
    spec: Optional[dict[str, Any]] = None
    view: Optional[str] = None
    # full | propose | off; "" puts the board back on the global default
    autonomy: Optional[str] = None
    # Per-board shift limits (max_llm_calls, max_minutes, max_pages, max_steps); {} clears
    budget: Optional[dict[str, Any]] = None


class QuestionBody(BaseModel):
    question: str


class ClaimBody(BaseModel):
    title: str


class NodesBody(BaseModel):
    node_ids: list[str]


class PinsBody(BaseModel):
    node_ids: list[str]
    # False (a drop: the cards wait in the tray) | True (straight on the wall)
    place: bool = False


class SortBody(BaseModel):
    node_ids: list[str]
    to: str  # place | discard | tray
    why: Optional[str] = None


class SourcesBody(BaseModel):
    mode: str = "open"  # open | allow_only
    allow: list[str] = []
    deny: list[str] = []


class DenyBody(BaseModel):
    site: str  # a URL or a host


class VerdictBody(BaseModel):
    verdict: str  # accept | reject


def build_router(get_cfg: Callable[..., Any], require_token: Callable[..., Any]) -> APIRouter:
    router = APIRouter(
        prefix="/v1/portal/boards", tags=["boards"], dependencies=[Depends(require_token)]
    )

    @router.get("")
    async def boards_list(archived: bool = False, cfg: Any = Depends(get_cfg)) -> dict:
        return {"boards": await _call(boards.list_boards, cfg.db_dsn, archived=archived)}

    @router.post("", status_code=201)
    async def boards_create(body: BoardCreate, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(
            boards.create_board,
            cfg,
            title=body.title,
            kind=body.kind,
            spec=body.spec,
            nodes=body.nodes,
            folder_id=body.folder_id,
            tags=body.tags,
            chat_id=body.chat_id,
            question=body.question,
            subject_id=body.subject_id,
            store=_store(cfg) if body.kind == "question" else None,
        )

    @router.get("/wall")
    async def boards_wall(cfg: Any = Depends(get_cfg)) -> dict:
        """The case wall: one tile per board and the cards boards share."""
        out = await _call(boards.wall, cfg)
        try:
            out["learning"] = await _call(board_learn.status, cfg)
        except HTTPException:
            out["learning"] = None
        return out

    @router.get("/{board}")
    async def boards_get(board: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(boards.get_board, cfg.db_dsn, board)

    @router.patch("/{board}")
    async def boards_patch(board: str, body: BoardPatch, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(
            boards.patch_board, cfg.db_dsn, board, **body.model_dump(exclude_none=True)
        )

    @router.delete("/{board}")
    async def boards_delete(board: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(boards.delete_board, cfg.db_dsn, board)

    @router.post("/{board}/pins")
    async def boards_pin(board: str, body: PinsBody, cfg: Any = Depends(get_cfg)) -> dict:
        fn = boards.add_pins if body.place else boards.add_to_tray
        out = await _call(fn, cfg.db_dsn, board, body.node_ids)
        if not body.place and out.get("changed"):
            # Pawn picks a drop up at once (debounced): an intake shift.
            board_shift.on_drop(cfg, board, store=_store(cfg))
        return out

    @router.get("/{board}/tray")
    async def boards_tray(
        board: str, state: str = "tray", limit: int = 200, cfg: Any = Depends(get_cfg)
    ) -> dict:
        return {"cards": await _call(boards.tray_cards, cfg, board, state=state, limit=limit)}

    @router.post("/{board}/tray")
    async def boards_sort(board: str, body: SortBody, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(
            boards.sort_tray, cfg.db_dsn, board, body.node_ids, body.to, why=body.why
        )

    @router.get("/{board}/log")
    async def boards_log(
        board: str,
        limit: int = 100,
        before: Optional[str] = None,
        actor: Optional[str] = None,
        target: Optional[str] = None,
        cfg: Any = Depends(get_cfg),
    ) -> dict:
        await _call(boards.get_board, cfg.db_dsn, board)  # 404 for an unknown board
        return {
            "entries": await _call(
                ledger.list_log,
                cfg.db_dsn,
                board,
                limit=limit,
                before=before,
                actor=actor,
                target_ref=target,
            )
        }

    @router.post("/{board}/log/{log_id}/undo")
    async def boards_undo(board: str, log_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(ledger.undo, cfg, board, log_id)

    @router.post("/{board}/shifts")
    async def boards_shift_start(board: str, cfg: Any = Depends(get_cfg)) -> dict:
        """Work this board: a full shift now."""
        try:
            return board_shift.start(cfg, board, "manual", store=_store(cfg))
        except BrainmapError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @router.get("/{board}/shifts")
    async def boards_shifts(board: str, limit: int = 20, cfg: Any = Depends(get_cfg)) -> dict:
        await _call(boards.get_board, cfg.db_dsn, board)
        return {
            "shifts": await _call(board_shift.list_shifts, cfg.db_dsn, board, limit=limit),
            "running": board_shift.running(board),
        }

    @router.get("/{board}/shifts/{shift_id}")
    async def boards_shift_get(board: str, shift_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(board_shift.get_shift, cfg.db_dsn, board, shift_id)

    @router.post("/{board}/shifts/stop")
    async def boards_shift_stop(board: str, cfg: Any = Depends(get_cfg)) -> dict:
        """Pause: stop the running shift and keep what it did."""
        try:
            return await board_shift.stop(cfg, board)
        except BrainmapError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @router.post("/{board}/shifts/{shift_id}/undo")
    async def boards_shift_undo(board: str, shift_id: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(board_shift.undo_shift, cfg, board, shift_id)

    @router.get("/{board}/reads")
    async def boards_reads(
        board: str, shift_id: Optional[str] = None, cfg: Any = Depends(get_cfg)
    ) -> dict:
        """Pages shifts read for the board (cited, read, refused)."""
        await _call(boards.get_board, cfg.db_dsn, board)
        return {
            "reads": await _call(board_web.list_reads, cfg.db_dsn, board, shift_id=shift_id),
            "hosts": await _call(board_sources.board_hosts, cfg.db_dsn, board),
        }

    @router.put("/{board}/sources")
    async def boards_sources(board: str, body: SourcesBody, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(board_sources.set_sources, cfg.db_dsn, board, body.model_dump())

    @router.post("/{board}/sources/deny")
    async def boards_sources_deny(board: str, body: DenyBody, cfg: Any = Depends(get_cfg)) -> dict:
        """Never read this site for this board."""
        return await _call(board_sources.deny_host, cfg.db_dsn, board, body.site)

    @router.post("/{board}/sources/allow-only")
    async def boards_sources_only(board: str, cfg: Any = Depends(get_cfg)) -> dict:
        """Only these sources from now on: the hosts of the web cards on the board."""
        return await _call(board_sources.allow_only_from_reads, cfg.db_dsn, board)

    @router.post("/{board}/reopen")
    async def boards_reopen(board: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(boards.reopen, cfg.db_dsn, board)

    @router.post("/{board}/question")
    async def boards_question(board: str, body: QuestionBody, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(boards.set_question, cfg, board, body.question, store=_store(cfg))

    @router.post("/{board}/claims", status_code=201)
    async def boards_claim(board: str, body: ClaimBody, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(boards.add_claim, cfg, board, body.title)

    @router.post("/{board}/remove")
    async def boards_remove(board: str, body: NodesBody, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(boards.remove_nodes, cfg.db_dsn, board, body.node_ids)

    @router.post("/{board}/seen")
    async def boards_seen(board: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(boards.mark_seen, cfg.db_dsn, board)

    @router.post("/{board}/chat")
    async def boards_chat(board: str, cfg: Any = Depends(get_cfg)) -> dict:
        return await _call(boards.ensure_chat, cfg.db_dsn, board)

    @router.get("/{board}/proposals")
    async def boards_proposals(
        board: str, status: str = "proposed", cfg: Any = Depends(get_cfg)
    ) -> dict:
        return {
            "proposals": await _call(
                boards.list_proposals, cfg.db_dsn, board, status=status or None
            )
        }

    @router.post("/{board}/proposals/{proposal_id}")
    async def boards_decide(
        board: str, proposal_id: str, body: VerdictBody, cfg: Any = Depends(get_cfg)
    ) -> dict:
        return await _call(
            boards.decide_proposal, cfg, board, proposal_id, body.verdict, store=_store(cfg)
        )

    return router
