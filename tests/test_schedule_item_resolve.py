from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from pawn_agent.core.coworker import actions

ITEM = {
    "id": "i1",
    "short_id": "abc",
    "kind": "schedule_proposal",
    "payload": {"proposal_id": "p1"},
}
CFG = SimpleNamespace(db_dsn="x", agent_scheduler=SimpleNamespace(default_timezone="UTC"))


def _run(action, error):
    service = MagicMock()
    method = service.approve_proposal if action == "approve" else service.reject_proposal
    method.side_effect = error
    with (
        patch("pawn_agent.core.scheduler.AgentSchedulerService", return_value=service),
        patch.object(actions.itemdb, "update_item", return_value=None) as upd,
        patch.object(actions, "_rewrite_note"),
    ):
        receipt = actions._resolve_proposal(CFG, dict(ITEM), action, MagicMock())
    return receipt, upd


@pytest.mark.parametrize("msg", ["Unknown proposal: p1", "Proposal is already applied"])
def test_stale_proposal_closes_item_instead_of_raising(msg):
    receipt, upd = _run("approve", ValueError(msg))
    assert "stale" in receipt
    assert upd.call_args.kwargs["status"] == "dismissed"


def test_invalid_payload_keeps_item_open():
    receipt, upd = _run("approve", ValueError("run_at must be in the future"))
    assert receipt.startswith("Could not approve")
    upd.assert_not_called()
