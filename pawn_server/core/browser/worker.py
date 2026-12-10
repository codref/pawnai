"""The ``browser`` worker in ``pawn-server serve``.

Keeps the Browse relay and headless Chromium running, registers itself as a
desktop device (``browse.server.device_name``, default ``server``) offering
``browse_read``, and answers its device commands straight from the database
(no HTTP round trip: the worker lives in the same process tree as the API).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

from pawn_server.core import device_commands, devices
from pawn_server.core.browser import live
from pawn_server.core.browser.commands import run_browse_act, run_browse_read, run_browse_run
from pawn_server.core.browser.paths import BrowserPaths
from pawn_server.core.browser.runtime import BrowseError, BrowserRuntime

logger = logging.getLogger(__name__)


def capabilities(cfg: Any) -> list[str]:
    """Device tools the server browser offers."""
    tools = ["browse_read", "browse_run"]
    if cfg.browse.server.act:
        # Both type into pages: browse.server.act: false turns them off.
        tools[1:1] = ["browse_act"]
        tools += ["browse_flow", "browse_demonstrate"]
    return tools


def _runner(cfg: Any, tool: str) -> Callable[..., dict[str, Any]]:
    if tool == "browse_read":
        return run_browse_read
    if tool == "browse_act":
        return run_browse_act
    if tool == "browse_flow":

        def flow(browser: Any, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
            from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
            from pawn_server.core.browser import workflows  # noqa: PLC0415
            from pawn_server.core.browser.recipes import load_recipe  # noqa: PLC0415

            store = vault_store_from_config(cfg)
            return workflows.run_browse_flow(
                browser,
                args,
                load_recipe=lambda slug: load_recipe(cfg, store, slug),
                is_approved=lambda slug, sha: workflows.is_approved(cfg.db_dsn, slug, sha),
                **kw,
            )

        return flow

    def run(browser: Any, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
        from pawn_server.core.browser.recipes import load_recipe  # noqa: PLC0415
        from pawn_server.core.pulses import is_approved  # noqa: PLC0415

        store = vault_store_from_config(cfg)
        return run_browse_run(
            browser,
            args,
            load_recipe=lambda slug: load_recipe(cfg, store, slug),
            is_approved=lambda slug, sha: is_approved(cfg.db_dsn, slug, sha),
            **kw,
        )

    return run


PRESENCE_EVERY_S = 60.0


def is_long(cmd: dict[str, Any]) -> bool:
    """Commands that wait for a person (Watch me record / pick)."""
    return cmd.get("tool") == "browse_demonstrate" and (cmd.get("args") or {}).get("op") in (
        "record",
        "pick",
    )


def ensure_device(cfg: Any, paths: BrowserPaths) -> str:
    """Return the server browser's device id, registering it on first run."""
    name = str(cfg.browse.server.device_name or "server").strip()
    device_id = str(paths.read_state().get("device_id") or "")
    if device_id:
        try:
            devices.get_device(cfg.db_dsn, device_id)
        except devices.DeviceError:
            device_id = ""
    if not device_id:
        reg = devices.register_device(cfg.db_dsn, name, kind="desktop", platform="pawn-server")
        device_id = reg["device_id"]
        paths.write_state(device_id=device_id)
        logger.info("browser: registered device %s (%s)", name, device_id)
    devices.update_device(cfg.db_dsn, device_id, name=name, capabilities=capabilities(cfg))
    return device_id


def handle_command(cfg: Any, browser: Any, device_id: str, cmd: dict[str, Any]) -> None:
    """Run one device command and post its result (never raises)."""
    dsn = cfg.db_dsn
    op = str((cmd.get("args") or {}).get("op") or "")
    timeout = float(cfg.browse.command_timeout_s)
    try:
        tool = cmd["tool"]
        if tool not in capabilities(cfg):
            raise BrowseError(f"the server browser does not run {tool}", code="unsupported")
        # Validate again on the device side: the queue is shared with other writers.
        args = device_commands.validate_args(tool, cmd.get("args"))
        if tool == "browse_demonstrate":
            from pawn_server.core.browser.demonstrate import run_browse_demonstrate  # noqa: PLC0415

            def progress(view: dict[str, Any]) -> None:
                try:
                    device_commands.post_progress(dsn, device_id, cmd["id"], view)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("browser: progress for %s not saved: %s", cmd.get("id"), exc)

            result = run_browse_demonstrate(browser, args, progress=progress)
        else:
            result = _runner(cfg, tool)(
                browser,
                args,
                max_chars=int(cfg.browse.max_chars),
                # open = navigate + page read; both must fit the caller's wait.
                timeout=max(5.0, (timeout - 5.0) / 2),
            )
        status, payload, message = "ok", result, ""
    except BrowseError as exc:
        status, payload, message = "error", {"op": op, "code": exc.code}, str(exc)
    except device_commands.CommandError as exc:
        status, payload, message = "error", {"op": op, "code": "bad_args"}, str(exc)
    except Exception as exc:  # noqa: BLE001 — report every failure to the caller
        logger.exception("browser: command %s failed", cmd.get("id"))
        status, payload, message = "error", {"op": op, "code": "browse_error"}, str(exc)
    try:
        device_commands.post_result(
            dsn, device_id, cmd["id"], status=status, result=payload, message=message
        )
    except device_commands.CommandError as exc:
        if exc.status_code == 413:
            device_commands.post_result(
                dsn,
                device_id,
                cmd["id"],
                status="error",
                result={"op": op, "code": "too_large"},
                message="the page result is too large; ask for fewer characters",
            )
        else:
            logger.info("browser: result for %s dropped: %s", cmd.get("id"), exc)


async def _ensure_running(runtime: BrowserRuntime) -> bool:
    """(Re)start the relay and Chromium; True once the extension is connected."""
    await asyncio.to_thread(runtime.stop)
    await asyncio.to_thread(runtime.start_relay)
    await asyncio.to_thread(runtime.start_chrome)
    return await asyncio.to_thread(runtime.wait_connected, 45.0)


async def run_loop(cfg: Any, runtime: BrowserRuntime, device_id: str) -> None:
    dsn = cfg.db_dsn
    poll = max(0.05, float(cfg.browse.server.poll_s))
    backoff = 2.0
    healthy = False
    next_check = 0.0
    long_running: set[asyncio.Task[Any]] = set()
    while True:
        now = time.monotonic()
        if not runtime.processes_alive() or now >= next_check:
            if runtime.processes_alive():
                healthy = await asyncio.to_thread(runtime.connected)
            else:
                healthy = await _ensure_running(runtime)
            next_check = now + PRESENCE_EVERY_S
            try:
                await asyncio.to_thread(
                    devices.update_presence,
                    dsn,
                    device_id,
                    {"state": "active" if healthy else "away"},
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("browser: presence update failed: %s", exc)
            if not healthy:
                logger.warning("browser: Browse is not connected; restarting in %.0f s", backoff)
                await asyncio.to_thread(runtime.stop)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 300.0)
                next_check = 0.0
                continue
            backoff = 2.0
        commands = await asyncio.to_thread(device_commands.take_pending, dsn, device_id)
        for cmd in commands:
            if is_long(cmd):
                # Watch me waits for a person for minutes: run it beside the
                # loop so reads, runs and pulses keep going.
                task = asyncio.create_task(
                    asyncio.to_thread(handle_command, cfg, runtime, device_id, cmd)
                )
                long_running.add(task)
                task.add_done_callback(long_running.discard)
            else:
                await asyncio.to_thread(handle_command, cfg, runtime, device_id, cmd)
        # Live view (portal Browser tab): open or close the DevTools port
        # between commands, so a Chromium restart never cuts one short. Not
        # while someone is demonstrating: a restart would close their tab.
        if not long_running:
            try:
                await asyncio.to_thread(live.reconcile, cfg, runtime)
            except Exception as exc:  # noqa: BLE001
                logger.warning("browser: live view check failed: %s", exc)
        await asyncio.sleep(poll)


async def start_browser_worker(cfg: Any) -> None:
    """Run until cancelled. Never returns early: ``serve`` stops when a worker ends."""
    paths = BrowserPaths.from_cfg(cfg)
    missing = paths.missing()
    if missing:
        logger.error("browser worker idle: %s. Run `pawn-server browser setup`.", missing)
        await asyncio.Event().wait()
    runtime = BrowserRuntime(paths, cfg.browse.server)
    # A port file from an earlier run names a browser that is gone.
    live.clear_port(paths)
    if live.live_mode(cfg) == "always":
        runtime.debug_port = live.free_port()
    device_id = await asyncio.to_thread(ensure_device, cfg, paths)
    logger.info("browser worker: device %s, files in %s", device_id, paths.root)
    try:
        await run_loop(cfg, runtime, device_id)
    finally:
        live.clear_port(paths)
        await asyncio.to_thread(runtime.stop)
