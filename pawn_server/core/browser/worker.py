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
from pawn_server.core.browser import downloads, live
from pawn_server.core.browser.commands import run_browse_act, run_browse_read, run_browse_run
from pawn_server.core.browser.paths import SERVER, TOR, BrowserPaths, profile_settings
from pawn_server.core.browser.runtime import BrowseError, BrowserRuntime

logger = logging.getLogger(__name__)


#: ``platform`` each profile registers its device with (see :mod:`.routing`).
PLATFORMS = {SERVER: "pawn-server", TOR: "pawn-tor"}


def capabilities(cfg: Any, profile: str = SERVER) -> list[str]:
    """Device tools a server browser offers."""
    tools = ["browse_read", "browse_run"]
    if profile_settings(cfg, profile).act:
        # Both type into pages: browse.server.act: false turns them off.
        tools[1:1] = ["browse_act"]
        tools += ["browse_flow"]
        if profile == SERVER:
            tools += ["browse_demonstrate"]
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
    profile = paths.profile_name
    name = str(profile_settings(cfg, profile).device_name or profile).strip()
    device_id = str(paths.read_state().get("device_id") or "")
    if device_id:
        try:
            devices.get_device(cfg.db_dsn, device_id)
        except devices.DeviceError:
            device_id = ""
    if not device_id:
        reg = devices.register_device(cfg.db_dsn, name, kind="desktop", platform=PLATFORMS[profile])
        device_id = reg["device_id"]
        paths.write_state(device_id=device_id)
        logger.info("browser: registered device %s (%s)", name, device_id)
    devices.update_device(cfg.db_dsn, device_id, name=name, capabilities=capabilities(cfg, profile))
    return device_id


def _wrong_browser(args: dict[str, Any]) -> bool:
    """An onion page asked of the browser that has no Tor."""
    from pawn_core.onion import is_onion_url  # noqa: PLC0415

    return bool(args.get("url")) and is_onion_url(str(args["url"]))


def handle_command(
    cfg: Any, browser: Any, device_id: str, cmd: dict[str, Any], profile: str = SERVER
) -> None:
    """Run one device command and post its result (never raises)."""
    dsn = cfg.db_dsn
    op = str((cmd.get("args") or {}).get("op") or "")
    settings = profile_settings(cfg, profile) if profile == TOR else cfg.browse
    timeout = float(settings.command_timeout_s)
    try:
        tool = cmd["tool"]
        if tool not in capabilities(cfg, profile):
            raise BrowseError(f"the {profile} browser does not run {tool}", code="unsupported")
        # Validate again on the device side: the queue is shared with other writers.
        args = device_commands.validate_args(tool, cmd.get("args"))
        if profile == SERVER and _wrong_browser(args):
            raise BrowseError(
                "this browser has no Tor; .onion pages open in the Tor browser",
                code="unsupported",
            )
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
    if not await asyncio.to_thread(runtime.prepare):
        return False
    await asyncio.to_thread(runtime.start_relay)
    await asyncio.to_thread(runtime.start_chrome)
    return await asyncio.to_thread(runtime.wait_connected, 45.0)


async def run_loop(cfg: Any, runtime: BrowserRuntime, device_id: str) -> None:
    dsn = cfg.db_dsn
    profile = runtime.paths.profile_name
    poll = max(0.05, float(profile_settings(cfg, profile).poll_s))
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
                await asyncio.to_thread(downloads.Holding(cfg, runtime.paths).prune)
            except OSError as exc:
                logger.warning("browser: old downloads not deleted: %s", exc)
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
                    asyncio.to_thread(handle_command, cfg, runtime, device_id, cmd, profile)
                )
                long_running.add(task)
                task.add_done_callback(long_running.discard)
            else:
                await asyncio.to_thread(handle_command, cfg, runtime, device_id, cmd, profile)
        # Live view (portal Browser tab): open or close the DevTools port
        # between commands, so a Chromium restart never cuts one short. Not
        # while someone is demonstrating: a restart would close their tab.
        if not long_running:
            try:
                await asyncio.to_thread(live.reconcile, cfg, runtime)
            except Exception as exc:  # noqa: BLE001
                logger.warning("browser: live view check failed: %s", exc)
        await asyncio.sleep(poll)


async def start_browser_worker(cfg: Any, profile: str = SERVER) -> None:
    """Run until cancelled. Never returns early: ``serve`` stops when a worker ends."""
    from pawn_server.core.browser.tor import runtime_for  # noqa: PLC0415

    paths = BrowserPaths.from_cfg(cfg, profile)
    settings = profile_settings(cfg, profile)
    missing = paths.missing()
    if missing:
        flag = " --tor" if profile == TOR else ""
        logger.error(
            "%s browser worker idle: %s. Run `pawn-server browser setup%s`.",
            profile,
            missing,
            flag,
        )
        await asyncio.Event().wait()
    runtime = runtime_for(paths, settings)
    # A port file from an earlier run names a browser that is gone.
    live.clear_port(paths)
    if live.live_mode(cfg, profile) == "always":
        runtime.debug_port = live.free_port()
    device_id = await asyncio.to_thread(ensure_device, cfg, paths)
    logger.info("%s browser worker: device %s, files in %s", profile, device_id, paths.root)
    try:
        await run_loop(cfg, runtime, device_id)
    finally:
        live.clear_port(paths)
        await asyncio.to_thread(runtime.close)
