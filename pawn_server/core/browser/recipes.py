"""Recipes: stored Browse scripts that reach a page and extract JSON.

A recipe is a vault note ``{agent_root}/Recipes/{slug}.md``::

    ---
    pawn: recipe
    name: Cheapest 55" TV
    start_url: https://shop.example/search?q=tv+55
    origins: [shop.example]
    read_only: true
    runs_on: server
    id_field: id
    ---
    # Cheapest 55" TV

    ## Steps
    1. Open the search for 55" TVs. 2. Read each result's title and price.

    ## Script
    ```js browse
    return await page.$$eval('.result', rs => rs.map(r => ({id: r.dataset.id, ...})));
    ```

The script is the body of an async function run by ``browse execute`` in a
tab the worker already opened at ``start_url``, limited to ``origins`` and
read-only unless ``read_only: false``. It must ``return`` JSON: a list of
objects (each with ``id_field``) or one object.

:func:`recipe_hash` covers the script *and* where it may run (start URL,
origins, read-only), so editing any of them needs a new approval. Approvals
live in the database (``browse_pulses.sha256``), never in the note: the agent
can write notes, so a note cannot vouch for itself.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from pawn_core.vault import VaultNotFound, dump_frontmatter, normalize_vault_key, parse_frontmatter

_SCRIPT_RE = re.compile(r"```js browse[^\n]*\n(.*?)\n```", re.S)
_STEPS_RE = re.compile(r"^## Steps\s*\n(.*?)(?=^## |\Z)", re.S | re.M)
_SLUG_RE = re.compile(r"[^a-z0-9]+")

#: What a recipe script may not touch: anything that opens other tabs or
#: reaches past the one tab the worker opened for it.
FORBIDDEN = (
    "context.",
    "context[",
    "newPage",
    "browse.",
    "browser.",
    "files.",
    "handoff(",
    "demonstrate(",
    "network.",
    "pageConsole",
    "webmcp",
    "require(",
    "import(",
)
MAX_SCRIPT_CHARS = 20_000


class RecipeError(ValueError):
    pass


@dataclass
class Recipe:
    slug: str
    name: str
    start_url: str
    script: str
    origins: list[str] = field(default_factory=list)
    read_only: bool = True
    runs_on: str = ""
    id_field: str = "id"
    steps: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return recipe_hash(self)


def slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", (name or "").lower()).strip("-")
    return slug[:60].strip("-") or "recipe"


def recipe_path(cfg: Any, slug: str) -> str:
    root = normalize_vault_key(cfg.vault.agent_root).rstrip("/") or "Pawn"
    return f"{root}/Recipes/{slugify(slug)}.md"


def recipe_hash(recipe: Recipe) -> str:
    canonical = json.dumps(
        {
            "script": recipe.script.strip(),
            "start_url": recipe.start_url,
            "origins": sorted(recipe.origins),
            "read_only": bool(recipe.read_only),
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_script(script: str) -> None:
    """Refuse scripts that could leave their tab (see :data:`FORBIDDEN`)."""
    text = (script or "").strip()
    if not text:
        raise RecipeError("the script is empty")
    if len(text) > MAX_SCRIPT_CHARS:
        raise RecipeError(f"the script is longer than {MAX_SCRIPT_CHARS} characters")
    if "return" not in text:
        raise RecipeError("the script must return its data (`return …`)")
    used = sorted({word for word in FORBIDDEN if word in text})
    if used:
        raise RecipeError(
            "the script may only use `page` in its own tab; remove: " + ", ".join(used)
        )


def parse_recipe(slug: str, text: str) -> Recipe:
    meta, body = parse_frontmatter(text)
    if str(meta.get("pawn") or "") != "recipe":
        raise RecipeError(f"{slug} is not a recipe note (pawn: recipe)")
    match = _SCRIPT_RE.search(body)
    if match is None:
        raise RecipeError(f"{slug} has no ```js browse script block")
    start_url = str(meta.get("start_url") or "").strip()
    if not start_url.startswith(("http://", "https://")):
        raise RecipeError(f"{slug} needs an http(s) start_url")
    origins = meta.get("origins") or []
    if isinstance(origins, str):
        origins = [o for o in re.split(r"[,\s]+", origins) if o]
    steps = _STEPS_RE.search(body)
    known = {"pawn", "name", "start_url", "origins", "read_only", "runs_on", "id_field", "sha256"}
    return Recipe(
        slug=slug,
        name=str(meta.get("name") or slug),
        start_url=start_url,
        script=match.group(1).strip(),
        origins=[str(o).strip() for o in origins if str(o).strip()],
        read_only=meta.get("read_only") is not False,
        runs_on=str(meta.get("runs_on") or ""),
        id_field=str(meta.get("id_field") or "id"),
        steps=steps.group(1).strip() if steps else "",
        extra={k: v for k, v in meta.items() if k not in known},
    )


def render_recipe(recipe: Recipe) -> str:
    meta: dict[str, Any] = {
        "pawn": "recipe",
        "name": recipe.name,
        "start_url": recipe.start_url,
        "origins": list(recipe.origins),
        "read_only": bool(recipe.read_only),
        "id_field": recipe.id_field,
    }
    if recipe.runs_on:
        meta["runs_on"] = recipe.runs_on
    meta.update(recipe.extra)
    meta["sha256"] = recipe.sha256
    body = "\n".join(
        [
            f"# {recipe.name}",
            "",
            "## Steps",
            "",
            recipe.steps.strip() or "_(not described)_",
            "",
            "## Script",
            "",
            "Runs in a tab opened at `start_url`, limited to `origins`. Editing the "
            "script, the start URL, the origins or `read_only` needs a new approval.",
            "",
            "```js browse",
            recipe.script.strip(),
            "```",
            "",
        ]
    )
    return dump_frontmatter(meta, body)


def load_recipe(cfg: Any, store: Any, slug: str) -> Recipe:
    key = recipe_path(cfg, slug)
    try:
        text = store.read(key)
    except VaultNotFound as exc:
        raise RecipeError(f"no recipe note at {key}") from exc
    return parse_recipe(slugify(slug), text)


def save_recipe(cfg: Any, store: Any, recipe: Recipe) -> str:
    key = recipe_path(cfg, recipe.slug)
    recipe.extra.setdefault("created", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    store.write(key, render_recipe(recipe))
    return key


def shape_error(output: Any, id_field: str) -> Optional[str]:
    """Why *output* is not usable recipe data, or None."""
    if isinstance(output, dict):
        return None if output else "the script returned an empty object"
    if not isinstance(output, list):
        return f"the script must return a list or an object, not {type(output).__name__}"
    if not output:
        return "the script returned an empty list"
    if not all(isinstance(row, dict) for row in output):
        return "every list entry must be an object"
    missing = sum(1 for row in output if row.get(id_field) in (None, ""))
    if missing:
        return f"{missing} of {len(output)} entries have no {id_field!r}"
    return None
