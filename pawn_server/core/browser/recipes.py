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
    schema: {type: array, items: {type: object, required: [id, title, price], ...}}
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

``schema`` is a small JSON Schema of that output (``type``, ``required``,
``properties``, ``items``). :func:`infer_schema` writes it from the first good
dry run, and every run is checked against it (:func:`shape_error`), so a site
that renames a field or turns a number into text breaks the run and starts a
repair instead of quietly feeding wrong data to the condition. The schema is a
check, not an authority, so it is not part of the hash.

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

#: Recipe kinds that act (pawn_server/core/browser/workflows.py). A
#: ``page_agent`` is a workflow whose page is another assistant: it has an
#: ``input`` and an ``answer`` slot and is driven by ``page_agent_ask``.
WORKFLOW_KINDS = ("workflow", "page_agent")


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
    schema: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    # Workflows (``kind: workflow``, pawn_server/core/browser/workflows.py):
    # inputs, named page areas and the steps run after the setup script.
    kind: str = "recipe"
    params: list[dict[str, Any]] = field(default_factory=list)
    slots: dict[str, dict[str, Any]] = field(default_factory=dict)
    run: list[dict[str, Any]] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        return recipe_hash(self)

    @property
    def is_workflow(self) -> bool:
        return self.kind in WORKFLOW_KINDS

    @property
    def is_page_agent(self) -> bool:
        return self.kind == "page_agent"

    @property
    def is_askable(self) -> bool:
        """``page_agent_ask`` works on it: a page agent, or any workflow with a
        write slot ``input`` and a read slot ``answer`` (a recorded chat page)."""
        if self.is_page_agent:
            return True
        if not self.is_workflow:
            return False
        inp, ans = self.slots.get("input") or {}, self.slots.get("answer") or {}
        return inp.get("role") == "write" and ans.get("role") == "read"


def slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", (name or "").lower()).strip("-")
    return slug[:60].strip("-") or "recipe"


def recipe_path(cfg: Any, slug: str) -> str:
    root = normalize_vault_key(cfg.vault.agent_root).rstrip("/") or "Pawn"
    return f"{root}/Recipes/{slugify(slug)}.md"


def recipe_hash(recipe: Recipe) -> str:
    """The approved identity of a recipe (contracts/browse/hash.json).

    A workflow also hashes its params, slots (selectors included) and run
    steps, so changing where it writes needs a new approval. Plain recipes
    keep the contract's four keys, byte for byte.
    """
    payload: dict[str, Any] = {
        "script": recipe.script.strip(),
        "start_url": recipe.start_url,
        "origins": sorted(recipe.origins),
        "read_only": bool(recipe.read_only),
    }
    if recipe.is_workflow:
        payload.update(
            {
                "kind": recipe.kind,
                "params": recipe.params,
                "slots": recipe.slots,
                "run": recipe.run,
            }
        )
    canonical = json.dumps(payload, sort_keys=True)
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
    known = {
        "pawn",
        "name",
        "start_url",
        "origins",
        "read_only",
        "runs_on",
        "id_field",
        "schema",
        "sha256",
        "kind",
        "params",
        "slots",
        "run",
    }
    schema = meta.get("schema")
    kind = str(meta.get("kind") or "recipe")
    workflow: dict[str, Any] = {}
    if kind in WORKFLOW_KINDS:
        from pawn_server.core.browser.workflows import parse_workflow_fields  # noqa: PLC0415

        workflow = parse_workflow_fields(slug, meta)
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
        schema=schema if isinstance(schema, dict) else {},
        extra={k: v for k, v in meta.items() if k not in known},
        kind=kind,
        **workflow,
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
    if recipe.schema:
        meta["schema"] = recipe.schema
    if recipe.is_workflow:
        meta["kind"] = recipe.kind
        meta["params"] = recipe.params
        meta["slots"] = recipe.slots
        meta["run"] = recipe.run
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


def shape_error(
    output: Any, id_field: str, schema: Optional[dict[str, Any]] = None
) -> Optional[str]:
    """Why *output* is not usable recipe data, or None.

    With *schema*, the output must also fit it (see :func:`schema_error`).
    """
    if isinstance(output, dict):
        if not output:
            return "the script returned an empty object"
        return schema_error(output, schema) if schema else None
    if not isinstance(output, list):
        return f"the script must return a list or an object, not {type(output).__name__}"
    if not output:
        return "the script returned an empty list"
    if not all(isinstance(row, dict) for row in output):
        return "every list entry must be an object"
    missing = sum(1 for row in output if row.get(id_field) in (None, ""))
    if missing:
        return f"{missing} of {len(output)} entries have no {id_field!r}"
    return schema_error(output, schema) if schema else None


# ── Output schema ─────────────────────────────────────────────────────────

_JSON_TYPES = ("string", "number", "integer", "boolean", "object", "array", "null")


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _object_schema(rows: list[dict[str, Any]]) -> dict[str, Any]:
    seen: dict[str, set[str]] = {}
    for row in rows:
        for key, value in row.items():
            seen.setdefault(key, set()).add(_json_type(value))
    required = [key for key in seen if all(row.get(key) is not None for row in rows)]
    props: dict[str, Any] = {}
    for key, types in seen.items():
        if key in required:
            types = types - {"null"}
        elif "null" not in types:
            types = types | {"null"}
        ordered = [t for t in _JSON_TYPES if t in types]
        props[key] = {"type": ordered[0] if len(ordered) == 1 else ordered}
    return {"type": "object", "required": required, "properties": props}


def infer_schema(output: Any) -> dict[str, Any]:
    """A schema that the dry-run *output* fits (empty when there is nothing to learn).

    Fields present and non-null in every entry are required; a field's type is
    every JSON type seen for it. Integers count as ``number``.
    """
    if isinstance(output, dict) and output:
        return _object_schema([output])
    if isinstance(output, list) and output and all(isinstance(r, dict) for r in output):
        return {"type": "array", "items": _object_schema(output)}
    return {}


def _type_ok(value: Any, expected: Any) -> bool:
    names = expected if isinstance(expected, list) else [expected]
    actual = _json_type(value)
    for name in names:
        if name == actual:
            return True
        if name == "integer" and actual == "number" and float(value).is_integer():
            return True
    return False


def _entry_problems(entry: Any, schema: dict[str, Any]) -> list[str]:
    if "type" in schema and not _type_ok(entry, schema["type"]):
        return [f"is {_json_type(entry)}, not {schema['type']}"]
    if not isinstance(entry, dict):
        return []
    problems = [
        f"{key!r} is missing" for key in schema.get("required") or [] if entry.get(key) is None
    ]
    for key, spec in (schema.get("properties") or {}).items():
        if key in entry and isinstance(spec, dict) and "type" in spec:
            if not _type_ok(entry[key], spec["type"]):
                problems.append(f"{key!r} is {_json_type(entry[key])}, not {spec['type']}")
    return problems


def schema_error(output: Any, schema: Optional[dict[str, Any]]) -> Optional[str]:
    """Why *output* does not fit *schema*, or None.

    A list fails when more than half of its entries break the schema: a
    redesigned page breaks every entry, while one odd entry (a sponsored row
    without a price) is let through. The message names the most common problem.
    """
    if not schema:
        return None
    if "type" in schema and not _type_ok(output, schema["type"]):
        return f"the output is {_json_type(output)}, not {schema['type']} as the schema says"
    if not isinstance(output, list):
        problems = _entry_problems(output, schema)
        return f"the output does not fit the schema: {'; '.join(problems)}" if problems else None
    items = schema.get("items")
    if not isinstance(items, dict) or not output:
        return None
    counts: dict[str, int] = {}
    broken = 0
    for entry in output:
        problems = _entry_problems(entry, items)
        broken += bool(problems)
        for problem in problems:
            counts[problem] = counts.get(problem, 0) + 1
    if broken * 2 <= len(output):
        return None
    worst = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
    return f"{broken} of {len(output)} entries do not fit the schema: " + "; ".join(
        f"{problem} ({n})" for problem, n in worst
    )
