# SPDX-License-Identifier: MIT
"""Compare the OpenAI model ids named in src/ against GET /v1/models.

OpenAI's deprecations page recommends watching the `shutdown_date` field that
/v1/models reports for each model. This script does that for sanzaru: it finds
every OpenAI-looking model id in the source tree and flags

- ids the account no longer lists (shut down, or never an OpenAI model), and
- ids that carry a `shutdown_date`, with the date.

Only string literals are scanned in Python files (comments and docstrings
record history, such as which model a rule was measured on), plus the whole of
any Markdown/JSON/TOML file. A name that is only a prefix of a served model
("gpt-image-2.5" for "gpt-image-2.5-flare") counts as present: those are family
labels in prose. `ACKNOWLEDGED` lists ids that are named on purpose to tell
callers they are gone.

Read-only; needs OPENAI_API_KEY. Exit status is 1 when anything is flagged, so
it can gate a release checklist.

    uv run python scripts/check_openai_models.py [--src src]
"""

import argparse
import ast
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import httpx

# OpenAI model families sanzaru talks to. Deliberately narrow: a broad pattern
# would flag every "gpt-" in prose.
MODEL_ID = re.compile(
    r"\b("
    r"gpt-(?:image|audio|realtime|live|transcribe|4o|4\.1|5|6)[\w.\-]*"
    r"|chatgpt-image-latest"
    r"|dall-e-[23]"
    r"|whisper-1"
    r"|tts-1(?:-hd)?(?:-\d{4})?"
    r")\b"
)


# Shut-down ids that user-facing text names deliberately ("... are shut down;
# the API rejects them"), and prose labels that are not model ids.
ACKNOWLEDGED = {
    "chatgpt-image-latest",
    "dall-e-2",
    "dall-e-3",
    "gpt-image-1",
    "gpt-image-1-mini",
    "gpt-image-1.5",
    "gpt-4o",  # "gpt-4o models" in help text means the gpt-4o-*-transcribe ids
}


def _string_literals(source: str) -> list[str]:
    """Every string constant in `source` except docstrings."""
    tree = ast.parse(source)
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
    ]


def find_ids(src: Path) -> dict[str, set[str]]:
    """Map each model id found under `src` to the files that name it."""
    found: dict[str, set[str]] = defaultdict(set)
    for path in sorted(src.rglob("*")):
        if path.suffix not in {".py", ".md", ".json", ".toml"} or not path.is_file():
            continue
        text = path.read_text(errors="replace")
        chunks = _string_literals(text) if path.suffix == ".py" else [text]
        for chunk in chunks:
            for match in MODEL_ID.finditer(chunk):
                model = match.group(1).rstrip(".-")
                if model not in ACKNOWLEDGED:
                    found[model].add(str(path))
    return found


def fetch_models(api_key: str) -> dict[str, str | None]:
    """Model id → shutdown_date (None when the model has no scheduled shutdown)."""
    response = httpx.get(
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30,
    )
    response.raise_for_status()
    return {item["id"]: item.get("shutdown_date") for item in response.json()["data"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="src", type=Path, help="tree to scan (default: src)")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is not set", file=sys.stderr)
        return 2

    named = find_ids(args.src)
    served = fetch_models(api_key)

    missing: list[str] = []
    dated: list[tuple[str, str]] = []
    for model in sorted(named):
        if model in served:
            if served[model]:
                dated.append((model, served[model] or ""))
        elif not any(candidate.startswith(model) for candidate in served):
            missing.append(model)

    for model in missing:
        print(f"MISSING   {model:<36} {', '.join(sorted(named[model]))}")
    for model, date in sorted(dated, key=lambda row: (row[1], row[0])):
        print(f"SHUTDOWN  {model:<36} {date}  {', '.join(sorted(named[model]))}")
    if not missing and not dated:
        print(f"OK: {len(named)} model ids named in {args.src}, none missing or scheduled for shutdown")
    return 1 if missing or dated else 0


if __name__ == "__main__":
    raise SystemExit(main())
