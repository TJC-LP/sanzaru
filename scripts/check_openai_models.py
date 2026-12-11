# SPDX-License-Identifier: MIT
"""Compare the OpenAI model ids named in src/ against GET /v1/models.

OpenAI's deprecations page recommends watching the `shutdown_date` field that
/v1/models reports for each model. This script does that for sanzaru: it finds
every OpenAI-looking model id in the source tree and flags

- ids the account no longer lists (shut down, or never an OpenAI model), and
- ids that carry a `shutdown_date`, with the date.

Only string literals are scanned in Python files (comments and docstrings,
including the bare strings documenting an attribute, record history, such as
which model a rule was measured on), plus the whole of any Markdown/JSON/TOML
file. `FAMILY_LABELS` are prose labels ("gpt-image-2.5" for
"gpt-image-2.5-flare"), present while any served id starts with them; every
other name must be served exactly, because a real id is often a prefix of its
successor (gpt-image-2 of gpt-image-2.5-flare) and would otherwise never be
reported gone. `ACKNOWLEDGED` lists ids that are named on purpose to tell
callers they are gone, or that are kept on purpose so old callers still work.

Read-only; needs OPENAI_API_KEY. Exit status is 1 when anything is flagged, so
it can gate a release checklist.

    uv run python scripts/check_openai_models.py [--src <repo>/src]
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
    # /v1/audio/speech ids (shut down 2027-01-06), still accepted and mapped to
    # the Realtime model so saved calls and scripts keep rendering (#112).
    "gpt-4o-mini-tts",
    "gpt-4o-mini-tts-2025-12-15",
    "tts-1",
    "tts-1-hd",
}

# Prose names for a family of served ids, never sent to the API themselves.
FAMILY_LABELS = {
    "gpt-5.6",
    "gpt-image-2.5",
    "gpt-image-2.6",
    "gpt-live",
}


def _string_literals(source: str) -> list[str]:
    """Every string constant in `source` except docstrings.

    Any bare string statement counts as one, not only the first in a body: the
    string under an attribute documents it, and is never a value.
    """
    tree = ast.parse(source)
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            docstrings.add(id(node.value))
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
    default_src = Path(__file__).resolve().parents[1] / "src"
    parser.add_argument("--src", default=default_src, type=Path, help=f"tree to scan (default: {default_src})")
    args = parser.parse_args()
    if not args.src.is_dir():
        # An empty scan would print OK.
        print(f"{args.src} is not a directory", file=sys.stderr)
        return 2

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
        elif model not in FAMILY_LABELS or not any(candidate.startswith(model) for candidate in served):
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
