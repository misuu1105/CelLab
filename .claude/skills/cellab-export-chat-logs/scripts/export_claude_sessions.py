"""Export Claude Code session transcripts for this project to Markdown.

Usage:
    python export_claude_sessions.py [--project-dir DIR] [--out DIR] [--session ID] [--full-tools]

Reads ~/.claude/projects/<encoded project path>/*.jsonl and writes one
<date>_<session-id-prefix>.md per session into --out (default:
conversations-macasandrei/agentic). Existing files are overwritten, so it is
safe to re-run after a session continues.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOL_RESULT_LIMIT = 1500


def encode_project_path(path: Path) -> str:
    return "".join(c if c.isalnum() else "-" for c in str(path.resolve()))


def block_to_md(block: dict, full_tools: bool) -> str:
    kind = block.get("type")
    if kind == "text":
        return block.get("text", "").strip()
    if kind == "tool_use":
        inp = json.dumps(block.get("input", {}), ensure_ascii=False, indent=2)
        return f"**Tool call: `{block.get('name')}`**\n```json\n{inp}\n```"
    if kind == "tool_result":
        content = block.get("content", "")
        if isinstance(content, list):
            content = "\n".join(c.get("text", "") for c in content if c.get("type") == "text")
        content = str(content)
        if not full_tools and len(content) > TOOL_RESULT_LIMIT:
            content = content[:TOOL_RESULT_LIMIT] + f"\n... [truncated, {len(content)} chars]"
        return f"<details><summary>Tool result</summary>\n\n```\n{content}\n```\n</details>"
    return ""  # thinking, images, etc. are skipped


def export_session(jsonl: Path, out_dir: Path, full_tools: bool) -> Path | None:
    lines: list[str] = []
    first_ts = ""
    for raw in jsonl.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if entry.get("type") not in ("user", "assistant") or entry.get("isMeta"):
            continue
        msg = entry.get("message") or {}
        content = msg.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
        parts = [p for p in (block_to_md(b, full_tools) for b in blocks) if p]
        if not parts:
            continue
        first_ts = first_ts or entry.get("timestamp", "")
        only_results = all(b.get("type") == "tool_result" for b in blocks)
        role = "Tool" if only_results else ("User" if entry["type"] == "user" else "Claude")
        lines.append(f"### {role}\n\n" + "\n\n".join(parts) + "\n")

    if not lines:
        return None
    date = first_ts[:10] or "unknown-date"
    out = out_dir / f"{date}_{jsonl.stem[:8]}.md"
    header = f"# Claude Code session {jsonl.stem}\n\nStarted: {first_ts}\n\n---\n\n"
    out.write_text(header + "\n".join(lines), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path.cwd())
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--session", help="only export sessions whose id starts with this")
    ap.add_argument("--full-tools", action="store_true", help="do not truncate tool results")
    args = ap.parse_args()

    src = Path.home() / ".claude" / "projects" / encode_project_path(args.project_dir)
    if not src.is_dir():
        print(f"No Claude Code transcripts found at {src}", file=sys.stderr)
        return 1
    out_dir = args.out or args.project_dir / "conversations-macasandrei" / "agentic"
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for jsonl in sorted(src.glob("*.jsonl")):
        if args.session and not jsonl.stem.startswith(args.session):
            continue
        written = export_session(jsonl, out_dir, args.full_tools)
        if written:
            print(f"wrote {written}")
            count += 1
    print(f"{count} session(s) exported to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
