---
name: cellab-export-chat-logs
description: Export this project's Claude Code conversations to Markdown in conversations-macasandrei/agentic/. Saved agent chats are a mandatory graded deliverable for CelLab. Use it when the user asks to save, export, back up or sync chat logs, conversations or agent history, before a lab submission, or at the end of a substantial work session.
---

# Export CelLab chat logs

The course requires the full history of conversations with coding agents. `conversations-macasandrei/` has two subfolders: `agentic/`, for coding-agent sessions, and `generative/`, for web chats. `conversations-macasandrei/sync.py` already handles Gemini Takeout and Antigravity. This skill adds Claude Code.

## Run

From the project root:

```bash
.venv/bin/python .claude/skills/cellab-export-chat-logs/scripts/export_claude_sessions.py
```

- The script writes one `<YYYY-MM-DD>_<session-id-prefix>.md` file per session. Re-running it overwrites those files, so run it again whenever a session continues.
- `--session <id-prefix>` exports a single session. `--full-tools` keeps tool outputs at full length; by default they are cut at 1,500 characters to keep the files readable.
- The script skips thinking blocks and images. It keeps user messages, Claude's replies, tool calls and (truncated) tool results.

## After exporting

1. Tell the user how many files were written and where.
2. Before they commit or submit, remind them to **skim the files for secrets or personal data**, such as tokens, absolute paths or email addresses, since tool output can contain them.
3. Do not commit unless the user asks. The folder is currently untracked.
