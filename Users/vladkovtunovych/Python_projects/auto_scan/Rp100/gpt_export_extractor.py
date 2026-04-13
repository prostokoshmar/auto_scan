"""
ChatGPT Export Extractor
========================
Reads conversations.json from a ChatGPT data export and lets you:
  1. List all conversations with titles and dates
  2. Search by keyword
  3. Export selected conversations to compact .txt files
     ready to upload to Claude as context

Usage:
    python gpt_export_extractor.py                        # interactive mode
    python gpt_export_extractor.py --list                 # just list all chats
    python gpt_export_extractor.py --search "AFM"         # search by keyword
    python gpt_export_extractor.py --export 3,7,12        # export chats by index
    python gpt_export_extractor.py --export-all           # export every chat

Place conversations.json in the same folder as this script, or pass path:
    python gpt_export_extractor.py --file /path/to/conversations.json
"""

import json
import os
import sys
import argparse
import textwrap
from datetime import datetime

# ── helpers ──────────────────────────────────────────────────────────────────

def load_conversations(path: str) -> list:
    print(f"Loading {path}  …", end=" ", flush=True)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"{len(data)} conversations found.")
    return data


def get_title(conv: dict) -> str:
    return conv.get("title") or "(no title)"


def get_date(conv: dict) -> str:
    ts = conv.get("create_time") or conv.get("update_time")
    if ts:
        return datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
    return "unknown date"


def extract_messages(conv: dict) -> list[dict]:
    """Return list of {role, text} in chronological order."""
    mapping = conv.get("mapping", {})
    messages = []

    # Build ordered list from linked list structure
    # Find root node
    root = None
    children_map = {}
    for node_id, node in mapping.items():
        parent = node.get("parent")
        if parent is None or parent not in mapping:
            root = node_id
        children_map.setdefault(parent, []).append(node_id)

    # Walk tree depth-first (linear chains only — GPT history is linear)
    def walk(node_id):
        node = mapping.get(node_id, {})
        msg = node.get("message")
        if msg:
            role = msg.get("author", {}).get("role", "unknown")
            content = msg.get("content", {})
            parts = content.get("parts", [])
            text = "\n".join(str(p) for p in parts if isinstance(p, str)).strip()
            if text and role in ("user", "assistant", "system"):
                messages.append({"role": role, "text": text})
        for child_id in children_map.get(node_id, []):
            walk(child_id)

    if root:
        walk(root)

    return messages


def estimate_tokens(text: str) -> int:
    """Rough estimate: 1 token ≈ 4 chars."""
    return len(text) // 4


def conversation_summary(conv: dict, idx: int) -> str:
    msgs = extract_messages(conv)
    token_est = sum(estimate_tokens(m["text"]) for m in msgs)
    return (f"[{idx:>4}]  {get_date(conv)}  "
            f"msgs:{len(msgs):>4}  ~{token_est:>6} tok  "
            f"{get_title(conv)}")


def export_conversation(conv: dict, out_dir: str, idx: int) -> str:
    msgs = extract_messages(conv)
    title = get_title(conv).replace("/", "_").replace("\\", "_")[:60]
    filename = f"{idx:04d}_{title}.txt"
    filepath = os.path.join(out_dir, filename)

    lines = [
        f"=== ChatGPT Conversation Export ===",
        f"Title : {get_title(conv)}",
        f"Date  : {get_date(conv)}",
        f"Msgs  : {len(msgs)}",
        f"=" * 40,
        "",
    ]
    for m in msgs:
        role_label = "USER" if m["role"] == "user" else "ASSISTANT"
        lines.append(f"--- {role_label} ---")
        lines.append(m["text"])
        lines.append("")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return filepath


# ── main logic ────────────────────────────────────────────────────────────────

def cmd_list(convs):
    print(f"\n{'#':>4}  {'Date':<12}  {'Msgs':>5}  {'~Tokens':>7}  Title")
    print("-" * 80)
    for i, c in enumerate(convs):
        print(conversation_summary(c, i))


def cmd_search(convs, keyword: str):
    kw = keyword.lower()
    print(f"\nSearching for '{keyword}'…\n")
    found = []
    for i, c in enumerate(convs):
        title = get_title(c).lower()
        msgs = extract_messages(c)
        full_text = title + " " + " ".join(m["text"].lower() for m in msgs)
        if kw in full_text:
            found.append((i, c))

    if not found:
        print("No matches found.")
        return

    print(f"Found {len(found)} conversation(s):\n")
    for i, c in found:
        print(conversation_summary(c, i))


def cmd_export(convs, indices: list[int], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nExporting {len(indices)} conversation(s) to '{out_dir}/'…\n")
    for idx in indices:
        if idx < 0 or idx >= len(convs):
            print(f"  [SKIP] Index {idx} out of range.")
            continue
        path = export_conversation(convs[idx], out_dir, idx)
        size_kb = os.path.getsize(path) // 1024
        print(f"  [OK]  {path}  ({size_kb} KB)")
    print("\nDone! Upload these .txt files to Claude as context.")


def interactive(convs):
    print("\n=== GPT Export Extractor — Interactive Mode ===")
    print("Commands:  list | search <keyword> | export <idx,idx,...> | export-all | quit\n")
    while True:
        try:
            raw = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not raw:
            continue
        parts = raw.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in ("list", "l"):
            cmd_list(convs)
        elif cmd in ("search", "s"):
            cmd_search(convs, arg)
        elif cmd in ("export", "e"):
            try:
                idxs = [int(x.strip()) for x in arg.split(",")]
                cmd_export(convs, idxs, "exported_chats")
            except ValueError:
                print("Usage: export 3,7,12")
        elif cmd == "export-all":
            cmd_export(convs, list(range(len(convs))), "exported_chats")
        elif cmd in ("quit", "q", "exit"):
            break
        else:
            print("Unknown command. Try: list | search <kw> | export <idx> | quit")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ChatGPT export extractor for Claude context")
    parser.add_argument("--file", default="conversations.json",
                        help="Path to conversations.json (default: ./conversations.json)")
    parser.add_argument("--list", action="store_true", help="List all conversations")
    parser.add_argument("--search", metavar="KEYWORD", help="Search conversations by keyword")
    parser.add_argument("--export", metavar="INDICES",
                        help="Comma-separated indices to export, e.g. 3,7,12")
    parser.add_argument("--export-all", action="store_true", help="Export all conversations")
    parser.add_argument("--out-dir", default="exported_chats",
                        help="Output directory for exported files (default: ./exported_chats)")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"ERROR: File not found: {args.file}")
        print("Place conversations.json next to this script or use --file <path>")
        sys.exit(1)

    convs = load_conversations(args.file)

    if args.list:
        cmd_list(convs)
    elif args.search:
        cmd_search(convs, args.search)
    elif args.export:
        try:
            idxs = [int(x.strip()) for x in args.export.split(",")]
        except ValueError:
            print("ERROR: --export expects comma-separated integers, e.g. 3,7,12")
            sys.exit(1)
        cmd_export(convs, idxs, args.out_dir)
    elif args.export_all:
        cmd_export(convs, list(range(len(convs))), args.out_dir)
    else:
        interactive(convs)


if __name__ == "__main__":
    main()
