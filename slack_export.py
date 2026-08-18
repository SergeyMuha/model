#!/usr/bin/env python3
"""
slack_export.py — Export Slack channel history (with threads) to a text corpus.

Talks to the Slack Web API directly using a token. Reads each channel's message
history plus every thread's replies, resolves user IDs to names, cleans Slack
markup, and writes human-readable text — one file per channel under ./parts/
plus a combined ./data.txt.

This runs entirely outside any LLM. It does NOT consume Claude / model tokens —
only Slack API calls. Re-runnable and idempotent (overwrites output each run).

--------------------------------------------------------------------------------
SETUP
--------------------------------------------------------------------------------
1. Create (or reuse) a Slack app at https://api.slack.com/apps for the IDT
   workspace, or use an existing user token. The token needs these scopes:

       channels:read     channels:history      (public channels)
       groups:read       groups:history        (private channels, optional)
       users:read                              (map user IDs -> display names)

   A user token (xoxp-...) sees everything you can see. A bot token (xoxb-...)
   only sees channels the bot is invited to.

2. Export the token and run:

       export SLACK_TOKEN=xoxp-...
       python3 slack_export.py                     # all channels in CHANNELS below
       python3 slack_export.py --limit 500          # cap messages per channel
       python3 slack_export.py --no-threads         # skip thread expansion (fast)
       python3 slack_export.py C07N15F66TS C0...     # only these channel IDs

--------------------------------------------------------------------------------
"""

import argparse
import html
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

# --- Channels to export: name -> channel_id ---------------------------------
# (Resolved from the IDT workspace. Edit freely.)
CHANNELS = {
    "k8s_onprem_support": "C07N15F66TS",
    "team_developer":      "C06A0SHGK3L",
    "dtc_devops_crew":    "C02DRBAKWF2",
    "neteng":             "C61TRB3F1",
    "sysops-support":     "CQBJRA146",
    "team_admi":          "C011T2E066P",
    "engineering":        "CD0A1DCPJ",
    "dtc-engineering":    "C06EYGFE935",
    "t_f5_for_k8s":       "C07Q7LR0L93",
    "team_dtc_marcom":    "C06AM3Y7FN2",
}

API = "https://slack.com/api/"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts")
COMBINED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.txt")

# System message subtypes that carry no knowledge value — dropped.
SKIP_SUBTYPES = {
    "channel_join", "channel_leave", "channel_topic", "channel_purpose",
    "channel_name", "channel_archive", "channel_unarchive", "bot_add",
    "bot_remove", "pinned_item", "reminder_add",
}

_user_cache = {}


def api(method, token, **params):
    """Call a Slack Web API method (GET). Handles 429 rate limiting."""
    params = {k: v for k, v in params.items() if v is not None}
    url = API + method + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
    while True:
        try:
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = int(e.headers.get("Retry-After", "5"))
                print(f"  rate limited, sleeping {wait}s...", file=sys.stderr)
                time.sleep(wait)
                continue
            raise
        if not data.get("ok"):
            err = data.get("error", "unknown")
            if err == "ratelimited":
                time.sleep(5)
                continue
            raise RuntimeError(f"Slack API error on {method}: {err}")
        return data


def load_users(token):
    """Build a user_id -> display name cache via users.list (paginated)."""
    print("Loading users...", file=sys.stderr)
    cursor = None
    while True:
        data = api("users.list", token, limit=200, cursor=cursor)
        for u in data.get("members", []):
            prof = u.get("profile", {})
            name = (prof.get("display_name") or prof.get("real_name")
                    or u.get("name") or u.get("id"))
            _user_cache[u["id"]] = name
        cursor = data.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break
        time.sleep(0.5)
    print(f"  cached {len(_user_cache)} users", file=sys.stderr)


def user_name(uid, token):
    if uid in _user_cache:
        return _user_cache[uid]
    try:
        data = api("users.info", token, user=uid)
        prof = data["user"].get("profile", {})
        name = (prof.get("display_name") or prof.get("real_name")
                or data["user"].get("name") or uid)
    except Exception:
        name = uid
    _user_cache[uid] = name
    return name


# --- Slack markup cleaning ---------------------------------------------------
_RE_USER = re.compile(r"<@([UW][A-Z0-9]+)(?:\|([^>]+))?>")
_RE_SUBTEAM = re.compile(r"<!subteam\^[A-Z0-9]+(?:\|(@?[^>]+))?>")
_RE_SPECIAL = re.compile(r"<!(here|channel|everyone)(?:\|[^>]+)?>")
_RE_CHANNEL = re.compile(r"<#[A-Z0-9]+(?:\|([^>]+))?>")
_RE_LINK_LABEL = re.compile(r"<[^|>]+\|([^>]+)>")
_RE_LINK_BARE = re.compile(r"<((?:https?|mailto|tel)[^>]+)>")


def clean(text, token):
    if not text:
        return ""
    text = _RE_USER.sub(lambda m: "@" + (m.group(2) or user_name(m.group(1), token)), text)
    text = _RE_SUBTEAM.sub(lambda m: (m.group(1) or "").lstrip("@") and "@" + m.group(1).lstrip("@") or "", text)
    text = _RE_SPECIAL.sub(lambda m: "@" + m.group(1), text)
    text = _RE_CHANNEL.sub(lambda m: "#" + m.group(1) if m.group(1) else "", text)
    text = _RE_LINK_LABEL.sub(lambda m: m.group(1), text)
    text = _RE_LINK_BARE.sub(lambda m: m.group(1), text)
    text = html.unescape(text)
    return text.strip()


def fmt_ts(ts):
    return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M")


def fetch_history(channel_id, token, limit, oldest=None):
    """Return top-level messages (newest-first from API), up to `limit`.

    `oldest` is a Unix timestamp; only messages at or after it are returned.
    """
    messages = []
    cursor = None
    while True:
        page = api("conversations.history", token, channel=channel_id,
                   limit=min(200, limit - len(messages)) if limit else 200,
                   oldest=oldest, cursor=cursor)
        messages.extend(page.get("messages", []))
        cursor = page.get("response_metadata", {}).get("next_cursor")
        if not cursor or (limit and len(messages) >= limit):
            break
        time.sleep(1.2)  # stay under Tier-3 rate limits
    return messages[:limit] if limit else messages


def fetch_replies(channel_id, parent_ts, token):
    """Return thread replies (excluding the parent) for a parent message."""
    replies = []
    cursor = None
    while True:
        page = api("conversations.replies", token, channel=channel_id,
                   ts=parent_ts, limit=200, cursor=cursor)
        replies.extend(page.get("messages", []))
        cursor = page.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break
        time.sleep(1.2)
    # First element is the parent itself; drop it.
    return [m for m in replies if m.get("ts") != parent_ts]


def render_message(msg, token, indent=""):
    if msg.get("subtype") in SKIP_SUBTYPES or msg.get("subtype") == "tombstone":
        return None
    text = clean(msg.get("text", ""), token)
    if not text or text == "This message was deleted.":
        return None
    if "user" in msg:
        author = user_name(msg["user"], token)
    else:
        author = msg.get("username") or msg.get("bot_id") or "unknown"
    if author == "Slackbot":  # reminders / automated noise
        return None
    return f"{indent}[{fmt_ts(msg['ts'])}] {author}: {text}"


def export_channel(name, channel_id, token, limit, do_threads, oldest=None):
    print(f"Exporting #{name} ({channel_id})...", file=sys.stderr)
    history = fetch_history(channel_id, token, limit, oldest)
    # Chronological order (oldest first).
    history.sort(key=lambda m: float(m["ts"]))

    lines = [f"=== #{name} ===", ""]
    n_msgs = n_threads = n_replies = 0

    for msg in history:
        rendered = render_message(msg, token)
        if rendered is None:
            continue
        lines.append(rendered)
        n_msgs += 1

        if do_threads and msg.get("reply_count", 0) > 0 and msg.get("thread_ts") == msg.get("ts"):
            replies = fetch_replies(channel_id, msg["ts"], token)
            n_threads += 1
            for r in replies:
                rr = render_message(r, token, indent="    ↳ ")
                if rr:
                    lines.append(rr)
                    n_replies += 1
        lines.append("")

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{name}.txt")
    body = "\n".join(lines).rstrip() + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"  #{name}: {n_msgs} msgs, {n_threads} threads, {n_replies} replies "
          f"-> {path} ({len(body)} bytes)", file=sys.stderr)
    return body


def main():
    ap = argparse.ArgumentParser(description="Export Slack channels to a text corpus.")
    ap.add_argument("channel_ids", nargs="*",
                    help="Specific channel IDs to export (default: CHANNELS dict).")
    ap.add_argument("--limit", type=int, default=1000,
                    help="Max top-level messages per channel (0 = all). Default 1000.")
    ap.add_argument("--no-threads", action="store_true", help="Skip thread expansion.")
    ap.add_argument("--resume", action="store_true",
                    help="Skip channels whose part file already exists (continue a long run).")
    ap.add_argument("--after", metavar="YYYY-MM-DD",
                    default=(datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d"),
                    help="Only export messages on/after this date. "
                         "Default: 36 months ago. Use --after 1970-01-01 for all history.")
    args = ap.parse_args()

    token = os.environ.get("SLACK_TOKEN")
    if not token:
        sys.exit("ERROR: set SLACK_TOKEN env var (xoxp-... or xoxb-...).")

    limit = args.limit or None
    do_threads = not args.no_threads

    try:
        oldest = datetime.strptime(args.after, "%Y-%m-%d").timestamp()
    except ValueError:
        sys.exit(f"ERROR: --after must be YYYY-MM-DD, got '{args.after}'.")
    print(f"Cutoff: messages on/after {args.after} (oldest={int(oldest)})", file=sys.stderr)

    if args.channel_ids:
        targets = {cid: cid for cid in args.channel_ids}
    else:
        targets = CHANNELS

    load_users(token)

    for name, cid in targets.items():
        path = os.path.join(OUT_DIR, f"{name}.txt")
        if args.resume and os.path.exists(path):
            print(f"Skipping #{name} (resume; {path} exists)", file=sys.stderr)
            continue
        try:
            export_channel(name, cid, token, limit, do_threads, oldest)
        except Exception as e:
            print(f"  !! failed #{name}: {e}", file=sys.stderr)

    # Rebuild the combined corpus from whatever part files exist, in target order.
    # This means a partial/interrupted run still yields a valid data.txt.
    combined = []
    for name in targets:
        path = os.path.join(OUT_DIR, f"{name}.txt")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                combined.append(f.read().rstrip())
    with open(COMBINED, "w", encoding="utf-8") as f:
        f.write("\n\n".join(combined) + "\n")
    print(f"\nCombined corpus -> {COMBINED} ({len(combined)} channels)", file=sys.stderr)


if __name__ == "__main__":
    main()
