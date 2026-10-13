"""Fetch ICLR 2024 submissions (public notes, no login) from the OpenReview API v2.

Keeps id, number, title, abstract, venueid, venue for every public submission, including
rejected / withdrawn / desk-rejected. Sequential, 1 request per 2 s, exponential backoff on 429/5xx.
Output goes to data/ (gitignored); do not redistribute or commit.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

URL = "https://api2.openreview.net/notes"
INVITATION = "ICLR.cc/2024/Conference/-/Submission"
LIMIT = 1000
PAUSE = 2.0
OUT = Path(__file__).resolve().parent.parent / "data" / "iclr2024_submissions.json"


def get(params, max_tries=8):
    req = urllib.request.Request(f"{URL}?{urllib.parse.urlencode(params)}",
                                 headers={"User-Agent": "interestingness-research/0.1"})
    for attempt in range(max_tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            wait = float(e.headers.get("Retry-After") or 0) or min(2 ** attempt * 2, 120)
            print(f"  HTTP {e.code}, retrying in {wait:.0f}s (attempt {attempt + 1}/{max_tries})", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gave up after {max_tries} tries: {params}")


def value(note, field):
    v = note.get("content", {}).get(field)
    return v.get("value") if isinstance(v, dict) else v


def main():
    notes, offset = [], 0
    while True:
        page = get({"invitation": INVITATION, "limit": LIMIT, "offset": offset})["notes"]
        notes += page
        print(f"offset {offset}: +{len(page)} (total {len(notes)})", flush=True)
        if len(page) < LIMIT:
            break
        offset += LIMIT
        time.sleep(PAUSE)

    subs = [{"id": n["id"], "number": n.get("number"), "title": value(n, "title"),
             "abstract": value(n, "abstract"), "venueid": value(n, "venueid"), "venue": value(n, "venue")}
            for n in notes]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(subs), encoding="utf-8")
    print(f"\nsaved {len(subs)} submissions to {OUT}")
    print("by venueid:", dict(Counter(s["venueid"] for s in subs)))
    print("missing title:", sum(not s["title"] for s in subs), "missing abstract:", sum(not s["abstract"] for s in subs),
          "unique ids:", len({s["id"] for s in subs}))


if __name__ == "__main__":
    main()
