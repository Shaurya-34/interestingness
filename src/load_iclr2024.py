"""Parse ICLR 2024 submission pages saved by hand from the OpenReview API into one file.

No network calls. Input: data/raw/notes offset_*.json (api2.openreview.net/notes?invitation=
ICLR.cc/2024/Conference/-/Submission&limit=1000&offset=N). Output: data/iclr2024_submissions.json
with id, number, title, abstract, venueid, venue for every submission, incl. rejected/withdrawn.
data/ is gitignored; the abstracts are not to be redistributed or committed.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "iclr2024_submissions.json"


def value(note, field):
    v = note.get("content", {}).get(field)
    return v.get("value") if isinstance(v, dict) else v


def main():
    pages = sorted(RAW.glob("*.json"), key=lambda p: int(p.stem.split("_")[-1]))
    notes, counts = [], set()
    for p in pages:
        page = json.loads(p.read_text(encoding="utf-8"))
        notes += page["notes"]
        counts.add(page.get("count"))
        print(f"{p.name}: {len(page['notes'])} notes")
    assert len(counts) == 1, f"pages disagree on total count: {counts}"
    (api_count,) = counts
    assert not json.loads(pages[-1].read_text(encoding="utf-8"))["notes"], "last page should be empty"

    subs = [{"id": n["id"], "number": n.get("number"), "title": value(n, "title"),
             "abstract": value(n, "abstract"), "venueid": value(n, "venueid"), "venue": value(n, "venue")}
            for n in notes]
    OUT.write_text(json.dumps(subs), encoding="utf-8")
    print(f"\nsaved {len(subs)} submissions to {OUT} (API count: {api_count})")
    print("by venueid:", dict(Counter(s["venueid"] for s in subs)))
    print("missing title:", sum(not s["title"] for s in subs), "missing abstract:", sum(not s["abstract"] for s in subs),
          "unique ids:", len({s["id"] for s in subs}))


if __name__ == "__main__":
    main()
