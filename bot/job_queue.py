"""
Job queue shared with career-ops.

career-ops (a nightly Claude run) finds and ranks jobs and appends them to
<CAREER_OPS_DIR>/data/flam-queue.tsv. flam works through the "queued" rows one at a
time with /jobs, and writes the outcome back to the same row.

Columns: status, added, kind, company, role, url, location, pay, note
  status  queued | next-week | sent | skipped | failed
  kind    form (any apply link) | email (note holds the post) | yc (note is the founder message)

Confirmed submissions (queued or sent by hand) are also logged to the career-ops
tracker, so both tools agree on what was applied to.
"""
from __future__ import annotations

import asyncio
import csv
import logging
import os
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)

COLUMNS = ["status", "added", "kind", "company", "role", "url", "location", "pay", "note"]


def career_ops_dir() -> Path:
    return Path(os.getenv("CAREER_OPS_DIR", "~/Playground/job-search/career-ops")).expanduser()


def queue_path() -> Path:
    override = os.getenv("FLAM_QUEUE_PATH")  # on the server the queue lives in the storage bucket
    return Path(override) if override else career_ops_dir() / "data" / "flam-queue.tsv"


def load() -> list[dict]:
    path = queue_path()
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:  # -sig: Excel adds a BOM that hides the header
        return [{c: (row.get(c) or "").strip() for c in COLUMNS}
                for row in csv.DictReader(f, delimiter="\t")]


def queued() -> list[dict]:
    return [r for r in load() if r["status"] == "queued" and r["url"]]


def set_status(url: str, status: str) -> None:
    rows = load()
    for r in rows:
        if r["url"] == url and r["status"] in ("queued", "next-week"):
            r["status"] = status
            break  # only the row being worked on, not a duplicate of it further down
    path = queue_path()
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    try:
        tmp.replace(path)  # atomic, so a nightly append never sees half a file
    except OSError:  # some mounted storage can't rename; write in place instead
        path.write_text(tmp.read_text(encoding="utf-8"), encoding="utf-8")
        tmp.unlink(missing_ok=True)


def as_post_text(item: dict) -> str:
    """Text flam's normal intake understands: role, company, then the note and the link."""
    head = " at ".join(x for x in (item["role"], item["company"]) if x)
    return "\n".join(x for x in (item["url"], head, item["location"], item["note"]) if x)


async def _run(*args: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        *args, cwd=str(career_ops_dir()),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    return out.decode(errors="replace")


def _clean(v: str) -> str:
    return " ".join(str(v or "").replace("\t", " ").split())


async def log_to_tracker(company: str, role: str, url: str, how: str) -> None:
    """Add an Applied row to career-ops' tracker. Best effort: never blocks a submit."""
    root = career_ops_dir()
    if not (root / "merge-tracker.mjs").exists():
        return
    try:
        num = (await _run("node", "reserve-report-num.mjs")).strip().splitlines()[-1]
        n = str(int(num))
        tsv = root / "batch" / "tracker-additions" / f"{num}-flam.tsv"
        tsv.parent.mkdir(parents=True, exist_ok=True)
        head = "num\tdate\tcompany\trole\tstatus\tscore\tpdf\treport\tnotes\turl\n"
        row = [n, date.today().isoformat(), _clean(company) or "?", _clean(role) or "?",
               "Applied", "N/A", "❌", "—", _clean(f"Applied via flam ({how})."), _clean(url)]
        tsv.write_text(head + "\t".join(row) + "\n", encoding="utf-8")
        await _run("node", "merge-tracker.mjs")
        await _run("node", "reserve-report-num.mjs", "--release", num)
    except Exception as exc:
        logger.warning("career-ops tracker log failed: %s", exc)
