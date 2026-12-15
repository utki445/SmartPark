"""Reproducible literature search for the Smart Park paper's gap claims (G1, G3).

Stages
------
1. search   : run pre-defined query families against OpenAlex (and CrossRef),
              filtered to publication years 2020-2026; log query, filters, run
              date, hit count and the top-N records of every query.
2. snowball : backward (OpenAlex ``referenced_works``) and forward
              (OpenAlex ``cites:`` filter) citation snowballing from seed papers.
3. dedup    : merge all records by DOI (then OpenAlex id, then normalised
              title) into docs/literature/candidates.csv.
4. screen   : apply the written keyword pre-filter (rules E1-E4 below) and merge
              the single screener's recorded manual decisions
              (docs/literature/manual_screening.csv) into
              docs/literature/screening.csv. Every candidate gets a decision and
              a one-line reason; candidates with no rule hit and no manual
              decision are written as PENDING so that nothing is silently
              dropped.

Usage
-----
    venv\\Scripts\\python.exe scripts\\literature_search.py           # all stages
    venv\\Scripts\\python.exe scripts\\literature_search.py --screen-only

``--screen-only`` re-runs stage 4 from the saved search_log.json without any
network access. Re-running the full search later may return slightly different
counts because the indexes change; the log records the run date.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

import os

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "literature"
LOG = OUT / "search_log.json"
CANDIDATES = OUT / "candidates.csv"
SCREENING = OUT / "screening.csv"
MANUAL = OUT / "manual_screening.csv"

# Contact address for the OpenAlex/CrossRef polite pool; set it in the
# environment (LITSEARCH_MAILTO) rather than in the code.
MAILTO = os.environ.get("LITSEARCH_MAILTO", "")
OPENALEX = "https://api.openalex.org"
CROSSREF = "https://api.crossref.org/works"
YEAR_FILTER = "publication_year:2020-2026"
TOP_N_OPENALEX = 50
TOP_N_CROSSREF = 25

# Query families. ``openalex`` is a boolean expression for the OpenAlex
# ``title_and_abstract.search`` filter; ``crossref`` is a plain keyword string
# for CrossRef ``query.bibliographic`` (CrossRef has no boolean operators).
FAMILIES = [
    {
        "id": "F1",
        "name": "Two-wheeler parking violation / compliance",
        "openalex": '(motorcycle OR motorbike OR "two-wheeler" OR scooter) AND parking '
                    'AND (violation OR illegal OR improper OR compliance OR orientation OR angle)',
        "crossref": "motorcycle two-wheeler parking violation detection",
    },
    {
        "id": "F2",
        "name": "Illegal / improper parking detection with computer vision",
        "openalex": '("illegal parking" OR "improper parking" OR "parking violation" OR '
                    '"wrong parking" OR "double parking" OR "parking violations") AND '
                    '(camera OR video OR image OR vision OR YOLO OR "deep learning")',
        "crossref": "illegal parking detection computer vision deep learning",
    },
    {
        "id": "F3",
        "name": "Per-vehicle parking compliance / parking behaviour from images",
        "openalex": 'parking AND (compliance OR "parking rule" OR "parking rules" OR '
                    '"parking behavior" OR "parking behaviour" OR misaligned OR misparked) '
                    'AND (camera OR video OR image OR vision OR "deep learning")',
        "crossref": "parking compliance vehicle camera deep learning",
    },
    {
        "id": "F4",
        "name": "Automatic parking space / slot discovery without manual configuration",
        "openalex": '("parking space" OR "parking slot" OR "parking spot" OR "parking stall") AND '
                    '(automatic OR unsupervised OR discovery OR "manual annotation" OR '
                    '"manual labeling" OR "manually defined") AND (camera OR video OR image OR vision)',
        "crossref": "automatic parking space detection without manual annotation camera",
    },
    {
        "id": "F5",
        "name": "Parking image datasets and benchmarks",
        "openalex": '(PKLot OR CNRPark OR "CNRPark-EXT" OR "parking dataset" OR '
                    '"parking lot dataset" OR "parking benchmark" OR "parking image dataset")',
        "crossref": "parking lot image dataset benchmark PKLot CNRPark",
    },
    {
        "id": "F6",
        "name": "Vehicle orientation / angle estimation in parking scenes",
        "openalex": '(orientation OR "heading angle" OR "oriented bounding box" OR '
                    '"rotated bounding box" OR yaw OR "vehicle angle") AND '
                    '("parked vehicle" OR "parked vehicles" OR "parking lot" OR "parking space" '
                    'OR "parked motorcycles" OR "parked cars")',
        "crossref": "parked vehicle orientation estimation oriented bounding box parking lot",
    },
]

SEEDS = [
    {"key": "bakri", "doi": "10.46604/peti.2026.16020"},
    {"key": "makmur", "doi": "10.46604/aiti.2024.14075"},
    {"key": "sharma", "doi": "10.3390/s23135843"},
]

# DOIs / arXiv ids already cited in docs/latex/main.tex (for the "not yet cited" flag).
CITED_DOIS = {
    "10.3389/frai.2026.1854166", "10.1007/s11831-025-10250-7", "10.3390/s23135843",
    "10.46604/peti.2026.16020", "10.1007/s10791-025-09789-7", "10.46604/aiti.2024.14075",
    "10.1002/ail2.70029", "10.3389/frai.2025.1582257", "10.48550/arxiv.2306.09940",
    "10.48550/arxiv.2308.08192", "10.1007/978-3-031-20047-2_1",
    "10.1038/s41598-024-65272-1", "10.1007/978-981-97-3292-0_21",
}

SESSION = requests.Session()
SESSION.headers["User-Agent"] = ("smart-park-literature-search/1.0"
                                 + (f" (mailto:{MAILTO})" if MAILTO else ""))


def get(url: str, params: dict, tries: int = 4) -> dict:
    for attempt in range(tries):
        r = SESSION.get(url, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(3 * (attempt + 1))
            continue
        r.raise_for_status()
    r.raise_for_status()
    return {}


def norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip().lower())


def abstract_from_index(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def oa_record(w: dict, source: str, rank: int | None) -> dict:
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    return {
        "openalex_id": (w.get("id") or "").replace("https://openalex.org/", ""),
        "doi": norm_doi(w.get("doi")),
        "title": (w.get("title") or w.get("display_name") or "").strip(),
        "year": w.get("publication_year"),
        "venue": src.get("display_name") or "",
        "type": w.get("type") or "",
        "cited_by_count": w.get("cited_by_count"),
        "abstract": abstract_from_index(w.get("abstract_inverted_index")),
        "source": source,
        "rank": rank,
    }


OA_SELECT = ("id,doi,title,display_name,publication_year,primary_location,type,"
             "cited_by_count,abstract_inverted_index,referenced_works")


def run_openalex_family(fam: dict) -> dict:
    filt = f"title_and_abstract.search:{fam['openalex']},{YEAR_FILTER}"
    params = {"filter": filt, "per_page": TOP_N_OPENALEX, "sort": "relevance_score:desc",
              "select": OA_SELECT, "mailto": MAILTO}
    j = get(f"{OPENALEX}/works", params)
    meta = j.get("meta", {})
    return {
        "family": fam["id"], "database": "OpenAlex", "endpoint": f"{OPENALEX}/works",
        "query": fam["openalex"], "field": "title_and_abstract.search",
        "filters": YEAR_FILTER, "sort": "relevance_score:desc", "top_n": TOP_N_OPENALEX,
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "hits": meta.get("count"),
        "interpreted_query": (meta.get("x_query") or {}).get("oql"),
        "results": [oa_record(w, f"OpenAlex:{fam['id']}", i + 1)
                    for i, w in enumerate(j.get("results", []))],
    }


def run_crossref_family(fam: dict) -> dict:
    filt = "from-pub-date:2020-01-01,until-pub-date:2026-12-31"
    params = {"query.bibliographic": fam["crossref"], "filter": filt,
              "rows": TOP_N_CROSSREF, "sort": "relevance", "mailto": MAILTO,
              "select": "DOI,title,issued,container-title,type,abstract"}
    j = get(CROSSREF, params)
    msg = j.get("message", {})
    results = []
    for i, it in enumerate(msg.get("items", [])):
        year = None
        parts = (it.get("issued") or {}).get("date-parts") or [[None]]
        if parts and parts[0]:
            year = parts[0][0]
        abstract = re.sub(r"<[^>]+>", " ", it.get("abstract") or "")
        results.append({
            "openalex_id": "", "doi": norm_doi(it.get("DOI")),
            "title": " ".join(it.get("title") or []).strip(), "year": year,
            "venue": " ".join(it.get("container-title") or []), "type": it.get("type") or "",
            "cited_by_count": None, "abstract": re.sub(r"\s+", " ", abstract).strip(),
            "source": f"CrossRef:{fam['id']}", "rank": i + 1,
        })
    return {
        "family": fam["id"], "database": "CrossRef", "endpoint": CROSSREF,
        "query": fam["crossref"], "field": "query.bibliographic", "filters": filt,
        "sort": "relevance", "top_n": TOP_N_CROSSREF,
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "hits": msg.get("total-results"), "results": results,
    }


def openalex_by_ids(ids: list[str]) -> list[dict]:
    out = []
    for k in range(0, len(ids), 50):
        chunk = ids[k:k + 50]
        params = {"filter": "openalex_id:" + "|".join(chunk), "per_page": 50,
                  "select": OA_SELECT, "mailto": MAILTO}
        out.extend(get(f"{OPENALEX}/works", params).get("results", []))
    return out


def run_snowball() -> list[dict]:
    logs = []
    for seed in SEEDS:
        w = get(f"{OPENALEX}/works/doi:{seed['doi']}", {"select": OA_SELECT, "mailto": MAILTO})
        wid = w["id"].replace("https://openalex.org/", "")
        refs = [r.replace("https://openalex.org/", "") for r in w.get("referenced_works") or []]
        back = openalex_by_ids(refs) if refs else []
        logs.append({
            "seed": seed["key"], "seed_doi": seed["doi"], "seed_openalex_id": wid,
            "direction": "backward", "database": "OpenAlex",
            "query": f"referenced_works of {wid}", "filters": "none (all references kept)",
            "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "hits": len(refs),
            "results": [oa_record(x, f"Backward:{seed['key']}", None) for x in back],
        })
        params = {"filter": f"cites:{wid}", "per_page": 200, "select": OA_SELECT, "mailto": MAILTO}
        j = get(f"{OPENALEX}/works", params)
        logs.append({
            "seed": seed["key"], "seed_doi": seed["doi"], "seed_openalex_id": wid,
            "direction": "forward", "database": "OpenAlex",
            "query": f"cites:{wid}", "filters": "none",
            "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "hits": (j.get("meta") or {}).get("count"),
            "results": [oa_record(x, f"Forward:{seed['key']}", None) for x in j.get("results", [])],
        })
    return logs


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def dedup(log: dict) -> list[dict]:
    merged: dict[str, dict] = {}
    alias: dict[str, str] = {}
    blocks = log["searches"] + log["snowball"]
    for blk in blocks:
        for r in blk["results"]:
            keys = [k for k in (("doi:" + r["doi"]) if r["doi"] else "",
                                ("oa:" + r["openalex_id"]) if r["openalex_id"] else "",
                                ("t:" + norm_title(r["title"])) if norm_title(r["title"]) else "") if k]
            hit = next((alias[k] for k in keys if k in alias), None)
            if hit is None:
                hit = keys[0] if keys else f"anon{len(merged)}"
                merged[hit] = {**r, "sources": [r["source"]]}
            else:
                m = merged[hit]
                if r["source"] not in m["sources"]:
                    m["sources"].append(r["source"])
                for f in ("doi", "openalex_id", "venue", "abstract", "type", "year"):
                    if not m.get(f) and r.get(f):
                        m[f] = r[f]
            for k in keys:
                alias.setdefault(k, hit)
    rows = []
    for i, m in enumerate(merged.values(), 1):
        rows.append({
            "cand_id": f"C{i:04d}", "openalex_id": m["openalex_id"], "doi": m["doi"],
            "title": m["title"], "year": m["year"], "venue": m["venue"], "type": m["type"],
            "sources": ";".join(m["sources"]), "has_abstract": bool(m["abstract"]),
            "already_cited": m["doi"] in CITED_DOIS, "abstract": m["abstract"],
        })
    return rows


# ---------------------------------------------------------------- screening
PARK_RE = re.compile(r"\bpark(ing|ed)\b|\bcar ?park|\bpkLot\b|\bcnrpark", re.I)
VISION_RE = re.compile(
    r"camera|image|imagery|video|vision|visual|cctv|surveillance|yolo|\bcnn|convolution|"
    r"neural network|deep learning|segmentation|aerial|drone|\buav|satellite|photo|pixel|"
    r"frame|opencv|object detection|detector|lidar|point cloud", re.I)
EGO_RE = re.compile(
    r"surround[- ]view|around[- ]view|\bavm\b|valet parking|parking assist|self-parking|"
    r"path planning|trajectory planning|parallel parking|autonomous vehicles?\b|"
    r"automatic parking system|parking maneuver|parking manoeuvre", re.I)


def prefilter(row: dict) -> tuple[str, str] | None:
    text = f"{row['title']} {row['abstract']}"
    y = row["year"]
    if y is None or not (2020 <= int(y) <= 2026):
        return "exclude", "E1: outside publication window 2020-2026 (snowballed reference)"
    if not PARK_RE.search(text):
        return "exclude", "E2: no vehicle-parking term in title/abstract"
    if row["has_abstract"] in (True, "True") and not VISION_RE.search(text):
        return "exclude", "E3: not vision-based (no camera/image/video/vision term in abstract)"
    if EGO_RE.search(row["title"]):  # title only: abstracts mention these terms in passing
        return "exclude", "E4: ego-vehicle parking assistance / autonomous parking (title), not monitoring"
    return None


def screen(cands: list[dict]) -> list[dict]:
    manual = {}
    if MANUAL.exists():
        with MANUAL.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                manual[r["key"]] = r
    out = []
    for c in cands:
        key = c["doi"] or c["openalex_id"] or norm_title(c["title"])
        m = manual.get(key)
        pf = prefilter(c)
        if m:  # a recorded manual decision overrides the pre-filter
            dec, reason, stage = m["decision"], m["reason"], "manual"
        elif pf:
            dec, reason, stage = pf[0], pf[1], "keyword-prefilter"
        else:
            dec, reason, stage = "PENDING", "awaiting manual title/abstract screening", "none"
        out.append({"cand_id": c["cand_id"], "key": key, "decision": dec, "stage": stage,
                    "reason": reason, "title": c["title"], "year": c["year"],
                    "doi": c["doi"], "openalex_id": c["openalex_id"],
                    "already_cited": c["already_cited"], "sources": c["sources"]})
    return out


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen-only", action="store_true",
                    help="re-run screening from the saved search_log.json (no network)")
    ap.add_argument("--no-crossref", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.screen_only:
        log = json.loads(LOG.read_text(encoding="utf-8"))
    else:
        log = {"run_date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "script": "scripts/literature_search.py", "mailto": MAILTO,
               "year_window": "2020-2026", "families": FAMILIES, "seeds": SEEDS,
               "searches": [], "snowball": []}
        for fam in FAMILIES:
            print(f"OpenAlex {fam['id']} ...", flush=True)
            log["searches"].append(run_openalex_family(fam))
            if not args.no_crossref:
                print(f"CrossRef {fam['id']} ...", flush=True)
                log["searches"].append(run_crossref_family(fam))
            time.sleep(0.5)
        print("Snowballing ...", flush=True)
        log["snowball"] = run_snowball()
        LOG.write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")

    cands = dedup(log)
    write_csv(CANDIDATES, cands, ["cand_id", "openalex_id", "doi", "title", "year", "venue",
                                  "type", "sources", "has_abstract", "already_cited"])
    scr = screen(cands)
    write_csv(SCREENING, scr, ["cand_id", "key", "decision", "stage", "reason", "title", "year",
                               "doi", "openalex_id", "already_cited", "sources"])

    # PRISMA-style counts
    per_source = {}
    for blk in log["searches"]:
        per_source.setdefault(blk["database"], 0)
        per_source[blk["database"]] += len(blk["results"])
    snow = {"backward": 0, "forward": 0}
    for blk in log["snowball"]:
        snow[blk["direction"]] += len(blk["results"])
    total = sum(per_source.values()) + sum(snow.values())
    dec = {}
    for r in scr:
        dec[(r["decision"], r["stage"])] = dec.get((r["decision"], r["stage"]), 0) + 1
    print("\nRecords retrieved:", per_source, "snowball:", snow, "total:", total)
    print("Unique after dedup:", len(cands))
    for k, v in sorted(dec.items()):
        print(f"  {k[0]:8s} via {k[1]:18s}: {v}")
    reasons = {}
    for r in scr:
        if r["stage"] == "keyword-prefilter":
            code = r["reason"].split(":")[0]
            reasons[code] = reasons.get(code, 0) + 1
    print("  pre-filter exclusions by rule:", dict(sorted(reasons.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
