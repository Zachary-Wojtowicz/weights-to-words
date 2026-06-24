#!/usr/bin/env python3
"""Rebuild the enriched MovieLens corpus from scratch.

IMPORTANT — this is a RECONSTRUCTION, not the original generator. The enriched
corpus used by the movies experiments (``datasets/movielens-32m-enriched.csv``)
was built outside version control and shipped as a static artifact; the script
that originally produced it does not survive in this repository. This file
reproduces that pipeline as faithfully as forensics on the original file allow,
so the corpus can be regenerated from public sources. Expect cosmetic
differences from the shipped CSV (TMDB data changes over time; plot summaries
are LLM-generated and therefore not reproducible verbatim).

Reconstructed provenance of each column:

  * movie_id / title / genres   <- MovieLens-32M ``movies.csv`` (verbatim)
  * rating_count                <- MovieLens-32M ``ratings.csv`` (count per movie)
  * director / stars            <- TMDB API (credits: director from crew,
                                   top-billed cast as "stars")
  * plot_summary                <- an LLM, grounded on title/genres/TMDB overview,
                                   asked to write a clean 2-4 sentence summary
                                   (the original summaries are uniformly styled,
                                   ~366 characters, and do NOT match TMDB
                                   overviews verbatim, which is the basis for the
                                   LLM-generation conclusion)

Stages (each idempotent; skips when its output already exists):

  1. download   GroupLens ml-32m.zip -> movies.csv, ratings.csv, links.csv
  2. ratings    ratings.csv -> datasets/movielens-rating-counts.csv  (movieId,rating_count)
  3. enrich     TMDB lookups -> cached datasets/tmdb_cache.jsonl      (resumable)
  4. plot       LLM summaries -> merged into the cache                (resumable)
  5. write      datasets/movielens-32m-enriched.csv

TMDB resolution uses the MovieLens ``links.csv`` mapping (movieId -> tmdbId) for
an exact match, falling back to title+year search (the ``fetch_posters.py``
pattern) when a movie has no tmdbId.

Requirements:
    pip install requests pandas tqdm openai
    export TMDB_API_KEY=...                      # https://www.themoviedb.org/settings/api
    # for --plot llm: an OpenAI-compatible instruct endpoint (see discover_servers.py)

Examples:
    # Only enrich the movies that survive selection (rating_count >= 1000) -- fast.
    python datasets/download_movies.py --min-rating-count 1000 \
        --plot llm --instruct-base-url http://localhost:8004/v1

    # TMDB-overview plots, no LLM needed.
    python datasets/download_movies.py --min-rating-count 1000 --plot tmdb
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

ML_32M_URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
TMDB_BASE = "https://api.themoviedb.org/3"
N_STARS = 3  # top-billed cast members kept as "stars"

# Paths follow this repo's layout: the pipeline configs read the enriched corpus
# from datasets/ (see configs/movies_100.yaml: input_csv / aux_csv). Run from the
# repository root, e.g. `python datasets/download_movies.py ...`.
DATA_DIR = Path("datasets")
ML_DIR = DATA_DIR / "ml-32m"
RATING_COUNTS_CSV = DATA_DIR / "movielens-rating-counts.csv"
TMDB_CACHE = DATA_DIR / "tmdb_cache.jsonl"
OUTPUT_CSV = DATA_DIR / "movielens-32m-enriched.csv"

PLOT_PROMPT = (
    "Write a concise, spoiler-light plot summary of the movie below in 2-4 "
    "sentences (about 50-80 words). Describe the setup and central conflict in "
    "neutral, encyclopedic prose. Do not give away the ending. Output ONLY the "
    "summary text, with no preamble, title, or quotation marks.\n\n"
    "Title: {title}\nGenres: {genres}\n"
    "Reference overview (may be empty or rough): {overview}\n"
)


# --------------------------------------------------------------------------- #
# Stage 1: download MovieLens-32M
# --------------------------------------------------------------------------- #
def download_movielens() -> Tuple[Path, Path, Path]:
    movies = ML_DIR / "movies.csv"
    ratings = ML_DIR / "ratings.csv"
    links = ML_DIR / "links.csv"
    if movies.exists() and ratings.exists() and links.exists():
        print(f"[download] ml-32m already extracted at {ML_DIR}")
        return movies, ratings, links

    ML_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] fetching {ML_32M_URL} (~265 MB) ...")
    resp = requests.get(ML_32M_URL, stream=True, timeout=120)
    resp.raise_for_status()
    buf = io.BytesIO()
    total = int(resp.headers.get("content-length", 0))
    got = 0
    for chunk in resp.iter_content(chunk_size=1 << 20):
        buf.write(chunk)
        got += len(chunk)
        if total:
            print(f"\r[download]   {got/1e6:6.1f} / {total/1e6:6.1f} MB", end="", flush=True)
    print()
    with zipfile.ZipFile(buf) as zf:
        for name in ("movies.csv", "ratings.csv", "links.csv"):
            member = next(n for n in zf.namelist() if n.endswith("/" + name) or n == name)
            with zf.open(member) as src, open(ML_DIR / name, "wb") as dst:
                dst.write(src.read())
    print(f"[download] extracted movies.csv, ratings.csv, links.csv -> {ML_DIR}")
    return movies, ratings, links


# --------------------------------------------------------------------------- #
# Stage 2: rating counts
# --------------------------------------------------------------------------- #
def compute_rating_counts(ratings_csv: Path) -> Dict[int, int]:
    if RATING_COUNTS_CSV.exists():
        print(f"[ratings] using cached {RATING_COUNTS_CSV}")
        counts: Dict[int, int] = {}
        with open(RATING_COUNTS_CSV, newline="") as f:
            for row in csv.DictReader(f):
                counts[int(row["movieId"])] = int(row["rating_count"])
        return counts

    print(f"[ratings] counting ratings per movie from {ratings_csv} (32M rows) ...")
    import pandas as pd

    counts_series = (
        pd.read_csv(ratings_csv, usecols=["movieId"], dtype={"movieId": "int32"})
        ["movieId"].value_counts().sort_index()
    )
    counts_series.rename("rating_count").to_frame().reset_index().rename(
        columns={"index": "movieId"}
    ).to_csv(RATING_COUNTS_CSV, index=False)
    print(f"[ratings] wrote {RATING_COUNTS_CSV} ({len(counts_series)} movies)")
    return {int(k): int(v) for k, v in counts_series.items()}


# --------------------------------------------------------------------------- #
# Stage 3: TMDB enrichment (director + stars + overview)
# --------------------------------------------------------------------------- #
def _load_cache() -> Dict[str, dict]:
    cache: Dict[str, dict] = {}
    if TMDB_CACHE.exists():
        with open(TMDB_CACHE) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cache[str(rec["movie_id"])] = rec
    return cache


def _append_cache(rec: dict) -> None:
    with open(TMDB_CACHE, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _parse_title_year(raw: str) -> Tuple[str, Optional[str]]:
    """'Beautician and the Beast, The (1997)' -> ('The Beautician and the Beast', '1997')."""
    title, year = raw, None
    if raw.endswith(")") and "(" in raw:
        head, _, tail = raw.rpartition("(")
        yr = tail.rstrip(")").strip()
        if yr[:4].isdigit():
            year = yr[:4]
            title = head.strip()
    # de-articleize "Name, The" -> "The Name"
    for art in (", The", ", A", ", An", ", Le", ", La", ", Les", ", Il", ", Der"):
        if title.endswith(art):
            title = art[2:] + " " + title[: -len(art)]
            break
    return title.strip(), year


def _tmdb_get(session: requests.Session, path: str, params: dict, api_key: str,
              max_retries: int = 4) -> Optional[dict]:
    params = {**params, "api_key": api_key}
    for attempt in range(max_retries):
        try:
            r = session.get(f"{TMDB_BASE}{path}", params=params, timeout=20)
            if r.status_code == 429:  # rate limited
                wait = float(r.headers.get("Retry-After", 1)) + 0.5
                time.sleep(wait)
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(1.0 * (attempt + 1))
    return None


def _resolve_tmdb_id(session, raw_title, tmdb_id_hint, api_key) -> Optional[int]:
    if tmdb_id_hint:
        return int(tmdb_id_hint)
    title, year = _parse_title_year(raw_title)
    params = {"query": title, "language": "en-US", "page": 1}
    if year:
        params["year"] = year
    data = _tmdb_get(session, "/search/movie", params, api_key)
    results = (data or {}).get("results") or []
    return int(results[0]["id"]) if results else None


def _fetch_one(session, movie_id, raw_title, tmdb_id_hint, api_key) -> dict:
    rec = {"movie_id": str(movie_id), "tmdb_id": None,
           "director": "", "stars": "", "overview": ""}
    tid = _resolve_tmdb_id(session, raw_title, tmdb_id_hint, api_key)
    if tid is None:
        return rec
    rec["tmdb_id"] = tid
    data = _tmdb_get(session, f"/movie/{tid}",
                     {"language": "en-US", "append_to_response": "credits"}, api_key)
    if not data:
        return rec
    rec["overview"] = (data.get("overview") or "").strip()
    credits = data.get("credits") or {}
    directors = [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"]
    rec["director"] = ", ".join(directors)
    cast = sorted(credits.get("cast", []), key=lambda c: c.get("order", 1e9))
    rec["stars"] = ", ".join(c["name"] for c in cast[:N_STARS])
    return rec


def enrich_tmdb(rows: List[dict], links: Dict[int, str], api_key: str,
                workers: int) -> Dict[str, dict]:
    cache = _load_cache()
    todo = [r for r in rows if str(r["movieId"]) not in cache]
    print(f"[enrich] {len(cache)} cached, {len(todo)} to fetch from TMDB "
          f"({workers} workers) ...")
    if not todo:
        return cache

    session = requests.Session()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_fetch_one, session, r["movieId"], r["title"],
                      links.get(int(r["movieId"])), api_key): r
            for r in todo
        }
        for fut in as_completed(futs):
            rec = fut.result()
            _append_cache(rec)
            cache[rec["movie_id"]] = rec
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"\r[enrich]   {done}/{len(todo)}", end="", flush=True)
    print()
    return cache


# --------------------------------------------------------------------------- #
# Stage 4: LLM plot summaries
# --------------------------------------------------------------------------- #
def generate_plots(rows: List[dict], cache: Dict[str, dict], mode: str,
                   base_url: str, model: str, workers: int) -> None:
    """Fill cache[*]['plot_summary']. mode: 'tmdb' (use overview) or 'llm'."""
    need = [r for r in rows if not cache.get(str(r["movieId"]), {}).get("plot_summary")]
    if mode == "tmdb":
        for r in rows:
            rec = cache.setdefault(str(r["movieId"]), {"movie_id": str(r["movieId"])})
            rec["plot_summary"] = rec.get("overview", "")
        return

    print(f"[plot] generating {len(need)} summaries via LLM ({model}) ...")
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "dummy"))

    def _one(r: dict) -> Tuple[str, str]:
        mid = str(r["movieId"])
        rec = cache.get(mid, {})
        prompt = PLOT_PROMPT.format(title=r["title"], genres=r.get("genres", ""),
                                    overview=rec.get("overview", ""))
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_tokens=200,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return mid, resp.choices[0].message.content.strip().strip('"')
        except Exception as e:  # noqa: BLE001
            print(f"\n[plot] error for {mid}: {e}", file=sys.stderr)
            return mid, rec.get("overview", "")

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for mid, plot in ex.map(_one, need):
            cache.setdefault(mid, {"movie_id": mid})["plot_summary"] = plot
            done += 1
            if done % 25 == 0 or done == len(need):
                print(f"\r[plot]   {done}/{len(need)}", end="", flush=True)
    print()
    # Persist enriched cache (rewrite jsonl with plot summaries merged in).
    with open(TMDB_CACHE, "w") as f:
        for rec in cache.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Stage 5: write enriched CSV
# --------------------------------------------------------------------------- #
def write_output(rows: List[dict], cache: Dict[str, dict]) -> None:
    cols = ["movie_id", "title", "genres", "plot_summary", "director", "stars"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            rec = cache.get(str(r["movieId"]), {})
            w.writerow({
                "movie_id": r["movieId"],
                "title": r["title"],
                "genres": r["genres"],
                "plot_summary": rec.get("plot_summary", ""),
                "director": rec.get("director", ""),
                "stars": rec.get("stars", ""),
            })
    print(f"[write] wrote {len(rows)} rows -> {OUTPUT_CSV}")


# --------------------------------------------------------------------------- #
def load_movies_and_links(movies_csv: Path, links_csv: Path
                          ) -> Tuple[List[dict], Dict[int, str]]:
    rows: List[dict] = []
    with open(movies_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({"movieId": int(row["movieId"]),
                         "title": row["title"], "genres": row["genres"]})
    links: Dict[int, str] = {}
    with open(links_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("tmdbId"):
                links[int(row["movieId"])] = row["tmdbId"]
    return rows, links


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-rating-count", type=int, default=0,
                   help="Only enrich movies with at least this many ratings "
                        "(0 = all 87k; 1000 matches the selection filter, ~4.4k movies).")
    p.add_argument("--plot", choices=["llm", "tmdb"], default="llm",
                   help="Plot source: 'llm' (grounded generation, matches the "
                        "original) or 'tmdb' (raw overview).")
    p.add_argument("--instruct-base-url", default="http://localhost:8004/v1")
    p.add_argument("--instruct-model", default="Qwen/Qwen3-32B")
    p.add_argument("--tmdb-workers", type=int, default=16)
    p.add_argument("--llm-workers", type=int, default=32)
    args = p.parse_args()

    api_key = os.environ.get("TMDB_API_KEY", "")
    if not api_key:
        sys.exit("ERROR: set TMDB_API_KEY (https://www.themoviedb.org/settings/api)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    movies_csv, ratings_csv, links_csv = download_movielens()
    counts = compute_rating_counts(ratings_csv)
    rows, links = load_movies_and_links(movies_csv, links_csv)

    if args.min_rating_count > 0:
        rows = [r for r in rows if counts.get(r["movieId"], 0) >= args.min_rating_count]
        print(f"[filter] {len(rows)} movies with rating_count >= {args.min_rating_count}")

    cache = enrich_tmdb(rows, links, api_key, args.tmdb_workers)
    generate_plots(rows, cache, args.plot, args.instruct_base_url,
                   args.instruct_model, args.llm_workers)
    write_output(rows, cache)
    print("[done] enriched corpus rebuilt. rating counts: "
          f"{RATING_COUNTS_CSV}")


if __name__ == "__main__":
    main()
