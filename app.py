"""Aplikacja do oceniania filmów: python app.py, potem http://127.0.0.1:8765

Każda decyzja trafia najpierw do data/app.db, a dopiero potem (w tle, z ponawianiem) do Plexa.
"""
import csv
import json
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
import unicodedata
import urllib.error
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from itertools import islice
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np
import polars as pl

import export_plex
import rate_plex
from recommend import DATA, MIN_RATINGS_FOR_TASTE, TAG_WEIGHT, Model, filter_films, zscore

PORT = 8765
PAGE = Path(__file__).parent / "app.html"
DISCOVER = "https://discover.provider.plex.tv"
STATUSES = {"rated", "watchlist", "no", "skip"}
SKIP_DAYS = 30           # po tylu dniach pominięty film wraca do kolejki
QUEUE_MIN_VOTES = 20_000
CACHE_DAYS = 30
DIRECTORS = 200          # tylu najpopularniejszych reżyserów (suma głosów IMDb) na liście
MOOD_FILMS = 200
SEARCH_FILMS = 60
POLISH = re.compile("[ąćęłńóśźż]", re.I)


def fold(text):
    """Małe litery bez polskich i innych znaków, żeby „zolc” znalazło „Żółć”."""
    text = unicodedata.normalize("NFD", text.lower().replace("ł", "l"))
    return "".join(c for c in text if not unicodedata.combining(c))


class Store:
    """Dziennik decyzji. Stan filmu = jego ostatni wpis, więc cofnięcie to usunięcie wpisu."""

    def __init__(self, path):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, imdb_id TEXT NOT NULL,
                status TEXT NOT NULL, rating REAL, review TEXT NOT NULL DEFAULT '', title TEXT, year INTEGER,
                at INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS by_film ON events(imdb_id, id);
            CREATE TABLE IF NOT EXISTS outbox(n INTEGER PRIMARY KEY AUTOINCREMENT, imdb_id TEXT NOT NULL UNIQUE,
                clear_rating INTEGER NOT NULL, error TEXT);
            CREATE TABLE IF NOT EXISTS pins(director TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, json TEXT NOT NULL, at INTEGER NOT NULL);
        """)

    def query(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def states(self):
        return {r["imdb_id"]: r for r in self.query(
            "SELECT * FROM events WHERE id IN (SELECT MAX(id) FROM events GROUP BY imdb_id) ORDER BY id DESC")}

    def state(self, imdb_id):
        rows = self.query("SELECT * FROM events WHERE imdb_id = ? ORDER BY id DESC LIMIT 1", imdb_id)
        return rows[0] if rows else None

    def add(self, imdb_id, status, rating=None, review="", title=None, year=None, at=None, push=True):
        with self.lock, self.db:
            self.db.execute("BEGIN")
            new = self.db.execute(
                "INSERT INTO events(imdb_id, status, rating, review, title, year, at) VALUES(?,?,?,?,?,?,?)",
                (imdb_id, status, rating, review, title, year, at or int(time.time()))).lastrowid
            if push:
                self._push(imdb_id, False)
            return new

    def undo(self, event_id):
        with self.lock, self.db:
            self.db.execute("BEGIN")
            event = self.db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
            if not event or self.state(event["imdb_id"])["id"] != event_id:
                return False
            self.db.execute("DELETE FROM events WHERE id = ?", (event_id,))
            before = self.state(event["imdb_id"])
            # ocenę w Plexie kasujemy tylko wtedy, gdy sami ją przed chwilą wystawiliśmy
            self._push(event["imdb_id"], event["status"] == "rated" and (not before or before["status"] != "rated"))
            return True

    def _push(self, imdb_id, clear):
        old = self.db.execute("SELECT clear_rating FROM outbox WHERE imdb_id = ?", (imdb_id,)).fetchone()
        self.db.execute("INSERT OR REPLACE INTO outbox(imdb_id, clear_rating) VALUES(?, ?)",
                        (imdb_id, int(clear or bool(old and old[0]))))


def sync_film(token, store, job):
    """Doprowadza Plexa do stanu z aplikacji. Można bezpiecznie powtarzać."""
    state = store.state(job["imdb_id"])
    status = state["status"] if state else None
    key = rate_plex.find(token, job["imdb_id"])
    if not key:
        if status in ("rated", "watchlist"):
            raise LookupError("nie ma go w bazie Plexa")
        return
    if status == "rated":
        if rate_plex.current(token, key) != state["rating"] and rate_plex.rate(token, key, state["rating"]) != state["rating"]:
            raise OSError("Plex nie zapisał oceny")
    elif job["clear_rating"] and rate_plex.current(token, key) is not None:
        rate_plex.rate(token, key, -1)
    listed = bool(rate_plex.user_state(token, key).get("watchlistedAt"))
    if listed != (status == "watchlist"):
        action = "removeFromWatchlist" if listed else "addToWatchlist"
        rate_plex.call(token, f"/actions/{action}?ratingKey={key}", "PUT", DISCOVER)


def pick_images(images):
    """Kadry poziome spoza TMDB (jego regulamin wyklucza aplikacje związane z ML)."""
    wide = [i for i in images if i.get("source") in ("tvdb", "gracenote", "fanarttv")
            and 1.5 < i.get("width", 0) / max(i.get("height", 1), 1) < 2.6]
    wide.sort(key=lambda i: ("tvdb", "gracenote", "fanarttv").index(i["source"]))
    return list(dict.fromkeys(i["key"] for i in wide))


class App:
    def __init__(self, token, model, store):
        self.token, self.model, self.store = token, model, store
        fw = pl.read_parquet(DATA / "filmweb.parquet")
        self.filmweb = {r["imdb_id"]: r for r in fw.iter_rows(named=True)}
        self.dem = model.dem_ratings
        path = DATA / "dem.csv"  # rated_at jest tylko w plikach z refresh_dem.py
        with open(path if path.exists() else os.devnull, encoding="utf-8") as f:
            self.dem_dates = {r["imdb_id"]: int(r["rated_at"]) for r in csv.DictReader(f) if r.get("rated_at")}
        path = DATA / "awards.csv"  # listy z awards.py
        with open(path if path.exists() else os.devnull, encoding="utf-8") as f:
            self.awards = list(csv.DictReader(f))
        self.lock = threading.Lock()
        self.seen_version, self.ease, self.predicted = None, None, None
        self.tag_weights, self.tag_boost = None, None
        self.wake = threading.Event()
        self.plex_error = None

    # --- model ---

    def refresh(self):
        """Przelicza wyniki tylko wtedy, gdy zmieniły się oceny albo watchlista. Zwraca (stany, wiersze, oceny, watchlista)."""
        states = self.store.states()
        rated = [(self.model.index[i], s["rating"]) for i, s in states.items()
                 if s["status"] == "rated" and i in self.model.index]
        rows = np.array([r for r, _ in rated], int)
        ratings = np.array([r for _, r in rated], float)
        wanted = np.array(sorted(self.model.index[i] for i, s in states.items()
                                 if s["status"] == "watchlist" and i in self.model.index), int)
        with self.lock:
            version = sorted(rated), wanted.tolist()
            if version != self.seen_version:
                self.ease = self.model.ease(rows, ratings, wanted)
                self.predicted = self.model.with_dem(self.model.avg + self.model.taste(rows, ratings))
                self.tag_weights, self.tag_boost = self.model.tag_taste(rows, ratings)
                self.seen_version = version
        return states, rows, ratings, wanted

    def queue(self, n=12):
        """Najpierw filmy, które pewnie znasz: popularne i lubiane razem z tymi, które już oceniłeś/aś."""
        states, *_ = self.refresh()
        ok = (self.model.votes >= QUEUE_MIN_VOTES) & ~np.isnan(self.ease)
        limit = time.time() - SKIP_DAYS * 86400
        for i, s in states.items():
            if i in self.model.index and not (s["status"] == "skip" and s["at"] < limit):
                ok[self.model.index[i]] = False
        pool = np.flatnonzero(ok)
        score = zscore(np.log(self.model.votes[pool])) + zscore(self.ease[pool]) + TAG_WEIGHT * self.tag_boost[pool]
        ids = self.model.films["imdb_id"]
        return [ids[int(i)] for i in pool[np.argsort(-score)[:n]]]

    def guess(self, imdb_id):
        row = self.model.index.get(imdb_id)
        return None if row is None or self.predicted is None else round(float(self.predicted[row]), 1)

    # --- Plex ---

    def cached(self, key, load):
        hit = self.store.query("SELECT json FROM cache WHERE key = ? AND at > ?", key, int(time.time()) - CACHE_DAYS * 86400)
        if hit:
            return json.loads(hit[0]["json"])
        value = load()
        self.store.query("INSERT OR REPLACE INTO cache VALUES(?, ?, ?)", key, json.dumps(value), int(time.time()))
        return value

    def _load_film(self, imdb_id):
        key = rate_plex.find(self.token, imdb_id)
        if not key:
            return {}
        m = rate_plex.call(self.token, f"/library/metadata/{key}")["Metadata"][0]
        images = {i["type"]: i["url"] for i in m.get("Image", []) if "tmdb" not in i["url"]}
        poster = images.get("coverPoster")
        if not poster:
            found = rate_plex.call(self.token, f"/library/metadata/{key}/images").get("Thumb", [])
            poster = next((i["key"] for i in found if i.get("source") in ("gracenote", "tvdb", "fanarttv")), None)
        scores = {r["image"]: r["value"] for r in m.get("Rating", [])}
        score = lambda name: next((v for k, v in scores.items() if k.startswith(name)), None)
        return {"key": key, "title": m["title"], "year": m.get("year"), "summary": m.get("summary", ""),
                "runtime": round(m["duration"] / 60000) if m.get("duration") else None,
                "director": ", ".join(d["tag"] for d in m.get("Director", [])[:2]),
                "cast": [{"name": r["tag"], "role": r.get("role", ""), "photo": r.get("thumb")
                          if "tmdb" not in (r.get("thumb") or "") else None} for r in m.get("Role", [])[:8]],
                "poster": poster, "backdrop": images.get("background"),
                "imdb": score("imdb://"),
                "critics": score("rottentomatoes://image.rating.r"),       # ripe / rotten
                "audience": next((scores[k] for k in ("rottentomatoes://image.rating.upright",
                                                      "rottentomatoes://image.rating.spilled") if k in scores), None)}

    def film(self, imdb_id):
        """Karta filmu. Gdy Plex nie odpowiada, zostają dane z katalogu."""
        try:
            plex = self.cached("film:" + imdb_id, lambda: self._load_film(imdb_id))
        except OSError as error:
            plex = {}
            self.note(error)
        row = self.model.index.get(imdb_id)
        base = self.model.films.row(row, named=True) if row is not None else {}
        fw, state = self.filmweb.get(imdb_id, {}), self.store.state(imdb_id) or {}
        summary = plex.get("summary") or ""
        if fw.get("summary") and not POLISH.search(summary):  # Plex nie ma polskiego opisu
            summary = fw["summary"]
        self.refresh()
        tags = self.model.tags(row, self.tag_weights) if row is not None else []
        return {"tags": tags, **{k: plex.get(k) for k in ("poster", "backdrop", "critics", "audience")},
                "cast": plex.get("cast", []), "imdb_id": imdb_id, "summary": summary,
                "title": plex.get("title") or base.get("title") or state.get("title") or imdb_id,
                "original": base.get("original"), "year": base.get("year") or plex.get("year") or state.get("year"),
                "runtime": base.get("runtime") or plex.get("runtime"), "genres": base.get("genres") or [],
                "director": base.get("director") or plex.get("director"),
                "imdb": plex.get("imdb") or (round(base["avg"], 1) if base else None),
                "filmweb": fw.get("rating"), "dem": self.dem.get(imdb_id), "predicted": self.guess(imdb_id),
                "status": state.get("status"), "rating": state.get("rating"), "review": state.get("review", "")}

    def _load_scenes(self, imdb_id):
        key = rate_plex.find(self.token, imdb_id)
        if not key:
            return {"scenes": [], "trailer": None, "images": []}
        clips = []
        for e in rate_plex.call(self.token, f"/library/metadata/{key}/extras").get("Metadata", []):
            media = sorted((m for m in e.get("Media", []) if str(m.get("url", "")).startswith("https://")),
                           key=lambda m: m.get("height", 0))
            if media and e.get("subtype") in ("sceneOrSample", "trailer"):
                clips.append({"type": e["subtype"], "title": e["title"], "thumb": e.get("thumb"),
                              "seconds": e.get("duration", 0) // 1000, "video": media[-1]["url"],
                              "small": media[len(media) // 2]["url"]})
        trailers = [c for c in clips if c["type"] == "trailer" and c["seconds"] >= 60]
        images = rate_plex.call(self.token, f"/library/metadata/{key}/images").get("Art", [])
        return {"scenes": [c for c in clips if c["type"] == "sceneOrSample"][:9],
                "trailer": trailers[0] if trailers else None, "images": pick_images(images)[:9]}

    def scenes(self, imdb_id):
        return self.cached("scenes:" + imdb_id, lambda: self._load_scenes(imdb_id))

    def note(self, error):
        if isinstance(error, urllib.error.HTTPError) and error.code == 401:
            self.plex_error = "Plex odrzucił token"
        else:
            self.plex_error = f"Plex nie odpowiada: {error}"

    def import_plex(self):
        """Oceny i watchlista wystawione w samym Plexie. Nowszy wpis wygrywa."""
        waiting = {r["imdb_id"] for r in self.store.query("SELECT imdb_id FROM outbox")}
        states = self.store.states()
        for r in export_plex.cloud(self.token):
            old = states.get(r["imdb_id"])
            if not r["imdb_id"] or r["imdb_id"] in waiting or (
                    old and (old["at"] >= r["rated_at"] or old["rating"] == r["rating"])):
                continue
            self.store.add(r["imdb_id"], "rated", r["rating"], old["review"] if old else "", r["title"],
                           r["year"] or None, r["rated_at"], push=False)
        start, states = 0, self.store.states()
        while True:
            page = rate_plex.call(self.token, "/library/sections/watchlist/all?includeGuids=1"
                                  f"&X-Plex-Container-Start={start}&X-Plex-Container-Size=100", base=DISCOVER)
            items = page.get("Metadata", [])
            for item in items:
                imdb_id = export_plex.row(item)["imdb_id"]
                if item["type"] == "movie" and imdb_id and imdb_id not in states and imdb_id not in waiting:
                    self.store.add(imdb_id, "watchlist", title=item["title"], year=item.get("year"), push=False)
            start += len(items)
            if not items or start >= page.get("totalSize", 0):
                break
        self.export_csv()

    def worker(self):
        """Wysyła decyzje do Plexa; nieudane ponawia co minutę."""
        while True:
            self.wake.clear()
            failed = False
            for job in self.store.query("SELECT * FROM outbox"):
                try:
                    sync_film(self.token, self.store, job)
                    # n zmienia się przy nowej decyzji, więc nie skasujemy zadania dodanego w trakcie wysyłania
                    self.store.query("DELETE FROM outbox WHERE n = ?", job["n"])
                    self.plex_error = None
                except Exception as error:
                    failed = True
                    if isinstance(error, OSError):
                        self.note(error)
                    self.store.query("UPDATE outbox SET error = ? WHERE n = ?", str(error), job["n"])
            self.wake.wait(60 if failed else None)

    # --- akcje ---

    def export_csv(self):
        """data/app.csv dla recommend.py i evaluate.py."""
        part = DATA / "app.csv.part"
        with open(part, "w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            out.writerow([*export_plex.FIELDS, "watchlist"])
            for i, s in self.store.states().items():
                if s["status"] in ("rated", "no", "watchlist"):  # „nie chcę” udaje obejrzany, żeby nie wracał w poleceniach
                    out.writerow([i, s["title"] or "", s["year"] or "", s["rating"] or "",
                                  s["at"] if s["rating"] else "", 1 if s["status"] == "no" else "",
                                  1 if s["status"] == "watchlist" else ""])
        part.replace(DATA / "app.csv")

    def decide(self, body):
        imdb_id, status = str(body.get("imdb_id", "")), body.get("status")
        rating, review = body.get("rating"), str(body.get("review") or "").strip()[:20_000]
        if not re.fullmatch(r"tt\d{5,12}", imdb_id) or status not in STATUSES:
            raise ValueError("zły film albo status")
        if status == "rated":
            if isinstance(rating, bool) or not isinstance(rating, (int, float)) or rating not in range(1, 11):
                raise ValueError("ocena musi być liczbą całkowitą 1-10")
        else:
            rating = None
        row = self.model.index.get(imdb_id)
        old = self.store.state(imdb_id) or {}
        title, year = (self.model.films["title"][row], self.model.films["year"][row]) if row is not None else (
            old.get("title"), old.get("year"))
        guess = self.guess(imdb_id) if old.get("status") != "rated" else None  # model zna już tę ocenę
        event = self.store.add(imdb_id, status, rating, review, title, year)
        self.after_change()
        return {"event": event, "guess": guess}

    def undo(self, body):
        done = self.store.undo(body.get("event"))
        self.after_change()
        return {"ok": done}

    def after_change(self):
        self.export_csv()
        self.wake.set()

    def status(self):
        counts = {s: 0 for s in STATUSES}
        for s in self.store.states().values():
            counts[s["status"]] += 1
        return {"counts": counts, "waiting": self.store.query("SELECT COUNT(*) AS n FROM outbox")[0]["n"],
                "plex_error": self.plex_error}

    def listing(self, status):
        states, *_ = self.refresh()
        out = []
        for i, s in states.items():
            if s["status"] == status:
                row = self.model.index.get(i)
                out.append({"imdb_id": i, "title": s["title"], "year": s["year"], "rating": s["rating"],
                            "review": s["review"], "predicted": self.guess(i),
                            "runtime": self.model.films["runtime"][row] if row is not None else None})
        if status == "watchlist":
            out.sort(key=lambda f: -(f["predicted"] or 0))
        return out

    def dem_list(self):
        out = []
        for i, rating in self.dem.items():
            row = self.model.index.get(i)
            films = self.model.films
            out.append({"imdb_id": i, "rating": rating, "predicted": None, "rated_at": self.dem_dates.get(i),
                        "title": self.polish(row) if row is not None else i,
                        "year": films["year"][row] if row is not None else None,
                        "runtime": films["runtime"][row] if row is not None else None})
        return sorted(out, key=lambda f: -f["rating"])

    def award_list(self, name):
        """Filmy z jednej listy nagród, z Twoją oceną, jeśli ją masz."""
        states, films, out = self.store.states(), self.model.films, []
        for a in self.awards:
            if a["list"] != name:
                continue
            i = a["imdb_id"]
            row, state = self.model.index.get(i), states.get(i, {})
            out.append({"imdb_id": i, "award_year": int(a["year"]), "wins": int(a["wins"]),
                        "nominations": int(a["nominations"]), "status": state.get("status"),
                        "rating": state.get("rating"),
                        "title": self.polish(row) if row is not None else a["title"],
                        "year": films["year"][row] if row is not None else None,
                        "runtime": films["runtime"][row] if row is not None else None})
        return out

    @cached_property
    def filmography(self):
        """Reżyser -> wiersze jego filmów, od najpopularniejszych reżyserów."""
        films = self.model.films.with_row_index("row").drop_nulls("director")
        top = (films.with_columns(pl.col("director").str.split(", ")).explode("director")
               .group_by("director").agg("row", pl.col("votes").sum()).sort("votes", "director", descending=[True, False]))
        return dict(zip(top["director"], top["row"].to_list()))

    def directors(self):
        """Przypięci (alfabetycznie) i popularni."""
        pinned = [r["director"] for r in self.store.query("SELECT director FROM pins ORDER BY director")]
        popular = [n for n, rows in self.filmography.items() if len(rows) >= 4][:DIRECTORS]
        return {"pinned": pinned, "popular": [n for n in popular if n not in pinned]}

    def pin(self, body):
        name = body.get("director")
        if name not in self.filmography:
            raise ValueError("nie ma takiego reżysera")
        sql = "INSERT OR IGNORE INTO pins VALUES(?)" if body.get("pinned") else "DELETE FROM pins WHERE director = ?"
        self.store.query(sql, name)
        return self.directors()

    def director_list(self, query):
        return self.entries(self.filmography.get(parse_qs(query).get("name", [""])[0], []))

    def entries(self, rows):
        states, films, out = self.store.states(), self.model.films, []
        for row in rows:
            i = films["imdb_id"][row]
            state = states.get(i, {})
            out.append({"imdb_id": i, "title": self.polish(row), "year": films["year"][row],
                        "runtime": films["runtime"][row], "imdb": round(films["avg"][row], 1),
                        "status": state.get("status"), "rating": state.get("rating")})
        return out

    @cached_property
    def titles(self):
        """(wiersz, tytuły i rok do przeszukania), od najpopularniejszych filmów."""
        films = self.model.films
        order = np.argsort(-films["votes"].to_numpy(), kind="stable")
        names, years = list(zip(films["title"], films["original"])), films["year"]
        return [(int(i), fold(f"{self.polish(int(i))} {names[i][0]} {names[i][1] or ''} {years[int(i)]}")) for i in order]

    def search(self, query):
        """Filmy, których tytuł (polski, angielski lub oryginalny) albo rok zawiera wszystkie wpisane słowa."""
        words = fold(parse_qs(query).get("q", [""])[0]).split()
        found = (row for row, text in self.titles if all(w in text for w in words))
        return self.entries(islice(found, SEARCH_FILMS if words else 0))

    def tag_list(self):
        return sorted(str(t) for t in self.model.tag_names)

    def mood_list(self, query):
        """Najpopularniejsze filmy z tagiem. Próg 0,7, a dla rzadkich tagów 0,5 (tak jak na karcie)."""
        tag = parse_qs(query).get("tag", [""])[0]
        column = np.flatnonzero(self.model.tag_names == tag)
        if not column.size:
            return []
        rows = np.flatnonzero(self.model.tag_row >= 0)
        relevance = self.model.tag_matrix[self.model.tag_row[rows], column[0]]
        found = rows[relevance >= 0.7]
        if len(found) < 20:
            found = rows[relevance >= 0.5]
        votes = self.model.films["votes"].to_numpy()[found]
        return self.entries(int(r) for r in found[np.argsort(-votes, kind="stable")][:MOOD_FILMS])

    def polish(self, row):
        imdb_id = self.model.films["imdb_id"][row]
        return self.filmweb.get(imdb_id, {}).get("title_pl") or self.model.films["title"][row]

    def recommended(self, query=""):
        """Polecenia z naszego modelu (recommend.py). Plex nie ma na nie wpływu."""
        q = {k: v[0] for k, v in parse_qs(query or "").items()}
        number = lambda name: int(q[name]) if q.get(name) else None  # zła liczba = ValueError = 400
        films, n = self.model.films, min(number("n") or 24, 120)
        allowed = filter_films(films, [q["genre"]] if q.get("genre") else [], runtime=(None, number("max_runtime")),
                               year=(number("min_year"), number("max_year")))
        states, rows, ratings, wanted = self.refresh()
        if not len(rows):
            return {"ratings": 0, "items": []}
        exclude = [self.model.index[i] for i, s in states.items() if s["status"] != "skip" and i in self.model.index]
        picked = self.model.recommend(rows, ratings, exclude, allowed, n, q.get("explore") != "0", wanted)
        return {"ratings": len(rows), "taste": len(rows) >= MIN_RATINGS_FOR_TASTE, "items": [
            {"imdb_id": films["imdb_id"][i], "title": self.polish(i), "year": films["year"][i],
             "runtime": films["runtime"][i], "predicted": round(p, 1), "experiment": fresh,
             "tags": self.model.tags(i, self.tag_weights, 5),
             "because": [self.polish(j) for j in self.model.because(i, rows, ratings)]} for i, p, fresh in picked]}


def make_handler(app):
    film_id = r"(tt\d{5,12})"
    gets = [(r"/api/queue", lambda: app.queue()), (r"/api/status", lambda: app.status()),
            (r"/api/recommended(?:\?(.*))?", lambda q: app.recommended(q)),
            (r"/api/list/dem", lambda: app.dem_list()),
            (r"/api/tags", lambda: app.tag_list()), (r"/api/search\?(.*)", lambda q: app.search(q)),
            (r"/api/mood\?(.*)", lambda q: app.mood_list(q)),
            (r"/api/directors", lambda: app.directors()), (r"/api/director\?(.*)", lambda q: app.director_list(q)),
            (r"/api/awards/(oscar|cannes|annie)", lambda n: app.award_list(n)), (r"/api/list/(rated|watchlist|no)", lambda s: app.listing(s)),
            (rf"/api/film/{film_id}", lambda i: app.film(i)), (rf"/api/scenes/{film_id}", lambda i: app.scenes(i))]
    posts = {"/api/decide": app.decide, "/api/undo": app.undo, "/api/pin": app.pin}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json; charset=utf-8"):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def run(self, action, *args):
            try:
                self.reply(200, action(*args))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError as error:
                self.reply(400, {"error": str(error)})
            except OSError as error:
                app.note(error)
                self.reply(502, {"error": app.plex_error})
            except Exception:
                traceback.print_exc()
                self.reply(500, {"error": "błąd aplikacji, szczegóły w terminalu"})

        def allowed(self):
            # Obca strona otwarta w przeglądarce nie może czytać ani zmieniać ocen (DNS rebinding, CSRF).
            port = self.server.server_port
            extra = os.environ.get("APP_HOSTS", "").split(",")  # np. adres serwera w sieci domowej (Docker)
            if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}", *filter(None, extra)):
                return True
            self.reply(403, {"error": "niedozwolony adres"})

        def do_GET(self):
            if not self.allowed():
                return
            if self.path == "/":
                return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            for pattern, action in gets:
                if match := re.fullmatch(pattern, self.path):
                    return self.run(action, *match.groups())
            self.reply(404, {"error": "nie ma takiej strony"})

        def do_POST(self):
            if not self.allowed():
                return
            size = int(self.headers.get("Content-Length") or 0)
            if self.headers.get("Content-Type") != "application/json" or not 0 < size < 200_000:
                return self.reply(415, {"error": "oczekiwano JSON"})
            try:
                body = json.loads(self.rfile.read(size))
            except ValueError:
                return self.reply(400, {"error": "zły JSON"})
            if self.path not in posts or not isinstance(body, dict):
                return self.reply(404, {"error": "nie ma takiej akcji"})
            self.run(posts[self.path], body)

        def log_message(self, *args):
            pass

    return Handler


def main():
    app = App(rate_plex.get_token(), Model(), Store(DATA / "app.db"))
    server = ThreadingHTTPServer((os.environ.get("BIND", "127.0.0.1"), PORT), make_handler(app))

    def load():
        try:
            app.import_plex()
        except Exception as error:  # bez Plexa aplikacja nadal działa na lokalnych danych
            app.note(error)
            print("Import z Plexa nieudany:", error, file=sys.stderr)

    first_run = not app.store.query("SELECT 1 FROM events LIMIT 1")
    if first_run:
        print("Pierwsze uruchomienie: pobieram oceny i watchlistę z Plexa...", flush=True)
        load()
    threading.Thread(target=lambda: (first_run or load(), app.worker()), daemon=True).start()
    ThreadPoolExecutor(4).map(app.film, app.queue(6))  # rozgrzewa pierwsze karty
    url = f"http://127.0.0.1:{PORT}"
    print("Aplikacja działa:", url, "(Ctrl+C kończy)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
