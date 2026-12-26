"""python test_movies.py (nie wymaga pobranych danych)"""
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import polars as pl
import scipy.sparse as sp

import app
import awards
import export_plex
import rate_plex
from prepare import train_ease
from recommend import DEM_LIMIT, DEM_WEIGHT, WANTED_WEIGHT, Model, filter_films, load_ratings, wanted_rows

FILMS = [
    {"title": "Skazani na Shawshank", "originalTitle": "The Shawshank Redemption", "year": 1994, "userRating": 9.0,
     "lastRatedAt": 1700000000, "viewCount": 2, "Guid": [{"id": "tmdb://278"}, {"id": "imdb://tt0111161"}]},
    {"title": "Alien", "year": 1979, "guid": "com.plexapp.agents.imdb://tt0078748?lang=en"},
    {"title": "Le fabuleux destin d'Amélie Poulain", "year": 2001, "userRating": 7.0},
]


class FakePlex(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.headers["X-Plex-Token"] == "t" and "Token" not in self.path
        url = urlparse(self.path)
        if url.path == "/library/sections":
            body = {"Directory": [{"key": "1", "type": "movie"}, {"key": "2", "type": "show"}]}
        else:
            assert url.path == "/library/sections/1/all"
            start = int(parse_qs(url.query)["X-Plex-Container-Start"][0])
            body = {"totalSize": 3, "Metadata": FILMS[start:start + 2]}  # serwer tnie stronę do 2
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"MediaContainer": body}).encode())

    def log_message(self, *args):
        pass


def test_plex_to_ratings():
    server = HTTPServer(("127.0.0.1", 0), FakePlex)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rows = export_plex.export(f"http://127.0.0.1:{server.server_port}/", "t")
    server.shutdown()
    assert [r["imdb_id"] for r in rows] == ["tt0111161", "tt0078748", ""]
    rows.append({**rows[0], "rating": "", "rated_at": ""})  # druga kopia bez oceny nie może skasować oceny
    films = pl.DataFrame({
        "imdb_id": ["tt0111161", "tt0211915", "tt0078748"], "title": ["The Shawshank Redemption", "Amélie", "Alien"],
        "original": ["The Shawshank Redemption", "Le fabuleux destin d'Amélie Poulain", "Alien"],
        "year": pl.Series([1994, 2001, 1979], dtype=pl.Int32), "votes": [3, 2, 1]})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "r.csv"
        pl.DataFrame({k: [str(r[k]) for r in rows] for k in export_plex.FIELDS}).write_csv(path)
        got = {r["row"]: (r["rating"], r["watched"]) for r in load_ratings(films, [path]).to_dicts()}
    assert got == {0: (9.0, 1), 1: (7.0, 0), 2: (None, 0)}, got


def test_ease():
    # dwie grupy widzów: filmy 0-2 i 3-5
    x = np.zeros((40, 6), np.float32)
    x[:20, :3] = x[20:, 3:] = 1
    x[0, 2] = x[21, 4] = 0
    b = train_ease(sp.csr_matrix(x), 1.0)
    assert np.all(np.diag(b) == 0)
    assert b[0, 2] > 0.1 and abs(b[0, 4]) < 0.05


def test_rate_plex():
    state = {"a": None, "b": 5}
    writes = []

    def fake(token, path, method="GET"):
        if "matches" in path:
            key = {"tt1": "a", "tt2": "b"}.get(path.split("imdb://")[1])
            return {"Metadata": [{"ratingKey": key}]} if key else {}
        if path.startswith("/actions/rate"):
            query = parse_qs(urlparse(path).query)
            writes.append(path)
            state[query["key"][0]] = float(query["rating"][0])
            return None
        return {"UserState": {"userRating": state[path.split("/")[3]]}}

    rows = [{"imdb_id": i, "rating": r} for i, r in [("tt1", "8"), ("tt2", "9"), ("tt3", "7"), ("zle", "7")]]
    real, rate_plex.call = rate_plex.call, fake
    try:
        rate_plex.sync("t", rows)
        assert not writes  # podgląd niczego nie zapisuje
        rate_plex.sync("t", rows, apply=True)
        assert state == {"a": 8, "b": 5}, state  # istniejąca ocena zostaje
        rate_plex.sync("t", rows, apply=True, overwrite=True)
        assert state == {"a": 8, "b": 9} and len(writes) == 2, (state, writes)
    finally:
        rate_plex.call = real


def test_cloud_ratings():
    def node(key, user, date):
        return {"date": date, "userV2": {"id": user}, "metadataItem": {"id": key, "type": "MOVIE"}}

    pages = [[node("a", "ja", "2026-01-02T00:00:00.000Z"), node("a", "ja", "2026-01-01T00:00:00.000Z"),
              node("x", "znajomy", "2026-01-01T00:00:00.000Z")], [node("b", "ja", "2026-01-01T00:00:00.000Z")]]

    def fake_json(token, url, body=None):
        if body is None:
            return {"uuid": "ja"}
        i = int(body["variables"]["after"] or 0)
        return {"data": {"activityFeed": {"nodes": pages[i],
                                          "pageInfo": {"endCursor": "1", "hasNextPage": i == 0}}}}

    def fake_call(token, path, method="GET"):
        if path.endswith("/userState"):
            return {"UserState": {"userRating": 7} if "/a/" in path else {}}  # ocena b skasowana
        return {"Metadata": [{"title": "A", "year": 2000, "Guid": [{"id": "imdb://tt1"}]}]}

    real = export_plex.fetch_json, rate_plex.call
    export_plex.fetch_json, rate_plex.call = fake_json, fake_call
    try:
        got = export_plex.cloud("t")
    finally:
        export_plex.fetch_json, rate_plex.call = real
    assert got == [{"imdb_id": "tt1", "title": "A", "year": 2000, "rating": 7, "rated_at": 1767312000,
                    "watched": ""}], got


def test_filters():
    films = pl.DataFrame({"genres": [["Comedy"], ["Drama", "Comedy"], ["Drama"], ["Comedy"]],
                          "runtime": [90, 130, 95, None], "year": [1999, 2005, 2010, 2020]})
    assert filter_films(films).tolist() == [True] * 4
    assert filter_films(films, ["comedy"], runtime=(None, 100)).tolist() == [True, False, False, False]
    assert filter_films(films, [], ["Comedy"], year=(2005, 2010)).tolist() == [False, False, True, False]
    try:
        filter_films(films, ["foo"])
        assert False
    except ValueError:
        pass


def test_tag_boost():
    m = Model.__new__(Model)
    m.films = pl.DataFrame({"id": range(6)})
    m.tag_names = np.array(["noir", "slapstick"])
    #             lubiany  dobry noir  dobra komedia  słaby noir  niszowy noir  bez tagów
    m.tag_matrix = np.array([[.9, .1], [.95, .1], [.1, .9], [.9, .1], [.9, .1]])
    m.tag_row = np.array([0, 1, 2, 3, 4, -1])
    m.avg = np.array([8.0, 8.0, 8.0, 7.0, 8.0, 8.0])
    m.votes = np.array([99_999, 99_999, 99_999, 99_999, 1000, 99_999])
    weights, boost = m.tag_taste(np.array([0]), np.array([9.0]))
    assert boost[1] > 0 and not boost[2:].any(), boost
    assert m.tags(1, weights) == [{"name": "noir", "mine": True}] and m.tags(5, weights) == []


def test_watchlist_and_dem():
    m = Model.__new__(Model)
    m.films = pl.DataFrame({"id": range(4)})
    m.film_col = np.array([0, 1, 2, -1])
    m.col_film = np.array([0, 1, 2])
    m.b = np.array([[0, .1, .2], [.1, 0, .4], [.2, .4, 0]])
    alone, both = (m.ease(np.array([0]), np.array([9.0]), w) for w in ([], [1, 3]))  # 3 = spoza EASE
    assert np.allclose(alone[:3], [0, .1, .2]) and np.isnan(alone[3])
    assert np.allclose(both[:3], alone[:3] + WANTED_WEIGHT * m.b[1])

    m.dem = np.array([0.0] * 99 + [-9.0])  # skrajna ocena Dema ma ograniczony wpływ
    bonus = m.dem_bonus(np.arange(100))
    assert bonus.min() == -DEM_WEIGHT * DEM_LIMIT and m.dem_bonus(np.array([], int)).size == 0
    m.dem = np.zeros(4)  # brak dem.csv = brak wpływu
    assert not m.dem_bonus(np.arange(4)).any()

    films = pl.DataFrame({"imdb_id": ["tt1", "tt2", "tt3"], "title": ["A", "B", "C"], "original": ["A", "B", "C"],
                          "year": [2000] * 3, "votes": [1] * 3}, schema_overrides={"year": pl.Int32})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "app.csv"
        path.write_text("imdb_id,rating,watched,watchlist\ntt1,8,,\ntt2,,,1\ntt3,,1,1\n")
        history = load_ratings(films, [path])
    assert wanted_rows(history).tolist() == [1] and not history.filter(pl.col("row") == 1)["in_plex"][0]


def test_only_fresh_films():
    """Gdy filtry zostawiają same nowości (np. --in-plex), lista nie może być pusta."""
    m = Model.__new__(Model)
    m.films = pl.DataFrame({"year": [2000, 2025, 2025]})
    m.avg = m.weighted = np.array([8.0, 7.0, 7.5])
    m.votes = np.array([9000] * 3)
    m.content, m.dem = np.eye(3), np.zeros(3)
    m.rank = lambda *_: (np.array([], int), np.array([]), m.avg.copy(), np.array([True, False, False]))
    pick = lambda explore: m.recommend(np.array([0]), np.array([8.0]), [0], np.ones(3, bool), 5, explore)
    assert [(i, new) for i, _, new in pick(True)] == [(2, True), (1, True)] and pick(False) == []


def test_awards_parsing():
    page = """== Jury ==
* [[Ktoś]]
==In Competition==
Filmy o ''[[Palme d'Or]]'':
{| class="wikitable"
!Tytuł
|-
|''[[Amulet (film)|Amulet]]''
|[[Reżyser]]
|-style="background:#FFDEAD;"
|'''''[[Kronika]]'''''
|}
== Awards ==
* ''[[Inny film]]''
"""
    assert awards.competition(page) == [("Amulet (film)", "Amulet"), ("Kronika", "Kronika")]
    page = """==Winners and nominees==
! rowspan="2" | 1992
|-
| style="background:#FAEB86;" | '''''[[Bestia]]'''''
|-
|''[[Dzieci]]''
==Multiple wins and nominations==
|''[[Seria (franchise)]]''
"""
    assert [(y, f[1], won) for y, f, won in awards.annie(page)] == [(1992, "Bestia", True), (1992, "Dzieci", False)]
    header = "Ceremony\tYear\tClass\tCanonicalCategory\tFilm\tFilmId\tWinner\n"
    rows = ["1\t1927/28\tActing\tACTOR\tA|B\ttt1|tt2\tTrue", "1\t1927/28\tTitle\tBEST PICTURE\tA\ttt1\t",
            "1\t1927/28\tTitle\tSHORT FILM\tC\ttt3\t", "1\t1927/28\tSpecial\tHONORARY\tD\ttt4\tTrue"]
    got = awards.oscars(header + "\n".join(rows))
    assert {i: (f["year"], f["wins"], f["nominations"]) for i, f in got.items()} == {"tt1": (1927, 1, 2), "tt2": (1927, 1, 1)}


def test_directors():
    films = pl.DataFrame({"imdb_id": [f"tt{i}" for i in range(5)], "title": list("ABCDE"), "year": [2000] * 5,
                          "runtime": [90] * 5, "avg": [7.0] * 5, "votes": [10, 10, 10, 10, 500],
                          "director": ["X", "X", "X", "X, Y", None]})
    with tempfile.TemporaryDirectory() as tmp:
        a = app.App.__new__(app.App)
        a.model, a.store, a.filmweb = Model.__new__(Model), app.Store(Path(tmp) / "app.db"), {}
        a.model.films = films
        assert a.directors() == {"pinned": [], "popular": ["X"]}  # Y ma tylko jeden film
        assert a.pin({"director": "Y", "pinned": True}) == {"pinned": ["Y"], "popular": ["X"]}
        assert [f["title"] for f in a.director_list("name=Y")] == ["D"]
        assert a.pin({"director": "Y"})["pinned"] == []
        a.store.db.close()


def test_mood():
    with tempfile.TemporaryDirectory() as tmp:
        a = app.App.__new__(app.App)
        a.model, a.store, a.filmweb = Model.__new__(Model), app.Store(Path(tmp) / "app.db"), {}
        a.model.films = pl.DataFrame({"imdb_id": ["tt1", "tt2", "tt3"], "title": list("ABC"), "year": [2000] * 3,
                                      "runtime": [90] * 3, "avg": [7.0] * 3, "votes": [1, 9, 100]})
        a.model.tag_names, a.model.tag_row = np.array(["dark"]), np.array([0, 1, -1])
        a.model.tag_matrix = np.array([[0.9], [0.6]])
        assert [f["title"] for f in a.mood_list("tag=dark")] == ["B", "A"]  # rzadki tag: próg 0,5
        assert a.mood_list("tag=nie+ma") == []
        a.store.db.close()


def test_search():
    with tempfile.TemporaryDirectory() as tmp:
        a = app.App.__new__(app.App)
        a.model, a.store = Model.__new__(Model), app.Store(Path(tmp) / "app.db")
        a.filmweb = {"tt1": {"title_pl": "Żółć"}}
        a.model.films = pl.DataFrame({"imdb_id": ["tt1", "tt2"], "title": ["Bile", "Bile 2"], "original": ["Bile", None],
                                      "year": [2000, 2005], "runtime": [90] * 2, "avg": [7.0] * 2, "votes": [1, 9]})
        assert [f["title"] for f in a.search("q=bile")] == ["Bile 2", "Żółć"]  # popularniejszy pierwszy
        assert [f["title"] for f in a.search("q=ZOLC+2000")] == ["Żółć"]
        assert a.search("q=+") == [] and a.search("") == []
        a.store.db.close()


def test_app_sync_and_undo():
    plex = {"rating": None, "listed": False}

    def fake(token, path, method="GET", base=None):
        if "matches" in path:
            return {"Metadata": [{"ratingKey": "k"}]}
        if "actions/rate" in path:
            value = float(parse_qs(urlparse(path).query)["rating"][0])
            plex["rating"] = None if value < 0 else value
        elif "Watchlist" in path:
            plex["listed"] = "addTo" in path
        else:
            return {"UserState": {**({"userRating": plex["rating"]} if plex["rating"] else {}),
                                  **({"watchlistedAt": 1} if plex["listed"] else {})}}

    real, rate_plex.call = rate_plex.call, fake
    try:
        with tempfile.TemporaryDirectory() as tmp:
            store = app.Store(Path(tmp) / "app.db")

            def push():
                for job in store.query("SELECT * FROM outbox"):
                    app.sync_film("t", store, job)
                store.query("DELETE FROM outbox")
                return plex["rating"], plex["listed"]

            wanted = store.add("tt0000001", "watchlist")
            assert push() == (None, True)
            rated = store.add("tt0000001", "rated", 8, "recenzja")
            assert push() == (8, False)
            assert not store.undo(wanted)  # cofnąć można tylko ostatnią decyzję
            assert store.undo(rated) and push() == (None, True)  # wraca na watchlistę, ocena znika
            assert store.undo(wanted) and push() == (None, False) and store.state("tt0000001") is None
            # cofnięcie i nowa decyzja przed wysłaniem: ocena wysłana wcześniej i tak ma zniknąć
            rated = store.add("tt0000001", "rated", 5)
            push()
            store.undo(rated)
            store.add("tt0000001", "no")
            assert push() == (None, False)
            # ocena wystawiona w Plexie, o której aplikacja nie wie, nie może zostać skasowana
            plex["rating"] = 9
            store.add("tt0000001", "no")
            assert push() == (9, False)
            store.db.close()
    finally:
        rate_plex.call = real


if __name__ == "__main__":
    test_plex_to_ratings()
    test_ease()
    test_rate_plex()
    test_cloud_ratings()
    test_filters()
    test_tag_boost()
    test_watchlist_and_dem()
    test_only_fresh_films()
    test_awards_parsing()
    test_directors()
    test_mood()
    test_search()
    test_app_sync_and_undo()
    print("ok")
