"""Poleca filmy na podstawie data/ratings.csv.

python recommend.py -n 10 --max-runtime 100 --genre Comedy --in-plex
python recommend.py --survey     # mało ocen? oceń 40 znanych filmów
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import RidgeCV

DATA = Path(__file__).parent / "data"
CANDIDATES = 300
MIN_RATINGS_FOR_TASTE = 30
TASTE_WEIGHT = 0.5
DIVERSITY = 0.3
EXPLORE_EVERY = 5       # co piąte miejsce to eksperyment: nowość spoza MovieLens
SCHEMA = {"imdb_id": pl.String, "title": pl.String, "year": pl.Int32, "rating": pl.Float64,
          "rated_at": pl.Float64, "watched": pl.Int32}


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-9)


class Model:
    def __init__(self):
        self.films = pl.read_parquet(DATA / "catalog.parquet")
        self.index = {t: i for i, t in enumerate(self.films["imdb_id"])}
        self.avg = self.films["avg"].to_numpy().astype(np.float64)
        self.votes = self.films["votes"].to_numpy()
        # średnia ściągnięta do 6,5 przy małej liczbie głosów (świeże filmy miewają po 9,7 z kilku tysięcy)
        self.weighted = (self.votes * self.avg + 25_000 * 6.5) / (self.votes + 25_000)
        self.creators = self.films["creators"].fill_null([]).to_list()
        items = np.load(DATA / "ease_items.npy")
        self.b = np.load(DATA / "ease.npy", mmap_mode="r")
        self.col_film = np.array([self.index.get(t, -1) for t in items])  # kolumna EASE -> wiersz katalogu
        self.film_col = np.full(self.films.height, -1)
        known = self.col_film >= 0
        self.film_col[self.col_film[known]] = np.flatnonzero(known)
        self.content = self._content()

    def _content(self):
        """Cechy treści: gatunki + tagi. Każdy blok ma średnią normę wiersza ok. 1."""
        lists = self.films["genres"].to_list()
        names = sorted({g for gs in lists for g in gs if g})
        genres = np.array([[g in gs for g in names] for gs in lists], np.float32)
        genres -= genres.mean(0)
        z = np.load(DATA / "tags.npz")
        rows = np.array([self.index.get(t, -1) for t in z["ids"]])
        tags = z["matrix"] - z["matrix"].mean(0)
        tags /= np.sqrt((tags ** 2).sum(1).mean())
        full = np.zeros((self.films.height, tags.shape[1]), np.float32)  # brak tagów = zera = film przeciętny
        full[rows[rows >= 0]] = tags[rows >= 0]
        return np.hstack([genres, full])

    def ease(self, rows, ratings):
        """Wynik EASE dla każdego filmu; NaN = film spoza modelu (np. nowość)."""
        liked = rows[ratings >= ratings.mean()] if len(rows) else rows
        cols = self.film_col[liked]
        score = np.asarray(self.b[np.sort(cols[cols >= 0])]).sum(0)
        out = np.full(self.films.height, np.nan)
        known = self.col_film >= 0
        out[self.col_film[known]] = score[known]
        return out

    def taste(self, rows, ratings):
        """Przewidywane odchylenie Twojej oceny od średniej IMDb; zera, gdy ocen jest za mało."""
        if len(rows) < MIN_RATINGS_FOR_TASTE:
            return np.zeros(self.films.height)
        counts = {}
        for r in rows:
            for c in self.creators[r]:
                counts[c] = counts.get(c, 0) + 1
        repeated = {c: i for i, c in enumerate(c for c, n in counts.items() if n > 1)}
        people = np.zeros((self.films.height, len(repeated)), np.float32)
        for r, cs in enumerate(self.creators):
            for c in cs:
                if c in repeated:
                    people[r, repeated[c]] = 0.5
        numeric = np.column_stack([
            zscore(self.avg), zscore(np.log(self.votes)),
            zscore(self.films["year"].to_numpy().astype(float)),
            zscore(self.films["runtime"].fill_null(100).clip(40, 240).to_numpy().astype(float))]) * 0.5
        x = np.hstack([self.content, people, numeric.astype(np.float32)])
        ridge = RidgeCV(alphas=np.logspace(-1, 3, 13)).fit(x[rows], ratings - self.avg[rows])
        return ridge.predict(x)

    def rank(self, rows, ratings, ok):
        """300 kandydatów z EASE i ich wynik po uwzględnieniu gustu, plus przewidywane oceny i maska znanych EASE."""
        ease = self.ease(rows, ratings)
        predicted = np.clip(self.avg + self.taste(rows, ratings), 0, 10)
        pool = np.flatnonzero(ok & ~np.isnan(ease))
        pool = pool[np.argsort(-ease[pool])[:CANDIDATES]]
        score = zscore(ease[pool]) + TASTE_WEIGHT * zscore(predicted[pool]) if len(pool) else ease[pool]
        return pool, score, predicted, ~np.isnan(ease)

    def recommend(self, rows, ratings, exclude, allowed, n, explore=True):
        """Zwraca [(wiersz, przewidywana ocena, czy eksperyment)]."""
        ok = allowed.copy()
        ok[exclude] = False
        pool, score, predicted, known = self.rank(rows, ratings, ok)
        # Nowości: EASE ich nie zna, więc liczy się treść, twórcy i ostrożna średnia IMDb.
        fresh = np.flatnonzero(ok & ~known & (self.films["year"].to_numpy() >= 2023) & (self.votes >= 5000))
        predicted[fresh] += self.weighted[fresh] - self.avg[fresh]
        profile = self.content[rows].T @ (ratings - ratings.mean())
        fresh_score = zscore(predicted[fresh]) + 0.5 * zscore(self.content[fresh] @ profile) if len(fresh) else fresh

        unit = self.content / (np.linalg.norm(self.content, axis=1, keepdims=True) + 1e-9)
        chosen = []
        for slot in range(1, n + 1):
            is_fresh = explore and slot % EXPLORE_EVERY == 0 and len(fresh) > 0
            if not is_fresh and not len(pool):
                break
            films, base = (fresh, fresh_score) if is_fresh else (pool, score)
            penalty = 0
            if chosen:  # MMR: kara za podobieństwo do najbliższego już wybranego
                penalty = (unit[films] @ unit[[c[0] for c in chosen]].T).max(1)
            best = int(np.argmax((1 - DIVERSITY) * base - DIVERSITY * 3 * penalty))
            chosen.append((int(films[best]), float(predicted[films[best]]), is_fresh))
            if is_fresh:
                fresh, fresh_score = np.delete(fresh, best), np.delete(fresh_score, best)
            else:
                pool, score = np.delete(pool, best), np.delete(score, best)
        return chosen

    def because(self, film, rows, ratings, k=2):
        """Wiersze lubianych filmów, które najbardziej wpłynęły na polecenie (EASE) albo są najbardziej podobne (nowości)."""
        liked = rows[ratings >= ratings.mean()]
        col = self.film_col[film]
        if col >= 0:
            liked = liked[self.film_col[liked] >= 0]
            weight = np.asarray(self.b[self.film_col[liked], col])
        else:
            weight = self.content[liked] @ self.content[film]
        top = np.argsort(-weight)[:k]
        return [int(liked[i]) for i in top if weight[i] > 0]


def filter_films(films, genres=(), no_genres=(), **ranges):
    """Maska filmów spełniających filtry. ranges: kolumna=(od, do), None = bez granicy."""
    known = {g.lower(): g for gs in films["genres"] for g in gs if g}
    unknown = [g for g in [*genres, *no_genres] if g.lower() not in known]
    if unknown:
        raise ValueError(f"Nieznany gatunek {unknown}. Dostępne: {', '.join(sorted(known.values()))}")
    ok = pl.repeat(True, pl.len())
    for column, (low, high) in ranges.items():
        if low is not None:
            ok &= pl.col(column) >= low
        if high is not None:
            ok &= pl.col(column) <= high
    for g in genres:
        ok &= pl.col("genres").list.contains(known[g.lower()])
    for g in no_genres:
        ok &= ~pl.col("genres").list.contains(known[g.lower()])
    return films.select(ok.fill_null(False).alias("ok"))["ok"].to_numpy().copy()


def load_ratings(films, paths):
    """CSV -> kolumny row, rating, rated_at. Bez imdb_id dopasowuje po tytule (też oryginalnym) i roku."""
    frames = []
    for path in paths:
        df = pl.read_csv(path, infer_schema=False)
        if "rating" not in df.columns or not {"imdb_id", "title"} & set(df.columns):
            sys.exit(f"{path}: potrzebne kolumny rating oraz imdb_id albo title+year")
        frames.append(df.select(
            (pl.col(c).str.strip_chars().replace("", None).cast(t) if c in df.columns else pl.lit(None, t)).alias(c)
            for c, t in SCHEMA.items()))
    df = pl.concat(frames)
    bad = df.filter(~pl.col("rating").is_between(0, 10))
    if bad.height:
        sys.exit(f"Oceny poza skalą 0-10: {bad['rating'].to_list()[:5]}")
    key = lambda c: pl.col(c).str.to_lowercase().str.replace_all(r"[^\p{L}\p{N}]", "")
    ids = films.with_row_index("row")
    titles = pl.concat([ids.select("row", "year", "votes", key=key(c)) for c in ("title", "original")]).sort(
        "votes", descending=True).unique(["key", "year"], keep="first", maintain_order=True).select(
        "key", "year", by_title=pl.col("row"))
    df = df.with_columns(key=key("title")).join(ids.select("imdb_id", "row"), on="imdb_id", how="left").join(
        titles, on=["key", "year"], how="left")
    df = df.with_columns(row=pl.when(pl.col("imdb_id").is_null()).then("by_title").otherwise("row"))
    lost = df.filter(pl.col("row").is_null(), pl.col("rating").is_not_null())
    if lost.height:
        print(f"Pominięte oceny ({lost.height}) spoza katalogu, np.: {lost.select(pl.coalesce('title', 'imdb_id')).to_series().to_list()[:5]}", file=sys.stderr)
    # Ten sam film dwa razy (np. wersja 4K): zostaje najnowsza ocena, a „obejrzany” z którejkolwiek kopii.
    return df.drop_nulls("row").sort("rated_at", nulls_last=False, maintain_order=True).group_by(
        "row", maintain_order=True).agg(pl.col("rating").drop_nulls().last(), pl.col("rated_at").drop_nulls().last(),
                                        pl.col("watched").max().fill_null(0),
                                        in_plex=pl.col("watched").is_not_null().any())


def survey(model, seen, path):
    """40 popularnych, różnych od siebie filmów; dopisuje oceny do osobnego CSV, żeby eksport ich nie skasował."""
    allowed = model.votes >= 200_000
    pool = np.setdiff1d(np.flatnonzero(allowed), seen)
    unit = model.content / (np.linalg.norm(model.content, axis=1, keepdims=True) + 1e-9)
    picks, nearest = [], np.zeros(len(pool))
    for _ in range(min(40, len(pool))):
        best = int(np.argmax(np.log(model.votes[pool]) - 3 * nearest))
        picks.append(int(pool[best]))
        nearest = np.maximum(nearest, unit[pool] @ unit[pool[best]])
        nearest[best] = np.inf
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["imdb_id", "title", "year", "rating"])
        print("Ocena 1-10, Enter = nie widziałem/am, q = koniec")
        for i in picks:
            film = model.films.row(i, named=True)
            while True:
                answer = input(f"{film['title']} ({film['year']}): ").strip().replace(",", ".")
                if answer in ("", "q"):
                    break
                try:
                    if 1 <= float(answer) <= 10:
                        writer.writerow([film["imdb_id"], film["title"], film["year"], answer])
                        f.flush()
                        break
                except ValueError:
                    pass
                print("  liczba od 1 do 10")
            if answer == "q":
                break


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ratings", type=Path, default=DATA / "ratings.csv")
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--max-runtime", type=int)
    p.add_argument("--min-runtime", type=int)
    p.add_argument("--min-year", type=int)
    p.add_argument("--max-year", type=int)
    p.add_argument("--min-imdb", type=float)
    p.add_argument("--genre", action="append", default=[], help="wymagany gatunek IMDb po angielsku, można powtarzać")
    p.add_argument("--no-genre", action="append", default=[], help="wykluczony gatunek")
    p.add_argument("--in-plex", action="store_true", help="tylko nieobejrzane filmy z Twojej biblioteki")
    p.add_argument("--no-explore", action="store_true", help="bez miejsc na eksperyment")
    p.add_argument("--json", action="store_true")
    p.add_argument("--survey", action="store_true", help="ankieta: oceń 40 znanych filmów")
    a = p.parse_args()

    model = Model()
    films, survey_csv = model.films, DATA / "survey.csv"
    paths = [path for path in (survey_csv, a.ratings, DATA / "app.csv") if path.exists()]
    history = load_ratings(films, paths) if paths else None
    if a.survey:
        return survey(model, [] if history is None else history["row"].to_numpy(), survey_csv)
    if history is None or not history["rating"].count():
        sys.exit("Brak ocen. Uruchom export_plex.py albo recommend.py --survey.")

    try:
        allowed = filter_films(films, a.genre, a.no_genre, runtime=(a.min_runtime, a.max_runtime),
                               year=(a.min_year, a.max_year), avg=(a.min_imdb, None))
    except ValueError as error:
        sys.exit(str(error))
    if a.in_plex:
        owned = np.zeros(len(allowed), bool)
        owned[history.filter("in_plex")["row"].to_numpy()] = True
        allowed &= owned

    rated = history.drop_nulls("rating")
    rows, ratings = rated["row"].to_numpy().astype(int), rated["rating"].to_numpy()
    seen = history.filter((pl.col("watched") > 0) | pl.col("rating").is_not_null())["row"].to_numpy()
    if len(rows) < MIN_RATINGS_FOR_TASTE:
        print(f"Tylko {len(rows)} ocen: działa sam EASE. Dołóż oceny przez --survey.", file=sys.stderr)
    out = []
    for film, predicted, fresh in model.recommend(rows, ratings, seen, allowed, a.n, not a.no_explore):
        f = films.row(film, named=True)
        out.append({"imdb_id": f["imdb_id"], "title": f["title"], "year": f["year"], "runtime": f["runtime"],
                    "genres": f["genres"], "director": f["director"], "imdb": round(f["avg"], 1),
                    "predicted": round(predicted, 1), "experiment": fresh,
                    "because": [films["title"][i] for i in model.because(film, rows, ratings)]})
    if a.json:
        return print(json.dumps(out, ensure_ascii=False, indent=1))
    if not out:
        print("Nic nie pasuje do tych filtrów.")
    for i, f in enumerate(out, 1):
        print(f"{i:2}. {f['title']} ({f['year']}), {f['runtime'] or '?'} min, {'/'.join(f['genres'])}, "
              f"reż. {f['director'] or '?'}\n    IMDb {f['imdb']}, dla Ciebie ok. {f['predicted']}"
              f"{', EKSPERYMENT' if f['experiment'] else ''}"
              f"{'. Bo: ' + ', '.join(f['because']) if f['because'] else ''}")


if __name__ == "__main__":
    main()
