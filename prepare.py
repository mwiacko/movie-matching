"""Pobiera zbiory i buduje model. Pierwszy raz: kilka minut. Potem `prepare.py --refresh` odświeża samo IMDb (nowości)."""
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

DATA = Path(__file__).parent / "data"
RAW = DATA / "raw"
ML = "https://files.grouplens.org/datasets/movielens/"
IMDB = "https://datasets.imdbws.com/"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"

MIN_VOTES = 1000     # poniżej tylu głosów średnia IMDb to szum
EASE_ITEMS = 10_000  # ponytail: macierz n×n w RAM (~2 GB przy budowie); więcej filmów = więcej RAM
EASE_L2 = 500.0
HOLDOUT = 200        # co 200. użytkownik MovieLens nie trafia do treningu, służy do evaluate.py


def fetch(url, force=False):
    path = RAW / url.rsplit("/", 1)[1]
    if force or not path.exists():
        print("pobieram", path.name, flush=True)
        part = path.with_name(path.name + ".part")
        subprocess.run(["curl", "-fL", "--retry", "3", "-#", "-o", part, url], check=True)
        part.replace(path)
    return path


def imdb(name, columns, force):
    return pl.read_csv(fetch(f"{IMDB}{name}.tsv.gz", force), separator="\t", quote_char=None,
                       null_values="\\N", columns=columns, infer_schema=False)


def build_catalog(force=False):
    ratings = imdb("title.ratings", None, force).select(
        "tconst", avg=pl.col("averageRating").cast(pl.Float32), votes=pl.col("numVotes").cast(pl.Int32)
    ).filter(pl.col("votes") >= MIN_VOTES)
    basics = imdb("title.basics", ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult",
                                   "startYear", "runtimeMinutes", "genres"], force)
    films = basics.filter(pl.col("titleType").is_in(["movie", "tvMovie"]), pl.col("isAdult") == "0").select(
        "tconst", title="primaryTitle", original="originalTitle",
        year=pl.col("startYear").cast(pl.Int32), runtime=pl.col("runtimeMinutes").cast(pl.Int32),
        genres=pl.col("genres").fill_null("").str.split(","),
    ).join(ratings, on="tconst").drop_nulls("year")
    del basics
    crew = imdb("title.crew", None, force).join(films.select("tconst"), on="tconst", how="semi").select(
        "tconst", directors=pl.col("directors").fill_null("").str.split(","),
        writers=pl.col("writers").fill_null("").str.split(","))
    ids = crew.select(pl.col("directors").explode()).unique()
    names = imdb("name.basics", ["nconst", "primaryName"], force).join(
        ids, left_on="nconst", right_on="directors", how="semi")
    director = crew.select("tconst", nconst="directors").explode("nconst").join(names, on="nconst").group_by(
        "tconst", maintain_order=True).agg(director=pl.col("primaryName").str.join(", "))
    crew = crew.select("tconst", creators=pl.concat_list("directors", "writers").list.unique().list.set_difference([""]))
    films = films.join(crew, on="tconst", how="left").join(director, on="tconst", how="left")
    films = films.rename({"tconst": "imdb_id"}).sort("votes", descending=True)
    films.write_parquet(DATA / "catalog.parquet")
    print("katalog:", films.height, "filmów")


def unzip(archive, *names):
    out = []
    with zipfile.ZipFile(archive) as z:
        for name in names:
            path = RAW / f"{archive.stem}-{Path(name).name}"
            if not path.exists():
                part = path.with_name(path.name + ".part")
                with z.open(name) as src, open(part, "wb") as dst:
                    while chunk := src.read(1 << 22):
                        dst.write(chunk)
                part.replace(path)
            out.append(path)
    return out


def movielens_ids(links):
    return pl.read_csv(links, schema_overrides={"imdbId": pl.String}).select("movieId", imdb_id="tt" + pl.col("imdbId"))


def build_tags():
    scores, links, names = unzip(fetch(ML + "ml-25m.zip"), "ml-25m/genome-scores.csv", "ml-25m/links.csv",
                                 "ml-25m/genome-tags.csv")
    df = pl.read_csv(scores, schema_overrides={"relevance": pl.Float32}).sort("movieId", "tagId")
    movies = df["movieId"].unique(maintain_order=True)
    matrix = df["relevance"].to_numpy().reshape(len(movies), -1)
    ids = pl.DataFrame({"movieId": movies}).join(movielens_ids(links), on="movieId", how="left", maintain_order="left")
    np.savez(DATA / "tags.npz", ids=ids["imdb_id"].to_numpy().astype("U12"), matrix=matrix,
             names=pl.read_csv(names).sort("tagId")["tag"].to_numpy().astype(str))
    print("tagi:", matrix.shape)


def norm(column):
    return pl.col(column).str.to_lowercase().str.replace_all(r"[^\p{L}\p{N}]", "")


def match_filmweb(films, fw):
    """Łączy katalog z Filmwebem po tytule i roku (±1), bo zbiór nie ma wspólnego id."""
    fw = fw.with_row_index("fw")
    titles = pl.concat([films.select("imdb_id", "year", key=norm(c)) for c in ("title", "original")]).unique()
    names = pl.concat([fw.select("fw", "votes", fw_year="year", key=norm(c)) for c in ("title_en", "title_pl")])
    return titles.join(names.drop_nulls("key").filter(pl.col("key") != "").unique(), on="key").with_columns(
        gap=(pl.col("year") - pl.col("fw_year")).abs()).filter(pl.col("gap") <= 1).sort(
        "gap", "votes", descending=[False, True]).unique("imdb_id", keep="first", maintain_order=True).unique(
        "fw", keep="first", maintain_order=True).select("imdb_id", "fw").join(fw, on="fw")


def build_filmweb():
    """Oceny Filmwebu (marzec 2024, filmy do 2023) i polskie opisy z Kaggle. Tylko do wyświetlania w aplikacji."""
    films = pl.read_parquet(DATA / "catalog.parquet")
    with zipfile.ZipFile(fetch(KAGGLE + "jacobsoftware/filmweb-films-by-year")) as z:
        raw = pl.read_csv(z.read("filmweb_1939_2023.csv"), infer_schema=False)
    fw = raw.select(title_pl="film_title", title_en="film_title_eng",
                    year=pl.col("year_production").cast(pl.Int32, strict=False),
                    rating=pl.col("rating").cast(pl.Float64, strict=False),
                    votes=pl.col("votes").cast(pl.Float64, strict=False).cast(pl.Int32)).filter(pl.col("votes") >= 50)
    out = match_filmweb(films, fw).select("imdb_id", "title_pl", "rating", "votes")
    with zipfile.ZipFile(fetch(KAGGLE + "michau96/descriptions-of-popular-movies-polish-language")) as z:
        texts = pl.concat([pl.read_csv(z.read(n), infer_schema=False).select("Original_title", "Short_description")
                           for n in sorted(z.namelist()) if n.endswith(".csv") and "cleared" not in n])
    # opisy nie mają roku: przy powtórzonym tytule wygrywa film z większą liczbą głosów
    texts = texts.select(key=norm("Original_title"), summary="Short_description").drop_nulls().unique("key", keep="last")
    texts = films.select("imdb_id", key=norm("original")).unique("key", keep="first", maintain_order=True).join(
        texts, on="key").select("imdb_id", "summary")
    out = out.join(texts, on="imdb_id", how="full", coalesce=True)
    out.write_parquet(DATA / "filmweb.parquet")
    print("Filmweb:", out["rating"].count(), "ocen,", out["summary"].count(), "opisów")


def train_ease(x, l2):
    """EASE (Steck 2019): B = I - P/diag(P), P = (XᵀX + λI)⁻¹, zero na przekątnej."""
    gram = (x.T @ x).toarray().astype(np.float64)
    gram[np.diag_indices_from(gram)] += l2
    p = cho_solve(cho_factor(gram, overwrite_a=True), np.eye(len(gram)), overwrite_b=True)
    b = -p / np.diag(p)
    np.fill_diagonal(b, 0)
    return b.astype(np.float32)


def build_ease():
    ratings_csv, links = unzip(fetch(ML + "ml-32m.zip"), "ml-32m/ratings.csv", "ml-32m/links.csv")
    ratings = pl.read_csv(ratings_csv, schema_overrides={"rating": pl.Float32}).join(movielens_ids(links), on="movieId")
    held = pl.col("userId") % HOLDOUT == 0
    ratings.filter(held).select("userId", "imdb_id", rating=pl.col("rating") * 2,
                                rated_at="timestamp").write_parquet(DATA / "holdout.parquet")
    likes = ratings.filter(~held, pl.col("rating") >= 4)
    items = likes.group_by("imdb_id").len().sort("len", "imdb_id", descending=True).head(EASE_ITEMS)["imdb_id"]
    likes = likes.join(pl.DataFrame({"imdb_id": items}).with_row_index("col"), on="imdb_id")
    x = sp.csr_matrix((np.ones(likes.height, np.float32), (likes["userId"].to_numpy(), likes["col"].to_numpy())),
                      shape=(likes["userId"].max() + 1, len(items)))
    print("trenuję EASE:", x.shape, x.nnz, "polubień", flush=True)
    np.save(DATA / "ease_items.npy", items.to_numpy().astype("U12"))
    np.save(DATA / "ease.npy", train_ease(x, EASE_L2))


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    refresh = "--refresh" in sys.argv
    build_catalog(force=refresh)
    build_filmweb()
    if not (DATA / "tags.npz").exists() or "names" not in np.load(DATA / "tags.npz"):
        build_tags()
    if not (DATA / "ease.npy").exists():
        build_ease()
    print("gotowe")
