"""Ukrywa 20% najnowszych ocen i sprawdza, czy model je znajdzie lepiej niż prosta lista.

python evaluate.py               # na Twoich ocenach
python evaluate.py --movielens   # na użytkownikach MovieLens, których nie było w treningu
"""
import sys

import numpy as np
import polars as pl

from recommend import DATA, Model, load_ratings


def genre_baseline(model, rows, ratings):
    """„Najwyżej oceniane w moich gatunkach”: średnia ważona jak w IMDb Top 250, trzy najczęściej lubiane gatunki."""
    liked = model.films[rows[ratings >= ratings.mean()]]
    top = liked.select(pl.col("genres").explode()).to_series().value_counts(sort=True)["genres"][:3].to_list()
    mine = model.films["genres"].list.set_intersection(top).list.len().fill_null(0).to_numpy() > 0
    return np.where(mine, model.weighted, -np.inf)


def auc(score, liked, rest):
    diff = score[liked][:, None] - score[rest][None]
    return ((diff > 0) + 0.5 * (diff == 0)).mean()


def evaluate(model, rows, ratings, watched=()):
    """rows/ratings od najstarszej do najnowszej. None, gdy w ukrytej części brak lubianych filmów."""
    cut = int(len(rows) * 0.8)
    train, r_train, test = rows[:cut], ratings[:cut], rows[cut:]
    is_liked = ratings[cut:] >= r_train.mean()
    liked, rest = test[is_liked], test[~is_liked]
    if not len(liked):
        return None
    ok = np.ones(model.films.height, bool)
    ok[np.setdiff1d(np.asarray(watched, int), test)] = False
    ok[train] = False

    pool, score, predicted, _ = model.rank(train, r_train, ok)
    baseline = np.where(ok, genre_baseline(model, train, r_train), -np.inf)
    ease = np.where(ok, np.nan_to_num(model.ease(train, r_train), nan=-np.inf), -np.inf)
    lists = {"lista": np.argsort(-baseline), "sam EASE": np.argsort(-ease), "EASE + gust": pool[np.argsort(-score)]}
    out = {name: [np.isin(order[:k], liked).sum() for k in (10, 50)] for name, order in lists.items()}
    order_quality = [auc(s, liked, rest) for s in (model.avg, predicted)] if len(rest) else [np.nan, np.nan]
    return out, order_quality, len(liked)


def report(results):
    results = [r for r in results if r]
    if not results:
        sys.exit("W ukrytej części nie ma lubianych filmów, za mało ocen na test.")
    print(f"Ukrytych lubianych filmów (średnio na osobę): {np.mean([r[2] for r in results]):.1f}\n")
    print(f"{'':14}trafienia w 10  w 50")
    means = {}
    for name in results[0][0]:
        means[name] = np.mean([r[0][name] for r in results], axis=0)
        print(f"{name:14}{means[name][0]:14.2f}{means[name][1]:6.2f}")
    imdb, taste = np.nanmean([r[1] for r in results], axis=0) if any(
        not np.isnan(r[1][0]) for r in results) else (np.nan, np.nan)
    print(f"\nCzy lubiany film dostaje wyższą przewidywaną ocenę niż nielubiany (50% = rzut monetą):"
          f"\n  średnia IMDb {imdb:.0%}, model gustu {taste:.0%}")
    won = means["EASE + gust"][1] > means["lista"][1]
    print("\nModel wygrywa z prostą listą." if won else "\nModel NIE wygrywa z prostą listą. Nie rozbudowuj go.")


if __name__ == "__main__":
    model = Model()
    if "--movielens" in sys.argv:
        held = pl.read_parquet(DATA / "holdout.parquet").join(
            model.films.with_row_index("row").select("row", "imdb_id"), on="imdb_id").sort("rated_at")
        users = [u for u in held.partition_by("userId", maintain_order=True) if u.height >= 100]
        users = users[120:]  # na pierwszych 120 dobrano TASTE_WEIGHT
        print(f"{len(users)} użytkowników z min. 100 ocen")
        report([evaluate(model, u["row"].to_numpy().astype(int), u["rating"].to_numpy().astype(float)) for u in users])
    else:
        paths = [p for p in (DATA / "survey.csv", DATA / "ratings.csv", DATA / "app.csv") if p.exists()]
        if not paths:
            sys.exit("Brak data/ratings.csv. Uruchom export_plex.py albo recommend.py --survey.")
        history = load_ratings(model.films, paths)
        rated = history.drop_nulls("rating")
        if rated.height < 10:
            sys.exit(f"Masz {rated.height} ocen, test ma sens od kilkudziesięciu.")
        if rated["rated_at"].null_count() > rated.height / 2:
            print("Brak dat ocen, ukrywam losowe 20% zamiast najnowszych.")
            rated = rated.sample(fraction=1, shuffle=True, seed=0)
        else:
            rated = rated.sort("rated_at", nulls_last=False)
        watched = history.filter(pl.col("watched") > 0)["row"].to_numpy()
        report([evaluate(model, rated["row"].to_numpy().astype(int), rated["rating"].to_numpy(), watched)])
