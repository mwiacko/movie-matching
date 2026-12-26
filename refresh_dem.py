"""Odświeża oceny krytyka Jakuba Dębskiego (Filmweb: dem3000) w data/dem.csv.

python refresh_dem.py

Lista ocenionych filmów jest publiczna, ale same oceny widzi tylko zalogowany znajomy. Dlatego brakujące
i zmienione oceny pobiera ego-browser (https://ego.ai), czyli przeglądarka, w której jesteś zalogowany na Filmwebie
i masz dem3000 w znajomych. Wcześniej pobrane oceny zostają w data/filmweb_dem3000.json, więc kolejny
przebieg pobiera tylko nowe. Nic nie jest wysyłane poza Filmweb, ciasteczka zostają w przeglądarce.
"""
import csv
import json
import re
import subprocess
import unicodedata
import urllib.request
from pathlib import Path

import polars as pl

DATA = Path(__file__).parent / "data"
RAW = DATA / "filmweb_dem3000.json"
USER, API = 2595124, "https://www.filmweb.pl/api/v1/"


def get(path):
    request = urllib.request.Request(API + path, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def rated_ids():
    """{id: czas oceny} z publicznej listy (100 na stronę, bez wartości ocen)."""
    out, page = {}, 1
    while chunk := get(f"user/dem3000/vote/film?page={page}"):
        out.update({film: ts for film, ts in chunk})
        page += 1
    return out


def fetch_rates(ids):
    """Oceny z zalogowanej przeglądarki: {id: ocena albo None}."""
    script = f"""
const task = await taskSpace("filmweb dem refresh");
const page = task.page("p1");
await page.goto("https://www.filmweb.pl/user/dem3000");
const out = await page.evaluate(async (ids) => {{
  const rates = {{}};
  let next = 0;
  const worker = async () => {{
    while (next < ids.length) {{
      const id = ids[next++];
      const r = await fetch("/api/v1/users/{USER}/votes/film/" + id);
      rates[id] = r.status === 200 ? (await r.json()).rate ?? null : null;
    }}
  }};
  await Promise.all(Array.from({{ length: 6 }}, worker));
  return rates;
}}, {json.dumps(ids)});
console.log("RESULT " + JSON.stringify(out));
await task.finish({{ keep: [] }});
"""
    done = subprocess.run(["ego-browser", "nodejs"], input=script, capture_output=True, text=True)
    found = re.search(r"RESULT (\{.*\})", done.stdout + done.stderr)
    if not found:
        raise SystemExit(f"ego-browser nie zwrócił ocen:\n{done.stdout[-500:]}{done.stderr[-500:]}")
    return {int(k): v for k, v in json.loads(found.group(1)).items()}


def norm(text):
    text = unicodedata.normalize("NFKD", (text or "").lower().replace("ł", "l"))
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


def to_imdb(rows):
    """Dopasowanie po tytule (polskim lub oryginalnym) i roku do katalogu. Przy remisie wygrywa film z większą liczbą głosów."""
    catalog, filmweb = pl.read_parquet(DATA / "catalog.parquet"), pl.read_parquet(DATA / "filmweb.parquet")
    index, years, votes = {}, {}, {}
    for r in catalog.iter_rows(named=True):
        years[r["imdb_id"]], votes[r["imdb_id"]] = r["year"], r["votes"] or 0
        for title in (r["title"], r["original"]):
            if title and r["year"]:
                index.setdefault((norm(title), int(r["year"])), set()).add(r["imdb_id"])
    for r in filmweb.iter_rows(named=True):
        if r["title_pl"] and years.get(r["imdb_id"]):
            index.setdefault((norm(r["title_pl"]), int(years[r["imdb_id"]])), set()).add(r["imdb_id"])
    found, missing = {}, []
    for f in rows:
        ids = set()
        for shift in (0, 1, -1):  # rok premiery bywa inny (festiwal, kino), więc dopuszczamy ±1, ale dopiero gdy dokładny nie pasuje
            for title in (f["title"], f["originalTitle"]):
                ids |= index.get((norm(title), f["year"] + shift), set()) if f["year"] else set()
            if ids:
                break
        if ids:
            found[max(ids, key=lambda i: votes.get(i, 0))] = f
        else:
            missing.append(f)
    return found, missing


def main():
    ids = rated_ids()
    old = {f["id"]: f for f in json.loads(RAW.read_text(encoding="utf-8"))} if RAW.exists() else {}
    todo = [i for i, ts in ids.items() if i not in old or old[i]["ts"] != ts]
    print(f"Ocenionych filmów: {len(ids)}, do pobrania: {len(todo)}")
    rates = fetch_rates(todo) if todo else {}
    for i in todo:
        if rates.get(i) is None:
            print(f"Brak oceny dla filmu {i}, pomijam")
            continue
        info = get(f"film/{i}/info")
        old[i] = {"id": i, "ts": ids[i], "rate": rates[i], "favorite": None, "title": info.get("title"),
                  "originalTitle": info.get("originalTitle"), "year": info.get("year")}
    rows = [old[i] for i in ids if i in old]  # filmy, którym zdjął ocenę, odpadają
    RAW.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    found, missing = to_imdb([f for f in rows if f["rate"] is not None])
    write_csv(found)
    print(f"data/dem.csv: {len(found)} filmów, bez dopasowania do katalogu: {len(missing)}")


def write_csv(found):
    """rated_at = kiedy wystawił ocenę (sekundy uniksowe; Filmweb podaje milisekundy)."""
    with (DATA / "dem.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["imdb_id", "rating", "title", "year", "rated_at"])
        writer.writerows(sorted((i, f["rate"], f["title"], f["year"], f["ts"] // 1000) for i, f in found.items()))


if __name__ == "__main__":
    main()
