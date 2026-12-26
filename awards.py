"""Buduje data/awards.csv: nominacje i nagrody Oscarów, konkurs główny w Cannes i Annie za film animowany.

python awards.py      # raz w roku, po rozdaniu nagród

Źródła: github.com/DLu/oscar_data (Oscary, z identyfikatorami IMDb) i angielska Wikipedia (Cannes, Annie);
identyfikatory IMDb dla linków z Wikipedii z Wikidanych. Filmów krótkometrażowych nie ma.
"""
import csv
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date

from recommend import DATA
from refresh_dem import to_imdb

OSCARS = "https://raw.githubusercontent.com/DLu/oscar_data/main/oscars.csv"
FIELDS = ["list", "imdb_id", "year", "wins", "nominations", "title"]
ANNIE = ["Annie Award for Best Animated Feature", "Annie Award for Best Animated Feature — Independent"]
PALME = "Palme d'Or"
AWARD = re.compile(r"(Palme|Grand Prix)")  # linki do samych nagród, nie do filmów
FILM = re.compile(r"''+\s*(?:\{\{[^{}\[]*\|)?\[\[([^\]|#]+)(?:\|([^\]]*))?\]\]")  # ''[[Artykuł|Tytuł]]''
PLAIN = re.compile(r"^[|*]\s*(?:[^|\[\n]*\|)?\s*''+([^'\[\]{}|\n]+)''", re.M)    # film bez artykułu
COMPETITION = re.compile(r"(in[- ]competition|main competition|competition|(main )?feature films?( competition)?|films in competition)", re.I)


def get(url, params=None):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "movie-lists/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))  # Wikipedia prosi o wolniej


def wiki_api(titles, **params):
    """Zapytania po 50 tytułów; zwraca kolejne odpowiedzi."""
    for i in range(0, len(titles), 50):
        yield json.loads(get("https://en.wikipedia.org/w/api.php", {
            "action": "query", "titles": "|".join(titles[i:i + 50]), "redirects": 1, "format": "json",
            "formatversion": 2, **params}))["query"]


def wikitext(titles):
    """{podany tytuł: źródło strony}, także gdy strona jest przekierowaniem."""
    out = {}
    for q in wiki_api(titles, prop="revisions", rvprop="content", rvslots="main"):
        pages = {p["title"]: p["revisions"][0]["slots"]["main"]["content"] for p in q["pages"] if "revisions" in p}
        redirected = {r["from"]: r["to"] for r in q.get("redirects", [])}
        out.update({t: pages[redirected.get(t, t)] for t in titles if redirected.get(t, t) in pages})
    return out


def imdb_ids(articles):
    """{tytuł artykułu: imdb_id} przez Wikidane."""
    items = {}
    for q in wiki_api(articles, prop="pageprops", ppprop="wikibase_item"):
        pages = {p["title"]: p.get("pageprops", {}).get("wikibase_item") for p in q["pages"]}
        renamed = {r["from"]: r["to"] for r in q.get("normalized", [])}
        redirected = {r["from"]: r["to"] for r in q.get("redirects", [])}
        for title in articles:
            name = renamed.get(title, title)
            if item := pages.get(redirected.get(name, name)):
                items[title] = item
    ids, qids = {}, sorted(set(items.values()))
    for i in range(0, len(qids), 50):
        data = json.loads(get("https://www.wikidata.org/w/api.php", {
            "action": "wbgetentities", "ids": "|".join(qids[i:i + 50]), "props": "claims", "format": "json"}))
        for qid, entity in data["entities"].items():
            for claim in entity.get("claims", {}).get("P345", []):
                value = claim["mainsnak"].get("datavalue", {}).get("value", "")
                if value.startswith("tt"):
                    ids[qid] = value
    return {title: ids[qid] for title, qid in items.items() if qid in ids}


def film_in(chunk):
    """(artykuł albo None, tytuł) pierwszego filmu w wierszu tabeli lub punkcie listy."""
    for found in FILM.finditer(chunk):
        if AWARD.match(found[1].strip()):
            continue
        return found[1].strip(), re.sub("'{2,}", "", found[2] or found[1]).strip()
    if found := PLAIN.search(chunk):
        return None, found[1].strip()


def rows_of(text):
    """Wiersze tabel i punkty list."""
    return re.split(r"\n\s*\|-|\n(?=\*)", text)


def competition(text):
    """Filmy z konkursu głównego na stronie festiwalu."""
    parts = re.split(r"^(=+)\s*(.*?)\s*=+\s*$", text, flags=re.M)  # [wstęp, poziom, nagłówek, treść, ...]
    for i in range(1, len(parts), 3):
        level, heading, body = len(parts[i]), re.sub(r"['\[\]]", "", parts[i + 1]), parts[i + 2]
        if not COMPETITION.fullmatch(heading):
            continue
        for j in range(i + 3, len(parts), 3):  # podsekcje, np. „Feature films”, bez krótkiego metrażu
            if len(parts[j]) <= level or re.search("short", parts[j + 1], re.I):
                break
            body += parts[j + 2]
        if films := [f for row in rows_of(body) if (f := film_in(row))]:
            return films
    return []


def annie(text):
    """[(rok, film, czy wygrał)] z tabeli nominowanych; zwycięzca ma żółte tło."""
    out, year = [], None
    for row in rows_of(text.split("==Winners and nominees==")[1].split("==Multiple wins")[0]):
        if header := re.search(r"^!.*?\b((?:19|20)\d\d)\b", row, re.M):
            year = int(header[1])
        if year and (film := film_in(row)):
            out.append((year, film, "FAEB86" in row.upper()))
    return out


def oscars(text):
    """{imdb_id: wpis}; liczy nominacje i wygrane filmu, bez nagród specjalnych, technicznych i krótkiego metrażu."""
    out = {}
    for r in csv.DictReader(io.StringIO(text), delimiter="\t"):
        if r["Class"] in ("SciTech", "Special") or "SHORT" in r["CanonicalCategory"]:
            continue
        for imdb_id, title in zip(r["FilmId"].split("|"), r["Film"].split("|")):
            if not imdb_id.startswith("tt"):
                continue
            film = out.setdefault(imdb_id, {"list": "oscar", "imdb_id": imdb_id, "year": int(r["Year"][:4]),
                                            "wins": 0, "nominations": 0, "title": title})
            film["nominations"] += 1
            film["wins"] += r["Winner"] == "True"
    return out


def wikipedia():
    years = [y for y in range(1946, date.today().year + 1) if y not in (1948, 1950, 2020)]  # wtedy festiwalu nie było
    pages = wikitext([f"{y} Cannes Film Festival" for y in years] + ANNIE + [PALME])
    entries = []  # (lista, rok, (artykuł, tytuł), czy wygrał)
    for year in years:
        films = competition(pages.get(f"{year} Cannes Film Festival", ""))
        if len(films) < 8:
            print(f"Cannes {year}: tylko {len(films)} filmów w konkursie, sprawdź stronę")
        entries += [("cannes", year, film, False) for film in films]
    # zwycięzcy: tabele dekad na stronie Złotej Palmy (przed „Special Palme d'Or”)
    winners, year = pages[PALME].split("== Winners ==")[1].split("=== Special Palme")[0], None
    for row in rows_of(winners):
        if header := re.search(r"^!.*?\b((?:19|20)\d\d)\b", row, re.M):
            year = int(header[1])
        if year and (film := film_in(row)):
            entries.append(("cannes", year, film, True))
    for page in ANNIE:
        entries += [("annie", year, film, won) for year, film, won in annie(pages[page])]
    return entries


def main():
    entries = wikipedia()
    ids = imdb_ids(sorted({article for _, _, (article, _), _ in entries if article}))
    unknown = [{"title": t, "originalTitle": None, "year": y, "key": (a, t)}
               for _, y, (a, t), _ in entries if a not in ids]
    by_title = {f["key"]: imdb_id for imdb_id, f in to_imdb(unknown)[0].items()}
    films, lost = oscars(get(OSCARS)), defaultdict(set)
    for name, year, (article, title), won in entries:
        imdb_id = ids.get(article) or by_title.get((article, title))
        if not imdb_id:
            lost[name].add(title)
            continue
        film = films.setdefault((name, imdb_id), {"list": name, "imdb_id": imdb_id, "year": year,
                                                  "wins": 0, "nominations": 1, "title": title})
        film["wins"] = max(film["wins"], int(won))
    for name, titles in lost.items():
        print(f"{name}: bez identyfikatora IMDb {len(titles)}, np. {sorted(titles)[:5]}")
    part = DATA / "awards.csv.part"
    with part.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        out.writerows(sorted(films.values(), key=lambda f: (f["list"], f["year"], f["imdb_id"])))
    part.replace(DATA / "awards.csv")
    for name in ("oscar", "cannes", "annie"):
        mine = [f for f in films.values() if f["list"] == name]
        print(f"{name}: {len(mine)} filmów, nagrodzonych {sum(f['wins'] > 0 for f in mine)}, "
              f"lata {min(f['year'] for f in mine)}-{max(f['year'] for f in mine)}")


if __name__ == "__main__":
    main()
