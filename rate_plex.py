"""Wpisuje oceny z CSV (imdb_id, rating 1-10) na Twoje konto Plex, także dla filmów spoza biblioteki.

python rate_plex.py              # podgląd, nic nie zmienia
python rate_plex.py --apply      # zapisuje; istniejących ocen nie rusza bez --overwrite

Domyślnie czyta data/survey.csv. Token (konta): PLEX_TOKEN albo Pęk kluczy.
Nieoficjalne API chmury Plexa (akcja /actions/rate dostawcy metadanych): może przestać działać bez ostrzeżenia.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

CLOUD = "https://metadata.provider.plex.tv"
KEYCHAIN = "movie-matching-plex"


def get_token():
    """Token ze zmiennej PLEX_TOKEN albo z Pęku kluczy macOS."""
    if os.environ.get("PLEX_TOKEN"):
        return os.environ["PLEX_TOKEN"]
    try:
        found = subprocess.run(["security", "find-generic-password", "-s", KEYCHAIN, "-w"],
                               capture_output=True, text=True)
    except FileNotFoundError:  # nie macOS
        found = None
    if found and found.returncode == 0:
        return found.stdout.strip()
    sys.exit(f"Brak tokenu Plexa. Ustaw PLEX_TOKEN albo zapisz go w Pęku kluczy:\n"
             f"security add-generic-password -U -a plex -s {KEYCHAIN} -w")


def call(token, path, method="GET", base=CLOUD):
    request = urllib.request.Request(base + path, method=method, headers={
        "X-Plex-Token": token, "Accept": "application/json", "X-Plex-Client-Identifier": "movie-matching",
        "X-Plex-Language": "pl"})
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read()
    return json.loads(body)["MediaContainer"] if method == "GET" else None


def find(token, imdb_id):
    found = call(token, f"/library/metadata/matches?type=1&guid=imdb://{imdb_id}").get("Metadata", [])
    return found[0]["ratingKey"] if found else None


def user_state(token, key):
    state = call(token, f"/library/metadata/{key}/userState").get("UserState", {})
    return state[0] if isinstance(state, list) else state


def current(token, key):
    return user_state(token, key).get("userRating")


def rate(token, key, rating):
    """rating -1 kasuje ocenę. Zwraca ocenę odczytaną po zapisie."""
    call(token, f"/actions/rate?identifier=tv.plex.provider.metadata&key={key}&rating={rating:g}", "PUT")
    return current(token, key)


def sync(token, rows, apply=False, overwrite=False):
    """Zwraca [(tytuł, wynik)]."""
    out = []
    for r in rows:
        title, imdb_id = r.get("title") or r.get("imdb_id"), r.get("imdb_id", "")
        if not r.get("rating"):
            continue
        rating = float(r["rating"])
        if not (1 <= rating <= 10) or not (imdb_id.startswith("tt") and imdb_id[2:].isdigit()):
            out.append((title, "pominięty: zła ocena albo brak id IMDb"))
            continue
        try:
            key = find(token, imdb_id)
            old = current(token, key) if key else None
            if not key:
                result = "nie znaleziony w Plexie"
            elif old == rating:
                result = f"już ma {rating:g}"
            elif old is not None and not overwrite:
                result = f"zostaje {old:g} (w CSV {rating:g}, użyj --overwrite)"
            elif not apply:
                result = f"do zapisania: {rating:g}"
            else:
                new = rate(token, key, rating)
                result = f"zapisano {rating:g}" if new == rating else f"BŁĄD: po zapisie Plex pokazuje {new}"
        except OSError as error:  # błędy HTTP i sieci: jeden film nie przerywa reszty
            result = f"BŁĄD: {error}"
        out.append((title, result))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="?", type=Path, default=Path(__file__).parent / "data" / "survey.csv")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    token = get_token()
    if not a.csv.exists():
        sys.exit(f"Brak pliku {a.csv}")
    with open(a.csv, newline="", encoding="utf-8") as f:
        for title, result in sync(token, csv.DictReader(f), a.apply, a.overwrite):
            print(f"{title}: {result}")
    if not a.apply:
        print("\nTo był podgląd. Zapis: --apply")


if __name__ == "__main__":
    main()
