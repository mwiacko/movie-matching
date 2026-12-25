"""Eksport filmów z Plexa do data/ratings.csv (oceny 0-10, obejrzane, id IMDb).

PLEX_URL=http://adres:32400 python export_plex.py
Token: PLEX_TOKEN albo Pęk kluczy macOS (rate_plex.get_token).
Oprócz biblioteki zbiera oceny z konta Plex (także filmów, których nie masz na serwerze).
Skąd go wziąć: https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/
"""
import csv
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import rate_plex

OUT = Path(__file__).parent / "data" / "ratings.csv"
FIELDS = ["imdb_id", "title", "year", "rating", "rated_at", "watched"]
PAGE = 500


def get(base, token, path):
    # token w nagłówku, nie w URL-u: nie trafia do logów ani komunikatów o błędach
    request = urllib.request.Request(base.rstrip("/") + path,
                                     headers={"X-Plex-Token": token, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["MediaContainer"]


def row(item):
    ids = [g["id"][7:] for g in item.get("Guid", []) if g["id"].startswith("imdb://")]
    if not ids and "imdb://" in item.get("guid", ""):  # stary agent: com.plexapp.agents.imdb://tt0111161?lang=pl
        ids = [item["guid"].split("imdb://")[1].split("?")[0]]
    return {"imdb_id": ids[0] if ids else "", "title": item.get("originalTitle") or item["title"],
            "year": item.get("year", ""), "rating": item.get("userRating", ""),
            "rated_at": item.get("lastRatedAt", ""), "watched": int(item.get("viewCount", 0) > 0)}


def export(base, token):
    rows = []
    for section in get(base, token, "/library/sections").get("Directory", []):
        if section["type"] != "movie":
            continue
        start = 0
        while True:
            page = get(base, token, f"/library/sections/{section['key']}/all?type=1&includeGuids=1"
                                    f"&X-Plex-Container-Start={start}&X-Plex-Container-Size={PAGE}")
            items = page.get("Metadata", [])
            rows += map(row, items)
            start += len(items)
            if not items or start >= page.get("totalSize", start):
                break
    return rows


FEED = """query($after: String) {
  activityFeed(first: 50, after: $after, types: [RATING]) {
    nodes { date userV2 { id } metadataItem { id type } }
    pageInfo { endCursor hasNextPage }
  }
}"""


def fetch_json(token, url, body=None):
    request = urllib.request.Request(url, data=body and json.dumps(body).encode(), headers={
        "X-Plex-Token": token, "Accept": "application/json", "Content-Type": "application/json",
        "X-Plex-Client-Identifier": "movie-matching"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def cloud(token):
    """Twoje oceny filmów z konta Plex (nieoficjalne API społecznościowe). Aktualną ocenę bierze z userState."""
    me = fetch_json(token, "https://plex.tv/api/v2/user")["uuid"]
    dates, after = {}, None
    while True:
        reply = fetch_json(token, "https://community.plex.tv/api", {"query": FEED, "variables": {"after": after}})
        if reply.get("errors"):
            raise OSError(reply["errors"][0]["message"])
        feed = reply["data"]["activityFeed"]
        for node in feed["nodes"]:  # kanał zawiera też wpisy znajomych
            if node["userV2"]["id"] == me and node["metadataItem"]["type"] == "MOVIE":
                when = int(datetime.fromisoformat(node["date"].replace("Z", "+00:00")).timestamp())
                key = node["metadataItem"]["id"]
                dates[key] = max(when, dates.get(key, 0))
        if not feed["pageInfo"]["hasNextPage"]:
            break
        after = feed["pageInfo"]["endCursor"]
    rows = []
    for key, when in dates.items():
        rating = rate_plex.current(token, key)
        if rating is None:  # ocena skasowana
            continue
        item = rate_plex.call(token, f"/library/metadata/{key}")["Metadata"][0]
        # watched puste = filmu nie ma w bibliotece (patrz --in-plex)
        rows.append({**row(item), "rating": rating, "rated_at": when, "watched": ""})
    return rows


if __name__ == "__main__":
    try:
        url, token = os.environ["PLEX_URL"], rate_plex.get_token()
    except KeyError as missing:
        sys.exit(f"Ustaw zmienną {missing}\n{__doc__}")
    rows = export(url, token)
    try:
        rows += cloud(token)
    except (OSError, KeyError) as error:
        print(f"Ocen z konta Plex nie pobrano ({error}), zostaje sama biblioteka.", file=sys.stderr)
    if not rows:
        sys.exit("Plex nie zwrócił żadnych filmów, nie nadpisuję CSV.")
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{OUT}: {len(rows)} pozycji, {len({r['imdb_id'] or r['title'] for r in rows if r['rating'] != ''})} ocenionych filmów, "
          f"{sum(not r['imdb_id'] for r in rows)} bez id IMDb")
