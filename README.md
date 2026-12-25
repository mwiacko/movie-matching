<img src="assets/icon.svg" width="64" height="64" alt="">

# movie-matching

Lokalne polecanie filmów na podstawie ocen z Plexa. Bez deep learningu, bez wysyłania ocen na zewnątrz.

## Start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python prepare.py          # pobiera ok. 1,1 GB i buduje model

security add-generic-password -U -a plex -s movie-matching-plex -w   # zapyta o token, macOS
PLEX_URL=http://adres-serwera:32400 .venv/bin/python export_plex.py
.venv/bin/python evaluate.py         # czy model wygrywa z prostą listą na Twoich ocenach?
.venv/bin/python recommend.py
```

[Skąd wziąć token Plexa](https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/).
Eksport zbiera filmy z bibliotek serwera oraz oceny z Twojego konta Plex (także filmów, których nie masz).

Wpisanie ocen z CSV na konto: `.venv/bin/python rate_plex.py` (podgląd), potem `--apply`.
Obie rzeczy związane z kontem korzystają z nieoficjalnego API chmury Plexa, które może przestać działać.

Masz własny CSV? Zapisz go jako `data/ratings.csv`. Wymagane kolumny: `rating` (0-10) oraz `imdb_id` albo
`title` + `year`. Opcjonalne: `rated_at` (sekundy uniksowe), `watched` (0/1).

Mniej niż 30 ocen: `recommend.py --survey` (40 znanych filmów, oceny trafiają do `data/survey.csv`).

## Aplikacja do oceniania

```bash
.venv/bin/python app.py              # otwiera http://127.0.0.1:8765
```

- Karta filmu: chcę obejrzeć (W), nie chcę (N), oglądałem i oceniam (O), pomiń na 30 dni (spacja), cofnij (Z).
- Ocena: klipy scen, kadry i klatki ze zwiastuna, gwiazdki jak w Plexie (1-9, 0 = 10), recenzja (⌘ Enter zapisuje).
- Decyzje trafiają do `data/app.db`, a oceny i watchlista w tle także do Plexa. „Nie chcę” i recenzje zostają tylko lokalnie.
- „Dla Ciebie”: polecenia z lokalnego modelu, niezależne od Plexa, z filtrami i uzasadnieniem. Zmieniają się po każdej ocenie.
- Przy starcie pobiera nowe oceny i watchlistę z Plexa. Film usunięty z watchlisty w Plexie trzeba usunąć też tutaj.
- `recommend.py` i `evaluate.py` czytają te oceny z `data/app.csv`.

Kopia zapasowa recenzji i odrzuconych filmów: plik `data/app.db`.

## Przykłady

```bash
.venv/bin/python recommend.py --genre comedy --max-runtime 100
.venv/bin/python recommend.py --in-plex          # tylko nieobejrzane z Twojej biblioteki
.venv/bin/python prepare.py --refresh            # świeże IMDb (nowości), bez ponownego treningu
```

Możesz też otworzyć projekt w agencie i napisać „coś lekkiego, do 100 minut”. Instrukcja jest w `AGENTS.md`.

## Jak to działa

1. **Kandydaci**: EASE na 15,6 mln polubień z MovieLens 32M wybiera 300 filmów.
2. **Twój gust**: regresja grzbietowa przewiduje odchylenie Twojej oceny od średniej IMDb z gatunków, tagów,
   twórców, roku i długości. Włącza się od 30 ocen.
3. **Lista**: bez obejrzanych, z karą za podobieństwo. Co piąte miejsce to nowość (od 2023), której MovieLens nie zna.
4. **LLM**: agent zamienia prośbę na filtry i uzasadnia wybór, ale nie ocenia filmów.

## Wynik testu

280 użytkowników MovieLens spoza treningu, ukryte 20% najnowszych ocen (`evaluate.py --movielens`):

| | trafienia w 10 | trafienia w 50 |
|---|---|---|
| najwyżej oceniane w ulubionych gatunkach | 0,84 | 2,32 |
| sam EASE | 2,04 | 6,07 |
| EASE + gust | 2,05 | 6,26 |

Prawie całą przewagę daje EASE. Model gustu trochę lepiej odróżnia filmy lubiane od nielubianych
(72% wobec 67% dla średniej IMDb). Test nie obejmuje nowości, kary za podobieństwo ani użytkowników z mniej niż 100 ocenami.

## Dane

- [MovieLens 32M i 25M](https://grouplens.org/datasets/movielens/) (z 25M pochodzą tylko tagi: 13 816 filmów, 1128 tagów).
- [IMDb](https://developer.imdb.com/non-commercial-datasets/): wyłącznie użytek osobisty i niekomercyjny.
- [Oceny Filmwebu](https://www.kaggle.com/datasets/jacobsoftware/filmweb-films-by-year) (marzec 2024, filmy do 2023)
  i [polskie opisy](https://www.kaggle.com/datasets/michau96/descriptions-of-popular-movies-polish-language) z Kaggle:
  tylko do wyświetlania w aplikacji.
- Plakaty, kadry, klipy i pozostałe oceny: Plex, z pominięciem obrazów i ocen TMDB.
- Katalog `data/` jest w `.gitignore`. Nie publikuj go.
