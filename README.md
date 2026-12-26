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

- Karta otwarta z listy („Dla Ciebie”, „Dem”, „Nagrody” i pozostałe): strzałki ← → przechodzą po filmach w kolejności listy.
- Karta filmu: chcę obejrzeć (W), nie chcę (N), oglądałem i oceniam (O), pomiń na 30 dni (spacja), cofnij (Z).
- Zwiastun gra w tym samym miejscu: „▶” na plakacie (lista i karta) albo kadr na ekranie oceny. T na karcie i ocenie, Esc zamyka.
- Ocena: klipy scen, kadry i klatki ze zwiastuna, gwiazdki jak w Plexie (1-9, 0 = 10), recenzja (⌘ Enter zapisuje).
- Decyzje trafiają do `data/app.db`, a oceny i watchlista w tle także do Plexa. „Nie chcę” i recenzje zostają tylko lokalnie.
- „Dla Ciebie”: polecenia z lokalnego modelu, niezależne od Plexa, z filtrami i uzasadnieniem. Zmieniają się po każdej ocenie.
- Przy starcie pobiera nowe oceny i watchlistę z Plexa. Film usunięty z watchlisty w Plexie trzeba usunąć też tutaj.
- `recommend.py` i `evaluate.py` czytają te oceny z `data/app.csv`.

Oceny krytyka Jakuba Dębskiego (Filmweb `dem3000`, zakładka „Dem” z sortowaniem po ocenie i dacie jej wystawienia, ocena na karcie): `.venv/bin/python refresh_dem.py`.
Same oceny widzi tylko zalogowany znajomy, więc skrypt pobiera je przez ego-browser, w którym jesteś zalogowany na Filmwebie
(przy kolejnym uruchomieniu tylko nowe i zmienione). Wynik: `data/dem.csv`, potem uruchom `app.py` ponownie.

Zakładka „Szukaj”: po tytule (polskim, angielskim lub oryginalnym, znaki typu ł można pominąć) i roku. Kliknięcie otwiera
kartę filmu z ocenianiem. Katalog to ten sam co w poleceniach.

Zakładka „Reżyserzy”: filmy 200 najpopularniejszych reżyserów (wg liczby głosów IMDb), z sortowaniem po roku premiery
i ocenie IMDb. Ulubionych można przypiąć na górze.

Zakładka „Nastrój”: najpopularniejsze filmy z wybranym tagiem MovieLens (nie obejmuje nowości spoza MovieLens).
Tagi na karcie filmu są klikalne i otwierają tę listę.

Zakładka „Nagrody” (Oscary, konkurs główny w Cannes, Annie za film animowany): `.venv/bin/python awards.py` buduje
`data/awards.csv`, potem uruchom `app.py` ponownie. Oscary pochodzą z [DLu/oscar_data](https://github.com/DLu/oscar_data),
Cannes i Annie z angielskiej Wikipedii. Bez filmów krótkometrażowych. Uruchamiaj po rozdaniu nagród.

Kopia zapasowa recenzji i odrzuconych filmów: plik `data/app.db`.

## Docker (np. Unraid)

Model buduje się na Macu, na serwer idzie gotowy katalog `data/` (bez `data/raw`). Najpierw zamknij aplikację na Macu,
żeby `data/app.db` było spójne.

```bash
# na Macu, w katalogu projektu
rsync -av --exclude .git --exclude .venv --exclude __pycache__ --exclude data/raw ./ root@IP:/mnt/user/appdata/movie-matching/

# na Unraidzie (SSH albo terminal w panelu)
cd /mnt/user/appdata/movie-matching
(umask 077; read -rsp "Token Plexa: " t; echo "PLEX_TOKEN=$t" > .env); echo
chown -R 99:100 data
docker build -t movie-matching .
docker run -d --name movie-matching --init --restart unless-stopped --user 99:100 \
  -p 8765:8765 -e APP_HOSTS=IP:8765 --env-file .env -v "$PWD/data:/app/data" movie-matching
```

`IP` to adres Unraida dokładnie taki, jak w pasku przeglądarki (kilka adresów po przecinku). Aplikacja nie ma logowania:
każdy w sieci domowej może zmieniać oceny, także na koncie Plex. Nie wystawiaj jej do internetu.

- Aktualizacja kodu: powtórz `rsync` bez `data/` (`--exclude data`), potem `docker build`, `docker rm -f movie-matching`
  i `docker run`.
- Nowości z IMDb: `docker exec movie-matching python prepare.py --refresh`, potem `docker restart movie-matching`.
- Od teraz baza ocen żyje na serwerze: nie nadpisuj jej starą kopią z Maca.

## Przykłady

```bash
.venv/bin/python recommend.py --genre comedy --max-runtime 100
.venv/bin/python recommend.py --in-plex          # tylko nieobejrzane z Twojej biblioteki
.venv/bin/python prepare.py --refresh            # świeże IMDb (nowości), bez ponownego treningu
```

Możesz też otworzyć projekt w agencie i napisać „coś lekkiego, do 100 minut”. Instrukcja jest w `AGENTS.md`.

## Jak to działa

1. **Kandydaci**: EASE na 15,6 mln polubień z MovieLens 32M wybiera 300 filmów na podstawie tych, które oceniasz
   co najmniej na swoją średnią. Film z watchlisty liczy się jak pół polubionego.
2. **Twój gust**: regresja grzbietowa przewiduje odchylenie Twojej oceny od średniej IMDb z gatunków, tagów,
   twórców, roku i długości. Włącza się od 30 ocen, ale przy kilkudziesięciu prawie nic jeszcze nie wnosi.
3. **Dem**: ten sam model uczy się na jego ocenach, co ceni wyżej niż IMDb, więc doradza też przy filmach, których nie ocenił.
   Dla ocenionych liczy się średnia przewidywania i prawdziwej oceny. Waga jest mała (`DEM_WEIGHT`) i ma górny limit
   (`DEM_LIMIT`), więc nawet 0/10 od Dema nie skreśla filmu. Bez `data/dem.csv` ten krok znika.
4. **Tagi**: filmy z IMDb powyżej 7,5 i min. 50 tys. głosów dostają premię (w „Dla Ciebie” i przy ocenianiu) za tagi
   częste w filmach, które wysoko oceniasz. Tagi są widoczne w aplikacji, Twoje podświetlone.
5. **Lista**: bez obejrzanych, z karą za podobieństwo. Co piąte miejsce to nowość (od 2023), której MovieLens nie zna.
6. **LLM**: agent zamienia prośbę na filtry i uzasadnia wybór, ale nie ocenia filmów.

## Wynik testu

280 użytkowników MovieLens spoza treningu, ukryte 20% najnowszych ocen (`evaluate.py --movielens`):

| | trafienia w 10 | trafienia w 50 |
|---|---|---|
| najwyżej oceniane w ulubionych gatunkach | 0,84 | 2,32 |
| sam EASE | 2,04 | 6,07 |
| EASE + gust + tagi | 2,02 | 6,22 |

Prawie całą przewagę daje EASE. Model gustu trochę lepiej odróżnia filmy lubiane od nielubianych
(72% wobec 67% dla średniej IMDb). Test nie obejmuje nowości, kary za podobieństwo ani użytkowników z mniej niż 100 ocenami.
Dema i watchlisty też nie: tamte osoby ich nie mają.

Na własnych danych `evaluate.py` ukrywa po 1/5 watchlisty (ok. 13 filmów) i sprawdza, ile z nich model znajdzie:

| | w pierwszych 50 | w pierwszych 200 |
|---|---|---|
| same oceny | 0,80 | 2,80 |
| + watchlista | 0,90 | 3,37 |
| + Dem | 0,97 | 3,43 |

Wagę Dema dobrano na 400 osobach z MovieLens: każda miała 40 ocen i „mentora” o podobnym guście. Waga 0,15-0,3 lekko
pomagała albo nic nie zmieniała, od 0,5 zysk znikał, a mentor o przypadkowym guście przy wadze od 0,3 szkodził. Kara za popularność
pogarszała wyniki, więc jej nie ma.

## Dane

- [MovieLens 32M i 25M](https://grouplens.org/datasets/movielens/) (z 25M pochodzą tylko tagi: 13 816 filmów, 1128 tagów).
- [IMDb](https://developer.imdb.com/non-commercial-datasets/): wyłącznie użytek osobisty i niekomercyjny.
- [Oceny Filmwebu](https://www.kaggle.com/datasets/jacobsoftware/filmweb-films-by-year) (marzec 2024, filmy do 2023)
  i [polskie opisy](https://www.kaggle.com/datasets/michau96/descriptions-of-popular-movies-polish-language) z Kaggle:
  tylko do wyświetlania w aplikacji.
- Plakaty, kadry, klipy i pozostałe oceny: Plex, z pominięciem obrazów i ocen TMDB.
- Katalog `data/` jest w `.gitignore`. Nie publikuj go.
