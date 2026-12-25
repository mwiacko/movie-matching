# Polecanie filmów

Gdy użytkownik prosi o film, np. „coś lekkiego, do 100 minut”:

1. Zamień prośbę na filtry i uruchom `.venv/bin/python recommend.py --json ...` (lista filtrów: `--help`).
   Przykład: `--max-runtime 100 --genre Comedy --no-genre War`. Dodaj `--in-plex`, gdy film ma być w bibliotece.
2. Nastrój nie ma własnego filtra. Weź więcej wyników (`-n 25`) i odrzuć te, które nie pasują do nastroju.
3. Pokaż 3-5 filmów w kolejności z wyniku. Uzasadniaj polami `because`, `predicted`, `imdb`, `dem` (ocena krytyka, tylko dodatek), `director`.
   Filmy z `experiment: true` oznacz jako eksperyment.

Nie dodawaj filmów spoza wyniku, nie zmieniaj kolejności i nie oceniaj ich samodzielnie: LLM ciągnie do popularnych
tytułów. Jeśli wynik jest pusty, powiedz to i zaproponuj, który filtr poluzować.

# Kod

- Po zmianie: `.venv/bin/python test_movies.py`, a po zmianie rankingu też `evaluate.py --movielens` (ok. 1 min).
- Nie wypisuj ani nie zapisuj `PLEX_TOKEN`. Nie podłączaj TMDB: regulamin API ogranicza użycie w ML/AI.
