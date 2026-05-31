# Delft Communities Scraper

> **Note:** Code in this repository was used to build [Bonfire](https://github.com/SainHT/Bonfire), our submission for EurHackNL 2026 Buildathon.

Scrapes community, hobby, and activity data from Delft-based sites
(`delftsekaart.nl` and `vak-delft.nl`) using Playwright + BeautifulSoup,
maps the results to a strict JSON schema, translates Dutch fields to
English, and writes a single file: `delft_communities.json`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

## Run

```bash
python scraper.py
```

Optional flags:

```bash
# Skip translation (much faster; keeps Dutch text)
python scraper.py --no-translate

# Limit how many detail pages are followed per source (for debugging)
python scraper.py --max-items 5

# Run with a visible browser window
python scraper.py --headed
```

The result is written to `./delft_communities.json` in the current
working directory.

## Architecture

```
Crawler           Playwright lifecycle, navigation, rate limiting
   |
   v
Parser            Cleans HTML (strips scripts/styles/header/footer)
   |              and isolates relevant text per source
   v
Transformer      Maps to schema, generates slugs, translates NL -> EN,
   |              applies validation + null-safety
   v
Storage           Writes the final JSON array to disk
```

## Notes on hallucination control

- All fields that cannot be confidently extracted from the rendered page
  are emitted as `null` (or omitted from `tags`) rather than guessed.
- The transformer never invents emails, addresses, postal codes, ages,
  or fees. It only accepts values that match deterministic regexes or
  appear in known DOM positions.
- Translation is applied **only** to `description_short`,
  `description_full`, and `tags`, as specified.
