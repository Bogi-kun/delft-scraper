"""
Delft Communities Scraper
=========================

Scrapes community / hobby / activity data from a fixed list of Delft-based
URLs using Playwright (for JS-rendered pages) and BeautifulSoup (for parsing
and DOM cleaning). Output is written to ``delft_communities.json`` matching
the strict schema described in the project brief.

Architecture
------------

    Crawler       -> Playwright lifecycle, navigation, rate limiting
    Parser        -> Cleans HTML, isolates relevant text per source
    Transformer   -> Maps fields to schema, translates NL -> EN, slugify
    Storage       -> Writes the JSON array to disk

Hallucination guardrails
------------------------

* Unknown fields are emitted as ``null`` (or ``[]`` for ``tags``).
* Regexes (email, postal code, price, age) only accept literal matches
  found on the page; nothing is inferred.
* Translation is applied **only** to ``description_short``,
  ``description_full`` and ``tags`` per the spec.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Tag
from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

try:
    from deep_translator import GoogleTranslator  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    GoogleTranslator = None  # type: ignore


# ---------------------------------------------------------------------------
# Constants & configuration
# ---------------------------------------------------------------------------

TARGET_URLS: List[str] = [
    "https://delftsekaart.nl/",
    "https://vak-delft.nl/course-category/theater/",
    "https://vak-delft.nl/course-category/beeldend/",
    "https://vak-delft.nl/course-category/dans/",
    "https://vak-delft.nl/course-category/schrijven/",
    "https://vak-delft.nl/course-category/body-mind/",
    "https://vak-delft.nl/course-category/muziek/",
    "https://vak-delft.nl/course-category/combicursussen/",
    "https://www.tudelft.nl/en/student/my-study-me/personal-development/student-life-and-associations/associations",
]

OUTPUT_FILE = "delft_communities.json"

VALID_CATEGORIES = {"Social", "Sports", "Academic", "Culture", "Hobby"}

# Map vak-delft URL slug -> (Category, default English tags)
VAK_CATEGORY_MAP: Dict[str, Tuple[str, List[str]]] = {
    "theater": ("Culture", ["theater", "acting", "performing arts"]),
    "beeldend": ("Culture", ["visual arts", "painting", "drawing"]),
    "dans": ("Culture", ["dance"]),
    "schrijven": ("Culture", ["writing", "creative writing"]),
    "body-mind": ("Hobby", ["body & mind", "wellness", "yoga"]),
    "muziek": ("Culture", ["music"]),
    "combicursussen": ("Culture", ["combination course"]),
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
POSTAL_RE = re.compile(r"\b([1-9][0-9]{3}\s?[A-Z]{2})\b")
PRICE_RE = re.compile(
    r"(?:€\s?|EUR\s?)([0-9]{1,4}(?:[.,][0-9]{1,2})?)|"
    r"([0-9]{1,4}(?:[.,][0-9]{1,2})?)\s?(?:euro|€)",
    re.IGNORECASE,
)
AGE_RANGE_RE = re.compile(
    r"\b(\d{1,2})\s?(?:-|t/m|tot)\s?(\d{1,2})\s?jaar\b", re.IGNORECASE
)
AGE_MIN_RE = re.compile(r"\b(?:vanaf|min(?:imaal)?)\s+(\d{1,2})\s?jaar\b", re.IGNORECASE)
AGE_MAX_RE = re.compile(r"\b(?:tot|max(?:imaal)?)\s+(\d{1,2})\s?jaar\b", re.IGNORECASE)

UNIVERSITY_KEYWORDS = [
    ("TU Delft", ["tu delft", "tu-delft", "technische universiteit delft", "tudelft"]),
    ("Inholland", ["inholland", "hogeschool inholland"]),
]

# Phrases that look like tag-widget links but are actually navigation cruft.
# Matched case-insensitively after collapse_whitespace(); also matched as
# prefixes for "back to ..." / "terug naar ..." style strings.
NAV_TAG_BLOCKLIST = {
    "back", "back to overview", "back to the overview",
    "terug", "terug naar overzicht", "terug naar het overzicht",
    "view all", "see all", "show all", "all", "alle",
    "overview", "overzicht",
    "home", "homepage",
    "read more", "lees meer", "lees verder", "meer",
    "more info", "more information", "meer info", "meer informatie",
    "next", "previous", "volgende", "vorige",
    "share", "delen", "print",
    "contact", "contacteer ons",
    "sign up", "subscribe", "aanmelden", "inschrijven",
    "menu", "search", "zoeken",
    "courses", "cursussen", "cursus",
    "category", "categorie", "categorieën",
    "skip to content", "skip to main content",
}

NAV_TAG_PREFIXES = (
    "back to", "terug naar", "ga terug", "go back",
    "view all", "see all", "show all", "bekijk alle",
    "all ", "alle ",
)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("delft-scraper")


# ---------------------------------------------------------------------------
# Schema dataclass
# ---------------------------------------------------------------------------


@dataclass
class CommunityRecord:
    """One JSON output entry, strictly matching the prescribed schema."""

    id: int
    name: str
    acronym: Optional[str]
    city: str
    category: str
    tags: List[str] = field(default_factory=list)
    # NOTE: keys with hyphens are written via to_dict() below.
    min_age: Optional[int] = None
    max_age: Optional[int] = None
    is_university_affiliated: bool = False
    institution: str = "Independent"
    description_short: Optional[str] = None
    description_full: Optional[str] = None
    estimated_annual_fee_eur: Optional[float] = None
    primary_language: str = "Dutch"
    location_type: Optional[str] = None
    address: Optional[str] = None
    postal_code: Optional[str] = None
    website_url: Optional[str] = None
    instagram_url: Optional[str] = None
    contact_email: Optional[str] = None
    image_url: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "acronym": self.acronym,
            "city": self.city,
            "category": self.category,
            "tags": self.tags,
            "min-age": self.min_age,
            "max-age": self.max_age,
            "is_university_affiliated": self.is_university_affiliated,
            "institution": self.institution,
            "description_short": self.description_short,
            "description_full": self.description_full,
            "estimated_annual_fee_eur": self.estimated_annual_fee_eur,
            "primary_language": self.primary_language,
            "location_type": self.location_type,
            "address": self.address,
            "postal_code": self.postal_code,
            "website_url": self.website_url,
            "instagram_url": self.instagram_url,
            "contact_email": self.contact_email,
            "image_url": self.image_url,
        }


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def slugify(value: str) -> str:
    """Convert a string into a stable, lowercase, hyphenated slug."""
    if not value:
        return "unknown"
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return value or "unknown"


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def is_navigation_tag(text: str) -> bool:
    """Return True if a candidate tag string is really a navigation label."""
    if not text:
        return True
    t = collapse_whitespace(text).lower().rstrip(".,:;!?")
    if not t or len(t) < 2 or len(t) > 40:
        return True
    if t in NAV_TAG_BLOCKLIST:
        return True
    if any(t.startswith(prefix) for prefix in NAV_TAG_PREFIXES):
        return True
    # Reject "tags" that are really numeric pagination labels.
    if t.isdigit():
        return True
    return False


def clean_tag_candidates(raw_tags: Iterable[str]) -> List[str]:
    """Filter, normalise, and dedupe tag strings."""
    out: List[str] = []
    seen: set[str] = set()
    for raw in raw_tags:
        if is_navigation_tag(raw):
            continue
        norm = collapse_whitespace(raw).lower()
        if norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return out


def first_sentence(text: str) -> Optional[str]:
    if not text:
        return None
    text = collapse_whitespace(text)
    if not text:
        return None
    match = re.match(r"^(.+?[.!?])(?:\s|$)", text)
    sentence = match.group(1) if match else text
    if len(sentence) > 240:
        sentence = sentence[:237].rstrip() + "..."
    return sentence


def extract_acronym(name: str) -> Optional[str]:
    """Pull an acronym from the name if it appears as 'Foo Bar (FB)'."""
    m = re.search(r"\(([A-Z][A-Z0-9&.\-]{1,9})\)", name)
    return m.group(1) if m else None


def parse_age(text: str) -> Tuple[Optional[int], Optional[int]]:
    if not text:
        return None, None
    blob = text.lower()
    m = AGE_RANGE_RE.search(blob)
    if m:
        try:
            return int(m.group(1)), int(m.group(2))
        except ValueError:
            pass
    lo = AGE_MIN_RE.search(blob)
    hi = AGE_MAX_RE.search(blob)
    return (int(lo.group(1)) if lo else None, int(hi.group(1)) if hi else None)


def parse_price_eur(text: str) -> Optional[float]:
    if not text:
        return None
    m = PRICE_RE.search(text)
    if not m:
        return None
    raw = m.group(1) or m.group(2)
    if not raw:
        return None
    try:
        return float(raw.replace(".", "").replace(",", ".")) if "," in raw else float(raw)
    except ValueError:
        return None


def parse_email(text: str) -> Optional[str]:
    if not text:
        return None
    m = EMAIL_RE.search(text)
    return m.group(0).lower() if m else None


def parse_postal_code(text: str) -> Optional[str]:
    if not text:
        return None
    m = POSTAL_RE.search(text)
    return m.group(1).upper().replace(" ", "") if m else None


def detect_institution(text: str) -> Tuple[bool, str]:
    blob = (text or "").lower()
    for label, keywords in UNIVERSITY_KEYWORDS:
        if any(k in blob for k in keywords):
            return True, label
    return False, "Independent"


def detect_language(text: str) -> str:
    if not text:
        return "Dutch"
    blob = text.lower()
    english_markers = (" the ", " and ", " with ", " for ", " our ", " we ")
    dutch_markers = (" de ", " het ", " een ", " met ", " voor ", " onze ", " wij ")
    en = sum(blob.count(m) for m in english_markers)
    nl = sum(blob.count(m) for m in dutch_markers)
    if en > nl * 1.5 and en > 2:
        return "English"
    if en > 0 and nl > 0 and abs(en - nl) <= max(en, nl) * 0.3:
        return "Mixed"
    return "Dutch"


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------


class Translator:
    """Thin wrapper around deep-translator with batching and caching."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled and GoogleTranslator is not None
        if enabled and GoogleTranslator is None:
            log.warning(
                "deep-translator not available; output will remain in Dutch."
            )
        self._cache: Dict[str, str] = {}

    def translate(self, text: Optional[str]) -> Optional[str]:
        if not text or not self._enabled:
            return text
        if text in self._cache:
            return self._cache[text]
        try:
            translated = GoogleTranslator(source="auto", target="en").translate(text)
            translated = collapse_whitespace(translated or "") or text
        except Exception as exc:
            log.warning("Translation failed (%s); keeping original.", exc)
            translated = text
        self._cache[text] = translated
        return translated

    def translate_list(self, items: Iterable[str]) -> List[str]:
        return [t for t in (self.translate(i) for i in items) if t]


# ---------------------------------------------------------------------------
# Crawler
# ---------------------------------------------------------------------------


class Crawler:
    """Wraps Playwright. Handles browser lifecycle and rate-limited fetches."""

    def __init__(
        self,
        headed: bool = False,
        request_delay: float = 1.2,
        nav_timeout_ms: int = 35000,
    ) -> None:
        self.headed = headed
        self.request_delay = request_delay
        self.nav_timeout_ms = nav_timeout_ms
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None

    async def __aenter__(self) -> "Crawler":
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=not self.headed)
        self._context = await self._browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="nl-NL",
            viewport={"width": 1366, "height": 900},
        )
        self._context.set_default_navigation_timeout(self.nav_timeout_ms)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        try:
            if self._context:
                await self._context.close()
            if self._browser:
                await self._browser.close()
        finally:
            if self._playwright:
                await self._playwright.stop()

    async def fetch_html(self, url: str, wait_selector: Optional[str] = None) -> Optional[str]:
        """Navigate to a URL and return rendered HTML, or None on failure."""
        assert self._context is not None, "Crawler must be used as async context manager."
        page = await self._context.new_page()
        try:
            log.info("Fetching: %s", url)
            await page.goto(url, wait_until="domcontentloaded")
            try:
                await page.wait_for_load_state("networkidle", timeout=self.nav_timeout_ms)
            except PlaywrightTimeoutError:
                log.debug("networkidle timeout on %s (continuing).", url)
            if wait_selector:
                try:
                    await page.wait_for_selector(wait_selector, timeout=8000)
                except PlaywrightTimeoutError:
                    log.debug("Selector %s not found on %s.", wait_selector, url)
            await asyncio.sleep(0.4)
            html = await page.content()
            await asyncio.sleep(self.request_delay)
            return html
        except Exception as exc:
            log.error("Failed to fetch %s: %s", url, exc)
            return None
        finally:
            await page.close()


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def clean_soup(html: str) -> BeautifulSoup:
    """Build a BeautifulSoup tree with header/footer/script/style stripped."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()
    for selector in ("header", "footer", "nav", "form.search-form", ".site-footer", ".site-header"):
        for el in soup.select(selector):
            el.decompose()
    return soup


def soup_text(soup_or_tag: Any) -> str:
    if soup_or_tag is None:
        return ""
    return collapse_whitespace(soup_or_tag.get_text(" ", strip=True))


def find_meta(soup: BeautifulSoup, property_or_name: str) -> Optional[str]:
    el = soup.find("meta", attrs={"property": property_or_name}) or soup.find(
        "meta", attrs={"name": property_or_name}
    )
    if el and el.get("content"):
        return collapse_whitespace(el["content"])
    return None


# ---------------------------------------------------------------------------
# Source-specific parsers
# ---------------------------------------------------------------------------


@dataclass
class RawItem:
    """A loosely-structured intermediate record produced by parsers."""

    source: str
    url: str
    name: str
    raw_text: str = ""
    summary: Optional[str] = None
    image_url: Optional[str] = None
    address: Optional[str] = None
    email: Optional[str] = None
    instagram_url: Optional[str] = None
    website_url: Optional[str] = None
    explicit_tags: List[str] = field(default_factory=list)
    category_hint: Optional[str] = None
    fee_hint: Optional[float] = None
    age_hint: Tuple[Optional[int], Optional[int]] = (None, None)
    location_type_hint: Optional[str] = None


class VakDelftParser:
    """Parses vak-delft.nl course-category listings and detail pages."""

    BASE = "https://vak-delft.nl"

    def __init__(self, crawler: Crawler) -> None:
        self.crawler = crawler

    async def collect(self, category_url: str, max_items: Optional[int] = None) -> List[RawItem]:
        slug = self._category_slug(category_url)
        log.info("[vak-delft] Scraping category page: %s", category_url)
        html = await self.crawler.fetch_html(category_url, wait_selector="a")
        if not html:
            return []
        soup = clean_soup(html)
        detail_links = self._find_course_links(soup, category_url)
        log.info("[vak-delft] %s: found %d course links.", slug, len(detail_links))

        if max_items is not None:
            detail_links = detail_links[:max_items]

        items: List[RawItem] = []
        for href in detail_links:
            item = await self._parse_detail(href, slug)
            if item is not None:
                items.append(item)
        return items

    @staticmethod
    def _category_slug(url: str) -> str:
        path = urlparse(url).path.strip("/")
        parts = path.split("/")
        return parts[-1] if parts else ""

    def _find_course_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        """Extract distinct course detail URLs from a category landing page."""
        candidates: List[str] = []
        seen = set()

        # vak-delft typically nests course cards inside <article> or course list items.
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href:
                continue
            full = urljoin(base_url, href)
            parsed = urlparse(full)
            if "vak-delft.nl" not in parsed.netloc:
                continue
            # Course detail URLs typically look like /course/<slug>/ or /cursus/<slug>/
            path = parsed.path
            if not re.search(r"/(course|cursus)/[^/]+/?$", path):
                continue
            if full in seen:
                continue
            seen.add(full)
            candidates.append(full)

        return candidates

    async def _parse_detail(self, url: str, category_slug: str) -> Optional[RawItem]:
        log.info("[vak-delft] -> detail: %s", url)
        html = await self.crawler.fetch_html(url)
        if not html:
            return None
        soup = clean_soup(html)

        title_el = soup.find(["h1", "h2"])
        name = soup_text(title_el) or find_meta(soup, "og:title") or "Untitled course"

        # Main content body (heuristic: largest <article>/<main> block).
        body = soup.find("article") or soup.find("main") or soup.find("div", class_=re.compile("content|course"))
        body_text = soup_text(body) if body else soup_text(soup)

        summary = find_meta(soup, "og:description") or first_sentence(body_text)
        image = find_meta(soup, "og:image") or self._first_image(soup)

        tags = self._extract_taxonomy_tags(soup)

        # VAK courses are run from VAK locations -> classify as Public Facility.
        return RawItem(
            source="vak-delft.nl",
            url=url,
            name=name,
            raw_text=body_text,
            summary=summary,
            image_url=image,
            email=parse_email(body_text) or parse_email(html),
            explicit_tags=tags,
            category_hint=VAK_CATEGORY_MAP.get(category_slug, ("Culture", []))[0],
            fee_hint=parse_price_eur(body_text),
            age_hint=parse_age(body_text),
            location_type_hint="Public Facility",
        )

    @staticmethod
    def _first_image(soup: BeautifulSoup) -> Optional[str]:
        for img in soup.find_all("img"):
            src = img.get("src") or img.get("data-src")
            if src and not src.startswith("data:"):
                return src
        return None

    @staticmethod
    def _extract_taxonomy_tags(soup: BeautifulSoup) -> List[str]:
        """Look for course taxonomy/tag widgets - taxonomy links only, not nav.

        We restrict ourselves to anchors that live inside an explicit tag widget
        container (``.tag-cloud``, ``.entry-tags``, ``.post-tags``, etc.) and
        anchors marked with ``rel='tag'``. Plain links to ``/course-category/``
        are excluded because they are typically "back to overview" nav links on
        VAK Delft detail pages.
        """
        candidates: List[str] = []
        selectors = [
            "a[rel~='tag']",
            ".tag-cloud a",
            ".tagcloud a",
            ".entry-tags a",
            ".post-tags a",
            ".course-tags a",
            ".tags a",
            "a[href*='course_tag']",
            "a[href*='/tag/']",
        ]
        for sel in selectors:
            for a in soup.select(sel):
                text = soup_text(a)
                if text:
                    candidates.append(text)
        return clean_tag_candidates(candidates)


class DelftseKaartParser:
    """Parses delftsekaart.nl - a community/activity map of Delft."""

    BASE = "https://delftsekaart.nl"

    def __init__(self, crawler: Crawler) -> None:
        self.crawler = crawler

    async def collect(self, root_url: str, max_items: Optional[int] = None) -> List[RawItem]:
        log.info("[delftsekaart] Scraping landing page: %s", root_url)
        html = await self.crawler.fetch_html(root_url, wait_selector="a")
        if not html:
            return []
        soup = clean_soup(html)
        detail_links = self._find_detail_links(soup, root_url)
        log.info("[delftsekaart] Found %d candidate detail links.", len(detail_links))

        if max_items is not None:
            detail_links = detail_links[:max_items]

        items: List[RawItem] = []
        for href in detail_links:
            item = await self._parse_detail(href)
            if item is not None:
                items.append(item)
        return items

    def _find_detail_links(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        candidates: List[str] = []
        seen = set()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith("#"):
                continue
            full = urljoin(base_url, href)
            parsed = urlparse(full)
            if "delftsekaart.nl" not in parsed.netloc:
                continue
            path = parsed.path.strip("/")
            # Skip pure category/menu pages; keep slug-like detail URLs.
            if not path or path.count("/") > 3:
                continue
            if re.search(
                r"^(category|categorie|tag|page|wp-|feed|sitemap|contact|over|about)\b",
                path,
                re.IGNORECASE,
            ):
                continue
            if full in seen:
                continue
            seen.add(full)
            candidates.append(full)
        return candidates

    async def _parse_detail(self, url: str) -> Optional[RawItem]:
        log.info("[delftsekaart] -> detail: %s", url)
        html = await self.crawler.fetch_html(url)
        if not html:
            return None
        soup = clean_soup(html)

        title_el = soup.find(["h1", "h2"])
        name = soup_text(title_el) or find_meta(soup, "og:title") or ""
        if not name:
            return None

        body = soup.find("article") or soup.find("main") or soup
        body_text = soup_text(body)

        # Look for an external website link (skip social and same-host links).
        website_url = self._find_external_website(soup, exclude_host="delftsekaart.nl")
        insta = self._find_instagram(soup)

        return RawItem(
            source="delftsekaart.nl",
            url=url,
            name=name,
            raw_text=body_text,
            summary=find_meta(soup, "og:description") or first_sentence(body_text),
            image_url=find_meta(soup, "og:image") or VakDelftParser._first_image(soup),
            address=self._find_address(soup, body_text),
            email=parse_email(body_text) or parse_email(html),
            instagram_url=insta,
            website_url=website_url,
            explicit_tags=self._extract_tags(soup),
            category_hint=None,  # inferred later from text
            fee_hint=parse_price_eur(body_text),
            age_hint=parse_age(body_text),
            location_type_hint=None,
        )

    @staticmethod
    def _find_external_website(soup: BeautifulSoup, exclude_host: str) -> Optional[str]:
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href.startswith("http"):
                continue
            host = urlparse(href).netloc.lower()
            if not host or exclude_host in host:
                continue
            if any(s in host for s in ("facebook.com", "instagram.com", "twitter.com", "x.com", "linkedin.com", "youtube.com", "tiktok.com")):
                continue
            return href
        return None

    @staticmethod
    def _find_instagram(soup: BeautifulSoup) -> Optional[str]:
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if "instagram.com" in href.lower():
                return href
        return None

    @staticmethod
    def _find_address(soup: BeautifulSoup, body_text: str) -> Optional[str]:
        # Try a Schema.org / microformat address first.
        addr = soup.find(attrs={"itemprop": "address"}) or soup.find("address")
        if addr:
            text = soup_text(addr)
            if text:
                return text
        # Fallback: line containing a Dutch postal code.
        for line in (l.strip() for l in re.split(r"[\n\r]+", body_text) if l.strip()):
            if POSTAL_RE.search(line):
                return collapse_whitespace(line)
        return None

    @staticmethod
    def _extract_tags(soup: BeautifulSoup) -> List[str]:
        candidates: List[str] = []
        selectors = [
            "a[rel~='tag']",
            ".tag-cloud a",
            ".tagcloud a",
            ".entry-tags a",
            ".post-tags a",
            ".tags a",
            "a[href*='/tag/']",
        ]
        for sel in selectors:
            for a in soup.select(sel):
                text = soup_text(a)
                if text:
                    candidates.append(text)
        return clean_tag_candidates(candidates)


class TUDelftAssociationsParser:
    """Parses the TU Delft student associations directory page.

    The page is a single landing URL listing many student associations
    grouped under section headings (Sports, Cultural, Study, etc.).
    Each association has a name, short description, and an external website
    link (the association's own homepage).
    """

    BASE = "https://www.tudelft.nl"

    SECTION_CATEGORY_MAP: List[Tuple[str, str, List[str]]] = [
        # (heading keyword, schema category, default English tags)
        ("sport", "Sports", ["sports", "student sports"]),
        ("cultural", "Culture", ["culture", "student culture"]),
        ("culture", "Culture", ["culture", "student culture"]),
        ("study", "Academic", ["study association", "faculty"]),
        ("faculty", "Academic", ["study association", "faculty"]),
        ("debat", "Academic", ["debate"]),
        ("debate", "Academic", ["debate"]),
        ("religious", "Social", ["religion", "worldview"]),
        ("worldview", "Social", ["worldview"]),
        ("international", "Social", ["international", "student community"]),
        ("student association", "Social", ["student association"]),
        ("fraternit", "Social", ["fraternity"]),
        ("sororit", "Social", ["sorority"]),
        ("politic", "Social", ["political"]),
        ("media", "Culture", ["student media"]),
    ]

    SOCIAL_LINK_HOSTS = (
        "facebook.com", "instagram.com", "twitter.com", "x.com",
        "linkedin.com", "youtube.com", "tiktok.com",
    )

    def __init__(self, crawler: Crawler) -> None:
        self.crawler = crawler

    async def collect(self, url: str, max_items: Optional[int] = None) -> List[RawItem]:
        log.info("[tudelft-associations] Scraping: %s", url)
        html = await self.crawler.fetch_html(url, wait_selector="main, article, h2")
        if not html:
            return []
        soup = clean_soup(html)

        # Restrict ourselves to the main content area when possible.
        main = soup.find("main") or soup.find("article") or soup
        items = self._extract_from_card_layout(main, url)
        if not items:
            items = self._extract_from_heading_layout(main, url)

        log.info("[tudelft-associations] Extracted %d associations.", len(items))
        if max_items is not None:
            items = items[:max_items]
        return items

    # -- Layout strategy 1: card / list items --------------------------------

    def _extract_from_card_layout(self, root: Tag, page_url: str) -> List[RawItem]:
        candidates: List[Tag] = []
        for sel in (
            "article",
            "li.has-link",
            "li:has(h2,h3,h4)",
            ".card",
            ".teaser",
            ".association",
            ".content-block",
        ):
            try:
                candidates.extend(root.select(sel))
            except Exception:
                continue

        items: List[RawItem] = []
        seen_names: set[str] = set()
        for node in candidates:
            heading = node.find(["h2", "h3", "h4"])
            if not heading:
                continue
            name = soup_text(heading)
            if not name or len(name) < 3 or name.lower() in seen_names:
                continue
            paragraphs = [soup_text(p) for p in node.find_all("p")]
            description = collapse_whitespace(" ".join(p for p in paragraphs if p))
            if not description and len(node.get_text(" ", strip=True)) > 30:
                description = soup_text(node)
            external = self._find_external_link(node)
            category, default_tags = self._classify_by_context(heading, name, description)
            seen_names.add(name.lower())
            items.append(
                RawItem(
                    source="tudelft.nl",
                    url=external or page_url,
                    name=name,
                    raw_text=description or name,
                    summary=first_sentence(description) if description else None,
                    image_url=self._first_image(node),
                    explicit_tags=list(default_tags),
                    category_hint=category,
                    website_url=external or page_url,
                    location_type_hint="Campus Room",
                )
            )
        return items

    # -- Layout strategy 2: linear heading-driven layout ---------------------

    def _extract_from_heading_layout(self, root: Tag, page_url: str) -> List[RawItem]:
        items: List[RawItem] = []
        seen_names: set[str] = set()
        current_section_cat: Optional[str] = None
        current_section_tags: List[str] = []

        for el in root.find_all(["h2", "h3", "h4"]):
            heading_text = soup_text(el)
            if not heading_text:
                continue
            # Treat h2 as section heading; h3/h4 as association name.
            if el.name == "h2":
                current_section_cat, current_section_tags = self._classify_by_context(
                    el, heading_text, ""
                )
                continue

            name = heading_text
            if len(name) < 3 or name.lower() in seen_names:
                continue

            # Walk siblings until next heading to gather description + link.
            description_parts: List[str] = []
            external: Optional[str] = None
            image: Optional[str] = None
            for sibling in el.next_siblings:
                if isinstance(sibling, Tag):
                    if sibling.name in ("h2", "h3", "h4"):
                        break
                    if sibling.name == "p":
                        description_parts.append(soup_text(sibling))
                    if external is None:
                        external = self._find_external_link(sibling)
                    if image is None:
                        img = sibling.find("img") if hasattr(sibling, "find") else None
                        if img and img.get("src"):
                            image = img["src"]

            description = collapse_whitespace(" ".join(p for p in description_parts if p))
            seen_names.add(name.lower())
            items.append(
                RawItem(
                    source="tudelft.nl",
                    url=external or page_url,
                    name=name,
                    raw_text=description or name,
                    summary=first_sentence(description) if description else None,
                    image_url=image,
                    explicit_tags=list(current_section_tags),
                    category_hint=current_section_cat or "Social",
                    website_url=external or page_url,
                    location_type_hint="Campus Room",
                )
            )
        return items

    # -- Helpers --------------------------------------------------------------

    def _classify_by_context(
        self, heading_el: Tag, name: str, description: str
    ) -> Tuple[str, List[str]]:
        """Decide category + default tags from heading / surrounding text."""
        blob = " ".join([self._ancestor_text(heading_el), name, description]).lower()
        for keyword, category, tags in self.SECTION_CATEGORY_MAP:
            if keyword in blob:
                return category, list(tags)
        return "Social", ["student association"]

    @staticmethod
    def _ancestor_text(el: Tag) -> str:
        """Pull text from the nearest preceding h2 to give context."""
        for prev in el.find_all_previous(["h2", "h3"]):
            text = soup_text(prev)
            if text:
                return text
        return ""

    def _find_external_link(self, node: Tag) -> Optional[str]:
        if not isinstance(node, Tag):
            return None
        for a in node.find_all("a", href=True):
            href = a["href"].strip()
            if not href.startswith("http"):
                continue
            host = urlparse(href).netloc.lower()
            if not host or "tudelft.nl" in host:
                continue
            if any(s in host for s in self.SOCIAL_LINK_HOSTS):
                continue
            return href
        return None

    @staticmethod
    def _first_image(node: Tag) -> Optional[str]:
        if not isinstance(node, Tag):
            return None
        for img in node.find_all("img"):
            src = img.get("src") or img.get("data-src")
            if src and not src.startswith("data:"):
                return src
        return None


# ---------------------------------------------------------------------------
# Transformer (RawItem -> CommunityRecord)
# ---------------------------------------------------------------------------


class Transformer:
    """Maps loose RawItem data into the strict CommunityRecord schema."""

    SPORT_KEYWORDS = {
        "voetbal", "rugby", "hockey", "tennis", "roeien", "rowing", "sport",
        "sports", "klimmen", "climbing", "atletiek", "athletics", "zwemmen",
        "swim", "judo", "korfbal", "schaken", "fitness", "yoga", "pilates",
        "dansen", "dance",  # dance is also Culture; sports wins only if explicit "sportclub"
    }
    SOCIAL_KEYWORDS = {
        "vereniging", "studievereniging", "studentenvereniging", "sorority",
        "fraternity", "social", "community", "meetup", "borrel", "borrels",
    }
    ACADEMIC_KEYWORDS = {
        "studie", "academic", "studievereniging", "research", "scientific",
        "wetenschap", "universiteit", "faculteit", "faculty",
    }
    CULTURE_KEYWORDS = {
        "theater", "muziek", "music", "dance", "dans", "kunst", "art", "schilderen",
        "painting", "schrijven", "writing", "koor", "choir", "orkest", "orchestra",
        "cultuur", "culture", "film",
    }
    HOBBY_KEYWORDS = {
        "hobby", "knutselen", "fotografie", "photography", "tuinieren",
        "gardening", "schaken", "chess", "board game", "bordspel", "modelbouw",
        "lego", "vrije tijd", "leisure", "ambacht", "craft",
    }

    LOCATION_KEYWORDS = {
        "Campus Room": ["campus", "tu delft", "tudelft", "x tu delft", "x delft", "aula"],
        "Private Clubhouse": ["clubhuis", "sociëteit", "societeit", "sociteit", "verenigingsgebouw"],
        "Public Facility": ["buurthuis", "wijkcentrum", "bibliotheek", "library", "vak ", "theater de veste"],
        "Movable": ["wisselend", "verschillende locaties", "verschillende plekken", "diverse locaties"],
    }

    def __init__(self, translator: Translator) -> None:
        self.translator = translator
        self._next_id: int = 1

    def transform(self, raw: RawItem) -> Optional[CommunityRecord]:
        if not raw.name or not raw.url:
            return None

        name = collapse_whitespace(raw.name)
        acronym = extract_acronym(name)
        category = self._infer_category(raw)
        min_age, max_age = raw.age_hint

        is_university, institution = detect_institution(
            " ".join([name, raw.raw_text or "", raw.address or ""])
        )
        # Anything sourced from the TU Delft associations directory is by
        # definition TU Delft-affiliated, even if the blurb doesn't repeat it.
        if raw.source == "tudelft.nl":
            is_university, institution = True, "TU Delft"

        text_for_language = raw.raw_text or raw.summary or ""
        language = detect_language(text_for_language)

        location_type = raw.location_type_hint or self._infer_location_type(raw.raw_text)

        # Build description fields (translated).
        description_full_src = collapse_whitespace(raw.raw_text or "")
        if len(description_full_src) > 4000:
            description_full_src = description_full_src[:4000].rstrip() + "..."
        description_short_src = raw.summary or first_sentence(description_full_src)

        description_short = self.translator.translate(description_short_src) if description_short_src else None
        description_full = self.translator.translate(description_full_src) if description_full_src else None

        # Translate tags too; fall back to category defaults if none.
        # Re-run the nav-filter here so a defensive second pass also catches
        # anything a site-specific parser leaked through.
        tags_src = clean_tag_candidates(raw.explicit_tags or [])
        if not tags_src and raw.source == "vak-delft.nl":
            slug = VakDelftParser._category_slug(raw.url)
            tags_src = list(VAK_CATEGORY_MAP.get(slug, ("Culture", []))[1])
        tags = self.translator.translate_list(tags_src) if tags_src else []
        tags = self._dedupe_lower(tags)

        record_id = self._next_id
        self._next_id += 1

        record = CommunityRecord(
            id=record_id,
            name=name,
            acronym=acronym,
            city="Delft",
            category=category,
            tags=tags,
            min_age=min_age,
            max_age=max_age,
            is_university_affiliated=is_university,
            institution=institution,
            description_short=description_short,
            description_full=description_full,
            estimated_annual_fee_eur=raw.fee_hint,
            primary_language=language,
            location_type=location_type,
            address=raw.address,
            postal_code=parse_postal_code(raw.address or raw.raw_text or ""),
            website_url=raw.website_url or raw.url,
            instagram_url=raw.instagram_url,
            contact_email=raw.email,
            image_url=raw.image_url,
        )

        if record.category not in VALID_CATEGORIES:
            log.warning("Coercing invalid category for %s -> Hobby", record.name)
            record.category = "Hobby"

        return record

    def _infer_category(self, raw: RawItem) -> str:
        if raw.category_hint in VALID_CATEGORIES:
            return raw.category_hint
        blob = " ".join([raw.name, raw.raw_text or "", " ".join(raw.explicit_tags)]).lower()
        scores = {
            "Sports": sum(1 for k in self.SPORT_KEYWORDS if k in blob),
            "Academic": sum(1 for k in self.ACADEMIC_KEYWORDS if k in blob),
            "Culture": sum(1 for k in self.CULTURE_KEYWORDS if k in blob),
            "Hobby": sum(1 for k in self.HOBBY_KEYWORDS if k in blob),
            "Social": sum(1 for k in self.SOCIAL_KEYWORDS if k in blob),
        }
        top_cat, top_score = max(scores.items(), key=lambda x: x[1])
        if top_score == 0:
            return "Social"
        return top_cat

    def _infer_location_type(self, text: Optional[str]) -> Optional[str]:
        if not text:
            return None
        blob = text.lower()
        for label, keywords in self.LOCATION_KEYWORDS.items():
            if any(k in blob for k in keywords):
                return label
        return None

    @staticmethod
    def _dedupe_lower(items: Iterable[str]) -> List[str]:
        out, seen = [], set()
        for it in items:
            key = (it or "").strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(key)
        return out


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


class Storage:
    def __init__(self, path: str = OUTPUT_FILE) -> None:
        self.path = path

    def write(self, records: List[CommunityRecord]) -> None:
        payload = [r.to_dict() for r in records]
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        log.info("Wrote %d records to %s", len(payload), self.path)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


async def run(
    headed: bool = False,
    translate: bool = True,
    max_items_per_source: Optional[int] = None,
) -> None:
    translator = Translator(enabled=translate)
    transformer = Transformer(translator=translator)
    storage = Storage(OUTPUT_FILE)

    all_records: List[CommunityRecord] = []

    async with Crawler(headed=headed) as crawler:
        vak_parser = VakDelftParser(crawler)
        kaart_parser = DelftseKaartParser(crawler)
        tudelft_parser = TUDelftAssociationsParser(crawler)

        for url in TARGET_URLS:
            start = time.time()
            try:
                if "vak-delft.nl" in url:
                    raw_items = await vak_parser.collect(url, max_items=max_items_per_source)
                elif "delftsekaart.nl" in url:
                    raw_items = await kaart_parser.collect(url, max_items=max_items_per_source)
                elif "tudelft.nl" in url:
                    raw_items = await tudelft_parser.collect(url, max_items=max_items_per_source)
                else:
                    log.warning("No parser registered for %s", url)
                    continue
            except Exception as exc:
                log.exception("Crawl failed for %s: %s", url, exc)
                continue

            log.info("[%s] %d raw items collected (%.1fs)", url, len(raw_items), time.time() - start)

            for raw in raw_items:
                try:
                    record = transformer.transform(raw)
                except Exception as exc:
                    log.exception("Transform failed for %s: %s", raw.url, exc)
                    continue
                if record is not None:
                    all_records.append(record)

    storage.write(all_records)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrape Delft community data.")
    p.add_argument("--headed", action="store_true", help="Show the browser window.")
    p.add_argument("--no-translate", action="store_true", help="Disable NL->EN translation.")
    p.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Limit detail pages per source (debug).",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        asyncio.run(
            run(
                headed=args.headed,
                translate=not args.no_translate,
                max_items_per_source=args.max_items,
            )
        )
    except KeyboardInterrupt:
        log.warning("Interrupted by user.")
        return 130
    except Exception as exc:
        log.exception("Fatal error: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
