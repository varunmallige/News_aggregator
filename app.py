"""
News Aggregation and Media Trend Analysis System
------------------------------------------------
Flask backend that
  1. scrapes public RSS feeds + one simple HTML page (requests + BeautifulSoup),
  2. removes duplicates using Python sets,
  3. extracts dates / emails / keywords and categorises articles with regex,
  4. analyses trends with Pandas and NumPy,
  5. saves CSV / JSON / TXT outputs and serves them for download,
  6. exposes a small JSON API consumed by templates/index.html.
"""

import html
import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from flask import Flask, abort, jsonify, render_template, send_from_directory

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

CSV_FILE = "collected_articles.csv"
JSON_FILE = "collected_articles.json"
REPORT_FILE = "media_trend_report.txt"
ALLOWED_DOWNLOADS = {CSV_FILE, JSON_FILE, REPORT_FILE}

CATEGORIES = ["Sports", "Technology", "Education", "Business", "Health", "General"]

REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; NewsTrendStudentProject/1.0; educational use)"
}
REQUEST_TIMEOUT = 10  # seconds

# Public RSS feeds (BBC, NPR, The Guardian, Al Jazeera)
RSS_FEEDS = [
    {"source": "BBC News", "url": "http://feeds.bbci.co.uk/news/rss.xml"},
    {"source": "BBC News", "url": "http://feeds.bbci.co.uk/news/technology/rss.xml"},
    {"source": "BBC News", "url": "http://feeds.bbci.co.uk/news/business/rss.xml"},
    {"source": "BBC News", "url": "http://feeds.bbci.co.uk/news/health/rss.xml"},
    {"source": "BBC News", "url": "http://feeds.bbci.co.uk/news/education/rss.xml"},
    {"source": "BBC News", "url": "http://feeds.bbci.co.uk/sport/rss.xml"},
    {"source": "NPR", "url": "https://feeds.npr.org/1001/rss.xml"},
    {"source": "NPR", "url": "https://feeds.npr.org/1019/rss.xml"},
    {"source": "NPR", "url": "https://feeds.npr.org/1006/rss.xml"},
    {"source": "NPR", "url": "https://feeds.npr.org/1128/rss.xml"},
    {"source": "The Guardian", "url": "https://www.theguardian.com/world/rss"},
    {"source": "The Guardian", "url": "https://www.theguardian.com/technology/rss"},
    {"source": "The Guardian", "url": "https://www.theguardian.com/sport/rss"},
    {"source": "Al Jazeera", "url": "https://www.aljazeera.com/xml/rss/all.xml"},
]

# One plain HTML news page, to demonstrate BeautifulSoup HTML scraping
HTML_PAGES = [{"source": "NPR (text edition)", "url": "https://text.npr.org/"}]

# --------------------------------------------------------------------------- #
# Regex patterns
# --------------------------------------------------------------------------- #
MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
DATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}"                       # 2026-12-07
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"             # 07/12/2026
    rf"|{MONTHS}\s+\d{{1,2}}(?:,\s*\d{{4}})?"      # Dec 7, 2026
    rf"|\d{{1,2}}\s+{MONTHS}(?:\s+\d{{4}})?)\b",   # 7 December 2026
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]{3,}")
TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")

CATEGORY_PATTERNS = {
    "Sports": re.compile(
        r"\b(?:football|soccer|cricket|tennis|olympic\w*|league|tournament|championship\w*|"
        r"goals?|coach\w*|nba|nfl|fifa|athlet\w*|world cup|grand slam|premier league|rugby|"
        r"golf\w*|f1|formula one|medal\w*|stadium\w*|players?|striker|midfielder|wicket|"
        r"innings|marathon|boxing|ufc|racing|fixture\w*|referee\w*)\b",
        re.I,
    ),
    "Technology": re.compile(
        r"\b(?:ai|artificial intelligence|software|tech\w*|cyber\w*|apps?|apple|google|"
        r"microsoft|robot\w*|chips?|semiconductor\w*|internet|startups?|smartphones?|quantum|"
        r"algorithm\w*|digital|online|social media|openai|chatbot\w*|computer\w*|"
        r"hack\w*|data centre\w*|data center\w*|satellite\w*|spacex|tesla|gadget\w*)\b",
        re.I,
    ),
    "Education": re.compile(
        r"\b(?:schools?|universit\w*|college\w*|students?|teachers?|exams?|education\w*|"
        r"curriculum|tuition|campus\w*|degrees?|academic\w*|pupils?|classroom\w*|"
        r"lecturer\w*|scholarship\w*|graduat\w*|a-levels?|gcse\w*)\b",
        re.I,
    ),
    "Business": re.compile(
        r"\b(?:econom\w*|markets?|stocks?|trade|tariffs?|banks?|banking|inflation|profits?|"
        r"compan(?:y|ies)|invest\w*|shares?|revenue\w*|business\w*|ceo|financ\w*|oil|"
        r"merger\w*|sales|retail\w*|prices?|interest rates?|gdp|budget|tax\w*|"
        r"earnings|bankrupt\w*|startup funding|shareholder\w*)\b",
        re.I,
    ),
    "Health": re.compile(
        r"\b(?:health\w*|hospital\w*|doctors?|diseases?|cancer|vaccin\w*|virus\w*|medical|"
        r"medicine\w*|patients?|nhs|covid|mental|drugs?|surgery|nurses?|clinic\w*|"
        r"outbreak\w*|wellbeing|diabetes|obesity|dementia|flu|treatment\w*|symptom\w*)\b",
        re.I,
    ),
}

STOPWORDS = set(
    """
    about above after again against also amid among another around because been before being
    below between both bring brings could does doing down during each even every from further
    gets getting going have having here herself himself into itself just know like make makes
    many might more most much must never next once only other ought over really said same
    says should since some such take than that their theirs them then there these they this
    those through today under until very want wants well were what when where which while who
    whom whose will with within without would year years your yours first last live news
    video watch report reports reported say still back made ahead now new one two three
    people time week weeks month months day days latest how why all and are but can for has
    had her his its not our out she the was you off per via may
    """.split()
)

# --------------------------------------------------------------------------- #
# Global state (kept in memory; files are written to /output after each scrape)
# --------------------------------------------------------------------------- #
STATE = {"articles": [], "stats": None, "meta": {"last_updated": None, "errors": [], "used_sample": False}}
SCRAPE_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Helper functions: text, dates, URLs
# --------------------------------------------------------------------------- #
def clean_text(raw):
    """Strip HTML tags/entities and collapse whitespace using regex."""
    if not raw:
        return ""
    text = html.unescape(TAG_RE.sub(" ", raw))
    return SPACE_RE.sub(" ", text).strip()


def tag_text(tag):
    return tag.get_text(strip=True) if tag else ""


def parse_date(raw):
    """Parse RSS (RFC 822) or ISO dates into an aware UTC datetime; default = now."""
    dt = None
    if raw:
        try:
            dt = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            try:
                dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            except ValueError:
                dt = None
    if dt is None:
        dt = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_url(url):
    """Lower-case, drop query string / fragment / trailing slash so URL duplicates match."""
    url = re.sub(r"[?#].*$", "", url.strip().lower())
    return url.rstrip("/")


def normalize_title(title):
    return SPACE_RE.sub(" ", re.sub(r"[^a-z0-9]+", " ", title.lower())).strip()


# --------------------------------------------------------------------------- #
# 1. Scraping
# --------------------------------------------------------------------------- #
def fetch_rss(feed):
    """Download one RSS feed and return a list of raw article dictionaries."""
    resp = requests.get(feed["url"], headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.content, "xml")
    items = []
    for item in soup.find_all("item"):
        items.append(
            {
                "title": clean_text(tag_text(item.find("title"))),
                "link": tag_text(item.find("link")),
                "published_raw": tag_text(item.find("pubDate")),
                "summary": clean_text(tag_text(item.find("description"))),
                "source": feed["source"],
            }
        )
    return items


def fetch_html_page(page):
    """Scrape article links from a simple HTML news page with BeautifulSoup."""
    resp = requests.get(page["url"], headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    link_pattern = re.compile(r"^/(?:nx-[\w-]+|\d{6,})/?")
    items = []
    for a in soup.find_all("a", href=True):
        title = clean_text(a.get_text(" "))
        if link_pattern.match(a["href"]) and len(title) > 25:
            items.append(
                {
                    "title": title,
                    "link": urljoin(page["url"], a["href"]),
                    "published_raw": "",
                    "summary": "",
                    "source": page["source"],
                }
            )
    return items


def safe_fetch(job):
    """Run one scrape job; return (label, items, error_message)."""
    kind, config = job
    try:
        items = fetch_rss(config) if kind == "rss" else fetch_html_page(config)
        return config["source"], items, None
    except Exception as exc:  # network errors must never crash the app
        return config["source"], [], f"{config['source']} ({exc.__class__.__name__})"


def sample_articles():
    """Offline fallback so the dashboard still works when no feed is reachable."""
    now = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000")
    rows = [
        ("Local football club wins league title after dramatic final match",
         "The team beat rivals 2-1 in front of a packed stadium, ending a ten year wait for the championship."),
        ("New AI chip promises faster smartphone performance",
         "A major technology company unveiled a processor built for artificial intelligence apps on phones."),
        ("University launches free online courses for students nationwide",
         "The college said the new digital curriculum will help thousands of students prepare for exams."),
        ("Central bank holds interest rates as inflation cools",
         "Markets rose and company shares gained after the bank said the economy remained stable."),
        ("Hospital trial shows promising results for new cancer vaccine",
         "Doctors reported that patients responded well to treatment, according to results published on 2026-12-01."),
        ("City council approves new public transport budget",
         "Residents can email feedback to transport@example.com before the plan is finalised."),
        ("Local football club wins league title after dramatic final match",
         "Duplicate entry used to demonstrate duplicate detection."),
    ]
    return [
        {"title": t, "link": f"https://example.com/sample/{i}", "published_raw": now,
         "summary": s, "source": "Sample Data"}
        for i, (t, s) in enumerate(rows, 1)
    ]


# --------------------------------------------------------------------------- #
# 2. Duplicate detection (Python sets)
# --------------------------------------------------------------------------- #
def remove_duplicates(raw_articles):
    """Return (unique_articles, duplicates_removed) using sets of URLs and titles."""
    seen_urls, seen_titles = set(), set()
    unique, duplicates = [], 0
    for art in raw_articles:
        if not art["title"] or not art["link"]:
            continue
        url_key = normalize_url(art["link"])
        title_key = normalize_title(art["title"])
        if url_key in seen_urls or title_key in seen_titles:
            duplicates += 1
            continue
        seen_urls.add(url_key)
        seen_titles.add(title_key)
        unique.append(art)
    return unique, duplicates


# --------------------------------------------------------------------------- #
# 3. Regex extraction + categorisation
# --------------------------------------------------------------------------- #
def extract_keywords(text):
    """Lower-cased unique keywords, in order of first appearance, stop-words removed."""
    seen, keywords = set(), []
    for word in WORD_RE.findall(text):
        w = word.lower().strip("'-")
        if len(w) > 3 and w not in STOPWORDS and w not in seen:
            seen.add(w)
            keywords.append(w)
    return keywords


def categorize(title, summary):
    """Keyword-score each category with regex (title hits count double)."""
    scores = {
        cat: 2 * len(rx.findall(title)) + len(rx.findall(summary))
        for cat, rx in CATEGORY_PATTERNS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General"


def enrich(raw):
    """Turn a raw scraped record into the final article dictionary."""
    title, summary = raw["title"], raw["summary"]
    text = f"{title}. {summary}"
    published = parse_date(raw["published_raw"])
    return {
        "title": title,
        "link": raw["link"],
        "source": raw["source"],
        "published": published.strftime("%Y-%m-%d %H:%M"),
        "summary": summary,
        "category": categorize(title, summary),
        "keywords": extract_keywords(text)[:8],
        "dates_found": sorted(set(DATE_RE.findall(text))),
        "emails_found": sorted(set(EMAIL_RE.findall(text))),
        "word_count": len(re.findall(r"\b\w+\b", summary)),
    }


# --------------------------------------------------------------------------- #
# 4. Trend analysis (Pandas + NumPy)
# --------------------------------------------------------------------------- #
def analyze(articles, duplicates_removed):
    stats = {
        "total": len(articles),
        "duplicates_removed": int(duplicates_removed),
        "top_category": "-",
        "avg_word_count": 0.0,
        "std_word_count": 0.0,
        "max_word_count": 0,
        "min_word_count": 0,
        "median_word_count": 0.0,
        "category_counts": {c: 0 for c in CATEGORIES},
        "source_counts": {},
        "source_category": {},
        "top_keywords": [],
        "articles_with_dates": 0,
        "articles_with_emails": 0,
    }
    if not articles:
        return stats

    df = pd.DataFrame(articles)

    # Pandas: category-wise and source-wise distribution
    cat_counts = df["category"].value_counts().reindex(CATEGORIES, fill_value=0)
    src_counts = df["source"].value_counts()
    cross = pd.crosstab(df["source"], df["category"]).reindex(columns=CATEGORIES, fill_value=0)

    stats["category_counts"] = {c: int(n) for c, n in cat_counts.items()}
    stats["source_counts"] = {s: int(n) for s, n in src_counts.items()}
    stats["source_category"] = {s: {c: int(v) for c, v in row.items()} for s, row in cross.iterrows()}
    stats["top_category"] = str(cat_counts.idxmax())

    # NumPy: summary-length statistics (articles that have a summary)
    lengths = np.array([a["word_count"] for a in articles if a["word_count"] > 0], dtype=float)
    if lengths.size:
        stats["avg_word_count"] = round(float(np.mean(lengths)), 1)
        stats["std_word_count"] = round(float(np.std(lengths)), 1)
        stats["max_word_count"] = int(np.max(lengths))
        stats["min_word_count"] = int(np.min(lengths))
        stats["median_word_count"] = round(float(np.median(lengths)), 1)

    # Top 10 keywords (each article counts a keyword once)
    counter = Counter()
    for a in articles:
        counter.update(set(extract_keywords(f"{a['title']}. {a['summary']}")))
    stats["top_keywords"] = [{"keyword": k, "count": int(c)} for k, c in counter.most_common(10)]

    stats["articles_with_dates"] = sum(1 for a in articles if a["dates_found"])
    stats["articles_with_emails"] = sum(1 for a in articles if a["emails_found"])
    return stats


# --------------------------------------------------------------------------- #
# 5. File storage
# --------------------------------------------------------------------------- #
def build_report(articles, stats, generated_at):
    line = "=" * 64
    total = max(stats["total"], 1)
    out = [line, "  MEDIA TREND REPORT", f"  Generated: {generated_at}", line, ""]

    out += ["1. OVERVIEW", "-" * 64]
    out += [
        f"Total unique articles : {stats['total']}",
        f"Duplicates removed    : {stats['duplicates_removed']}",
        f"Top category          : {stats['top_category']}",
        f"Number of sources     : {len(stats['source_counts'])}",
        f"Articles with dates   : {stats['articles_with_dates']}",
        f"Articles with emails  : {stats['articles_with_emails']}",
        "",
    ]

    out += ["2. CATEGORY DISTRIBUTION (Pandas)", "-" * 64]
    for cat, n in stats["category_counts"].items():
        out.append(f"{cat:<12} {n:>5}   {n / total * 100:5.1f}%   {'#' * int(n / total * 40)}")
    out.append("")

    out += ["3. SOURCE DISTRIBUTION (Pandas)", "-" * 64]
    for src, n in stats["source_counts"].items():
        out.append(f"{src:<22} {n:>5}   {n / total * 100:5.1f}%")
    out.append("")

    out += ["4. SUMMARY LENGTH STATISTICS in words (NumPy)", "-" * 64]
    out += [
        f"Mean               : {stats['avg_word_count']}",
        f"Standard deviation : {stats['std_word_count']}",
        f"Maximum            : {stats['max_word_count']}",
        f"Minimum            : {stats['min_word_count']}",
        f"Median             : {stats['median_word_count']}",
        "",
    ]

    out += ["5. TOP 10 KEYWORDS", "-" * 64]
    for i, kw in enumerate(stats["top_keywords"], 1):
        out.append(f"{i:>2}. {kw['keyword']:<20} {kw['count']}")
    out.append("")

    out += ["6. SOURCE x CATEGORY TABLE", "-" * 64]
    if articles:
        cross = pd.DataFrame(stats["source_category"]).T.reindex(columns=CATEGORIES, fill_value=0)
        out.append(cross.to_string())
    out.append("")

    out += ["7. LATEST 10 HEADLINES", "-" * 64]
    for a in articles[:10]:
        out.append(f"[{a['category']}] {a['title']}  ({a['source']}, {a['published']})")
    out.append("")
    return "\n".join(out)


def save_outputs(articles, stats, generated_at):
    # CSV (lists are flattened to text)
    df = pd.DataFrame(articles)
    if not df.empty:
        for col in ("keywords", "dates_found", "emails_found"):
            df[col] = df[col].apply(lambda v: "; ".join(v))
    df.to_csv(OUTPUT_DIR / CSV_FILE, index=False, encoding="utf-8")

    # JSON
    payload = {
        "generated_at": generated_at,
        "total_articles": stats["total"],
        "duplicates_removed": stats["duplicates_removed"],
        "articles": articles,
    }
    (OUTPUT_DIR / JSON_FILE).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Text report
    (OUTPUT_DIR / REPORT_FILE).write_text(build_report(articles, stats, generated_at), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_pipeline():
    jobs = [("rss", f) for f in RSS_FEEDS] + [("html", p) for p in HTML_PAGES]
    raw, errors = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _label, items, err in pool.map(safe_fetch, jobs):
            raw.extend(items)
            if err:
                errors.append(err)

    used_sample = False
    if not raw:
        raw, used_sample = sample_articles(), True

    unique, duplicates = remove_duplicates(raw)
    articles = [enrich(r) for r in unique]
    articles.sort(key=lambda a: a["published"], reverse=True)

    stats = analyze(articles, duplicates)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_outputs(articles, stats, generated_at)

    STATE["articles"] = articles
    STATE["stats"] = stats
    STATE["meta"] = {
        "last_updated": generated_at,
        "errors": sorted(set(errors)),
        "used_sample": used_sample,
    }


def load_previous_run():
    """If the app was run before, reload the saved JSON so the dashboard isn't empty."""
    path = OUTPUT_DIR / JSON_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        articles = data["articles"]
        STATE["articles"] = articles
        STATE["stats"] = analyze(articles, data.get("duplicates_removed", 0))
        STATE["meta"]["last_updated"] = data.get("generated_at")
    except (OSError, ValueError, KeyError):
        STATE["stats"] = analyze([], 0)


# --------------------------------------------------------------------------- #
# Flask app
# --------------------------------------------------------------------------- #
app = Flask(__name__)


def current_payload():
    return jsonify({"articles": STATE["articles"], "stats": STATE["stats"], "meta": STATE["meta"]})


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    return current_payload()


@app.route("/api/scrape", methods=["POST"])
def api_scrape():
    if not SCRAPE_LOCK.acquire(blocking=False):
        return jsonify({"error": "A scrape is already running. Try again in a moment."}), 409
    try:
        run_pipeline()
    finally:
        SCRAPE_LOCK.release()
    return current_payload()


@app.route("/download/<filename>")
def download(filename):
    if filename not in ALLOWED_DOWNLOADS or not (OUTPUT_DIR / filename).exists():
        abort(404)
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


load_previous_run()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
