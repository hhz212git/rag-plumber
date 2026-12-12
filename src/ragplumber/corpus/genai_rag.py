"""The GenAI RAG corpus: 36 arXiv papers, 10 Wikipedia pages, 9 blog posts and 5 enterprise RAG pages on
retrieval-augmented generation and LLMs, with 75 validation questions answered for two personas.

The documents are not redistributed. ``prepare_genai_rag`` downloads each source, extracts its text the same way
the original LangChain build did (PyMuPDF per PDF page, BeautifulSoup with the same class filters, the Wikipedia
plain-text extract), and writes ``docs.jsonl``. Raw downloads are kept under ``raw/`` so a rebuild reuses them
instead of fetching pages that may have changed.

Each arXiv page is its own record (the original split each page separately); records carry a ``group`` (the paper)
so chunk indexes run across a paper's pages and neighbour checks work across page breaks.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable
from importlib import resources
from pathlib import Path

from ..io import write_json, write_jsonl

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/115.0.0.0 Safari/537.36"
)
WIKI_UA = "rag-plumber/0.1 (https://github.com/hhz212git/rag-plumber; corpus rebuild)"
WIKI_API = "https://en.wikipedia.org/w/api.php"


def package_file(name: str) -> Path:
    return Path(str(resources.files("ragplumber") / "datasets" / "genai_rag" / name))


def load_sources() -> dict:
    return json.loads(package_file("sources.json").read_text(encoding="utf-8"))


# --- text extraction (pure functions, tested offline) ----------------------------------------------------------


def _bs4():
    try:
        import bs4
    except ImportError as e:  # pragma: no cover
        raise ImportError('install the corpus extra: pip install "rag-plumber[genai-rag]"') from e
    return bs4


def blog_text(html: str, classes: list[str]) -> str:
    """What LangChain's WebBaseLoader returns with a SoupStrainer on ``classes``: the matching elements' text."""
    bs4 = _bs4()
    soup = bs4.BeautifulSoup(html, "html.parser", parse_only=bs4.SoupStrainer(class_=tuple(classes)))
    return soup.get_text()


def enterprise_text(html: str) -> str:
    """The original enterprise-page cleaner: blog classes if present, else the body without script, style,
    nav, footer and header; whitespace collapsed to one phrase per line."""
    bs4 = _bs4()
    soup = bs4.BeautifulSoup(html, "html.parser")
    div = soup.find(class_=("post-content", "post-title", "post-header"))
    if div and div.get_text().strip():
        text = div.get_text()
    else:
        for el in soup(["script", "style", "nav", "footer", "header"]):
            el.decompose()
        text = soup.get_text()
    lines = (line.strip() for line in text.splitlines())
    phrases = (p.strip() for line in lines for p in line.split("  "))
    return "\n".join(p for p in phrases if p)


def pdf_pages(data: bytes) -> list[str]:
    """Plain text of every page, as LangChain's PyMuPDFLoader extracts it."""
    try:
        import pymupdf
    except ImportError as e:  # pragma: no cover
        raise ImportError('install the corpus extra: pip install "rag-plumber[genai-rag]"') from e
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return [page.get_text() for page in doc]


def wiki_extract(payload: dict) -> tuple[str, str]:
    """(title, plain text) from a MediaWiki ``prop=extracts&explaintext`` response."""
    pages = payload["query"]["pages"]
    page = next(iter(pages.values()))
    if "missing" in page:
        raise LookupError(f"no Wikipedia page {page.get('title')!r}")
    return page["title"], page.get("extract", "")


# --- downloading with a local snapshot --------------------------------------------------------------------------


def _key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:16]


class Fetcher:
    """GET with a raw-file snapshot: a file already under ``raw_dir`` is reused, never re-downloaded."""

    def __init__(self, raw_dir: Path, client=None, pause: float = 0.5, log: Callable = print):
        import httpx

        self.raw = Path(raw_dir)
        self.raw.mkdir(parents=True, exist_ok=True)
        self.client = client or httpx.Client(follow_redirects=True, timeout=60)
        self.pause = pause
        self.log = log

    def get(self, url: str, name: str, headers: dict | None = None, params: dict | None = None) -> bytes:
        path = self.raw / name
        if path.exists():
            return path.read_bytes()
        r = self.client.get(url, headers=headers or {}, params=params)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        if self.pause:
            time.sleep(self.pause)
        return r.content


# --- the build ----------------------------------------------------------------------------------------------------


def build_docs(fetch: Fetcher, sources: dict, log: Callable = print) -> tuple[list[dict], list[str]]:
    """Every document record, in the original load order, plus a list of sources that failed."""
    docs: list[dict] = []
    failed: list[str] = []

    def web(url: str, extract: Callable[[str], str], source: str, headers: dict | None = None) -> None:
        try:
            html = fetch.get(url, f"web/{_key(url)}.html", headers=headers).decode("utf-8", errors="replace")
            text = extract(html)
            if not text.strip():
                raise ValueError("no text extracted")
            docs.append({"doc_id": f"web:{_key(url)}", "text": text, "source": source, "url": url})
            log(f"{len(text):>8} chars  {url}")
        except Exception as e:  # keep going; report at the end
            failed.append(f"{url}: {e}")
            log(f"FAILED  {url}: {e}")

    agent = sources["agent_post"]
    web(agent["url"], lambda h: blog_text(h, agent["classes"]), "WWW")

    for arxiv_id in sources["arxiv"]:
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        try:
            pages = pdf_pages(fetch.get(url, f"arxiv/{arxiv_id}.pdf"))
            for n, text in enumerate(pages):
                docs.append(
                    {
                        "doc_id": f"arxiv:{arxiv_id}/p{n}",
                        "group": f"arxiv:{arxiv_id}",
                        "text": text,
                        "source": "ArXiv",
                        "url": f"https://arxiv.org/abs/{arxiv_id}",
                        "page": n,
                    }
                )
            log(f"{len(pages):>8} pages  arXiv {arxiv_id}")
        except Exception as e:
            failed.append(f"arXiv {arxiv_id}: {e}")
            log(f"FAILED  arXiv {arxiv_id}: {e}")

    for group in sources["wikipedia"]:
        for title in group["titles"]:
            params = {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "redirects": 1,
                "titles": title,
                "format": "json",
            }
            try:
                raw = fetch.get(
                    WIKI_API, f"wikipedia/{_key(title)}.json", headers={"User-Agent": WIKI_UA}, params=params
                )
                resolved, text = wiki_extract(json.loads(raw))
                docs.append(
                    {
                        "doc_id": f"wikipedia:{resolved}",
                        "text": text,
                        "source": "Wikipedia",
                        "url": f"https://en.wikipedia.org/wiki/{resolved.replace(' ', '_')}",
                    }
                )
                log(f"{len(text):>8} chars  Wikipedia: {resolved}")
            except Exception as e:
                failed.append(f"Wikipedia {title}: {e}")
                log(f"FAILED  Wikipedia {title}: {e}")

    blogs = sources["blogs"]
    for url in blogs["urls"]:
        web(url, lambda h, c=blogs["classes"]: blog_text(h, c), "WWW")
    for url in sources["enterprise"]:
        web(url, enterprise_text, "WWW", headers={"User-Agent": BROWSER_UA})
    return docs, failed


def chunk_counts(docs: list[dict], size: int, overlap: int, splitter: str) -> dict[str, int]:
    """Chunks per source family, for comparison with the reference build."""
    from .chunking import splitter_fn

    split = splitter_fn(splitter)
    sources = load_sources()
    blog_urls, agent = set(sources["blogs"]["urls"]), sources["agent_post"]["url"]
    counts: dict[str, int] = {}
    for d in docs:
        if d.get("url") == agent:
            k = "agent_post"
        elif d["source"] == "ArXiv":
            k = "arxiv"
        elif d["source"] == "Wikipedia":
            k = "wikipedia"
        else:
            k = "blogs" if d.get("url") in blog_urls else "enterprise"
        counts[k] = counts.get(k, 0) + len(split(d["text"], size, overlap))
    counts["total"] = sum(counts.values())
    return counts


def prepare_genai_rag(out_dir: str | Path, client=None, log: Callable = print, pause: float = 0.5) -> dict:
    """Download the corpus into ``out_dir`` and copy the question sets beside it. Returns a build report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sources = load_sources()
    fetch = Fetcher(out / "raw", client=client, pause=pause, log=log)
    docs, failed = build_docs(fetch, sources, log)
    write_jsonl(out / "docs.jsonl", docs)
    for name in ("validation.jsonl", "test.jsonl"):
        shutil.copyfile(package_file(name), out / f"genai_rag_{name}")
    ck = sources["chunking"]
    counts = chunk_counts(docs, ck["size"], ck["overlap"], ck["splitter"])
    report = {
        "documents": len(docs),
        "chunks": counts,
        "reference_chunks": sources["reference_counts"],
        "failed": failed,
    }
    write_json(out / "build_report.json", report)
    return report
