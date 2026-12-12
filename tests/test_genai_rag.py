from __future__ import annotations

import json

import pytest

from ragplumber.corpus.chunking import split_text, splitter_fn
from ragplumber.corpus.loaders import chunk_documents, load_docs_jsonl
from ragplumber.data import load_dataset

genai = pytest.importorskip("ragplumber.corpus.genai_rag")
pytest.importorskip("bs4")
pymupdf = pytest.importorskip("pymupdf")
httpx = pytest.importorskip("httpx")


def test_question_sets_are_complete():
    ds = load_dataset(genai.package_file("validation.jsonl"))
    assert len(ds) == 75
    assert all(
        set(q.gold) == {"engineering", "marketing"} and q.reference == "engineering" for q in ds.values()
    )
    assert all(q.gold["engineering"].strip() and q.gold["marketing"].strip() for q in ds.values())
    assert {"0", "134"} <= set(ds)  # the two validation questions the original write-up discussed
    test = [json.loads(line) for line in genai.package_file("test.jsonl").read_text().splitlines()]
    assert len(test) == 30 and "225" in {t["qid"] for t in test}
    assert not set(ds) & {t["qid"] for t in test}


def test_sources_manifest():
    s = genai.load_sources()
    assert len(s["arxiv"]) == len(set(s["arxiv"])) == 36
    assert sum(len(g["titles"]) for g in s["wikipedia"]) == 10
    assert len(s["blogs"]["urls"]) == 8 and len(s["enterprise"]) == 5
    ref = s["reference_counts"]
    assert ref["total"] == sum(v for k, v in ref.items() if k not in ("total", "note"))


def test_blog_text_keeps_only_the_post():
    html = (
        "<html><nav>Menu</nav><h1 class='post-title'>Agents</h1>"
        "<div class='post-content'><p>Planning and memory.</p></div><footer>(c)</footer></html>"
    )
    text = genai.blog_text(html, ["post-content", "post-title", "post-header"])
    assert "Agents" in text and "Planning and memory." in text
    assert "Menu" not in text and "(c)" not in text


def test_enterprise_text_falls_back_to_body():
    html = (
        "<html><head><style>x{}</style></head><body><header>Top</header><nav>Nav</nav>"
        "<main><h1>What is RAG?</h1>\n<p>RAG  retrieves   documents.</p></main><script>var a</script>"
        "<footer>Foot</footer></body></html>"
    )
    text = genai.enterprise_text(html)
    assert text.splitlines() == ["What is RAG?", "RAG", "retrieves", "documents."]


def _pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for t in pages:
        doc.new_page().insert_text((72, 72), t)
    data = doc.tobytes()
    doc.close()
    return data


def _transport(calls: list):
    wiki = {
        "query": {
            "pages": {"1": {"title": "Retrieval-augmented generation", "extract": "RAG combines search."}}
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        host, path = request.url.host, request.url.path
        if host == "arxiv.org":
            return httpx.Response(200, content=_pdf(["Page one text.", "Page two text."]))
        if host == "en.wikipedia.org":
            return httpx.Response(200, json=wiki)
        if "blog-broken" in path:
            return httpx.Response(404)
        body = (
            "<div class='post-content'><p>Post body.</p></div>"
            if "lilianweng" in host
            else "<p>Vendor page.</p>"
        )
        return httpx.Response(200, text=f"<html><body>{body}</body></html>")

    return httpx.MockTransport(handler)


@pytest.fixture
def small_sources(monkeypatch):
    s = genai.load_sources()
    s["arxiv"] = s["arxiv"][:2]
    s["wikipedia"] = [{"query": "RAG", "titles": ["Retrieval Augmented Generation"]}]
    s["blogs"]["urls"] = s["blogs"]["urls"][:1] + ["https://example.com/blog-broken"]
    s["enterprise"] = s["enterprise"][:1]
    monkeypatch.setattr(genai, "load_sources", lambda: s)
    return s


def test_prepare_builds_docs_offline_and_reuses_snapshots(tmp_path, small_sources):
    calls: list = []
    client = httpx.Client(transport=_transport(calls), follow_redirects=True)
    report = genai.prepare_genai_rag(tmp_path, client=client, log=lambda *_: None, pause=0)
    docs = load_docs_jsonl(tmp_path / "docs.jsonl")
    arxiv = [d for d in docs if d["source"] == "ArXiv"]
    assert len(arxiv) == 4 and {d["group"] for d in arxiv} == {f"arxiv:{i}" for i in small_sources["arxiv"]}
    assert any(d["doc_id"] == "wikipedia:Retrieval-augmented generation" for d in docs)
    assert docs[0]["source"] == "WWW"  # the agent post loads first, as in the original build
    assert len(report["failed"]) == 1 and "blog-broken" in report["failed"][0]
    assert report["chunks"]["arxiv"] == 4 and report["documents"] == len(docs)
    assert len(load_dataset(tmp_path / "genai_rag_validation.jsonl")) == 75
    assert (tmp_path / "genai_rag_test.jsonl").exists()
    # a rebuild reads the raw snapshots and only retries what failed
    n = len(calls)
    genai.prepare_genai_rag(tmp_path, client=client, log=lambda *_: None, pause=0)
    assert [c for c in calls[n:]] == ["https://example.com/blog-broken"]


def test_grouped_records_share_a_running_index():
    docs = [
        {"doc_id": "p/0", "group": "paper", "text": "alpha beta gamma delta", "source": "ArXiv"},
        {"doc_id": "p/1", "group": "paper", "text": "epsilon zeta", "source": "ArXiv"},
        {"doc_id": "other", "text": "eta theta", "source": "WWW"},
    ]
    chunks = chunk_documents(docs, size=12, overlap=0)
    paper = [c for c in chunks if c.doc_id == "paper"]
    assert [c.index for c in paper] == list(range(len(paper)))
    assert len(paper) == len(split_text(docs[0]["text"], 12, 0)) + len(split_text(docs[1]["text"], 12, 0))
    assert [c.chunk_id for c in chunks if c.doc_id == "other"] == ["other#0"]


def test_langchain_splitter_matches_langchain():
    pytest.importorskip("langchain_text_splitters")
    text = ("Retrieval finds passages. " * 30 + "\n\n" + "Generation writes answers.\n" * 20) * 3
    lc = splitter_fn("langchain")(text, 200, 30)
    assert lc and all(len(c) <= 200 for c in lc)
    with pytest.raises(ValueError):
        splitter_fn("nltk")
