# GenAI RAG benchmark

A question-answering benchmark for retrieval-augmented generation over technical writing about RAG and LLMs.

## Questions

| File | Contents |
| --- | --- |
| `validation.jsonl` | 75 questions, each with two gold answers: `engineering` (a detailed technical answer) and `marketing` (one or two plain-language sentences). `engineering` is the reference persona. |
| `test.jsonl` | 30 further questions without gold answers, some deliberately outside the corpus (for example, question 225 asks about film casting). |

The question IDs are the original ones, so they are not consecutive.

The questions and gold answers come from the final project of UC Berkeley MIDS DATASCI 267 (Generative AI) and are
published here with the instructor's permission.

## Corpus

`sources.json` lists every source in load order; `ragplumber prepare genai-rag` downloads and extracts them.

| Source | Documents | Extraction | Chunks in the original build |
| --- | --- | --- | --- |
| Lilian Weng, "LLM Powered Autonomous Agents" | 1 | post body by HTML class | 63 |
| arXiv | 36 papers | PyMuPDF, one record per page | 3,843 |
| Wikipedia | 10 pages from 4 searches (titles pinned) | MediaWiki plain-text extract | 278 |
| Blogs (Lilian Weng, Chip Huyen, LangChain) | 8 posts | post body by HTML class | 373 |
| Enterprise RAG pages (Salesforce, Meilisearch, IBM, Oracle, NVIDIA) | 5 pages | page text without navigation, header and footer | 91 |
| **Total** | | | **4,648** |

Chunking is LangChain's `RecursiveCharacterTextSplitter` with 1,000 characters, 150 overlap and the separators
`["\n\n", "\n", ". ", " ", ""]`, applied to each page or document on its own.

The documents are not redistributed. Each belongs to its authors; arXiv papers carry their own licenses, and
Wikipedia text is CC BY-SA. Live pages change, so a rebuild may differ by a few chunks; the raw downloads are kept
under `raw/` so later rebuilds on the same machine are identical.
