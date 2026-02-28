# RAG Pipeline for Pittsburgh/CMU QA

End-to-end RAG pipeline: retrieves relevant chunks from a knowledge base, then generates answers via a local LLM (Ollama).

## Requirements

- Python 3.10+
- [Ollama](https://ollama.ai) (for generation)

## Setup

```bash
pip install -r requirements.txt
ollama pull mistral
```

## Running the Pipeline

With pre-built indices (included in repo):

```bash
python pipeline.py --questions queries/leaderboard_queries.json --output system_outputs/output.json
```

Options: `--retrieval-mode` (dense | sparse | hybrid), `--model`, `--top-k`

## Rebuilding the Knowledge Base

To scrape, chunk, and re-index from scratch:

```bash
python rebuild_kb.py --scrape
```

Then run the pipeline as above.

## File Structure

```
├── pipeline.py              # Main entry point
├── rebuild_kb.py            # Scrape → chunk → index
├── preprocessing/chunker.py
├── indexing/build_indices.py
├── retrievers/              # dense, sparse, hybrid
├── generation/generator_ollama.py
├── scraping/                # Web scrapers
├── config/sites.yaml        # Scrape targets
├── queries/                 # Question sets
├── data/
│   ├── chunks/              # Pre-chunked documents
│   ├── indices/             # FAISS + BM25 indices
│   └── eval/                # Eval set
└── requirements.txt
```
