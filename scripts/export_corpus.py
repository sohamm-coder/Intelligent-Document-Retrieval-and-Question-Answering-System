"""Export the indexed corpus to docs/corpus.json for the GitHub Pages demo.

Uses the same sentence splitter and sliding-window settings as
build_sentence_index.py (window_size=4, stride=1) so the browser demo
retrieves over exactly the chunks the Python pipeline indexes.

Phone numbers are removed before export because the site is public.

Run from the repo root:
    python scripts/export_corpus.py              # index data/
    python scripts/export_corpus.py sample_data  # index the demo document
"""
import json
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data"
SOURCE_DIRS = [os.path.join(ROOT, "extracted_texts"), os.path.join(ROOT, "profession_summaries")]
OUTPUT_PATH = os.path.join("docs", "corpus.json")
WINDOW_SIZE = 4
STRIDE = 1

LABELS = {
    "extracted_texts": "Extracted text",
    "student": "Student summary",
    "technical_professional": "Technical summary",
    "non-technical_reader": "Non-technical summary",
}

PHONE_LINE = re.compile(r"^.*Phone Number:.*\n?", re.MULTILINE)
PHONE = re.compile(r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\s*\|?\s*")


def redact(text):
    text = PHONE_LINE.sub("", text)
    return PHONE.sub("", text)


def split_into_sentences(text):
    """Same logic as build_sentence_index.py.

    Returns (sentences, display, mode). `display` holds the same segments
    with their original whitespace so the site can show the text faithfully
    when the splitter falls back to fixed 200-character blocks.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    mode = "sentence"
    if len(sentences) <= 1:
        sentences = [text[i:i + 200] for i in range(0, len(text), 200)]
        mode = "fixed"
    kept = [s for s in sentences if len(s.strip()) > 5]
    return [s.strip() for s in kept], kept, mode


def window_ranges(n, window_size=WINDOW_SIZE, stride=STRIDE):
    if n < window_size:
        return [(0, n)]
    return [(i, i + window_size) for i in range(0, n - window_size + 1, stride)]


def label_for(folder, fname):
    if folder.endswith("extracted_texts"):
        return LABELS["extracted_texts"]
    for key, label in LABELS.items():
        if fname.endswith(f"_{key}.txt"):
            return label
    return os.path.splitext(fname)[0]


def main():
    documents, chunks = [], []
    for folder in SOURCE_DIRS:
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".txt"):
                continue
            with open(os.path.join(folder, fname), "r", encoding="utf-8") as f:
                text = redact(f.read())
            sents, display, mode = split_into_sentences(text)
            if not sents:
                continue
            doc_id = len(documents)
            documents.append({
                "id": doc_id,
                "file": fname,
                "folder": folder,
                "label": label_for(folder, fname),
                "split": mode,
                "text": text.strip(),
                "sentences": sents,
                "display": display,
            })
            for start, end in window_ranges(len(sents)):
                chunks.append({
                    "doc": doc_id,
                    "start": start,
                    "end": end,
                    "text": " ".join(sents[start:end]),
                })

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "documents": documents,
            "chunks": chunks,
        }, f, ensure_ascii=False, indent=1)
    print(f"Exported {len(documents)} documents and {len(chunks)} chunks to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
