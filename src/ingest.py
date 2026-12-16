"""Run python -m src.ingest --download once, then python -m src.ingest offline."""
import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[1] / "data"
DOCS = DATA / "docs"
CACHE = DATA / ".cache"
BASE = "https://docs.opnsense.org/"
PAGES = {
    "hardware/quickstart.html": "Quickstart / getting started",
    "manual/install.html": "Initial Installation & Configuration",
    "hardware/serial_connectivity.html": "Serial Console connectivity",
    "manual/gateways.html": "Gateways",
    "hardware/support.html": "Support",
}
LICENSE = "https://api.github.com/repos/opnsense/docs/contents/LICENSE"
MODEL = ("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/"
         "resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/")


def embedding_text(title, heading, text):
    return f"{title}\n{heading}\n{text}"


def article(html, title):
    soup = BeautifulSoup(html, "html.parser")
    main = soup.select_one('[role="main"]')
    if not main:
        raise ValueError(f"Missing article for {title}")
    for item in main.select("nav, script, style, footer, header, .headerlink, .toctree-wrapper"):
        item.decompose()
    if not main.h1 or main.h1.get_text(strip=True) != title or len(main.find_all("p")) < 3:
        raise ValueError(f"Unexpected content for {title}: {ascii(str(main.h1))}")
    return main


def fetch(url):
    response = requests.get(url, timeout=40)
    response.raise_for_status()
    return response.content


def download():
    DOCS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    for path, title in PAGES.items():
        html = fetch(BASE + path)
        article(html, title)
        (DOCS / Path(path).name).write_bytes(html)
        print(title, len(html))
    for name in ("sentence_bert_config.json", "tokenizer.json"):
        content = fetch(MODEL + name)
        json.loads(content)
        (CACHE / name).write_bytes(content)
    notice = base64.b64decode(json.loads(fetch(LICENSE))["content"])
    if b"OPNsense documentation" not in notice or b"Redistribution and use" not in notice:
        raise ValueError("Unexpected documentation licence")
    (DATA / "OPNsense-LICENSE.txt").write_bytes(notice)


def clean(tag):
    return " ".join(tag.get_text().split())


def sections(main):
    """Read blocks in page order. Never include nested table cells twice."""
    heading, anchor, blocks = "", "", []
    for tag in main.select("h1,h2,h3,h4,h5,h6,p,dt,pre,tr,li"):
        if tag.name.startswith("h"):
            if blocks:
                yield heading, anchor, blocks
            heading = clean(tag)
            parent = tag.find_parent("section")
            anchor = tag.get("id") or (parent.get("id", "") if parent else "")
            blocks = []
            continue
        if tag.find_parent("tr"):
            continue
        if tag.name == "tr":
            text = " | ".join(clean(cell) for cell in tag.select("th,td"))
        elif tag.name == "pre":
            text = tag.get_text().strip()
        elif tag.name == "li":
            if tag.find("p"):
                continue
            text = "- " + clean(tag)
        else:
            text = clean(tag)
            if tag.parent.name == "li":
                item = tag.parent
                number = len(item.find_previous_siblings("li")) + int(item.parent.get("start", 1))
                prefix = f"{number}. " if item.parent.name == "ol" else "- "
                text = prefix + text
            if "admonition-title" in tag.get("class", []):
                continue
            note = tag.find_parent(class_="admonition")
            if note and (label := note.select_one(".admonition-title")):
                text = clean(label) + ": " + text
        if text:
            blocks.append(text)
    if blocks:
        yield heading, anchor, blocks


def tokenizer():
    config = json.loads((CACHE / "sentence_bert_config.json").read_bytes())
    tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok, config["max_seq_length"]


def chunk_section(blocks, fits):
    """Pack complete paragraphs first. Split oversized blocks at lines or spaces."""
    def pieces(text):
        if fits(text):
            yield text
            return
        if "\n" in text:
            for line in text.splitlines():
                if line.strip():
                    yield from pieces(line)
            return
        words = text.split()
        if len(words) < 2:
            raise ValueError("Single word exceeds token budget")
        mid = len(words) // 2
        yield from pieces(" ".join(words[:mid]))
        yield from pieces(" ".join(words[mid:]))

    group = []
    for block in blocks:
        for part in pieces(block):
            if group and not fits("\n".join(group + [part])):
                yield "\n".join(group)
                # Carry one short instruction, never an entire previous chunk.
                last = group[-1]
                group = [last] if (len(group) > 1 and len(last.split()) <= 18
                                   and fits(last + "\n" + part)) else []
            group.append(part)
    if group:
        yield "\n".join(group)


def build():
    tok, limit = tokenizer()
    chunks, sources = [], []
    for path, title in PAGES.items():
        raw = (DOCS / Path(path).name).read_bytes()
        main = article(raw, title)
        footer = BeautifulSoup(raw, "html.parser").select_one("footer")
        if not footer or "Copyright" not in footer.text:
            raise ValueError(f"Missing copyright for {title}")
        copyright_text = next(line.strip() for line in footer.stripped_strings if "Copyright" in line)
        url = BASE + path
        sources.append(dict(title=title, url=url, copyright=copyright_text,
                            sha256=hashlib.sha256(raw).hexdigest()))
        start, words = len(chunks), 0
        for heading, anchor, blocks in sections(main):
            source = url + ("#" + anchor if anchor else "")
            words += sum(len(b.split()) for b in blocks)

            def fits(text):
                full = embedding_text(title, heading, text)
                return len(text.split()) <= 200 and len(tok.encode(full).ids) <= limit

            for text in chunk_section(blocks, fits):
                if not fits(text):
                    raise ValueError(f"Chunk exceeds embedding limit: {source}")
                key = hashlib.sha256(f"{source}\n{text}".encode()).hexdigest()[:16]
                chunks.append(dict(chunk_id=key, document_title=title,
                                   section_heading=heading, text=text, source_url=source))
        if len(chunks) == start:
            raise ValueError(f"Empty document: {title}")
        print(title, words, "words,", len(chunks) - start, "chunks")
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Duplicate chunks detected")
    return chunks, sources


def run():
    if not (DATA / "OPNsense-LICENSE.txt").is_file():
        raise ValueError("Missing licence. Run with --download first.")
    chunks, sources = build()
    for name, records in [("sources", sources), ("chunks", chunks)]:
        output = DATA / f"{name}.json"
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Refresh pages, licence and tokenizer")
    if parser.parse_args().download:
        download()
    run()
