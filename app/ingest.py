"""
Parse Lenny's Podcast transcripts and ingest into ChromaDB.
Run once: python -m app.ingest
"""

import re
import sys
from pathlib import Path

import chromadb

from app.config import TRANSCRIPTS_DIR, CHROMA_DIR, CHUNK_TURN_COUNT, CHUNK_OVERLAP_TURNS

SPEAKER_RE = re.compile(r"^(.+?)\s*\((\d{2}:\d{2}:\d{2})\):\s*$")
TIMESTAMP_ONLY_RE = re.compile(r"^\((\d{2}:\d{2}:\d{2})\):\s*$")

SKIP_FILES = {"EOY Review", "Teaser_2021", "Interview Q Compilation", "Failure"}

SPONSOR_KEYWORDS = [
    "brought to you by", "this episode is brought", "head over to",
    "sign up and get", "use code", "promo code", "limited time offer",
    "visit productboard", "visit descript", "getdx.com", "brex.com",
]


def is_sponsor_block(text: str) -> bool:
    lower = text.lower()
    return sum(1 for kw in SPONSOR_KEYWORDS if kw in lower) >= 2


def parse_transcript(filepath: Path) -> list[dict]:
    """Parse a transcript file into a list of speaker turns."""
    lines = filepath.read_text(encoding="utf-8", errors="replace").splitlines()
    turns = []
    current_speaker = None
    current_timestamp = None
    current_lines: list[str] = []

    for line in lines:
        speaker_match = SPEAKER_RE.match(line)
        ts_only_match = TIMESTAMP_ONLY_RE.match(line)

        if speaker_match:
            if current_speaker and current_lines:
                text = " ".join(current_lines).strip()
                if text:
                    turns.append({
                        "speaker": current_speaker,
                        "timestamp": current_timestamp,
                        "text": text,
                    })
            current_speaker = speaker_match.group(1)
            current_timestamp = speaker_match.group(2)
            current_lines = []
        elif ts_only_match:
            if current_speaker and current_lines:
                text = " ".join(current_lines).strip()
                if text:
                    turns.append({
                        "speaker": current_speaker,
                        "timestamp": current_timestamp,
                        "text": text,
                    })
            current_timestamp = ts_only_match.group(1)
            current_lines = []
        else:
            stripped = line.strip()
            if stripped:
                current_lines.append(stripped)

    if current_speaker and current_lines:
        text = " ".join(current_lines).strip()
        if text:
            turns.append({
                "speaker": current_speaker,
                "timestamp": current_timestamp,
                "text": text,
            })

    return turns


def chunk_turns(turns: list[dict], expert_name: str) -> list[dict]:
    """Group turns into overlapping chunks for embedding."""
    non_sponsor = [t for t in turns if not is_sponsor_block(t["text"])]
    if not non_sponsor:
        return []

    chunks = []
    step = max(1, CHUNK_TURN_COUNT - CHUNK_OVERLAP_TURNS)

    for i in range(0, len(non_sponsor), step):
        window = non_sponsor[i : i + CHUNK_TURN_COUNT]
        if not window:
            break

        text_parts = []
        speakers_in_chunk = set()
        for turn in window:
            text_parts.append(f"{turn['speaker']}: {turn['text']}")
            speakers_in_chunk.add(turn['speaker'])

        chunk_text = "\n\n".join(text_parts)
        chunks.append({
            "text": chunk_text,
            "expert": expert_name,
            "timestamp": window[0]["timestamp"],
            "speakers": list(speakers_in_chunk),
            "chunk_index": len(chunks),
        })

    return chunks


def ingest():
    """Main ingestion pipeline."""
    if not TRANSCRIPTS_DIR.exists():
        print(f"Transcripts directory not found: {TRANSCRIPTS_DIR}")
        sys.exit(1)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    existing = [c.name for c in client.list_collections()]
    if "transcripts" in existing:
        client.delete_collection("transcripts")
        print("Cleared existing collection.")

    collection = client.get_or_create_collection(
        name="transcripts",
        metadata={"hnsw:space": "cosine"},
    )

    txt_files = sorted(TRANSCRIPTS_DIR.glob("*.txt"))
    total_chunks = 0
    experts = []

    for idx, filepath in enumerate(txt_files, 1):
        expert_name = filepath.stem
        if expert_name in SKIP_FILES:
            print(f"  [{idx}/{len(txt_files)}] Skipping {expert_name}")
            continue

        turns = parse_transcript(filepath)
        chunks = chunk_turns(turns, expert_name)

        if not chunks:
            print(f"  [{idx}/{len(txt_files)}] No chunks for {expert_name}")
            continue

        ids = [f"{expert_name}_{c['chunk_index']}" for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "expert": c["expert"],
                "timestamp": c["timestamp"],
                "speakers": ", ".join(c["speakers"]),
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ]

        batch_size = 100
        for b in range(0, len(ids), batch_size):
            collection.add(
                ids=ids[b : b + batch_size],
                documents=documents[b : b + batch_size],
                metadatas=metadatas[b : b + batch_size],
            )

        total_chunks += len(chunks)
        experts.append(expert_name)
        print(f"  [{idx}/{len(txt_files)}] {expert_name}: {len(turns)} turns -> {len(chunks)} chunks")

    print(f"\nDone. {len(experts)} experts, {total_chunks} chunks indexed.")


if __name__ == "__main__":
    ingest()
