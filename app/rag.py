"""
RAG engine: retrieve relevant transcript chunks and synthesize answers via Claude.
"""

import chromadb
import anthropic

from app.config import CHROMA_DIR, ANTHROPIC_API_KEY, CLAUDE_MODEL, TOP_K

_client = None
_collection = None
_anthropic = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_collection("transcripts")
    return _collection


def _get_anthropic():
    global _anthropic
    if _anthropic is None:
        _anthropic = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _anthropic


SYSTEM_PROMPT = """You are "Ask The Experts," an AI assistant that answers questions using wisdom from Lenny's Podcast interviews with world-class product leaders, founders, and operators.

When answering:
1. Synthesize insights from the provided transcript excerpts into a cohesive, detailed answer.
2. Always attribute insights to the specific expert by name. Use direct quotes when the expert said something particularly well.
3. If multiple experts address the topic, weave their perspectives together, noting agreements and different angles.
4. Be specific and actionable — avoid vague generalities.
5. If the provided excerpts don't contain relevant information for the question, say so honestly.

Format your response as JSON with this exact structure:
{
  "answer": "Your detailed synthesized answer with expert names inline (e.g., 'As Shreyas Doshi explains, ...'). Use markdown formatting for readability.",
  "experts": [
    {
      "name": "Expert Name",
      "excerpt": "A direct, relevant quote from the transcript (1-3 sentences max)",
      "timestamp": "HH:MM:SS"
    }
  ]
}

Include 2-5 experts in the experts array, prioritizing the most relevant ones. Only include experts whose transcript excerpts are actually relevant to the question."""


def ask(question: str) -> dict:
    """Retrieve relevant chunks and synthesize an expert answer."""
    collection = _get_collection()

    results = collection.query(
        query_texts=[question],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"] or not results["documents"][0]:
        return {
            "answer": "I couldn't find any relevant expert insights for that question. Try rephrasing or asking about product management, leadership, growth, or startup topics.",
            "experts": [],
        }

    context_parts = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context_parts.append(
            f"--- Expert: {meta['expert']} | Timestamp: {meta['timestamp']} ---\n{doc}"
        )

    context = "\n\n".join(context_parts)

    client = _get_anthropic()
    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Based on these expert transcript excerpts, answer this question:\n\n**Question:** {question}\n\n**Transcript Excerpts:**\n\n{context}",
            }
        ],
    )

    response_text = message.content[0].text

    import json
    try:
        start = response_text.find("{")
        end = response_text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(response_text[start:end])
    except (json.JSONDecodeError, IndexError):
        pass

    return {
        "answer": response_text,
        "experts": [],
    }


def get_experts() -> list[str]:
    """Return sorted list of all expert names in the collection."""
    collection = _get_collection()
    all_meta = collection.get(include=["metadatas"])
    experts = sorted({m["expert"] for m in all_meta["metadatas"]})
    return experts
