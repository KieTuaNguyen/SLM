"""
Minimal RAG chatbot scaffold.

This file deliberately leaves the language-model call as a placeholder.
Students must connect it to their chosen local model or approved hosted API.

The starter implementation prints the RAG prompt so that the retrieval and
prompt construction pipeline can be tested before generation is added.
"""

from __future__ import annotations
import ollama
import time
from typing import Any, Dict, List, Tuple

from config import DEFAULT_TOP_K, EMBEDDING_MODEL_NAME, PROMPT_DIR
from data_loader import load_all_plays
from chunking import create_chunks, format_chunk_for_display
from retrieval import EmbeddingRetriever


Chunk = Dict[str, Any]


def load_system_prompt() -> str:
    prompt_path = PROMPT_DIR / "system_prompt.txt"
    return prompt_path.read_text(encoding="utf-8")


def build_rag_prompt(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
    """
    Build a prompt for a RAG-based answer.
    """
    system_prompt = load_system_prompt()

    context_blocks = []
    for rank, (chunk, score) in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[Context {rank} | similarity={score:.4f}]\n"
            f"{format_chunk_for_display(chunk)[:500]}"
        )
        
    context = "\n\n".join(context_blocks)

    prompt = f"""{system_prompt}

Retrieved context:
{context}

User question:
{query}

Answer:
"""
    return prompt

def generate_answer(prompt: str) -> str:
    """
    Generate answer using local Phi-3 model through Ollama.
    """

    response = ollama.chat(
        model="phi3",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        options={
            "temperature": 0.3,
            "num_predict": 80,
            "top_k": 20,
            "num_ctx": 1024,
        },
    )

    return response["message"]["content"]

def main() -> None:
    records = load_all_plays()
    chunks = create_chunks(records)

    retriever = EmbeddingRetriever(EMBEDDING_MODEL_NAME)
    retriever.build_index(chunks)

    print("Shakespeare-aware RAG chatbot scaffold.")
    print("Type 'quit' to exit.\n")

    while True:
        query = input("Question: ").strip()
        if query.lower() in {"quit", "exit"}:
            break

        print("Retrieving...")
        retrieved = retriever.retrieve(query, top_k=DEFAULT_TOP_K)
        print("Building prompt...")
        prompt = build_rag_prompt(query, retrieved)

        print("Generating answer from Phi-3...")
        start_time = time.time()

        answer = generate_answer(prompt)

        end_time = time.time()

        latency = end_time - start_time
        print(f"\nGeneration latency: {latency:.2f} seconds")
        
        print("\nRetrieved evidence:")
        for rank, (chunk, score) in enumerate(retrieved, start=1):
            print("-" * 80)
            print(f"Rank {rank} | Score: {score:.4f}")
            print(format_chunk_for_display(chunk))

        print("\nGenerated answer:")
        print(answer)
        print("\n")


if __name__ == "__main__":
    main()
