import time

from retrieval import EmbeddingRetriever
from data_loader import load_all_plays
from chunking import create_chunks
from config import EMBEDDING_MODEL_NAME
from rag_chatbot import (
    build_rag_prompt,
    generate_answer,
)


QUESTIONS = [
    "Who is Macbeth?",
    "Who kills Macbeth?",
    "Why does Hamlet delay revenge?",
]

TOP_K_VALUES = [1, 2, 3]


def main():

    print("Loading data...")
    records = load_all_plays()

    print("Creating chunks...")
    chunks = create_chunks(records)

    print("Building retriever...")
    retriever = EmbeddingRetriever(
        EMBEDDING_MODEL_NAME
    )

    retriever.build_index(chunks)

    print("\n===== EXPERIMENTS =====\n")

    for top_k in TOP_K_VALUES:

        print("=" * 80)
        print(f"TOP_K = {top_k}")
        print("=" * 80)

        total_latency = 0.0

        for question in QUESTIONS:

            retrieved = retriever.retrieve(
                question,
                top_k=top_k,
            )

            prompt = build_rag_prompt(
                question,
                retrieved,
            )

            start = time.time()

            answer = generate_answer(prompt)

            end = time.time()

            latency = end - start

            total_latency += latency

            print(f"\nQuestion: {question}")
            print(f"Latency: {latency:.2f}s")

        avg_latency = (
            total_latency / len(QUESTIONS)
        )

        print("\nAverage latency:")
        print(f"{avg_latency:.2f}s")


if __name__ == "__main__":
    main()