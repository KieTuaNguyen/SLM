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
    "Why does Hamlet delay revenge?",
    "Who kills Macbeth?",
    "Why do Romeo and Juliet die?",
]


def build_plain_prompt(
    question: str,
) -> str:

    return (
        "Answer the following Shakespeare question.\n\n"
        f"Question: {question}"
    )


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

    print("\n===== RAG vs NO-RAG =====\n")

    for question in QUESTIONS:

        print("=" * 80)
        print(f"QUESTION: {question}")
        print("=" * 80)

        # NO RAG
        print("\n[NO RAG ANSWER]\n")

        plain_prompt = build_plain_prompt(
            question
        )

        no_rag_answer = generate_answer(
            plain_prompt
        )

        print(no_rag_answer)

        # WITH RAG
        print("\n[RAG ANSWER]\n")

        retrieved = retriever.retrieve(
            question,
            top_k=1,
        )

        rag_prompt = build_rag_prompt(
            question,
            retrieved,
        )

        rag_answer = generate_answer(
            rag_prompt
        )

        print(rag_answer)

        print("\n")


if __name__ == "__main__":
    main()