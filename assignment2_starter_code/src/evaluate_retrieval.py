from retrieval import EmbeddingRetriever
from data_loader import load_all_plays
from chunking import create_chunks
from config import EMBEDDING_MODEL_NAME
from evaluation_questions import EVALUATION_QUESTIONS


def main():

    print("Loading records...")
    records = load_all_plays()

    print("Creating chunks...")
    chunks = create_chunks(records)

    print("Building retriever...")
    retriever = EmbeddingRetriever(
        EMBEDDING_MODEL_NAME
    )

    retriever.build_index(chunks)

    correct = 0
    total = len(EVALUATION_QUESTIONS)

    print("\n===== RETRIEVAL EVALUATION =====\n")

    for item in EVALUATION_QUESTIONS:

        question = item["question"]
        expected_play = item["expected_play"]

        results = retriever.retrieve(
            question,
            top_k=1,
        )

        top_chunk, score = results[0]

        predicted_play = top_chunk.get(
            "play",
            "UNKNOWN",
        )

        is_correct = (
            predicted_play.lower()
            == expected_play.lower()
        )

        if is_correct:
            correct += 1

        print(f"Question: {question}")
        print(f"Expected: {expected_play}")
        print(f"Retrieved: {predicted_play}")
        print(f"Score: {score:.4f}")
        print(f"Correct: {is_correct}")
        print("-" * 60)

    accuracy = correct / total

    print("\n===== FINAL RESULTS =====")
    print(f"Accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    main()