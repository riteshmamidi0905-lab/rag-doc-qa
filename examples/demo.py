"""Offline end-to-end demo of the RAG pipeline.

    python examples/demo.py
"""

from ragqa import RAGPipeline

DOCS = {
    "return-policy": (
        "Our return policy allows returns within 30 days of purchase. "
        "Items must be unused and in original packaging. "
        "Refunds are processed to the original payment method within 5 to 7 business days. "
        "Sale items marked final are not eligible for return."
    ),
    "shipping": (
        "Standard shipping takes 3 to 5 business days and is free on orders over 50 dollars. "
        "Express shipping delivers in 1 to 2 business days for a 15 dollar fee. "
        "We currently ship within the United States and Canada only."
    ),
    "warranty": (
        "All electronics include a one year limited warranty covering manufacturing defects. "
        "The warranty does not cover accidental or water damage. "
        "To file a claim, contact support with your order number and a description of the issue."
    ),
}

QUESTIONS = [
    "How long do I have to return an item?",
    "Is shipping free?",
    "Does the warranty cover water damage?",
    "Do you ship to Europe?",
]


def main() -> None:
    rag = RAGPipeline(top_k=3)
    total = rag.ingest_many(DOCS)
    print(f"Ingested {len(DOCS)} documents into {total} chunks.\n")

    for q in QUESTIONS:
        ans = rag.query(q)
        print(f"Q: {q}")
        print(f"A: {ans.answer}")
        print(f"   sources={ans.sources}  confidence={ans.confidence:.3f}\n")


if __name__ == "__main__":
    main()
