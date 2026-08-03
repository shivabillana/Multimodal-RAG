import sys

from rag.generation import answer_question


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m rag.run \"<your question>\"")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"\nQuestion: {question}\n")
    print("Processing...\n")

    result = answer_question(question)

    print("=" * 70)
    print("ANSWER:")
    print("=" * 70)
    print(result.answer)
    print()

    if result.refused:
        print(f"[REFUSED: {result.refusal_reason}]")
        print()

    if result.citations:
        print("=" * 70)
        print("CITATIONS:")
        print("=" * 70)
        for c in result.citations:
            print(f"  [{c.index}] {c.source_doc}, {c.fiscal_year}, page {c.page_number}")
        print()

    if result.retrieved:
        print("=" * 70)
        print("RETRIEVED CHUNKS (for debugging):")
        print("=" * 70)
        for i, r in enumerate(result.retrieved, 1):
            print(f"  [{i}] score={r.score:.4f}  {r.chunk_id}  "
                  f"({r.source_doc} p{r.page_number})")
        print()

    print(f"Model: {result.model}  |  Latency: {result.latency_ms}ms")
    print(f"Model: {result.model}  |  Latency: {result.latency_ms}ms  |  "
          f"Cost: ${result.cost_usd:.4f}  |  "
          f"Tokens: {result.prompt_tokens}+{result.completion_tokens}")


if __name__ == "__main__":
    main()