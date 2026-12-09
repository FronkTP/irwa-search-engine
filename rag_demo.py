"""
rag_demo.py - Compare the baseline RAG with the improved RAG on the test queries.

Usage (from the project folder, with LLM_API_KEY set):

    python rag_demo.py

It prints, for every query, the context sent to the LLM and both answers, and
writes everything to rag_comparison.md so it can be pasted into the report.
"""

from search_engine import search_products
from rag import baseline_rag, improved_rag, build_context, format_context, assess_match

QUERIES = [
    "men wide blue v-neck t-shirt",       # many near-duplicate variants
    "raincoat waterproof women",          # men's raincoats among the candidates
    "summer dress pink",                  # no dresses in the catalogue (weak match)
    "women hoodie polycotton red graphic print",
    "purple tuxedo zzzz",                 # zero AND results
]


def main():
    lines = ["# RAG comparison: baseline vs improved\n"]

    for query in QUERIES:
        products = search_products(query, method="custom", topk=20)

        entries = build_context(products)
        coverage, missing = assess_match(query, entries)

        lines.append(f"## Query: {query}\n")
        lines.append(f"- Retrieved products: {len(products)}")
        lines.append(f"- Grouped products sent to the LLM (improved): {len(entries)}")
        lines.append(f"- Title coverage of the best product: {coverage:.2f}; missing words: {missing or 'none'}\n")

        if entries:
            lines.append("Context built by the improved pipeline:\n")
            lines.append("```\n" + format_context(entries) + "\n```\n")

        for name, pipeline in (("Baseline", baseline_rag), ("Improved", improved_rag)):
            try:
                result = pipeline(query, products)
                answer = f"({result['mode']}) {result['text']}"
            except Exception as error:  # keep going if the API fails for one query
                answer = f"ERROR: {error}"
            lines.append(f"**{name} answer:** {answer}\n")

        print("\n".join(lines[-6:]))

    with open("rag_comparison.md", "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("\nSaved rag_comparison.md")


if __name__ == "__main__":
    main()