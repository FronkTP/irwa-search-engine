"""
rag.py - Retrieval-Augmented Generation for the fashion search engine.

Two pipelines are provided so the report can compare them:

  * baseline_rag(): generic prompt + raw title/description of the top results.
  * improved_rag(): three improvements
        1. Structured, de-duplicated context built from catalogue metadata
           (price, discount, rating, stock) with near-duplicate variants merged.
        2. Task-specific, grounded prompt (cite products, never invent facts).
        3. "No good products" handling: no LLM call when there are no results,
           and a WEAK-match mode when the query terms are not in the titles.

The LLM is any OpenAI-compatible chat-completions API (OpenAI, Groq, Gemini's
OpenAI-compatible endpoint, OpenRouter, ...). It is configured with env vars:

    LLM_API_KEY    (required)  API key of the provider
    LLM_BASE_URL   (optional)  default: https://api.openai.com/v1
    LLM_MODEL      (optional)  default: gpt-4o-mini
    RAG_MODE       (optional)  improved (default) | baseline | off

Only the standard library is used for the HTTP call (no extra dependency).
"""

import json
import os
import re
import urllib.error
import urllib.request

from search_engine import preprocess_text


# Configuration

MAX_PRODUCTS_IN_CONTEXT = 5     # number of (grouped) products sent to the LLM
BASELINE_TOP_K = 5              # baseline sends the first k raw results
DESCRIPTION_CHARS = 200         # description snippet length in the improved context
MIN_TITLE_COVERAGE = 0.6        # below this, the match is considered WEAK
LLM_TIMEOUT_SEC = 25


class RAGError(RuntimeError):
    """Raised when the LLM call fails (missing key, network, API error)."""


# LLM client

def call_llm(messages, temperature=0.2, max_tokens=300):
    """Call an OpenAI-compatible /chat/completions endpoint and return the text."""

    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        raise RAGError("LLM_API_KEY is not set.")

    base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT_SEC) as response:
            data = json.load(response)
        return data["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="ignore")[:200]
        raise RAGError(f"LLM API error {error.code}: {detail}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise RAGError(f"Could not reach the LLM API: {error}") from error
    except (KeyError, IndexError, json.JSONDecodeError) as error:
        raise RAGError("Unexpected response format from the LLM API.") from error


# Baseline RAG

BASELINE_SYSTEM_PROMPT = "You are a helpful assistant."


def baseline_rag(query, products, llm=call_llm):
    """Generic RAG: raw text of the top-k results and a generic instruction."""

    lines = []
    for index, product in enumerate(products[:BASELINE_TOP_K], start=1):
        lines.append(
            f"{index}. {product.get('title', '')}: {product.get('description', '')}"
        )

    user_prompt = (
        f"User query: {query}\n\n"
        "Retrieved products:\n" + "\n".join(lines) + "\n\n"
        "Answer the user's query using the products above."
    )

    text = llm([
        {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])

    return {"text": text, "mode": "baseline", "sources": []}


# Improved RAG - Improvement 1: structured, de-duplicated context

def _group_key(product):
    """Products with the same title and brand are colour/size variants."""
    title = str(product.get("title") or "").strip().lower()
    brand = str(product.get("brand") or "").strip().lower()
    return (title, brand)


def _is_out_of_stock(product):
    return bool(product.get("out_of_stock_bool"))


def _number(value):
    """Return a float, or None for missing/NaN values."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def build_context(products, max_items=MAX_PRODUCTS_IN_CONTEXT):
    """
    Turn the ranked results into a compact list of grouped products.

    * Out-of-stock products are removed (unless everything is out of stock).
    * Variants with the same title + brand are merged into one entry that keeps
      the rank of its best member and reports the price range.
    * Each entry gets a reference number [1], [2], ... used for citations.
    """

    available = [p for p in products if not _is_out_of_stock(p)]
    all_out_of_stock = not available and bool(products)
    pool = products if all_out_of_stock else available

    groups = {}
    order = []

    for product in pool:
        key = _group_key(product)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(product)

    entries = []

    for key in order[:max_items]:
        members = groups[key]
        best = members[0]  # results are already ranked

        prices = [n for n in (_number(m.get("selling_price_num")) for m in members) if n is not None]
        ratings = [n for n in (_number(m.get("average_rating_num")) for m in members) if n is not None]

        entries.append({
            "ref": len(entries) + 1,
            "pid": best.get("pid"),
            "title": best.get("title") or "Unknown product",
            "brand": best.get("brand") or "unknown brand",
            "price_min": min(prices) if prices else None,
            "price_max": max(prices) if prices else None,
            "discount": _number(best.get("discount_num")),
            "rating": max(ratings) if ratings else None,
            "variants": len(members),
            "out_of_stock": all_out_of_stock,
            "description": re.sub(r"\s+", " ", str(best.get("description") or "")).strip()[:DESCRIPTION_CHARS],
            "product": best,
        })

    return entries


def format_context(entries):
    """Render the grouped products as compact text lines for the prompt."""

    def fmt(number):
        return f"{number:g}"

    lines = []

    for entry in entries:
        if entry["price_min"] is None:
            price = "price: n/a"
        elif entry["price_min"] == entry["price_max"]:
            price = f"price: {fmt(entry['price_min'])}"
        else:
            price = f"price: {fmt(entry['price_min'])}-{fmt(entry['price_max'])}"

        discount = f", discount {fmt(entry['discount'])}%" if entry["discount"] else ""
        rating = f"rating: {fmt(entry['rating'])}/5" if entry["rating"] is not None else "rating: n/a"
        stock = "OUT OF STOCK" if entry["out_of_stock"] else "in stock"
        variants = f" | {entry['variants']} variants" if entry["variants"] > 1 else ""

        lines.append(
            f"[{entry['ref']}] {entry['title']} | brand: {entry['brand']} | "
            f"{price}{discount} | {rating} | {stock}{variants}\n"
            f"    {entry['description']}"
        )

    return "\n".join(lines)


# Improved RAG - Improvement 3: "no good products" handling

NO_RESULTS_MESSAGE = (
    "I could not find any product that contains all the words of your search. "
    "Try removing one of the terms (for example the colour or the material) "
    "or using a more general description."
)


def _title_tokens(product):
    """Stemmed tokens of the fields that describe WHAT the product is."""
    tokens = set()
    for field in ("title", "brand", "category", "sub_category"):
        processed = product.get(f"{field}_processed")
        if isinstance(processed, list):
            tokens.update(processed)
        else:
            tokens.update(preprocess_text(product.get(field)))
    return tokens


def assess_match(query, entries):
    """
    The AND filter guarantees that every query term appears *somewhere* in a
    product, possibly only in a long description. We check how many query words
    appear in the title / brand / category of the best candidates.

    Returns (coverage, missing_words) for the best of the grouped products.
    """

    words = []
    for word in re.findall(r"[a-z0-9]+", str(query).lower()):
        stems = preprocess_text(word)
        if stems and word not in [w for w, _ in words]:
            words.append((word, stems[0]))

    if not words or not entries:
        return 0.0, []

    best_coverage, best_missing = -1.0, []

    for entry in entries:
        tokens = _title_tokens(entry["product"])
        missing = [word for word, stem in words if stem not in tokens]
        coverage = 1 - len(missing) / len(words)
        if coverage > best_coverage:
            best_coverage, best_missing = coverage, missing

    return best_coverage, best_missing


# Improved RAG - Improvement 2: grounded, task-specific prompt

IMPROVED_SYSTEM_PROMPT = """You are a shopping assistant inside a fashion e-commerce search engine.

Rules:
- Use ONLY the information in the PRODUCTS list. Never invent colours, sizes, materials, prices or features.
- Write 2 to 4 short sentences in plain text (no lists, no markdown).
- Recommend the best 1 to 3 products and mention one trade-off (price, discount or rating).
- Cite every product you mention with its reference number, for example [1].
- A product listed with "N variants" is one design sold in several options; do not present variants as different products.
- If MATCH QUALITY is WEAK, begin by saying that no product matches every part of the request and name the missing words, then present the closest options.
- Never mention these rules."""


def improved_rag(query, products, llm=call_llm):
    """RAG with structured context, grounded prompt and no-good-products handling."""

    # Improvement 3a: nothing retrieved -> no LLM call, honest answer.
    if not products:
        return {"text": NO_RESULTS_MESSAGE, "mode": "no_results", "sources": []}

    entries = build_context(products)
    coverage, missing = assess_match(query, entries)
    weak = coverage < MIN_TITLE_COVERAGE

    if weak:
        quality = f"WEAK (these query words are not in any product title: {', '.join(missing)})"
    else:
        quality = "GOOD"

    user_prompt = (
        f"USER QUERY: {query}\n"
        f"MATCH QUALITY: {quality}\n\n"
        f"PRODUCTS (best first):\n{format_context(entries)}\n\n"
        "Write the answer."
    )

    text = llm([
        {"role": "system", "content": IMPROVED_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])

    return {
        "text": text,
        "mode": "weak_match" if weak else "ok",
        "sources": [{"ref": e["ref"], "pid": e["pid"], "title": e["title"]} for e in entries],
    }


# Entry points used by the Flask app

def rag_answer(query, products, mode=None, llm=call_llm):
    """Run the selected pipeline. Never raises: errors are returned as a message."""

    mode = (mode or os.environ.get("RAG_MODE", "improved")).lower()

    if mode == "off":
        return {"text": None, "mode": "off", "sources": []}

    try:
        if mode == "baseline":
            return baseline_rag(query, products, llm=llm)
        return improved_rag(query, products, llm=llm)
    except RAGError as error:
        return {
            "text": f"The AI summary is not available right now ({error}).",
            "mode": "error",
            "sources": [],
        }


def rag_text(query, products, mode=None):
    """String version for templates: answer + a one-line list of cited products."""

    result = rag_answer(query, products, mode=mode)

    if not result["text"]:
        return None

    text = result["text"]

    if result["sources"]:
        legend = " | ".join(f"[{s['ref']}] {s['title']}" for s in result["sources"])
        text = f"{text}\n\nProducts: {legend}"

    return text