
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import nltk
import numpy as np
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer


# ============================================================
# 1. PATHS AND DATASET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "fashion_products_dataset.json"
WORD2VEC_PATH = BASE_DIR / "data" / "word2vec.model"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Make sure fashion_products_dataset.json is inside the data folder."
    )


# ============================================================
# 2. TEXT PREPROCESSING
# ============================================================

# Download stopwords only if they are not already installed.
try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

# Preserve these words because they can be important in product searches.
important_words = {"men", "women", "no", "not", "nor"}
stop_words -= important_words

stemmer = PorterStemmer()
tokenizer = RegexpTokenizer(r"\b[a-z0-9]+\b")


def flatten_product_details(details):
    """Convert the product_details list of dictionaries into text."""

    if not isinstance(details, list):
        return ""

    attributes = []

    for item in details:
        if isinstance(item, dict):
            for key, value in item.items():
                attributes.append(f"{key} {value}")

    return " ".join(attributes)


def preprocess_text(text):
    """Clean, tokenize, remove stopwords and stem text."""

    if not isinstance(text, str) or not text.strip():
        return []

    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()

    tokens = tokenizer.tokenize(text)

    filtered_tokens = [
        token for token in tokens
        if token not in stop_words
    ]

    return [stemmer.stem(token) for token in filtered_tokens]


# ============================================================
# 3. LOAD AND PREPARE DATASET
# ============================================================

with open(DATA_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

df = pd.DataFrame(data).copy()

# Remove products without a PID.
df = df.dropna(subset=["pid"]).copy()

# Use strings consistently for all product IDs.
df["pid"] = df["pid"].astype(str)

# The dataset should have one row per product.
if df["pid"].duplicated().any():
    raise ValueError("Duplicate PID values found in the dataset.")


# Convert prices, discounts and ratings to numeric values.
for column in ["selling_price", "actual_price"]:
    df[column + "_num"] = pd.to_numeric(
        df[column]
        .astype(str)
        .str.replace(",", "", regex=False),
        errors="coerce"
    )

df["discount_num"] = pd.to_numeric(
    df["discount"]
    .astype(str)
    .str.extract(r"(\d+(?:\.\d+)?)")[0],
    errors="coerce"
)

df["average_rating_num"] = pd.to_numeric(
    df["average_rating"].astype(str),
    errors="coerce"
)


def parse_out_of_stock(value):
    """Convert the out_of_stock field into a reliable boolean."""

    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    if isinstance(value, (int, float)):
        return bool(value)

    value = str(value).strip().lower()

    return value in {"true", "1", "yes", "out of stock"}


df["out_of_stock_bool"] = df["out_of_stock"].apply(
    parse_out_of_stock
)

# Convert structured product details into searchable text.
df["product_details_text"] = df["product_details"].apply(
    flatten_product_details
)


# ============================================================
# 4. PREPROCESS SEARCHABLE FIELDS
# ============================================================

other_fields = [
    "brand",
    "category",
    "sub_category",
    "seller",
    "product_details_text"
]

df["title_processed"] = df["title"].apply(preprocess_text)
df["description_processed"] = df["description"].apply(preprocess_text)

for field in other_fields:

    if field == "product_details_text":
        target_column = "product_details_processed"
    else:
        target_column = f"{field}_processed"

    df[target_column] = df[field].apply(preprocess_text)


# ============================================================
# 5. BUILD INDEX DATAFRAME
# ============================================================

SEARCHING_FIELDS = {
    "title": "title_processed",
    "description": "description_processed",
    "brand": "brand_processed",
    "category": "category_processed",
    "sub_category": "sub_category_processed",
    "product_details": "product_details_processed",
    "seller": "seller_processed"
}

FIELDS_WEIGHTS = {
    "title": 3.0,
    "description": 1.5,
    "brand": 2.0,
    "category": 1.0,
    "sub_category": 1.5,
    "product_details": 1.0,
    "seller": 0.5
}

index_df = df.copy()

# Ensure every searchable field contains a list of tokens.
for field, column in SEARCHING_FIELDS.items():
    index_df[column] = index_df[column].apply(
        lambda value: value if isinstance(value, list) else []
    )

N_DOCUMENTS = len(index_df)


# ============================================================
# 6. BUILD INVERTED INDEX
# ============================================================

inverted_index = {
    field: defaultdict(dict)
    for field in SEARCHING_FIELDS
}

for _, row in index_df.iterrows():

    pid = row["pid"]

    for field, column in SEARCHING_FIELDS.items():

        tokens = row[column]

        term_counts = Counter(tokens)

        for term, frequency in term_counts.items():

            inverted_index[field][term][pid] = frequency


# Convert defaultdicts to normal dictionaries.
inverted_index = {
    field: dict(term_postings)
    for field, term_postings in inverted_index.items()
}


# ============================================================
# 7. DOCUMENT FREQUENCY AND VOCABULARY
# ============================================================

document_frequency = defaultdict(int)

all_terms = set()

for field in SEARCHING_FIELDS:
    all_terms.update(inverted_index[field].keys())

for term in all_terms:

    matching_pids = set()

    for field in SEARCHING_FIELDS:

        matching_pids.update(
            inverted_index[field].get(term, {}).keys()
        )

    document_frequency[term] = len(matching_pids)

vocabulary = set(all_terms)

print("Search engine initialized.")
print("Number of indexed documents:", N_DOCUMENTS)
print("Vocabulary size:", len(vocabulary))


# ============================================================
# 8. CONJUNCTIVE SEARCH
# ============================================================

def get_postings(term):
    """Return {pid: {field: term_frequency}} for a term."""

    result = defaultdict(dict)

    for field in SEARCHING_FIELDS:

        postings = inverted_index[field].get(term, {})

        for pid, frequency in postings.items():
            result[pid][field] = frequency

    return dict(result)


def conjunctive_search(query):
    """Return products containing every preprocessed query term."""

    query_terms = list(
        dict.fromkeys(preprocess_text(query))
    )

    if not query_terms:
        return []

    term_postings = [
        get_postings(term)
        for term in query_terms
    ]

    # If any term does not exist, there are no AND matches.
    if any(not postings for postings in term_postings):
        return []

    matching_pids = set(term_postings[0].keys())

    for postings in term_postings[1:]:
        matching_pids.intersection_update(postings.keys())

    return list(matching_pids)


# ============================================================
# 9. ORIGINAL FIELD-WEIGHTED TF-IDF
# ============================================================

def compute_tfidf_score(pid, query_terms):
    """Calculate the original field-weighted TF-IDF score."""

    score = 0.0

    for term in query_terms:

        df_term = document_frequency.get(term, 0)

        if df_term == 0:
            continue

        idf = math.log(
            (N_DOCUMENTS + 1) / (df_term + 1)
        ) + 1

        for field in SEARCHING_FIELDS:

            tf = inverted_index[field].get(
                term, {}
            ).get(pid, 0)

            if tf > 0:

                tf_weighted = 1 + math.log(tf)

                score += (
                    tf_weighted
                    * idf
                    * FIELDS_WEIGHTS[field]
                )

    return score


def search_rank(query, topk=10):
    """Original TF-IDF ranking from Part 2."""

    query_terms = list(
        dict.fromkeys(preprocess_text(query))
    )

    if not query_terms:
        return []

    candidate_pids = conjunctive_search(query)

    if not candidate_pids:
        return []

    ranked = [
        (pid, compute_tfidf_score(pid, query_terms))
        for pid in candidate_pids
    ]

    ranked.sort(key=lambda item: (-item[1], item[0]))

    return ranked[:topk]


# ============================================================
# 10. TF-IDF + COSINE SIMILARITY
# ============================================================

def compute_idf(term):
    """Calculate smoothed IDF for a term."""

    df_term = document_frequency.get(term, 0)

    return math.log(
        (N_DOCUMENTS + 1) / (df_term + 1)
    ) + 1


# Calculate document norms efficiently.
norm_squared = defaultdict(float)

for term in vocabulary:

    weighted_tfs = defaultdict(float)

    for field in SEARCHING_FIELDS:

        postings = inverted_index[field].get(term, {})

        for pid, tf in postings.items():

            weighted_tfs[pid] += (
                (1 + math.log(tf))
                * FIELDS_WEIGHTS[field]
            )

    idf = compute_idf(term)

    for pid, weighted_tf in weighted_tfs.items():

        tfidf = weighted_tf * idf

        norm_squared[pid] += tfidf ** 2


document_norms = {
    pid: math.sqrt(norm_squared[pid])
    for pid in index_df["pid"]
}


def compute_tfidf_cosine_score(pid, query_terms):
    """Calculate TF-IDF cosine similarity for one product."""

    dot_product = 0.0
    query_squared_weights = 0.0

    for term in query_terms:

        idf = compute_idf(term)

        # Query TF is 1 because duplicate terms are removed.
        query_weight = idf

        query_squared_weights += query_weight ** 2

        weighted_tf = 0.0

        for field in SEARCHING_FIELDS:

            tf = inverted_index[field].get(
                term, {}
            ).get(pid, 0)

            if tf > 0:

                weighted_tf += (
                    (1 + math.log(tf))
                    * FIELDS_WEIGHTS[field]
                )

        document_weight = weighted_tf * idf

        dot_product += query_weight * document_weight

    query_norm = math.sqrt(query_squared_weights)
    doc_norm = document_norms.get(pid, 0.0)

    if query_norm == 0 or doc_norm == 0:
        return 0.0

    return dot_product / (query_norm * doc_norm)


def search_tfidf_cosine(query, topk=10):
    """Retrieve with AND semantics and rank using TF-IDF cosine."""

    query_terms = list(
        dict.fromkeys(preprocess_text(query))
    )

    if not query_terms:
        return []

    candidate_pids = conjunctive_search(query)

    if not candidate_pids:
        return []

    ranked = [
        (
            pid,
            compute_tfidf_cosine_score(pid, query_terms)
        )
        for pid in candidate_pids
    ]

    ranked.sort(key=lambda item: (-item[1], item[0]))

    return ranked[:topk]


# ============================================================
# 11. BM25
# ============================================================

K1 = 1.5
B = 0.75


# Calculate document lengths for each searchable field.
document_lengths = {
    field: {
        row["pid"]: len(row[column])
        for _, row in index_df.iterrows()
    }
    for field, column in SEARCHING_FIELDS.items()
}


# Calculate average document length for each field.
average_field_lengths = {
    field: (
        np.mean(list(lengths.values()))
        if lengths else 0
    )
    for field, lengths in document_lengths.items()
}


def compute_bm25_score(pid, query_terms):
    """Calculate field-weighted BM25 score for one product."""

    score = 0.0

    for term in query_terms:

        df_term = document_frequency.get(term, 0)

        if df_term == 0:
            continue

        idf = math.log(
            1 + (
                (N_DOCUMENTS - df_term + 0.5)
                / (df_term + 0.5)
            )
        )

        for field in SEARCHING_FIELDS:

            tf = inverted_index[field].get(
                term, {}
            ).get(pid, 0)

            if tf == 0:
                continue

            doc_length = document_lengths[field].get(pid, 0)
            avgdl = average_field_lengths[field]

            if avgdl == 0:
                continue

            length_normalization = (
                K1 * (1 - B + B * doc_length / avgdl)
            )

            term_score = (
                idf
                * (tf * (K1 + 1))
                / (tf + length_normalization)
            )

            score += term_score * FIELDS_WEIGHTS[field]

    return score


def search_bm25(query, topk=10):
    """Retrieve with AND semantics and rank using BM25."""

    query_terms = list(
        dict.fromkeys(preprocess_text(query))
    )

    if not query_terms:
        return []

    candidate_pids = conjunctive_search(query)

    if not candidate_pids:
        return []

    ranked = [
        (pid, compute_bm25_score(pid, query_terms))
        for pid in candidate_pids
    ]

    ranked.sort(key=lambda item: (-item[1], item[0]))

    return ranked[:topk]


# ============================================================
# 12. CUSTOM RANKING
# ============================================================

TEXT_WEIGHT = 0.65
RATING_WEIGHT = 0.15
AVAILABILITY_WEIGHT = 0.10
DISCOUNT_WEIGHT = 0.05
VENDOR_WEIGHT = 0.05


product_metadata = index_df.set_index("pid")


# Create clean vendor identifiers.
vendor_data = index_df[["pid", "seller"]].copy()

vendor_data["seller_key"] = (
    vendor_data["seller"]
    .astype("string")
    .str.strip()
)

vendor_data["seller_key"] = (
    vendor_data["seller_key"].replace("", pd.NA)
)

# Count unique products per vendor.
seller_product_counts = (
    vendor_data
    .dropna(subset=["seller_key"])
    .groupby("seller_key")["pid"]
    .nunique()
)

# Use the 75th percentile as the reference catalogue size.
REFERENCE_VENDOR_SIZE = (
    seller_product_counts.quantile(0.75)
    if not seller_product_counts.empty
    else 0
)


def compute_vendor_score(seller):
    """Calculate a normalized vendor score based on catalogue size."""

    if pd.isna(seller) or str(seller).strip() == "":
        return 0.5

    seller = str(seller).strip()

    product_count = seller_product_counts.get(seller, 0)

    if REFERENCE_VENDOR_SIZE <= 0:
        return 1.0

    vendor_score = (
        math.log1p(product_count)
        / math.log1p(REFERENCE_VENDOR_SIZE)
    )

    return min(1.0, vendor_score)


def compute_custom_score(pid, query_terms):
    """Calculate the custom relevance, quality and vendor score."""

    text_score = compute_tfidf_cosine_score(
        pid, query_terms
    )

    product = product_metadata.loc[str(pid)]

    rating = product["average_rating_num"]
    discount = product["discount_num"]
    out_of_stock = product["out_of_stock_bool"]
    seller = product["seller"]

    # Rating score.
    if pd.notna(rating):
        rating_score = np.clip(rating / 5.0, 0, 1)
    else:
        rating_score = 0.0

    # Availability score.
    availability_score = (
        0.0 if out_of_stock else 1.0
    )

    # Discount score.
    if pd.notna(discount):
        discount_score = np.clip(discount / 100.0, 0, 1)
    else:
        discount_score = 0.0

    # Vendor catalogue-size score.
    vendor_score = compute_vendor_score(seller)

    final_score = (
        TEXT_WEIGHT * text_score
        + RATING_WEIGHT * rating_score
        + AVAILABILITY_WEIGHT * availability_score
        + DISCOUNT_WEIGHT * discount_score
        + VENDOR_WEIGHT * vendor_score
    )

    return float(final_score)


def search_custom(query, topk=10):
    """Retrieve with AND semantics and rank using the custom formula."""

    query_terms = list(
        dict.fromkeys(preprocess_text(query))
    )

    if not query_terms:
        return []

    candidate_pids = conjunctive_search(query)

    if not candidate_pids:
        return []

    ranked = [
        (pid, compute_custom_score(pid, query_terms))
        for pid in candidate_pids
    ]

    ranked.sort(key=lambda item: (-item[1], item[0]))

    return ranked[:topk]


# ============================================================
# 13. WORD2VEC
# ============================================================

try:
    from gensim.models import Word2Vec

    # Combine all searchable fields into one token list per product.
    doc_tokens_by_pid = {}
    corpus_sentences = []

    for _, row in index_df.iterrows():

        pid = row["pid"]
        tokens = []

        for column in SEARCHING_FIELDS.values():

            field_tokens = row[column]

            if isinstance(field_tokens, list):
                tokens.extend(field_tokens)

        doc_tokens_by_pid[pid] = tokens

        if tokens:
            corpus_sentences.append(tokens)

    if WORD2VEC_PATH.exists():

        print("Loading existing Word2Vec model...")

        w2v_model = Word2Vec.load(str(WORD2VEC_PATH))

    else:

        print("Training Word2Vec model. This may take a while...")

        if not corpus_sentences:
            raise ValueError("The Word2Vec corpus is empty.")

        w2v_model = Word2Vec(
            sentences=corpus_sentences,
            vector_size=100,
            window=5,
            min_count=1,
            workers=4,
            sg=1,
            epochs=10,
            seed=42
        )

        # Save the trained model to avoid training it again.
        w2v_model.save(str(WORD2VEC_PATH))

    def get_average_vector(tokens, model):
        """Represent a list of tokens as the average Word2Vec vector."""

        vectors = [
            model.wv[word]
            for word in tokens
            if word in model.wv
        ]

        if not vectors:
            return np.zeros(
                model.vector_size,
                dtype=np.float32
            )

        return np.mean(vectors, axis=0)

    # Precompute vectors for all products.
    doc_vectors = {
        pid: get_average_vector(tokens, w2v_model)
        for pid, tokens in doc_tokens_by_pid.items()
    }

    def cosine_similarity(vec1, vec2):
        """Compute cosine similarity between two vectors."""

        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0

        return float(
            np.dot(vec1, vec2) / (norm1 * norm2)
        )

    def search_word2vec(query, topk=20):
        """Retrieve with AND semantics and rank using Word2Vec cosine."""

        query_terms = preprocess_text(query)

        if not query_terms:
            return []

        candidate_pids = conjunctive_search(query)

        if not candidate_pids:
            return []

        query_vec = get_average_vector(
            query_terms,
            w2v_model
        )

        if np.linalg.norm(query_vec) == 0.0:
            return []

        ranked = [
            (
                pid,
                cosine_similarity(
                    query_vec,
                    doc_vectors[pid]
                )
            )
            for pid in candidate_pids
        ]

        ranked.sort(key=lambda item: (-item[1], item[0]))

        return ranked[:topk]

    WORD2VEC_AVAILABLE = True

    print("Word2Vec initialized successfully.")

except Exception as error:

    print("Word2Vec could not be initialized:", error)

    WORD2VEC_AVAILABLE = False

    def search_word2vec(query, topk=20):
        raise RuntimeError(
            "Word2Vec is unavailable. Check that gensim is installed "
            "and that the model could be trained or loaded."
        )


# ============================================================
# 14. PRODUCT LOOKUP
# ============================================================

# Keep one original product row per PID.
products_by_pid = (
    df.drop_duplicates(subset=["pid"])
    .set_index("pid", drop=False)
)


def clean_value(value):
    """Convert pandas and NumPy values into template-friendly values."""

    if isinstance(value, dict):
        return {
            key: clean_value(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            clean_value(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return [
            clean_value(item)
            for item in value
        ]

    if isinstance(value, np.generic):
        value = value.item()

    if value is None:
        return None

    if isinstance(value, float) and math.isnan(value):
        return None

    return value


def get_product(pid):
    """Return the original product information for a PID."""

    pid = str(pid)

    if pid not in products_by_pid.index:
        return None

    product = products_by_pid.loc[pid].to_dict()

    return {
        key: clean_value(value)
        for key, value in product.items()
    }


# ============================================================
# 15. GENERAL SEARCH FUNCTION FOR FLASK
# ============================================================

SEARCH_METHODS = {
    "custom": search_custom,
    "bm25": search_bm25,
    "tfidf": search_tfidf_cosine,
    "tfidf_original": search_rank,
    "word2vec": search_word2vec
}


def search_products(query, method="custom", topk=20):
    """
    General search function.

    Receives a query and a ranking method.
    Returns a list of product dictionaries with their scores.
    """

    query = str(query).strip()

    if not query:
        return []

    if method not in SEARCH_METHODS:
        raise ValueError(
            f"Unknown search method: {method}"
        )

    search_function = SEARCH_METHODS[method]

    ranked_results = search_function(
        query,
        topk=topk
    )

    results = []

    for pid, score in ranked_results:

        product = get_product(pid)

        if product is None:
            continue

        product["score"] = round(float(score), 5)

        results.append(product)

    return results


print("All search methods are ready.")
