# IRWA Final Project (2026) - Part 4: RAG, User Interface, Web Analytics

## Project Overview

This repository contains Part 4 of the Information Retrieval and Web Analytics (IRWA) Final Project (2026). It implements a Flask web user interface for the search engine, an improved Retrieval-Augmented Generation (RAG) summary module grounded in catalogue metadata, and an in-memory web analytics engine and dashboard.

**Git Tag:** `IRWA-2026-part-4`

## Requirements

Before running the application, ensure the dataset is placed inside the `data/` directory at the root of the project (`irwa-search-engine/data/`):

- `data/fashion_products_dataset.json`: The main product dataset (on the first run, the engine also builds and saves `data/word2vec.model` here so subsequent starts are faster).

Required Python packages:

- Python 3.12+

- py -3.12 -m pip install flask pandas numpy nltk gensim

## Environment Variables (`.env`)

The RAG module (rag.py) connects to any OpenAI-compatible /chat/completions endpoint (configured for Google Gemini by default) using Python's built-in urllib library. Before starting the server, configure the following environment variables in your terminal session:

- $env:LLM_API_KEY="your-api-key-here"
- $env:LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
- $env:LLM_MODEL="gemini-3.5-flash-lite"

* `Optional`
- $env:RAG_MODE="improved"   # Options: "improved" (default), "baseline", or "off"

## Directory Contents

- `README.md`: This instruction file.
- `requirements.txt`: Python dependencies list.
- `data/`: Contains fashion_products_dataset.json and the persisted word2vec.model.
- `templates/`: HTML templates (base.html, dashboard.html, doc_details.html, index.html, results.html, stats.html).
- `static/`: Static assets (CSS/images) served by Flask.

## Search Engine files

- `app.py`: Main Flask web application, routes (/, /search, /doc_details/<pid>, /stats, /dashboard, /plot_number_of_views), and request hooks for session and dwell-time tracking.

- `search_engine.py`: Loads and preprocesses the dataset, builds the inverted index and Word2Vec model at startup, and exposes search_products() and get_product().

- `rag.py`: Implements both baseline_rag() and improved_rag().

- `analytics.py`: In-memory star-schema analytics store (WebAnalyticsEngine) that tracks requests, physical sessions, logical missions, queries, clicks, and dwell time.


## How to Run the Code

* 1. Open a terminal and navigate to the irwa-search-engine directory:
`cd path\to\irwa-search-engine`

* 2. Install the required packages (only needed once):
`py -3.12 -m pip install flask pandas numpy nltk gensim`

* 3. Set your LLM environment variables in the terminal (if using default URL and MODEL skip those steps):
`$env:LLM_API_KEY="API-KEY"`
`$env:LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"`
`$env:LLM_MODEL="gemini-3.5-flash-lite"`

* 4. Run the Flask application using Python 3.12:
`py -3.12 app.py`

* 5. Wait until the terminal finishes initializing the index and prints 'All search methods are ready.' along with the local server URL (http://127.0.0.1:5000), then open your browser:
`Search Home Page: http://127.0.0.1:5000/`

## AI Usage Acknowledgment

In accordance with the course's AI Usage Policy, we acknowledge the following use of AI tools in the development of this project submission:

* AI tools (such as ChatGPT) were used to assist in structuring this `README.md` file and formatting our documentation.
* AI was utilized as a debugging assistant during the development of the flask app (e.g. page routing).

All final code and explanations have been reviewed by the team.
