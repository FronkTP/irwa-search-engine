# IRWA Final Project (2026) - Part 4: RAG, User Interface, Web Analytics

## Project Overview

This repository contains Part 4 of the Information Retrieval and Web Analytics (IRWA) Final Project (2026). It implements a user interface for the search engine, an improved Retrieval-Augmented Generation (RAG), and a mechanism for web analytics.

**Git Tag:** `IRWA-2026-part-4`

## Requirements

Before running the notebook, ensure the data files are located in the main `data/` directory at the root of the project:

* `../../data/fashion_products_dataset.json`: The main dataset.

Required Python packages:
* Python 3.12+

```bash
py -3.12 -m pip install flask pandas numpy matplotlib nltk gensim jupyter
```

## Directory Contents

* `part4.ipynb`: The main Jupyter Notebook containing the code for ...
* `manual_test_relevance.csv`: A generated CSV file for part 2 containing our manual, binary relevance judgments (Ground Truth) for our five custom test queries.
* `README.md`: This instruction file.

## Search Engine files

* `app.py`: Engine of the user interface application.
* `search_engine.py`: has the needed functions for the search engine.

## How to Run the Code

To run the User interface, first go to the irwa-search-engine folder in the terminal. After all the packages are installed with the command already given, to run the project in the terminal use the command `python app.py`. If it is using a python version previous to 3.12, it may raise an error. In this case, specify the python version when running the project by using the command `py -3.12 app.py` instead.

## Test Queries Evaluated

The notebook evaluates and compares all ranking methods on the 5 queries defined in Part 2:

1. `"women hoodie polycotton red graphic print"`
2. `"men wide blue v-neck t-shirt"`
3. `"summer dress pink"`
4. `"yellow running shoes"`
5. `"raincoat waterproof women"`

## AI Usage Acknowledgment

In accordance with the course's AI Usage Policy, we acknowledge the following use of AI tools in the development of this project submission:

* AI tools (such as ChatGPT) were used to assist in structuring this `README.md` file and formatting our documentation.
* AI was utilized as a debugging assistant during the development of the text ranking functions.

All final code and explanations have been reviewed by the team.