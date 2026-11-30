from flask import (
    Flask,
    render_template,
    request,
    abort,
    Response,
)

from myapp.generation.rag import RAGGenerator
from search_engine import (
    search_products,
    get_product,
)


app = Flask(__name__)

rag_generator = RAGGenerator()


# ============================================================
# HOMEPAGE
# ============================================================

@app.route("/")
def index():

    return render_template(
        "index.html",
        page_title="Home"
    )


# ============================================================
# SEARCH RESULTS
# ============================================================

@app.route("/search", methods=["GET", "POST"])
def search():

    if request.method == "POST":

        query = request.form.get(
            "search-query", ""
        ).strip()

        method = request.form.get(
            "method", "custom"
        )

    else:

        query = request.args.get(
            "search-query", ""
        ).strip()

        method = request.args.get(
            "method", "custom"
        )

    if not query:
        return render_template(
            "results.html",
            page_title="Search Results",
            found_counter=0,
            results_list=[],
            rag_response=None,
            search_query="",
            selected_method=method,
            error_message="Please enter a search query."
        )

    try:

        results_list = search_products(
            query=query,
            method=method,
            topk=20
        )

        error_message = None

    except (ValueError, RuntimeError) as error:

        results_list = []
        error_message = str(error)

    rag_response = (
        rag_generator.generate_response(query, results_list, top_N=10)
        if results_list
        else {
            "text": "There are no good products that fit the request based on the retrieved results.",
            "best_pid": None,
            "best_title": None,
            "alt_pid": None,
            "alt_title": None,
        }
    )

    return render_template(
        "results.html",
        page_title="Search Results",
        found_counter=len(results_list),
        results_list=results_list,
        rag_response=rag_response,
        search_query=query,
        selected_method=method,
        error_message=error_message
    )


# ============================================================
# PRODUCT DETAILS
# ============================================================

@app.route("/doc_details/<pid>")
def doc_details(pid):

    product = get_product(pid)

    if product is None:
        abort(404)

    return render_template(
        "doc_details.html",
        page_title="Product Details",
        product=product
    )


# ============================================================
# STATS PAGE
# Placeholder for the analytics part of the assignment.
# ============================================================

@app.route("/stats")
def stats():

    return render_template(
        "stats.html",
        page_title="Quick Stats",
        clicks_data=[]
    )


# ============================================================
# DASHBOARD PAGE
# Placeholder for the analytics part of the assignment.
# ============================================================

@app.route("/dashboard")
def dashboard():

    return render_template(
        "dashboard.html",
        page_title="Dashboard"
    )


# ============================================================
# DASHBOARD CHART PLACEHOLDER
# The iframe in dashboard.html needs this route.
# ============================================================

@app.route("/plot_number_of_views")
def plot_number_of_views():

    return Response(
        "<p>Analytics chart will be implemented later.</p>",
        mimetype="text/html"
    )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )