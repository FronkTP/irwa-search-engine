import time
import uuid

from flask import (
    Flask,
    render_template,
    request,
    abort,
    Response,
    session,
    g,
)

from myapp.generation.rag import RAGGenerator
from search_engine import (
    search_products,
    get_product,
)
from analytics import analytics_store
from rag import rag_answer


app = Flask(__name__)
app.secret_key = "irwa-upf-web-analytics-secret-key"

rag_generator = RAGGenerator()


# ============================================================
# AUTHENTICATION AND SESSION MANAGEMENT
# ============================================================

def get_browser_token():
    """Ensure every visitor has a persistent browser token stored in Flask's cookie session."""
    if "browser_token" not in session:
        session["browser_token"] = uuid.uuid4().hex
    return session["browser_token"]


def get_client_ip():
    """Extract client IP address safely."""
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "127.0.0.1"


@app.before_request
def track_request_start():
    g.request_start_time = time.perf_counter()
    token = get_browser_token()

    # Finalize dwell time if user navigated back from a product details page to search/home
    if request.endpoint in ("index", "search"):
        analytics_store.finalize_pending_dwell_time(token)


@app.after_request
def track_request_end(response):
    # Skip static asset requests so analytics only reflect user navigation
    if request.endpoint == "static":
        return response

    elapsed_ms = (
        time.perf_counter() - getattr(g, "request_start_time", time.perf_counter())
    ) * 1000.0
    analytics_store.log_request(
        browser_token=get_browser_token(),
        ip_address=get_client_ip(),
        user_agent=request.headers.get("User-Agent", ""),
        endpoint=request.endpoint,
        method=request.method,
        path=request.path,
        status_code=response.status_code,
        response_time_ms=elapsed_ms,
    )
    return response


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def index():
    return render_template(
        "index.html",
        page_title="Home",
    )


# ============================================================
# SEARCH RESULTS PAGE
# ============================================================

@app.route("/search", methods=["GET", "POST"])
def search():
    if request.method == "POST":
        query = request.form.get("search-query", "").strip()
        method = request.form.get("method", "custom")
    else:
        query = request.args.get("search-query", "").strip()
        method = request.args.get("method", "custom")

    if not query:
        return render_template(
            "results.html",
            page_title="Search Results",
            found_counter=0,
            results_list=[],
            rag_response=None,
            search_query="",
            selected_method=method,
            query_id=None,
            error_message="Please enter a search query.",
        )

    try:
        results_list = search_products(
            query=query,
            method=method,
            topk=20,
        )
        error_message = None
    except (ValueError, RuntimeError) as error:
        results_list = []
        error_message = str(error)

    # RAG AI summary of the retrieved products
    rag_response = rag_answer(query, results_list) if not error_message else None

    # Log search query and mission into the analytics store
    query_id, _ = analytics_store.log_search(
        browser_token=get_browser_token(),
        ip_address=get_client_ip(),
        user_agent=request.headers.get("User-Agent", ""),
        raw_query=query,
        ranking_method=method,
        results_count=len(results_list),
    )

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
        query_id=query_id,
        error_message=error_message,
    )


# ============================================================
# PRODUCT DETAILS PAGE
# ============================================================

@app.route("/doc_details/<pid>")
def doc_details(pid):
    product = get_product(pid)

    if product is None:
        abort(404)

    # Optional context passed from results.html links
    rank_position = request.args.get("rank", type=int)
    query_id = request.args.get("query_id", default=None, type=str)
    ranking_method = request.args.get("method", default=None, type=str)

    analytics_store.log_click(
        browser_token=get_browser_token(),
        ip_address=get_client_ip(),
        user_agent=request.headers.get("User-Agent", ""),
        product=product,
        rank_position=rank_position,
        query_id=query_id,
        ranking_method=ranking_method,
    )

    return render_template(
        "doc_details.html",
        page_title="Product Details",
        product=product,
    )


# ============================================================
# STATS PAGE
# ============================================================

@app.route("/stats")
def stats():
    clicks_data = analytics_store.get_clicked_docs_stats()
    metrics = analytics_store.get_dashboard_metrics()

    return render_template(
        "stats.html",
        page_title="Quick Stats",
        clicks_data=clicks_data,
        kpis=metrics["kpis"],
        recent_clicks=metrics["recent_clicks"],
    )


# ============================================================
# DASHBOARD PAGE
# ============================================================

@app.route("/dashboard")
def dashboard():
    metrics = analytics_store.get_dashboard_metrics()

    return render_template(
        "dashboard.html",
        page_title="Dashboard",
        kpis=metrics["kpis"],
        charts=metrics["charts"],
        recent_sessions=metrics["recent_sessions"],
        recent_missions=metrics["recent_missions"],
    )


# ============================================================
# DASHBOARD CHART.JS IFRAME ENDPOINTS
# ============================================================

@app.route("/plot_number_of_views")
def plot_number_of_views():
    """Renders the standalone Chart.js visualization inside dashboard.html's iframe."""
    metrics = analytics_store.get_dashboard_metrics()
    charts = metrics["charts"]

    html_chart = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/3.6.2/chart.min.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 10px; }}
    </style>
</head>
<body>
    <canvas id="viewsChart" height="170"></canvas>
    <script>
        const labels = {charts["top_docs_labels"]};
        const values = {charts["top_docs_values"]};
        const ctx = document.getElementById('viewsChart').getContext('2d');
        new Chart(ctx, {{
            type: 'bar',
            data: {{
                labels: labels.length ? labels : ['No clicks recorded yet'],
                datasets: [{{
                    label: 'Document Views (Clicks)',
                    data: values.length ? values : [0],
                    backgroundColor: 'rgba(54, 162, 235, 0.7)',
                    borderColor: 'rgba(54, 162, 235, 1)',
                    borderWidth: 1
                }}]
            }},
            options: {{
                indexAxis: 'y',
                responsive: true,
                plugins: {{
                    legend: {{ display: false }},
                    title: {{ display: true, text: 'Most Viewed Products' }}
                }},
                scales: {{
                    x: {{ beginAtZero: true, ticks: {{ precision: 0 }} }}
                }}
            }}
        }});
    </script>
</body>
</html>"""
    return Response(html_chart, mimetype="text/html")


# ============================================================
# RUN APPLICATION IN DEBUG MODE FOR DEVELOPMENT
# ============================================================

if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False,
    )