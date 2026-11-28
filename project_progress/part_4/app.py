from flask import Flask, render_template, request, redirect, url_for
from part_4 import search, get_product

app = Flask(__name__)


@app.route("/")
def home():
    """Display the main search page."""

    return render_template("index.html")


@app.route("/search")
def search_page():
    """Execute a search and display its results."""

    query = request.args.get("q", "").strip()
    method = request.args.get("method", "custom")

    if not query:
        return redirect(url_for("home"))

    results = search(
        query=query,
        method=method,
        topk=20
    )

    return render_template(
        "results.html",
        query=query,
        results=results,
        method=method
    )


@app.route("/product/<pid>")
def product_page(pid):
    """Display the details of an individual product."""

    product = get_product(pid)

    if product is None:
        return "Product not found", 404

    return render_template(
        "product.html",
        product=product
    )


if __name__ == "__main__":
    app.run(debug=True)
