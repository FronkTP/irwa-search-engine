import json
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


class RAGGenerator:
    PROMPT_TEMPLATE = """
You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

## Instructions:
1. Identify the single best product that matches the user's request based ONLY on the retrieved products below.
2. Prefer products marked as "In stock" over "Out of stock" items, and mention availability when relevant.
3. Do NOT show internal product IDs/codes (like PIDs) in the user-facing text. Refer to products by their clear product name.
4. Include an optional alternative product if another retrieved item is a strong fit (for example, contrasting price, discount, rating, or pack size).
5. If retrieved_results is empty or no product is a good fit, set "best_pid" to null and "text" to:
"There are no good products that fit the request based on the retrieved results."

Return ONLY valid JSON with this exact schema:
{{
  "best_pid": "string or null",
  "best_title": "string or null",
  "alt_pid": "string or null",
  "alt_title": "string or null",
  "text": "Clear explanation of the best match (and optional alternative) referencing price, discount, rating, availability, or description without raw PIDs."
}}

## Retrieved Products:
{retrieved_results}

## User Request:
{user_query}
"""

    @staticmethod
    def _field(item, *keys, default="N/A"):
        for k in keys:
            if isinstance(item, dict) and k in item and item[k] not in (None, ""):
                return item[k]
            if hasattr(item, k) and getattr(item, k) not in (None, ""):
                return getattr(item, k)
        return default

    def _is_out_of_stock(self, item) -> bool:
        val = self._field(item, "out_of_stock_bool", "out_of_stock", default=False)
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("true", "1", "yes", "out of stock")

    def generate_response(self, user_query: str, retrieved_results: list, top_N: int = 10) -> dict:
        fallback_error = {
            "text": "RAG is not available. Check your credentials (.env file) or account limits.",
            "best_pid": None,
            "best_title": None,
            "alt_pid": None,
            "alt_title": None,
        }
        empty_result = {
            "text": "There are no good products that fit the request based on the retrieved results.",
            "best_pid": None,
            "best_title": None,
            "alt_pid": None,
            "alt_title": None,
        }

        if not retrieved_results:
            return empty_result

        try:
            client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
            model_name = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

            available_results = [
                res for res in retrieved_results if not self._is_out_of_stock(res)
            ]
            candidates = available_results if available_results else retrieved_results

            lines = []
            valid_pids = set()
            for res in candidates[:top_N]:
                pid = str(self._field(res, "pid", "doc_id", default=""))
                if pid:
                    valid_pids.add(pid)
                title = self._field(res, "title")
                brand = self._field(res, "brand")
                category = self._field(res, "category")
                availability = "Out of stock" if self._is_out_of_stock(res) else "In stock"
                price = self._field(res, "selling_price", "selling_price_num")
                discount = self._field(res, "discount", "discount_num")
                rating = self._field(res, "average_rating", "average_rating_num")
                desc = str(self._field(res, "description", default=""))[:180]
                lines.append(
                    f"- PID: {pid} | Title: {title} | Brand: {brand} | Category: {category} | "
                    f"Availability: {availability} | Price: {price} | Discount: {discount} | "
                    f"Rating: {rating} | Desc: {desc}"
                )

            prompt = self.PROMPT_TEMPLATE.format(
                retrieved_results="\n".join(lines),
                user_query=user_query,
            )

            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=model_name,
            )
            raw_content = (chat_completion.choices[0].message.content or "").strip()

            cleaned_json = raw_content
            if cleaned_json.startswith("```"):
                cleaned_json = cleaned_json.strip("`")
                if cleaned_json.startswith("json"):
                    cleaned_json = cleaned_json[4:].strip()

            parsed = json.loads(cleaned_json)
            best_pid = parsed.get("best_pid")
            alt_pid = parsed.get("alt_pid")

            return {
                "text": parsed.get("text") or empty_result["text"],
                "best_pid": best_pid if best_pid in valid_pids else None,
                "best_title": parsed.get("best_title"),
                "alt_pid": alt_pid if alt_pid in valid_pids else None,
                "alt_title": parsed.get("alt_title"),
            }
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return fallback_error