import base64
import io
import os
from urllib.parse import quote_plus

import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

from ml.model import load_model, predict_item_name


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# OpenRouter API for "Deep search" — vision model returns product name from image
OPENROUTER_API_KEY = "put your openrouter api key here"
OPENROUTER_URL = "put your openrouter url here"
DEEP_SEARCH_MODEL = "google/gemini-3.1-flash-lite-preview"


app = Flask(__name__)
app.config["SECRET_KEY"] = "change-me-in-production"
# Allow frontend (e.g. localhost:5173) to call this API
CORS(app, resources={r"/*": {"origins": "*"}})


# Load DINOv2 + ChromaDB collection once at startup (no training, inference only)
model = load_model()


def _deep_search_product_name(image_bytes: bytes, mime_type: str = "image/jpeg") -> str | None:
    """Call OpenRouter vision API to get product name from image. Returns None on failure."""
    try:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_uri = f"data:{mime_type};base64,{b64}"
        payload = {
            "model": DEEP_SEARCH_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Identify the exact product or clothing item in this image. Reply with only the product name or a short search query that could be used to find this item online. No other text.",
                        },
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "max_tokens": 150,
        }
        resp = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://findthefit.app",
            },
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        name = (message.get("content") or "").strip()
        return name if name else None
    except Exception:
        return None


@app.route("/find", methods=["POST"])
def find():
    if "image" not in request.files:
        return jsonify({"error": "No image file in request."}), 400

    file = request.files["image"]
    search_type = request.form.get("search_type", "both")
    deep_search = request.form.get("deep_search", "").lower() in ("true", "1", "yes")

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # Read image once so we can pass it to DINOv2 and/or OpenRouter
    raw_bytes = file.read()
    image_buffer = io.BytesIO(raw_bytes)

    matches = []
    best_name = "fashion item"

    # Deep search: use OpenRouter vision API for exact product name; else use DINOv2 + ChromaDB
    if deep_search:
        mime = "image/png" if (file.filename or "").lower().endswith(".png") else "image/jpeg"
        openrouter_name = _deep_search_product_name(raw_bytes, mime)
        if openrouter_name:
            best_name = openrouter_name
        # Still run DINOv2 for similar-product matches in the UI
        try:
            match_info = predict_item_name(model, image_buffer)
            matches = match_info.get("matches", [])
        except Exception:
            pass
    else:
        try:
            match_info = predict_item_name(model, image_buffer)
            best_name = match_info.get("best_name", best_name)
            matches = match_info.get("matches", [])
        except Exception:
            pass

    query = quote_plus(best_name)  # URL-encode for marketplace links

    # Build marketplace search URLs using the recognized product name
    links = {
        "original": [],
        "duplicate": [],
    }

    # "Original" items: Amazon + eBay + StockX
    if search_type in ("original", "both"):
        links["original"].append(
            ("Amazon", f"https://www.amazon.com/s?k={query}")
        )
        links["original"].append(
            ("eBay", f"https://www.ebay.com/sch/i.html?_nkw={query}")
        )
        links["original"].append(
            ("StockX", f"https://stockx.com/search?s={query}")
        )

    # "Duplicate" items: Temu + Alibaba
    if search_type in ("duplicate", "both"):
        links["duplicate"].append(
            ("Temu", f"https://www.temu.com/search_result.html?search_key={query}")
        )
        links["duplicate"].append(
            ("Alibaba", f"https://www.alibaba.com/trade/search?SearchText={query}")
        )

    result = {
        "item_name": best_name,
        "search_type": search_type,
        "links": links,
        "matches": matches,
    }

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)

