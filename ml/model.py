import os
from typing import Any, Dict, List

from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel

from ml.vector_store import get_collection


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_NAME = "facebook/dinov2-base"


def load_model() -> Any:
    """
    Load DINOv2 + processor and the ChromaDB collection used for search.
    Called once at app startup; no training, only inference.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Same Vision Transformer as in ml.train (facebook/dinov2-base)
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    # Match the collection used by ml.train (ChromaDB Cloud "find_the_fit")
    collection = get_collection("find_the_fit")

    return {
        "processor": processor,
        "model": model,
        "device": device,
        "collection": collection,
    }


def _clean_label(raw_label: str) -> str:
    """
    Clean raw label strings coming from filenames, e.g.
    "Nike-Air-Force-1-07-White-Side-View" -> "Nike Air Force 1 07 White".
    """
    base = raw_label

    # Drop trailing _<number> suffixes
    if "_" in base:
        head, tail = base.rsplit("_", 1)
        if tail.isdigit():
            base = head

    # Replace hyphens with spaces
    base = base.replace("-", " ").strip()

    # Remove trailing generic view/angle words
    tokens = base.split()
    trailing_junk = {
        "view",
        "side",
        "angle",
        "top",
        "bottom",
        "front",
        "back",
        "profile",
        "closeup",
        "close",
        "up",
        "detail",
        "shot",
        "image",
        "photo",
    }

    while tokens and tokens[-1].lower() in trailing_junk:
        tokens.pop()

    pretty = " ".join(tokens).strip()
    return pretty or raw_label


def predict_item_name(model: Any, image_file: Any) -> Dict[str, Any]:
    """
    Embed the query image with DINOv2, query ChromaDB (vector similarity search), and return:
    - best_name: cleaned product name of the best match
    - matches: top-5 matches with product_name, similarity_score, image_path
    """
    if not isinstance(model, dict):
        return {
            "best_name": "fashion item",
            "matches": [],
        }

    processor = model.get("processor")
    backbone = model.get("model")
    device: torch.device = model.get("device", torch.device("cpu"))
    collection = model.get("collection")

    if processor is None or backbone is None or collection is None:
        return {
            "best_name": "fashion item",
            "matches": [],
        }

    image = Image.open(image_file).convert("RGB")

    # Same embedding pipeline as in ml.train (must match for correct similarity)
    with torch.no_grad():
        inputs = processor(images=image, return_tensors="pt").to(device)
        outputs = backbone(**inputs)

        last_hidden = outputs.last_hidden_state  # (1, seq_len, dim)
        emb_dino = last_hidden.mean(dim=1)  # (1, D) pool to one vector
        emb_dino = torch.nn.functional.normalize(emb_dino, p=2, dim=1)

    query_embedding = emb_dino.cpu().squeeze(0).tolist()

    # k-nearest-neighbor search in ChromaDB (same collection as training)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        include=["metadatas", "distances"],
    )

    metadatas = results.get("metadatas") or []
    distances = results.get("distances") or []

    matches: List[Dict[str, Any]] = []
    if metadatas and metadatas[0]:
        metas_row = metadatas[0]
        dists_row = distances[0] if distances and distances[0] else []
        for idx, meta in enumerate(metas_row):
            raw_label = meta.get("label", "fashion item")
            product_name = _clean_label(raw_label)
            distance = dists_row[idx] if idx < len(dists_row) else None
            similarity = 1.0 - distance if distance is not None else None

            matches.append(
                {
                    "product_name": product_name,
                    "similarity_score": similarity,
                    "image_path": meta.get("image_path"),
                }
            )

    # Best match drives the search query used for marketplace links
    best_name = matches[0]["product_name"] if matches else "fashion item"

    return {
        "best_name": best_name,
        "matches": matches,
    }

