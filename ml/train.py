"""
FindTheFit: DINOv2 + ChromaDB Cloud indexer.

- Reads images from: data/train/Dataset
- Embeds with DINOv2 (facebook/dinov2-base) in batches for speed
- Upserts into ChromaDB Cloud database "find_the_fit", collection "find_the_fit"

Run: python -m ml.train
"""

import os
from typing import List, Tuple

import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModel

from ml.vector_store import get_collection


# Paths: training images live in data/train/Dataset (filename = product label)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_DIR = os.path.join(DATA_DIR, "train", "Dataset")

# ChromaDB Cloud: same collection name used by app.py search (ml.model)
COLLECTION_NAME = "find_the_fit"
MODEL_NAME = "facebook/dinov2-base"


def _iter_image_files(directory: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files: List[str] = []
    if not os.path.isdir(directory):
        return files
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in exts:
            files.append(path)
    return sorted(files)


def _base_label(label: str) -> str:
    """Group same product with different angles: e.g. nike_air_1, nike_air_2 -> nike_air."""
    if "_" in label:
        head, tail = label.rsplit("_", 1)
        if tail.isdigit():
            return head
    return label


def build_index(inference_batch_size: int = 32, upsert_batch_size: int = 128) -> None:
    """Embed all dataset images with DINOv2 and upload vectors to ChromaDB Cloud (no model training)."""
    image_paths = _iter_image_files(DATASET_DIR)
    if not image_paths:
        raise RuntimeError(
            f"No images found in {DATASET_DIR}. Add images there and run again."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"ChromaDB Cloud collection: {COLLECTION_NAME}")
    print(f"Total images: {len(image_paths)}")

    # Pre-trained Vision Transformer (ViT): used as fixed feature extractor, no training
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    # Cloud collection where embeddings are stored; app searches this at query time
    collection = get_collection(COLLECTION_NAME)

    skipped = 0
    all_ids: List[str] = []
    all_embeddings: List[List[float]] = []
    all_metadatas: List[dict] = []
    doc_counter = 0

    with torch.no_grad():
        i = 0
        while i < len(image_paths):
            batch_paths = image_paths[i : i + inference_batch_size]
            batch_pils: List[Image.Image] = []
            batch_infos: List[Tuple[str, str]] = []

            for img_path in batch_paths:
                try:
                    raw_img = Image.open(img_path).convert("RGB")
                except (UnidentifiedImageError, OSError):
                    skipped += 1
                    print(f"Skipping unreadable: {img_path}")
                    continue
                filename = os.path.basename(img_path)
                label = os.path.splitext(filename)[0]
                base = _base_label(label)
                batch_pils.append(raw_img)
                batch_infos.append((base, img_path))

            if not batch_pils:
                i += len(batch_paths)
                continue

            # Batched forward pass: many images at once for speed (GPU-friendly)
            inputs = processor(images=batch_pils, return_tensors="pt").to(device)
            outputs = model(**inputs)
            last_hidden = outputs.last_hidden_state
            emb_dino = last_hidden.mean(dim=1)  # pool sequence -> one vector per image
            emb_dino = torch.nn.functional.normalize(emb_dino, p=2, dim=1)  # L2 norm for cosine similarity

            for k, (base, img_path) in enumerate(batch_infos):
                doc_counter += 1
                emb_list = emb_dino[k].cpu().tolist()
                doc_id = f"product::{base}::{doc_counter}"
                all_ids.append(doc_id)
                all_embeddings.append(emb_list)
                all_metadatas.append({"label": base, "image_path": img_path})

            # Send batches to ChromaDB to reduce API round-trips
            if len(all_ids) >= upsert_batch_size:
                collection.upsert(
                    ids=all_ids,
                    embeddings=all_embeddings,
                    metadatas=all_metadatas,
                )
                all_ids.clear()
                all_embeddings.clear()
                all_metadatas.clear()

            i += len(batch_paths)
            done = min(i, len(image_paths))
            if done % 200 == 0 or done == len(image_paths):
                print(f"Embedded {done}/{len(image_paths)} images...")

    if all_ids:
        collection.upsert(
            ids=all_ids,
            embeddings=all_embeddings,
            metadatas=all_metadatas,
        )

    total = len(image_paths) - skipped
    print(f"Done. Uploaded {total} images to ChromaDB Cloud collection '{COLLECTION_NAME}'.")
    print("You can delete local training images; the app uses the online database.")


if __name__ == "__main__":
    build_index()

