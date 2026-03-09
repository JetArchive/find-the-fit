# FindTheFit 👕🔍

**AI-Powered Fashion Image Search**

FindTheFit is a visual product search application that allows users to upload an image of a clothing item and instantly discover similar products online. Using modern computer vision and vector similarity search, the app identifies visually similar items and generates purchase links from popular online marketplaces.

Instead of searching by text, users can **search fashion using images**.

---

# 🚀 Features

* 📷 **Image Upload** – Upload a clothing image directly from your device
* 🧠 **AI Visual Recognition** – Uses Meta's **DINOv2 Vision Transformer** to analyze visual features
* 🔎 **Similarity Search** – Finds visually similar products using **vector embeddings**
* 🛍 **Marketplace Links** – Automatically generates search links for:

  * Amazon
  * eBay
  * StockX
  * Temu
  * Alibaba
* 🤖 **Deep Search (AI Vision)** – Uses **Google Gemini** when the product isn't in the dataset
* ⚡ **Fast Results** – Similar items retrieved in seconds
* 🎨 **Modern UI** – Smooth animations and responsive design

---

# 🧠 How It Works

FindTheFit uses **computer vision and vector similarity search** to identify clothing items.

## 1️⃣ Image Upload

The user uploads a clothing image through the web interface.

## 2️⃣ Feature Extraction

The backend processes the image using **DINOv2**, a pre-trained Vision Transformer by Meta.

DINOv2 converts the image into a **numerical vector (embedding)** that represents visual characteristics such as:

* shape
* texture
* color
* patterns
* style

No training is performed on user data — the model is used as a **fixed feature extractor**.

## 3️⃣ Vector Similarity Search

The generated embedding is compared against **thousands of product embeddings** stored in **ChromaDB Cloud**.

ChromaDB performs **nearest-neighbor search** to find the most visually similar items.

## 4️⃣ Product Matching

The closest matching product returns a product name derived from the **dataset image filename**.

## 5️⃣ Marketplace Search

The backend generates search URLs for marketplaces:

**Original Items**

* Amazon
* eBay
* StockX

**Lookalikes / Dupes**

* Temu
* Alibaba

## 6️⃣ Deep Search (Optional)

If the item is not in the dataset:

* User can use Deep Search toggle to send the image to **Google Gemini Vision API**
* Gemini identifies the product name
* The name is then used to search marketplaces

---

# 🏗 System Architecture

```
User Upload Image
        │
        ▼
Frontend (React + Vite)
        │
        ▼
Flask Backend API
        │
        ▼
DINOv2 Vision Transformer
        │
        ▼
Image Embedding Vector
        │
        ▼
ChromaDB Vector Search
        │
        ▼
Closest Product Match
        │
        ▼
Marketplace Search Links
```

---

# 🧰 Technologies Used

| Layer            | Technology                                                               |
| ---------------- | ------------------------------------------------------------------------ |
| Frontend         | React 18, Vite, Three.js (React Three Fiber + Drei), GSAP, Framer Motion |
| Backend          | Python, Flask, Flask-CORS                                                |
| Machine Learning | PyTorch, HuggingFace Transformers                                        |
| Vision Model     | DINOv2 (facebook/dinov2-base)                                            |
| Vector Database  | ChromaDB Cloud                                                           |
| Deep Search      | OpenRouter API, Google Gemini Vision                                     |
| Image Processing | Pillow                                                                   |
| Training         | DINOv2 embedding generation                                              |

---

# 🧪 Machine Learning Techniques

### Vision Transformer (ViT)

DINOv2 uses a **Vision Transformer architecture** to understand visual patterns in images.

### Self-Supervised Learning

The model was pre-trained by Meta using **self-supervised learning (DINO)**.

### Feature Extraction

FindTheFit uses the model as a **pre-trained feature extractor** without additional training.

### Vector Similarity Search

Product embeddings are compared using **nearest neighbor distance metrics** to retrieve visually similar items.

---

# 📂 Dataset Structure

Your dataset must be organized as follows:

```
findthefit/
│
├── data/
│   └── train/
│       └── Dataset/
│           ├── black_nike_hoodie.jpg
│           ├── white_adidas_shoes.jpg
│           ├── blue_denim_jacket.jpg
│
├── ml/
│   └── train.py
│
├── models/
│   └── findthefit_index.pt
│
├── app.py
└── README.md
```

### Important Rule

The **image filename (without extension)** becomes the **product label**.

Example:

```
black_nike_hoodie.jpg
```

Label stored in the index:

```
black_nike_hoodie
```

---

# ⚙️ Installation

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/JetArchive/find-the-fit
cd findthefit
```

---

## 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

Activate it:

### Windows

```bash
venv\Scripts\activate
```

### Mac/Linux

```bash
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🧠 Build the Embedding Index (its already using the database on ChromaDB if you want to train new data)

Place all dataset images in:

```
data/train/Dataset/
```

Then generate embeddings and build the vector index:

```bash
python -m ml.train
```

This creates:

```
models/findthefit_index.pt
```

The web app uses this file to perform similarity search.

---

# ▶️ Running the Application

Start the Flask server:

```bash
python app.py
```

Open your browser:

```
http://127.0.0.1:5000
```

Upload a clothing image and choose:

* **Original**
* **Duplicate**
* **Both**

Then click **Find**.

---

# 🔍 Deep Search (Optional)

If the system cannot recognize an item from the dataset:

1. Enable **Deep Search**
2. The image is sent to **Google Gemini Vision**
3. Gemini predicts the product name
4. The app searches marketplaces using that name

---

# 📈 Future Improvements

* Real-time product API integrations
* Mobile app version
* Larger product embedding database
* Outfit detection (multiple clothing items)
* User accounts and saved searches
* Fashion recommendation engine

---

# 📜 License

This project is created for **educational and research purposes**.

---

# 👨‍💻 Author

**J.E. Thushan Sameera Pereira**
Software Engineering Student

Project: **FindTheFit – AI Fashion Image Search**
