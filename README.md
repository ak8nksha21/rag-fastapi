# AetherRAG - Local Document Intelligence Platform

AetherRAG is a secure, locally-hosted Retrieval-Augmented Generation (RAG) application. It provides complete document intelligence without leaking sensitive data to public APIs by running embedding generation, vector storage, and language models locally on your machine.

---

## ✦ Key Features
- **100% Local Privacy**: Runs entirely on your local machine with zero external API dependencies or data telemetry.
- **Minimalist Web Dashboard**: A clean slate-and-white theme featuring a responsive chat pane, drag-and-drop document upload, and real-time indexing status.
- **Multiformat Parser Routing**: Automatically parses and chunks `.pdf`, `.txt`, and `.docx` documents.
- **Real-Time DB Monitor**: Provides active status checks, displaying total document count and total indexed text chunks.
- **Grounded Context Referencing**: Displays the exact context snippets retrieved from the vector database alongside the AI's generated response for complete auditability.

---

## 🛠️ Tech Stack
- **Core Web Framework**: FastAPI (asynchronous orchestration)
- **Vector Database**: ChromaDB (persistent vector storage)
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (runs locally)
- **Synthesis Engine**: Google `Flan-T5-base` (runs locally)
- **Document Loading & Splitting**: LangChain

---

## 📂 Project Structure
```text
rag-fastapi/
├── ingestion/
│   └── index.py            # Document parsing, chunking, and ChromaDB indexing
├── retrieval/
│   └── search.py           # Similarity search and Flan-T5 generation pipeline
├── templates/
│   └── index.html          # Minimalist web dashboard frontend
├── data/
│   ├── chroma/             # Local Chroma DB persistent storage
│   └── uploads/            # Copy of uploaded documents
├── app.py                  # Main FastAPI application & lifespan management
├── requirements.txt        # Python package dependencies
├── scratch_test.py         # Standalone script to test local model execution
└── README.md               # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9 or higher installed on your system.

### 1. Installation & Environment Setup
Clone or navigate to the project directory and set up a virtual environment:
```bash
# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Application
Start the FastAPI server:
```bash
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```
Once started, open your browser and navigate to:
**`http://127.0.0.1:8000`**

### 3. Standalone Model Test
To test local HuggingFace model loading and answer generation independently of the web server:
```bash
python scratch_test.py
```

---

## 📤 Pushing to GitHub

To host this repository on GitHub, run the following commands in your terminal:

### 1. Initialize Git and Add Files
Ensure you ignore the virtual environment (`venv`) and local database cache files so they aren't uploaded to GitHub:
```bash
# Create a gitignore file to exclude large cache/venv files
echo "venv/\n__pycache__/\ndata/\n.DS_Store" > .gitignore

# Initialize git repository
git init

# Add all files to staging
git add .

# Commit changes
git commit -m "Initial commit: Local RAG FastAPI application"
```

### 2. Link and Push to GitHub
1. Go to [GitHub](https://github.com/) and create a new repository (do not initialize it with a README, gitignore, or license).
2. Copy your repository's URL (e.g., `https://github.com/your-username/your-repo-name.git`).
3. Run the following commands in your terminal:
   ```bash
   # Rename the default branch to main
   git branch -M main

   # Add the remote origin url
   git remote add origin https://github.com/your-username/your-repo-name.git

   # Push to GitHub
   git push -u origin main
   ```
