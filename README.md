# AI-Powered Script Continuity and Narrative Consistency Analysis System Using RAG

A beginner-friendly college project built with **Python**, **Streamlit**, **scikit-learn (TF-IDF)**, **FAISS (with automatic Cosine Similarity fallback)**, and the **Google Gemini API**.

## Project Overview

Writers and filmmakers often miss subtle mistakes across long scripts—such as a character's name changing spelling, a broken prop reappearing intact, or a sudden jump from morning to midnight. This web application uses a lightweight **Retrieval-Augmented Generation (RAG)** pipeline:

1. **Python Text Chunking** splits uploaded scripts (`PDF`, `DOCX`, `TXT`) into scenes.
2. **TF-IDF Embeddings (`scikit-learn`)** turn each scene into numerical vectors.
3. **FAISS / Cosine Similarity** retrieves the most relevant script sections for continuity checks.
4. **Google Gemini API** analyzes the retrieved sections and returns errors by severity (`High`, `Medium`, `Low`) with scene references, explanations, and suggested fixes.
5. **Streamlit Dashboard** displays results cleanly and exports downloadable **Markdown** and **JSON** reports.

---

## Project Structure

```text
ScriptContinuityStreamlit/
├── .streamlit/
│   └── config.toml             # Blue & white Streamlit theme settings
├── sample_data/
│   └── sample_script.txt       # Ready-to-test sample script with intentional errors
├── src/
│   ├── __init__.py             # Marks src as a Python package
│   ├── script_parser.py        # Extracts text (PDF, DOCX, TXT) & splits into scenes
│   ├── rag_engine.py           # TF-IDF embeddings + FAISS (or cosine similarity fallback)
│   ├── analyzer.py             # Prompts Gemini AI using retrieved script sections
│   └── report_generator.py     # Generates downloadable Markdown & JSON reports
├── tests/
│   └── test_mvp.py             # Automated unit tests
├── .env.example                # Safe template for your Gemini API key
├── .gitignore                  # Prevents committing .env and .venv to GitHub
├── app.py                      # Main Streamlit UI & Results Dashboard
├── requirements.txt            # Lightweight required Python packages
└── README.md                   # Setup and usage guide
```

---

## Step-by-Step Installation

1. **Open a terminal** inside the `ScriptContinuityStreamlit` folder:
   ```powershell
   cd C:\Users\shiva\.gemini\antigravity\scratch\ScriptContinuityStreamlit
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install the required packages:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## How to Configure Your Gemini API Key Securely

Never paste your API key directly into `.py` files or push it to GitHub!

1. Get a free API key from **Google AI Studio**: https://aistudio.google.com/apikey
2. Make a copy of `.env.example` and rename it to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Open `.env` and replace the placeholder with your real key:
   ```env
   GEMINI_API_KEY=AIzaSyYourRealKeyHere
   GEMINI_MODEL=gemini-2.5-flash
   ```
4. `.gitignore` already ignores `.env`, so your secret stays safe on your computer.
5. *(Alternative)* You can also paste the key into the masked password box in the app's sidebar—it is kept in memory only for that browser session.

---

## Run the Application

```powershell
streamlit run app.py
```

Then open the local URL printed in your terminal (usually `http://localhost:8501`).

Click **"Load Sample Script"** to test the app immediately!

---

## Run Automated Tests

```powershell
pytest -v
```
