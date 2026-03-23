# CrisisRAG 🆘

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-F5F5F5?style=for-the-badge&logo=groq&logoColor=black)

CrisisRAG is a multilingual Retrieval-Augmented Generation (RAG) humanitarian assistant tailored for civilians in conflict zones. It allows users to ask questions in English, Arabic, or Farsi, translates the query, retrieves accurate and life-saving information from ingested documents (like emergency shelter or aid delivery guides), and responds precisely in the user's native language without hallucination.

## Architecture

```text
User Input (Ar/Fa/En) -> detect_and_translate() -> English Query
                                                        |
                                                        V
Document -> ingestor -> embedder -> ChromaDB -> retrieve_context() -> Context
                                                        |
                                                        V
    Translated Answer <- llama3 via Groq <- Prompt(Context + Query)
```

## Features
- **Multilingual Support**: Supports Arabic, Farsi, and English dynamically.
- **Precision Retrieval**: Grounded fully on ingested documents; no hallucinations.
- **Document Loading**: Seamlessly ingest `.txt` and `.pdf` files.
- **Robust UI**: Built using Streamlit for an interactive chat experience with context "Details" drawer.
- **Performant AI**: Uses local `sentence-transformers` for embeddings and `Groq` for high-speed LLM generation.

## Installation Steps
1. Clone the repository 
2. Create and activate a Virtual Environment
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install required packages
   ```bash
   pip install -r requirements.txt
   ```
4. Configure Environment
   - Rename/edit `.env` and add your Groq API Key: `GROQ_API_KEY=your_key_here`

## How to Run
First, build the local vector database from the sample documents:
```bash
python src/embedder.py
```

Then, start the interactive Streamlit UI:
```bash
streamlit run app.py
```

## How to Deploy on HuggingFace Spaces
1. Go to HuggingFace Spaces and create a new Space.
2. Select **Streamlit** as the Space SDK.
3. Upload all the files in this repository.
4. Go to Space Settings -> Variables and secrets -> Add `GROQ_API_KEY` to the repository secrets.
5. HuggingFace will automatically install from `requirements.txt` and launch `app.py`.

## Tech Stack
| Component | Technology |
|---|---|
| Large Language Model | Groq API (llama3-8b-8192) |
| Vector Database | ChromaDB |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Orchestration | LangChain |
| Translation | deep-translator (GoogleTranslator) |
| UI | Streamlit |

---
*Built for CV - Demonstrates expertise in AI Engineering, LangChain, RAG Systems, Multi-Language LLM Pipelines, and Prompt Engineering.*
