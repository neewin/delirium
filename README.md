# 🌀 Delirium: RAG-Based Document Chatbot with Hallucination Detection

Upload a PDF, ask questions about it, and get an answer that is **fact-checked against the document**. Every statement in the answer is labelled as confirmed, not confirmed, or conflicting, with the supporting evidence and page numbers.

## How it works

| Module | File | What it does |
|---|---|---|
| 1. Document processing | `Module1/document_processor.py` | Extracts text with PyMuPDF, cleans it, and splits it into page-aware chunks |
| 2. Retrieval | `Module2/retriever.py` | Embeds chunks (Sentence Transformers), searches them with FAISS, and re-ranks with keyword matching |
| 3. Answer generation | `Module3/answer_generator.py` | Sends the question and retrieved passages to an LLM through an OpenAI-compatible REST API |
| 4. Hallucination detection | `Module4/hallucination_detector.py` | Splits the answer into claims and checks each one against the evidence using Natural Language Inference (NLI) |
| Interface | `Module4/app.py` | Streamlit chat interface |

Pipeline: `PDF → chunks → embeddings + FAISS → retrieved passages → LLM answer → claim-by-claim verification`

## Setup

Python 3.10+ is required. Python 3.12 is recommended.

```bash
git clone https://github.com/neewin/delirium.git
cd delirium
python -m venv venv
venv\Scripts\activate          # Windows (use: source venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
python download_models.py      # downloads the models once
```

Copy `.env.example` to `.env` and fill it in:

```text
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=model_id_from_your_provider
NLI_MODEL=MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
```

- Any OpenAI-compatible provider works (Gemini is used in development). Copy the exact model ID from the provider's documentation.
- `NLI_MODEL` is optional. Remove it to use the smaller default (`cross-encoder/nli-deberta-v3-small`).
- Never commit `.env`. It is listed in `.gitignore`.

## Run

```bash
streamlit run Module4/app.py --server.fileWatcherType none
```

1. Upload a PDF in the sidebar and click **Process document**.
2. Ask a question in the chat box.
3. Read the answer, the colour-coded statements, and the evidence behind each verdict. Turn on **Show technical scores** in the sidebar for the raw model scores.

## Testing and evaluation

```bash
python Module4/test_hallucination_detector.py     # unit tests (no model download)
python evaluate.py --pdf uploads/your_file.pdf --claims eval/forensics_claims.csv --questions eval/forensics_questions.csv --top-k 5
```

`evaluate.py` reports retrieval accuracy (hit@k, MRR) and fact-checker accuracy (precision, recall, F1, confusion matrix, hallucination catch rate) on claims you label yourself. Add your own CSV files for other PDFs.

## Limitations

- The fact-check is an automated estimate and can be wrong. "Not confirmed" means the document does not confirm the statement, not that it is false.
- NLI models can misjudge list-style passages, paraphrases and heavily hedged statements.
- Only text-based PDFs are supported (no OCR for scanned documents).
- Thresholds are starting values and are not calibrated on a large dataset.

## Tech stack

Python, Streamlit, PyMuPDF, Sentence Transformers, FAISS, Hugging Face Transformers, an OpenAI-compatible LLM API (Gemini).

## Author

Neewin Chandran K, MCA, Vidya Academy of Science and Technology, Thrissur