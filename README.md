# Delirium

Delirium is a Streamlit-based document question-answering application that uses retrieval-augmented generation (RAG) and claim-level hallucination detection.

Upload a text-based PDF, ask a question, and Delirium will:

1. Extract and chunk the PDF content.
2. Retrieve the passages most relevant to the question.
3. Generate an answer through an OpenAI-compatible chat API.
4. Split the answer into claims and verify each claim against the retrieved document evidence.
5. Display confirmed, conflicting, mixed, or not-confirmed statements with page references.

## Project structure

| Path | Purpose |
|---|---|
| `Module1/document_processor.py` | Validates PDFs, extracts text with PyMuPDF, cleans it, and creates page-aware chunks |
| `Module2/retriever.py` | Creates MiniLM embeddings, builds an exact FAISS index, and performs hybrid semantic/keyword retrieval |
| `Module3/answer_generator.py` | Builds the grounded prompt and calls an OpenAI-compatible LLM |
| `Module4/hallucination_detector.py` | Extracts answer claims and verifies them with an NLI model |
| `Module4/app.py` | Streamlit chat interface |
| `uploads/` | Runtime storage for uploaded PDFs; created automatically and ignored by Git |
| `data/` | Generated FAISS indexes and metadata; ignored by Git |
| `eval/` | Optional local labelled CSV data for evaluation; ignored by Git |
| `eval_output*/` | Optional evaluation reports and generated output; ignored by Git |

There are also small Streamlit entry points for the individual modules:

- `Module1/app.py`
- `Module2/app.py`
- `Module3/app.py`
- `Module4/app.py`

## Requirements

- Python 3.10 or newer
- Internet access for the first Hugging Face model downloads
- An API key and model from an OpenAI-compatible provider

The main dependencies are PyMuPDF, Streamlit, Sentence Transformers, FAISS, Transformers, PyTorch, python-dotenv, NumPy, and the OpenAI Python client.

## Installation

Clone the repository and create a virtual environment:

```powershell
git clone https://github.com/neewin/delirium.git
cd delirium
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```text
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=your_model_id
NLI_MODEL=MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
```

Environment variables:

- `LLM_API_KEY`: API key for the OpenAI-compatible provider.
- `LLM_BASE_URL`: Provider chat-completions API base URL.
- `LLM_MODEL`: Exact model ID expected by the provider.
- `NLI_MODEL`: Optional Hugging Face cross-encoder used for claim verification. If omitted, Delirium uses `cross-encoder/nli-deberta-v3-small`.

Do not commit `.env`. It is included in `.gitignore`.

The application uses Hugging Face's offline mode by default. To allow model downloads from the application process, set `ALLOW_MODEL_DOWNLOAD=1`.

## Running the application

From the project root:

```powershell
streamlit run Module4/app.py --server.fileWatcherType none
```

Open the URL displayed by Streamlit, then:

1. Upload a PDF in the sidebar.
2. Select **Process document**.
3. Enter a question in the chat.
4. Review the answer, verification summary, supporting passages, and source page numbers.

Enable **Show technical scores** in the sidebar to view similarity and NLI scores for each evidence passage.

## How verification works

For every generated factual sentence:

- The detector retrieves the closest sentences from the document.
- A cross-encoder NLI model calculates entailment, contradiction, and neutral scores.
- Similarity is used to select evidence, not to determine the final verdict.
- A claim is reported as:
  - Confirmed
  - Conflicting
  - Not confirmed
  - Mixed/conflicting evidence

Verification is an automated estimate. “Not confirmed” means the supplied document did not provide enough support for the claim; it does not prove that the claim is false.

## Testing

Run the focused unit tests:

```powershell
python Module1/test_processor.py
python Module2/test_retriever.py
python Module3/test_answer_generator.py
python Module4/test_hallucination_detector.py
```

The tests use mocked dependencies or fake data where appropriate. Loading a live NLI model is optional and is not required for the normal mocked test suite.

## Evaluation

Place labelled CSV files in `eval/`, then run:

```powershell
python evaluate.py --pdf uploads\your_file.pdf --claims eval\claims.csv --questions eval\questions.csv --top-k 5
```

`evaluate.py`, `test_evaluate.py`, `diag_nli.py`, `eval/`, `eval_output/`, `eval_output_base/`, `eval_output_fp32/`, `uploads/`, and `data/` are local or generated files and are excluded from Git. Do not expect these paths to be present in a fresh clone unless they are created locally or provided separately.

The evaluation script reports:

- Retrieval hit-at-1/3/5 and MRR for hybrid and semantic-only search
- Claim-verification accuracy
- Macro F1
- Per-class precision, recall, and F1
- Confusion matrix
- Hallucination catch rate
- False-alarm rate

CSV claim rows require `claim` and `expected` columns. Question rows require `question` and `expected_pages`.

## Local and generated files

The following files and directories are intentionally not committed:

- `.env` - API credentials and provider configuration
- `venv/` - The local Python virtual environment
- `__pycache__/` and `*.py[cod]` - Python bytecode and cache files
- `uploads/` - PDFs uploaded through the application
- `data/` - Generated FAISS indexes and retrieval metadata
- `eval/` - Local labelled evaluation datasets
- `eval_output/`, `eval_output_base/`, and `eval_output_fp32/` - Generated evaluation results
- `diag_nli.py`, `evaluate.py`, and `test_evaluate.py` - Local diagnostic and evaluation scripts

Create these files and directories locally as needed, and keep secrets in `.env` rather than source-controlled files.

## Limitations

- Scanned PDFs and image-only PDFs require OCR before processing.
- The detector does not verify information outside the supplied document.
- NLI thresholds are starting values and may need calibration for another domain.
- Very complex or compound sentences can be less reliable than short, single-fact claims.
- API usage depends on the selected provider's availability and pricing.

## Author

Neewin Chandran K  
MCA, Vidya Academy of Science and Technology, Thrissur
