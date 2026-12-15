# PolyChat AI

A bilingual, task-oriented dialogue system for English and Arabic, developed as an NLP academic project. PolyChat compares three neural sequence-to-sequence architectures and provides a local Streamlit workspace for travel assistance, documentation retrieval and experimental analysis.

## Features

- Bidirectional LSTM with Bahdanau attention, custom encoder-decoder Transformer, and fine-tuned multilingual T5 (`google/mt5-small`).
- English/Arabic dialogue, automatic response-language detection, bilingual interface and Arabic text alignment.
- Hybrid Travel RAG with structured filtering and character-level TF-IDF retrieval over 6,100 static Multi3WOZ database records.
- Separate Documentation Assistant with extractive answers and cited source passages; optional constrained evidence selection using local Ollama Qwen.
- Model comparison, response timing, session-scoped conversation histories, CSV/JSON export, and experimental analytics with GPU information.

## Architecture

```mermaid
flowchart TD
    U[Streamlit bilingual workspace] --> T[Travel Assistant]
    U --> D[Documentation Assistant]
    U --> A[Model Analytics]
    T --> R[Hybrid travel retrieval]
    T --> M[Selected neural model]
    M --> L[LSTM with attention]
    M --> X[Custom Transformer]
    M --> P[Fine-tuned mT5]
    R --> E[Grounded database evidence]
    M --> N[Unverified neural generation]
    D --> F[Retrieve bilingual documents]
    F --> S[Extractive answer or optional Qwen source selection]
    A --> V[Saved evaluation results and plots]
```

## Dataset and experiments

Multi3WOZ is the downstream dialogue dataset used for all three evaluated models. The processed English/Arabic splits contain 97,519 training, 12,450 validation and 12,464 test pairs. LSTM and Transformer share a custom SentencePiece tokenizer; mT5 uses its pretrained tokenizer.

| Model | Parameters | Validation BLEU | Test BLEU | Test chrF | Test ROUGE-L |
|---|---:|---:|---:|---:|---:|
| LSTM | 13,324,992 | 8.5025 | 7.9996 | 23.8756 | 0.2801 |
| Custom Transformer | 9,626,624 | 12.4898 | 12.2082 | 28.2979 | 0.3136 |
| Pretrained mT5 | 300,176,768 | 7.7886 | 10.1406 | 26.3590 | 0.2899 |

Generation evaluation uses 400 fixed held-out examples per model (200 English, 200 Arabic); teacher-forced test loss uses all 12,464 test pairs. The custom Transformer leads the overall reference-based generation metrics and is the default selected using validation results. Loss, perplexity and token accuracy are not directly comparable across different tokenizers. Reference overlap does not guarantee factual correctness.

![Official held-out model comparison](plots/official/final_test_model_comparison.png)

### Documentation retrieval evaluation

| Experiment | Designed questions | Extractive strict success | Qwen-assisted strict success |
|---|---:|---:|---:|
| Original Kaggle, Qwen2.5-1.5B-Instruct | 16 | 87.50% | 75.00% |
| Local Windows, Ollama Qwen2.5-3B-Instruct | 12 | 100.00% | 91.67% |

These are distinct development evaluations with different question sets and generator configurations, not an independent benchmark or a controlled comparison between Qwen models. The local development checks were used during prompt refinement. Extractive retrieval remains the default. Qwen is an auxiliary documentation evidence selector, not a fourth trained dialogue model.

## Local installation (Windows / PowerShell)

The working local environment was Python 3.13.3, PyTorch 2.11.0+cu130, CUDA 13.0, Streamlit 1.45.1 and an NVIDIA RTX 2070 with 8 GiB VRAM. See `environment-local.json`. Original Kaggle training dependencies and environment are preserved separately in `requirements.txt`, `requirements-kaggle.txt` and `environment.json`.

1. Clone the repository using its actual GitHub URL and open the cloned folder in VS Code.
2. Restore the missing trained checkpoints, data and travel knowledge base according to [MODEL_SETUP.md](MODEL_SETUP.md). The Git repository intentionally excludes these large assets. The archive must be obtained separately from the project team or an authorized distribution source.
3. Create and activate a Python 3.13 virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

4. For the verified NVIDIA/CUDA configuration, install the matching PyTorch wheels. Use a compatible NVIDIA driver and GPU. For CPU-only or other CUDA configurations, choose the appropriate build from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

```powershell
python -m pip install torch==2.11.0+cu130 torchvision==0.26.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-local.txt
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The local requirements pin the observed package versions, not every transitive dependency. The original working environment reused some system packages, so this clean-environment recipe still needs independent verification. CPU inference may be significantly slower, especially for mT5.

5. Launch the app (from the repository root):

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL shown by Streamlit (normally `http://127.0.0.1:8501`). Select Travel Assistant, Documentation Assistant or Model Analytics. The application is intended for local educational use; do not expose it publicly without appropriate authentication and security review.

### Optional Ollama documentation generator

Install [Ollama](https://ollama.com/) separately, if not already installed. Start its local service if it is not running, and check the available models:

```powershell
ollama list
```

Only if the model is missing, obtain it using `ollama pull qwen2.5:3b-instruct`. Enable the optional local generator in Documentation Assistant and enter that tag. The app uses the local Ollama API on port 11434. If the generator fails or returns invalid evidence, the app can use an extractive fallback. Ollama is not required for extractive documentation retrieval or the three neural dialogue models.

## Verification

From the repository root, with the environment activated:

```powershell
python -m tests.evaluate_documentation
python -m tests.smoke_models .
```

The model smoke test requires the restored assets and may write verification results. These commands do not retrain models. The final notebook at `notebooks/PolyChat_AI_Final.ipynb` preserves experimental code and outputs; a clean Kaggle Run All has not been independently verified after local integration.

## Repository organization

| Path | Purpose |
|---|---|
| `app.py`, `src/` | Streamlit app, inference, retrieval, localization and analytics |
| `docs/` | Bilingual documentation corpus |
| `models/`, `tokenizers/` | Model configuration, training history and tokenizers (weights separate) |
| `notebooks/` | Final experimental notebook |
| `results/official/`, `plots/official/` | Official evaluation summaries and figures |
| `results/final_test/` | Selected held-out evaluation artifacts |
| `results/documentation_rag/` | Original documentation evaluation artifacts |
| `results/local_verification/` | Local documentation evaluation records |
| `development/` | Earlier experimental artifacts; not interchangeable with final results |
| `tests/` | Documentation and model verification scripts |

## Limitations and responsible use

PolyChat uses static educational travel data and does not perform live reservations, transactions or real-time travel searches. Neural outputs may contain hallucinations and unsupported numbers. Retrieved evidence is displayed separately. Conversation histories are kept within the active browser session, not permanent storage. Designed development checks do not establish real-world generalization; no collected human evaluation ratings are claimed.

## References and acknowledgment

- Multi3WOZ: https://github.com/cambridgeltl/multi3woz
- Dataset paper: https://aclanthology.org/2023.tacl-1.79/
- mT5: https://huggingface.co/google/mt5-small
- Qwen models: https://huggingface.co/Qwen

ChatGPT assisted with implementation, debugging, evaluation design and documentation. The project team is responsible for reviewing, understanding and verifying the implementation. Model and dataset redistribution must respect their applicable terms; repository availability does not grant rights to third-party assets.
