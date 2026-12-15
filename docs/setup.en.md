# Installation and checkpoint recovery

Extract the verified Cell 25 ZIP archive and select the PolyChat_AI directory containing models, tokenizers and rag. Install the dependencies and a compatible PyTorch build. Launch app.py with Streamlit. The inference loader verifies tokenizer IDs and parameter counts and restores the saved weights; no retraining is needed. A compatible GPU is recommended for mT5; CPU inference is supported but slower.
