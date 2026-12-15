# Model and data setup

The repository does not contain trained weights, the processed dataset or the travel knowledge base. Obtain the verified original PolyChat model archive from the project team (the original archive was named `PolyChat_AI_Final_Submission.zip`). An external download link has not yet been configured. Do not download unrelated checkpoints or retrain merely to launch the app.

## Restore these exact paths

Extract the archive into a separate temporary directory first. Locate its inner `PolyChat_AI` folder. Copy the required assets into the cloned repository at the matching relative paths. **Do not overwrite the newer app, source files, notebook, README or local dependencies with older archive versions.**

| Relative path | Purpose |
|---|---|
| `models/LSTM/best_model.pt` | LSTM trained weights |
| `models/Transformer/best_model.pt` | Custom Transformer trained weights |
| `models/mT5/full_training/best_model/model_state.pt` | Fine-tuned mT5 weights |
| `rag/` | Complete travel retrieval assets (including `knowledge_base.json`) |
| `data/` | Processed training, validation and test data, and any auxiliary dataset files |

Keep the committed model configurations and tokenizer files in their original locations. The processed data is needed for reproducing dataset-dependent experiments; do not assume every inference route requires it. Documentation-only retrieval can operate using `docs/` without neural checkpoints.

The original verified checkpoint sizes in bytes are:

| Checkpoint | Bytes |
|---|---:|
| LSTM | 53,309,109 |
| Transformer | 38,755,797 |
| mT5 | 1,200,795,475 |

Check these paths and sizes in PowerShell from the repository root:

```powershell
Get-Item models/LSTM/best_model.pt, models/Transformer/best_model.pt, models/mT5/full_training/best_model/model_state.pt | Select-Object FullName,Length
Test-Path rag/knowledge_base.json
Test-Path data/train.csv
Test-Path data/validation.csv
Test-Path data/test.csv
```

File size alone does not prove integrity. Compare SHA-256 hashes against the trusted archive's recorded checksums if available. Only load trusted PyTorch checkpoints; serialized weights may present security risks. Do not replace the mT5 checkpoint with generic pretrained weights: the project's custom loader preserves its expected embedding and output-projection structure.

Once assets and dependencies are restored, follow the README verification and launch commands. No retraining is required. Keep your private backups outside the repository and review dataset/model redistribution terms before sharing the archive.
