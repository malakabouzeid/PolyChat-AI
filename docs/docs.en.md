# Documentation assistant

Documentation Assistant mode retrieves relevant sections of this application guide. It displays source IDs and evidence. Extractive mode returns documentation passages; optional local generative mode asks an Ollama instruction model to select exact supporting passages and rejects selections not in the retrieved evidence. If no sufficiently relevant section is found, the assistant declines to answer. The three evaluated dialogue models remain unchanged.
