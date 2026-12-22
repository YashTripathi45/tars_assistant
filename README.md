# TARS — Local Voice, Text and Code AI Assistant

A local-first Python assistant built around Ollama with mode switching (`default` and `coding`), desktop/laptop controls, persistent memory, VS Code **Continue** support, and a ChromaDB RAG pipeline (`rag_store.py`) for querying `.md`, `.txt`, `.c`, `.cpp`, and `.pdf` files under strict single-model RAM limits (`OLLAMA_MAX_LOADED_MODELS=1`).

Local Ollama-powered assistant (`assistant.py`, `modes.py`, `tools.py`, `memory.py`) with local notes RAG (`rag_store.py`, ChromaDB, `nomic-embed-text`).

## Setup
1. Install Ollama and pull the required models:
   - `ollama pull llama3.2:3b`
   - `ollama pull qwen2.5-coder:3b`
   - `ollama pull nomic-embed-text`
2. Install Python packages:
   - `py -3.12 -m pip install chromadb ollama pypdf langchain-ollama SpeechRecognition pyaudio pyttsx3`
3. Drop `.md`, `.txt`, `.c`, `.cpp`, or `.pdf` files into `notes/`, then run:
   - `py -3.12 -c "from rag_store import ingest_notes; print(ingest_notes())"`
4. Start TARS:
   - `py -3.12 assistant.py`
