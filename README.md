# TARS — Local Voice & Text AI Assistant

A local-first Python AI assistant (**TARS**, inspired by *Interstellar*, originally named *Asus*) built around **Ollama**, laptop/system automation, persistent memory, **VS Code Continue** integration, and a single-model RAM-safe **ChromaDB RAG** pipeline for querying local notes, code, and PDFs (`.md`, `.txt`, `.c`, `.cpp`, `.pdf`).

## Architecture & Project Structure

- `assistant.py`: Main entry point with offline/online voice & text input modes, spoken announcements, and RAG-grounded note/PDF queries (`run_rag_query`, `read_note_text`).
- `modes.py`: Mode switching (including coding mode) with automatic/manual model unloading (`keep_alive=0`, `unload_ollama_model`) to respect `OLLAMA_MAX_LOADED_MODELS=1`.
- `tools.py`: Desktop and laptop automation controls.
- `memory.py`: Persistent memory helpers (`memory_store.json` runtime state).
- `rag_store.py`: ChromaDB ingestion and retrieval pipeline using `nomic-embed-text` and `pypdf`.
- `tars_icon.ico` / `icon.ico` / `desktop.ini`: Desktop shortcut and folder icon assets.
- `last_output.txt`: Latest terminal/output capture (review/ignore if containing local logs).
- `.gitignore`, `LICENSE` (MIT), `README.md`.

## Full Setup (Terminal: Ollama to TARS)

### 1. Install Ollama via Terminal (Windows PowerShell)
```powershell
winget install --id Ollama.Ollama -e --source winget
```

### 2. Verify the installation
```powershell
ollama --version
ollama list
```

### 3. Set environment variables (optional RAM / storage control)
```powershell
setx OLLAMA_MAX_LOADED_MODELS "1"
```

### 4. Pull Core Models
```powershell
ollama pull llama3.2:3b
ollama pull qwen2.5-coder:3b
ollama pull nomic-embed-text
```

### 5. Clone & Install Python Dependencies
```powershell
git clone https://github.com/YashTripathi45/tars_assistant.git
cd tars_assistant
py -3.12 -m pip install chromadb ollama pypdf langchain-ollama SpeechRecognition pyaudio pyttsx3
```

### 6. Build Your Local RAG Index & Run TARS
```powershell
py -3.12 -c "from rag_store import ingest_notes; print(ingest_notes())"
py -3.12 assistant.py
```

### Optional Heavier Models (For Higher-VRAM / 32GB+ RAM Setups)
TARS is tuned for 16 GB shared-RAM laptops with 3B-class models, but if your machine has more headroom you can pull heavier alternatives:

- General reasoning & chat: `llama3.1:8b`, `qwen2.5:14b`, `gemma2:9b`
- Coding & debugging: `qwen2.5-coder:7b`, `qwen2.5-coder:14b`, `deepseek-coder-v2:16b`
- Embeddings: `mxbai-embed-large`

Example — installing one heavier coding model (and keeping single-model RAM discipline):
```powershell
ollama pull qwen2.5-coder:7b
```

### 7. Using TARS in VS Code (Continue Extension)
- Install the Continue extension in VS Code.
- Configure your local Ollama chat, coding, and embedding models (`llama3.2:3b`, `qwen2.5-coder:3b`, `nomic-embed-text`) in Continue's `config.yaml` so your notes, PDFs, and `.cpp` files can be indexed locally.
- Use Chat mode for Q&A and RAG workflows (avoiding unintended editor tool-call leaks that can happen in Agent mode on smaller local models).
- Open `D:\AIAssistant` (or your cloned folder) in VS Code's integrated terminal to run `rag_store.py` updates and `assistant.py`.

### Note for Users
I will regularly update TARS with better controls, smoother mode switching, stronger RAG grounding, and cleaner automation—pull the latest changes periodically (`git pull`) to stay up to date.
