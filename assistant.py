import re
import sys
import json
import urllib.request
import os
from langchain_core.messages import HumanMessage, SystemMessage
import numpy as np
import pyaudio
import pyttsx3
from faster_whisper import WhisperModel
from langchain_ollama import ChatOllama

from tools import ALL_TOOLS
from memory import append_turn, build_messages, load_store, remember_fact, save_store
from modes import MODES, apply_mode_routine
from rag_store import ingest_notes, retrieve_context
from pypdf import PdfReader
from pathlib import Path

# --- Settings ---
WAKE_WORDS = ["tars", "tar s", "tarss", "t ar s", "taars"]
EXIT_EXACT = {"stop", "exit", "quit", "close", "closed",
    "bye", "goodbye", "good bye", "sleep",}
EXIT_PHRASES = [
    "stop assistant",
    "stop the assistant",
    "stop assistance",
    "stop tars",
    "stop listening",
    "close assistant",
    "close tars",
    "exit assistant",
    "quit assistant",
    "shutdown assistant",
    "shut down assistant",
    "turn off assistant",
    "go to sleep",
    "good bye",
    "goodbye",
    "goodbye tars",

]
POWER_KEYWORDS = {
    "lock": ("lock",),
    "sleep": ("sleep", "hibernate"),
    "shutdown": ("shutdown", "shut down", "power off"),
    "restart": ("restart", "reboot"),
}

DEFAULT_INPUT_MODE = "text"  # Change to "voice" if you want to start in voice mode

SWITCH_TO_TEXT = {
    "text", "text mode", "texting", "texting mode",
    "typing", "typing mode", "type mode", "keyboard mode",
    "switch to text", "switch to text mode", "switch to texting mode",
}

SWITCH_TO_VOICE = {
    "voice", "voice mode", "speaking mode", "talk mode", "listen mode",
    "switch to voice", "switch to voice mode",
}
NOTES_TRIGGERS = (
    "from my notes",
    "in my notes",
    "check notes",
    "check my notes",
    "search notes",
    "rag ",
    "written",
    "notes",
)

MIN_RMS = 0.005  # Filters out 0.0019-0.0045 room noise while keeping 0.006+ speech

GEN_TRIGGERS = (
    "generate", "write", "draft", "create", "explain in detail",
    "explain", "define", "summarize", "what is", "what are",
    "who is", "how does", "how to", "why", "tell me",
)

TOOL_KEYWORDS = (
    "open", "launch", "close", "volume", "mute", "unmute", "louder", "quieter",
    "play", "pause", "resume", "next", "previous", "music", "media",
    "brightness", "dim", "brighter", "battery", "ram", "cpu", "status",
    "screenshot", "lock", "shutdown", "shut down", "restart", "reboot",
    "settings", "wifi", "bluetooth", "chrome", "notepad", "explorer",
    "file", "folder", "minimize", "maximize", "copy", "paste", "press",
)

def clean_phrase(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    cleaned = " ".join(cleaned.split())
    return re.sub(r"^(?:is|please|just|now)\s+", "", cleaned)


def should_exit(command: str) -> bool:
    cleaned = clean_phrase(command)
    return cleaned in EXIT_EXACT or any(p in cleaned for p in EXIT_PHRASES)


def detect_input_mode(command: str) -> str | None:
    cleaned = clean_phrase(command)
    if cleaned in SWITCH_TO_TEXT:
        return "text"
    if cleaned in SWITCH_TO_VOICE:
        return "voice"
    return None

MODEL_NAME = "llama3.2:3b"
CODING_MODEL = "qwen2.5-coder:3b"
WHISPER_SIZE = "base"          # Switch to "small" if you want higher accuracy
MIC_INDEX = 20                 # Index 20 is native 16 kHz; set to 1 or None if silent
TARGET_RATE = 16000            # Whisper expects 16 kHz mono audio
WAKE_SECONDS = 4.0
CMD_SECONDS = 5.5
MIN_RMS = 0.0015               # Raise to 0.005 if fan noise triggers transcription
ANNOUNCE_STARTUP = True        # Set to False for silent Windows startup
DEBUG = True                   # Prints mic RMS and Whisper text in terminal (safe in pyw)
GEN_MODEL = MODEL_NAME         # Reuses llama3.2:3b -> ~0 MB extra RAM
GEN_SECONDS = 12.0             # Longer listening window for detailed voice prompts
GEN_TRIGGERS = ("generate", "write", "draft", "create", "explain in detail")
GEN_OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_output.txt")

GEN_SYSTEM_PROMPT = (
    "You are Tars in Terminal Generator Mode. "
    "Produce clear, well-formatted plain text or code directly for the user's terminal. "
    "No unnecessary filler."
)
CODING_SYSTEM_PROMPT = (
    "You are Tars in Coding Mode. Write clean, bug-free, efficient code "
    "with brief explanations only where helpful. Prioritize accuracy over verbosity."
)

PUNCT = " ,.!?;:\"'()[]{}"

def run_rag_query(question: str) -> str:
    in_coding = store.get("mode") == "coding"
    active_llm = coding_gen_llm if in_coding else gen_llm
    active_name = CODING_MODEL if in_coding else GEN_MODEL

    # Evict the active LLM before embedding so only 1 model sits in RAM
    unload_ollama_model(active_name)
    hits = retrieve_context(question, top_k=4, unload_after=True)

    if not hits:
        return "I couldn't find any matching content in your notes folder."

    context_block = "\n\n".join(
    f"]\n{h['text']}" for h in hits
)
    
    rag_system = (
        "You are TARS answering strictly from the user's local notes below. "
        "Cite the filename in your answer. "
        "If the notes do not contain the answer, say so directly."
    )
    user_payload = f"NOTES:\n{context_block}\n\nQUESTION: {question}"

    speak("Checking your notes.")
    if sys.stdout is not None:
        print("\n" + "=" * 60, flush=True)
        print(f"RAG MODEL: {active_name} | SOURCES: {', '.join(sorted({h['source'] for h in hits}))}", flush=True)
        print("-" * 60, flush=True)

    chunks = []
    try:
        for chunk in active_llm.stream(
            [
                SystemMessage(content=rag_system),
                HumanMessage(content=user_payload),
            ]
        ):
            piece = chunk.content or ""
            if piece:
                chunks.append(piece)
                if sys.stdout is not None:
                    print(piece, end="", flush=True)
    except Exception as e:
        log(f"\n[RAG error]: {e}")
        return "RAG query failed. Please make sure Ollama is running."

    if sys.stdout is not None:
        print("\n" + "=" * 60 + "\n", flush=True)

    return "".join(chunks).strip()


def log(msg: str) -> None:
    if DEBUG and sys.stdout is not None:
        print(msg, flush=True)


# --- Voice & Model Setup ---
tts_engine = pyttsx3.init()
tts_engine.setProperty("rate", 175)


def speak(text: str) -> None:
    cleaned = (text or "").strip()
    if not cleaned:
        return
    log(f"Assistant: {cleaned}\n")
    tts_engine.say(cleaned)
    tts_engine.runAndWait()


def load_whisper() -> WhisperModel:
    try:
        return WhisperModel(
            WHISPER_SIZE,
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
    except Exception:
        log("Local Whisper cache not found. Downloading model once...")
        return WhisperModel(
            WHISPER_SIZE,
            device="cpu",
            compute_type="int8",
            local_files_only=False,
        )


whisper_model = load_whisper()
store = load_store()
tool_map = {t.name: t for t in ALL_TOOLS}
llm = ChatOllama(model=MODEL_NAME).bind_tools(ALL_TOOLS)
gen_llm = ChatOllama(
    model=GEN_MODEL,
    num_ctx=4096,
    num_predict=600,
)
coding_gen_llm = ChatOllama(model=CODING_MODEL, num_ctx=4096, num_predict=1024)


def unload_ollama_model(model_name: str) -> None:
    """Immediately evicts a model from RAM via Ollama's keep_alive=0 API."""
    payload = json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5):
            pass
        log(f"[RAM freed: unloaded {model_name}]")
    except Exception as e:
        log(f"[Unload skipped for {model_name}]: {e}")


# --- Local Audio Capture & Transcription ---
def open_mic_stream(pa: pyaudio.PyAudio, preferred_index: int | None):
    candidates = []
    if preferred_index is not None:
        candidates.append(preferred_index)
    try:
        default_idx = int(pa.get_default_input_device_info()["index"])
        if default_idx not in candidates:
            candidates.append(default_idx)
    except Exception:
        pass

    chunk = 1024
    last_err = None
    for idx in candidates:
        try:
            info = pa.get_device_info_by_index(idx)
            if int(info.get("maxInputChannels", 0)) <= 0:
                continue
            native_rate = int(info.get("defaultSampleRate") or TARGET_RATE)
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=native_rate,
                input=True,
                input_device_index=idx,
                frames_per_buffer=chunk,
            )
            return stream, native_rate, chunk
        except OSError as e:
            last_err = e
            continue

    raise RuntimeError(f"Could not open any microphone input device: {last_err}")


def record_audio(pa: pyaudio.PyAudio, seconds: float = 4.0) -> np.ndarray:
    stream, native_rate, chunk = open_mic_stream(pa, MIC_INDEX)
    frames = []
    try:
        total_chunks = max(1, int(native_rate / chunk * seconds))
        for _ in range(total_chunks):
            frames.append(stream.read(chunk, exception_on_overflow=False))
    finally:
        stream.stop_stream()
        stream.close()

    raw = b"".join(frames)
    if not raw:
        return np.array([], dtype=np.float32)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if native_rate != TARGET_RATE and samples.size > 1:
        target_len = int(samples.size * TARGET_RATE / native_rate)
        old_idx = np.linspace(0, samples.size - 1, num=samples.size)
        new_idx = np.linspace(0, samples.size - 1, num=target_len)
        samples = np.interp(new_idx, old_idx, samples).astype(np.float32)

    return samples


def listen_local(pa: pyaudio.PyAudio, seconds: float = 4.0) -> str:
    audio = record_audio(pa, seconds=seconds)
    if audio.size == 0:
        return ""

    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < MIN_RMS:
        log(f"[Mic RMS: {rms:.5f} — silence]")
        return ""

    # Moderate boost only (8x cap instead of 20x so room hum isn't amplified into speech)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        gain = min(0.5 / peak, 8.0)
        audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)

    segments, _ = whisper_model.transcribe(
        audio,
        beam_size=3,
        language="en",
        vad_filter=False,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        initial_prompt="TARS",
    )
    text = " ".join(
        seg.text.strip()
        for seg in segments
        if seg.no_speech_prob < 0.6
    ).lower().strip()
    log(f"[Mic RMS: {rms:.4f}] [Whisper heard]: {text!r}")
    return text


# --- Memory & Mode Commands ---
def handle_meta_commands(command: str) -> str | None:
    lower = command.lower().strip(PUNCT)

    if lower.startswith("remember "):
        return remember_fact(store, command[9:].strip(PUNCT))

    if "current mode" in lower or "which mode" in lower:
        return f"You are currently in {store['mode']} mode."

    for mode_name in MODES:
        if f"{mode_name} mode" in lower or lower == mode_name:
            old_mode = store.get("mode", "default")
            store["mode"] = mode_name
            save_store(store)
            if mode_name == "coding" and old_mode != "coding":
                unload_ollama_model(MODEL_NAME)
            elif old_mode == "coding" and mode_name != "coding":
                unload_ollama_model(CODING_MODEL)
            return apply_mode_routine(mode_name)

    if "clear memory" in lower or "forget conversation" in lower:
        store["history"] = []
        save_store(store)
        return "Cleared recent conversation history."

    return None

QUESTION_STARTERS = (
    "what is", "what are", "who is", "how does", "how to",
    "why", "explain", "define", "summarize", "tell me",
)

def extract_gen_prompt(command: str) -> tuple[bool, str]:
    """Returns (is_gen_request, prompt_text)."""
    lower = command.lower().strip(PUNCT)
    for q in QUESTION_STARTERS:
        if lower.startswith(q + " ") or lower == q:
            return True, command.strip(PUNCT)
    for trig in ("generate", "write", "draft", "create"):
        if lower == trig:
            return True, ""
        if lower.startswith(trig + " "):
            return True, command[len(trig):].strip(PUNCT)
    return False, ""

def run_generation(prompt: str) -> str:
    in_coding = store.get("mode") == "coding"
    active_llm = coding_gen_llm if in_coding else gen_llm
    sys_prompt = CODING_SYSTEM_PROMPT if in_coding else GEN_SYSTEM_PROMPT
    active_name = CODING_MODEL if in_coding else GEN_MODEL

    speak("Generating in terminal.")
    if sys.stdout is not None:
        print("\n" + "=" * 60, flush=True)
        print(f"MODEL: {active_name} | PROMPT: {prompt}", flush=True)
        print("-" * 60, flush=True)

    chunks = []
    try:
        for chunk in active_llm.stream(
            [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=prompt),
            ]
        ):
            piece = chunk.content or ""
            if piece:
                chunks.append(piece)
                if sys.stdout is not None:
                    print(piece, end="", flush=True)
    except Exception as e:
        log(f"\n[Generation error]: {e}")
        speak("Generation failed. Please check that Ollama is running.")
        return ""

def run_generation(prompt: str) -> str:
    """Streams generated text into the terminal and saves a copy to last_output.txt."""
    speak("Generating in terminal.")
    if sys.stdout is not None:
        print("\n" + "=" * 60, flush=True)
        print(f"PROMPT: {prompt}", flush=True)
        print("-" * 60, flush=True)

    chunks = []
    try:
        for chunk in gen_llm.stream(
            [
                SystemMessage(content=GEN_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        ):
            piece = chunk.content or ""
            if piece:
                chunks.append(piece)
                if sys.stdout is not None:
                    print(piece, end="", flush=True)
    except Exception as e:
        log(f"\n[Generation error]: {e}")
        speak("Generation failed. Please check that Ollama is running.")
        return ""

    if sys.stdout is not None:
        print("\n" + "=" * 60 + "\n", flush=True)

    full_text = "".join(chunks).strip()
    if full_text:
        try:
            with open(GEN_OUTPUT_FILE, "w", encoding="utf-8") as f:
                f.write(full_text + "\n")
        except OSError:
            pass
    return full_text

# --- Main Wake-Word Loop ---

# --- Main Dual-Input Loop ---
def main() -> None:
    pa = pyaudio.PyAudio()
    input_mode = DEFAULT_INPUT_MODE
    try:
        if ANNOUNCE_STARTUP:
            speak(
                f"Tars ready in {store['mode']} mode using {input_mode} input. "
                f"Say {WAKE_WORDS[0]} whenever you need me."
            )

        while True:
            # --- 1. Capture Command (Text or Voice) ---
            if input_mode == "text":
                if sys.stdin is None:
                    speak("No terminal available for text mode. Switching to voice input mode.")
                    input_mode = "voice"
                    continue
                try:
                    command = input("You [text] > ").strip(PUNCT)
                except EOFError:
                    break
                if not command:
                    continue
                for w in WAKE_WORDS:
                    if command.lower().startswith(w + " "):
                        command = command[len(w):].strip(PUNCT)
                        break
            else:
                log(f"Waiting for '{WAKE_WORDS[0]}'...")
                try:
                    heard = listen_local(pa, seconds=WAKE_SECONDS)
                except Exception as e:
                    log(f"[Mic error]: {e}")
                    continue

                if not heard:
                    continue

                matched = next((w for w in WAKE_WORDS if w in heard), None)
                if not matched:
                    continue

                command = heard.split(matched, 1)[1].strip(PUNCT)
                if not command:
                    speak("Yes?")
                    try:
                        command = listen_local(pa, seconds=CMD_SECONDS).strip(PUNCT)
                    except Exception as e:
                        log(f"[Mic error]: {e}")
                        continue
                    if not command:
                        continue

                log(f"You: {command}")

            # --- 2. Exit Check ---
            if should_exit(command):
                speak("Goodbye!")
                break

            # --- 3. Switch Between Voice & Text Input ---
            requested_input = detect_input_mode(command)
            if requested_input:
                if requested_input == "text" and sys.stdin is None:
                    speak("Text input requires a terminal window.")
                elif requested_input == input_mode:
                    speak(f"Already in {input_mode} input mode.")
                else:
                    input_mode = requested_input
                    speak(f"Switched to {input_mode} input mode.")
                continue

            # --- 4. Memory & Persona Mode Commands ---
            meta_reply = handle_meta_commands(command)
            if meta_reply:
                append_turn(store, command, meta_reply)
                speak(meta_reply)
                continue

            # --- 4.5. Local Notes RAG ---
            lower_cmd = command.lower()
            if lower_cmd in ("reindex notes", "refresh notes", "update notes"):
                active_name = CODING_MODEL if store.get("mode") == "coding" else MODEL_NAME
                unload_ollama_model(active_name)
                count = ingest_notes(unload_after=True)
                speak(f"Indexed {count} chunks from your notes.")
                continue

            matched_trigger = next((t for t in NOTES_TRIGGERS if t in lower_cmd), None)
            if matched_trigger:
                rag_q = lower_cmd.replace(matched_trigger, "", 1).strip(PUNCT)
                if rag_q:
                    rag_reply = run_rag_query(rag_q)
                    append_turn(store, command, f"[RAG: {rag_reply[:120]}...]")
                    speak("Done. Check your terminal.")
                else:
                    speak("What should I look up in your notes?")
                continue
                
            # --- 5. Terminal Generation ---
            is_gen, gen_prompt = extract_gen_prompt(command)
            if is_gen:
                if not gen_prompt:
                    if input_mode == "text":
                        try:
                            gen_prompt = input("Generate prompt > ").strip(PUNCT)
                        except EOFError:
                            break
                    else:
                        speak("What should I generate?")
                        try:
                            gen_prompt = listen_local(pa, seconds=GEN_SECONDS).strip(PUNCT)
                        except Exception as e:
                            log(f"[Mic error]: {e}")
                            continue
                    if not gen_prompt:
                        continue
                    log(f"Generate prompt: {gen_prompt}")

                generated = run_generation(gen_prompt)
                if generated:
                    append_turn(store, command, f"[Generated in terminal: {generated[:120]}...]")
                    speak("Done. Check your terminal.")
                continue

            if store.get("mode") == "coding" or not any(k in command.lower() for k in TOOL_KEYWORDS):
                generated = run_generation(command)
                if generated:
                    append_turn(store, command, f"[Generated in terminal: {generated[:120]}...]")
                    speak("Done. Check your terminal.")
                continue

            # --- 6. Tool-Bound Assistant ---
            mode_cfg = MODES.get(store["mode"], MODES["default"])
            messages = build_messages(mode_cfg["prompt"], store, command, window_size=6)

            try:
                response = llm.invoke(messages)
            except Exception as e:
                log(f"[Ollama error]: {e}")
                speak("I could not reach Ollama. Please make sure it is running.")
                continue

            if response.tool_calls:
                outputs = []
                for call in response.tool_calls:
                    tool_name = call["name"]
                    tool_args = call["args"]
                    if tool_name in tool_map:
                        if tool_name == "power_control":
                            action = str(tool_args.get("action", "")).lower()
                            allowed = POWER_KEYWORDS.get(action, (action,))
                            if not any(w in command.lower() for w in allowed):
                                log(f"[Blocked accidental power_control({action}) for: {command!r}]")
                                outputs.append("I didn't catch that. Please repeat.")
                                continue
                        log(f"[Running {tool_name} with {tool_args}...]")
                        try:
                            result = tool_map[tool_name].invoke(tool_args)
                            outputs.append(str(result))
                        except Exception as e:
                            log(f"[Tool error in {tool_name}]: {e}")
                            outputs.append(f"Sorry, {tool_name} failed to run.")
                    else:
                        outputs.append(f"Sorry, I don't have a tool named {tool_name}.")
                reply = " ".join(outputs) if outputs else "Done."
            else:
                reply = (response.content or "Done.").strip()

            append_turn(store, command, reply)
            speak(reply)
    except KeyboardInterrupt:
        log("\nAssistant stopped by user.")
    finally:
        pa.terminate()


if __name__ == "__main__":
    main()