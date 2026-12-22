import json
import os
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(BASE_DIR, "memory_store.json")
MAX_FACTS = 30


def load_store() -> dict:
    """Loads saved mode, user facts, and recent chat history from disk."""
    default_store = {"mode": "default", "facts": [], "history": []}
    if not os.path.exists(MEMORY_FILE):
        return default_store
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "mode": data.get("mode", "default"),
            "facts": data.get("facts", []),
            "history": data.get("history", []),
        }
    except Exception:
        return default_store


def save_store(store: dict) -> None:
    """Writes the current memory state to D:\\AIAssistant\\memory_store.json."""
    os.makedirs(BASE_DIR, exist_ok=True)
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)


def remember_fact(store: dict, fact: str) -> str:
    """Saves a short preference or note for future sessions."""
    cleaned = fact.strip()
    if not cleaned:
        return "Tell me what you want me to remember."
    if cleaned not in store["facts"]:
        store["facts"].append(cleaned)
        store["facts"] = store["facts"][-MAX_FACTS:]
        save_store(store)
    return f"Got it, I will remember: {cleaned}."


def build_messages(
    system_text: str,
    store: dict,
    user_text: str,
    window_size: int = 6,
) -> list[BaseMessage]:
    """Builds the system prompt, saved facts, rolling turn history, and current command."""
    facts_block = ""
    if store.get("facts"):
        recent_facts = "; ".join(store["facts"][-10:])
        facts_block = f" Saved user notes: {recent_facts}."

    messages: list[BaseMessage] = [SystemMessage(content=system_text + facts_block)]

    for item in store.get("history", [])[-(window_size * 2):]:
        role = item.get("role")
        content = item.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=user_text))
    return messages


def append_turn(
    store: dict,
    user_text: str,
    assistant_text: str,
    window_size: int = 6,
) -> None:
    """Appends the latest user/assistant exchange and trims older turns."""
    store["history"].append({"role": "user", "content": user_text})
    store["history"].append({"role": "assistant", "content": assistant_text})
    store["history"] = store["history"][-(window_size * 2):]
    save_store(store)