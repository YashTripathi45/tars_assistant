import subprocess
import webbrowser

try:
    import screen_brightness_control as sbc
except ImportError:
    sbc = None


MODES = {
    "default": {
        "prompt": (
            "You are Tars, a fast local Windows desktop voice assistant. "
            "Only call a tool when the user's command clearly and explicitly asks for that action. "
            "If the input is unclear or incomplete, do not call any tool—just ask the user to repeat. "
            "Keep spoken replies short (1 to 2 sentences)."
        ),
        "brightness": None,
        "apps": [],
        "urls": [],
    },
    "coding": {
        "prompt": (
            "You are Tars in Coding Mode. Give concise, technical answers for C, Python, "
            "and Windows or WSL debugging, and execute laptop tools directly without filler."
        ),
        "brightness": 75,
        "apps": ["code"],
        "urls": [],
    },
    "study": {
        "prompt": (
            "You are Tars in Study Mode. Give clear, brief explanations for coursework "
            "and help keep study sessions focused."
        ),
        "brightness": 65,
        "apps": [],
        "urls": ["https://notebooklm.google.com"],
    },
    "focus": {
        "prompt": (
            "You are Tars in Focus Mode. Reply in one short sentence and run only "
            "the exact system control requested."
        ),
        "brightness": 40,
        "apps": [],
        "urls": [],
    },
}


def apply_mode_routine(mode_name: str) -> str:
    """Applies brightness, app launches, and URLs configured for the selected mode."""
    cfg = MODES.get(mode_name)
    if not cfg:
        return f"I do not have a {mode_name} mode."

    if cfg["brightness"] is not None and sbc is not None:
        try:
            sbc.set_brightness(cfg["brightness"])
        except Exception:
            pass

    for app in cfg["apps"]:
        try:
            subprocess.Popen(app, shell=True)
        except Exception:
            pass

    for url in cfg["urls"]:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    return f"Switched to {mode_name} mode."