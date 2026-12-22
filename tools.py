import ctypes
import datetime
import os
import subprocess
import webbrowser
import psutil
import pyautogui
import screen_brightness_control as sbc
from langchain_core.tools import tool

# --- 1. Apps & Windows Settings ---
@tool
def manage_application(action: str, app_name: str) -> str:
    """Opens or closes a Windows application.
    action: 'open' or 'close'
    app_name: e.g., notepad, calculator, chrome, edge, vscode, explorer, settings, wifi, bluetooth, taskmanager
    """
    action = action.lower().strip()
    app_name = app_name.lower().strip()

    open_map = {
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "chrome": "start chrome",
        "edge": "start msedge",
        "vscode": "code",
        "explorer": "explorer.exe",
        "taskmanager": "taskmgr",
        "settings": "start ms-settings:",
        "wifi": "start ms-settings:network-wifi",
        "bluetooth": "start ms-settings:bluetooth",
    }

    close_map = {
        "notepad": "notepad.exe",
        "calculator": "CalculatorApp.exe",
        "chrome": "chrome.exe",
        "edge": "msedge.exe",
        "vscode": "Code.exe",
        "filemanager": "explorer.exe",
    }

    try:
        if action == "open":
            cmd = open_map.get(app_name, f"start {app_name}")
            subprocess.Popen(cmd, shell=True)
            return f"Opening {app_name}."
        elif action == "close":
            exe = close_map.get(app_name, f"{app_name}.exe")
            subprocess.run(["taskkill", "/IM", exe, "/F"], capture_output=True)
            return f"Closed {app_name}."
        return "Action must be open or close."
    except Exception as e:
        return f"Failed to {action} {app_name}: {e}"

# --- 2. Websites ---
@tool
def open_website(url: str) -> str:
    """Opens a website in the default browser. Always include https://."""
    if not url.startswith("http"):
        url = "https://" + url
    webbrowser.open(url)
    return f"Opening {url}."

# --- 3. Volume & Media Control ---
@tool
def control_media(action: str) -> str:
    """Controls system volume or media playback.
    action must be one of: volume_up, volume_down, mute, play_pause, next_track, prev_track
    """
    action = action.lower().strip()
    if action == "volume_up":
        for _ in range(5):  # Raises volume by ~10%
            pyautogui.press("volumeup")
        return "Volume increased."
    elif action == "volume_down":
        for _ in range(5):
            pyautogui.press("volumedown")
        return "Volume decreased."
    elif action == "mute":
        pyautogui.press("volumemute")
        return "Toggled mute."
    elif action == "play_pause":
        pyautogui.press("playpause")
        return "Toggled playback."
    elif action == "next_track":
        pyautogui.press("nexttrack")
        return "Skipped to next track."
    elif action == "prev_track":
        pyautogui.press("prevtrack")
        return "Went to previous track."
    return f"Unknown media action: {action}"

# --- 4. Screen Brightness ---
@tool
def set_brightness(level: int) -> str:
    """Sets laptop screen brightness to a percentage from 0 to 100."""
    level = max(0, min(100, int(level)))
    try:
        sbc.set_brightness(level)
        return f"Brightness set to {level} percent."
    except Exception as e:
        return f"Could not change brightness: {e}"

# --- 5. Battery, CPU & RAM Status ---
@tool
def get_system_status() -> str:
    """Checks current laptop battery percentage, charging status, CPU usage, and RAM usage."""
    cpu = psutil.cpu_percent(interval=0.5)
    ram = psutil.virtual_memory().percent
    battery = psutil.sensors_battery()
    if battery:
        plug = "plugged in" if battery.power_plugged else "on battery"
        return f"Battery is at {battery.percent} percent and {plug}. CPU is at {cpu} percent and RAM is at {ram} percent."
    return f"CPU is at {cpu} percent and RAM is at {ram} percent."

# --- 6. Screenshots ---
@tool
def take_screenshot() -> str:
    """Takes a full-screen screenshot and saves it in D:\\AIAssistant\\screenshots."""
    folder = r"D:\AIAssistant\screenshots"
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(folder, f"screenshot_{stamp}.png")
    pyautogui.screenshot(path)
    return f"Screenshot saved as screenshot_{stamp}.png."

# --- 7. Folders & Window Shortcuts ---
@tool
def open_folder(folder_name: str) -> str:
    """Opens a common Windows folder: downloads, documents, desktop, pictures, or d_drive."""
    home = os.path.expanduser("~")
    folders = {
        "downloads": os.path.join(home, "Downloads"),
        "documents": os.path.join(home, "Documents"),
        "desktop": os.path.join(home, "Desktop"),
        "pictures": os.path.join(home, "Pictures"),
        "d_drive": "D:\\",
    }
    target = folders.get(folder_name.lower().strip())
    if target and os.path.exists(target):
        os.startfile(target)
        return f"Opening {folder_name}."
    return f"Folder {folder_name} not found."

# --- 8. Safe Power Actions ---
@tool
def power_control(action: str) -> str:
    """Controls laptop power state. action must be 'lock', 'sleep', or 'minimize_all'."""
    action = action.lower().strip()
    if action == "lock":
        ctypes.windll.user32.LockWorkStation()
        return "Locking your laptop."
    elif action == "minimize_all":
        pyautogui.hotkey("win", "d")
        return "Minimized all windows."
    elif action == "sleep":
        subprocess.Popen("rundll32.exe powrprof.dll,SetSuspendState 0,1,0", shell=True)
        return "Putting laptop to sleep."
    return f"Unknown power action: {action}"

# Export all tools in one list
ALL_TOOLS = [
    manage_application,
    open_website,
    control_media,
    set_brightness,
    get_system_status,
    take_screenshot,
    open_folder,
    power_control,
]