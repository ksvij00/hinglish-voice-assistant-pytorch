"""Everything Jarvis can physically do on a Windows laptop. Nothing here deletes or changes your files."""
import ctypes
import json
import os
import subprocess
import time
import webbrowser
from ctypes import wintypes
from datetime import datetime
from urllib.parse import quote_plus

import psutil

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
HIDDEN = 0x08000000

SITES = {
    "youtube": "https://www.youtube.com", "gmail": "https://mail.google.com", "google": "https://www.google.com",
    "google maps": "https://maps.google.com", "google drive": "https://drive.google.com",
    "whatsapp web": "https://web.whatsapp.com", "whatsapp": "https://web.whatsapp.com", "linkedin": "https://www.linkedin.com",
    "claude": "https://claude.ai", "ecourts": "https://ecourts.gov.in", "supreme court": "https://www.sci.gov.in",
    "indian kanoon": "https://indiankanoon.org", "gst portal": "https://www.gst.gov.in", "mca": "https://www.mca.gov.in",
}


def known_folders():
    """Real locations of Desktop, Documents etc., including when OneDrive has moved them."""
    import winreg
    names = {"Desktop": "Desktop", "Personal": "Documents", "{374DE290-123F-4565-9164-39C4925E467B}": "Downloads",
             "My Pictures": "Pictures", "My Video": "Videos", "My Music": "Music"}
    out = {}
    key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
        for reg, nice in names.items():
            try:
                p = os.path.expandvars(winreg.QueryValueEx(k, reg)[0])
            except OSError:
                p = os.path.join(os.path.expanduser("~"), nice)
            if os.path.isdir(p):
                out[nice] = p
    return out


def start_apps():
    """Every app in the Start menu: {name: id}."""
    cmd = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-StartApps | ConvertTo-Json -Compress"
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, creationflags=HIDDEN, timeout=60)
    data = json.loads(r.stdout.decode("utf-8", "replace") or "[]")
    if isinstance(data, dict):
        data = [data]
    return {a["Name"]: a["AppID"] for a in data if "uninstall" not in a["Name"].lower()}


def launch_app(app_id):
    if app_id.lower().startswith(("http://", "https://")):
        webbrowser.open(app_id)
    else:
        subprocess.Popen(["explorer.exe", "shell:AppsFolder\\" + app_id])


def open_path(path):
    os.startfile(path)


def open_url(url):
    webbrowser.open(url)


def youtube(query):
    webbrowser.open("https://www.youtube.com/results?search_query=" + quote_plus(query))


def web_search(query):
    webbrowser.open("https://www.google.com/search?q=" + quote_plus(query))


def open_windows():
    """[(window handle, title, program name)] for normal visible windows."""
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(h, _):
        if user32.IsWindowVisible(h):
            buf = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(h, buf, 512)
            if buf.value:
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
                try:
                    found.append((h, buf.value, psutil.Process(pid.value).name().rsplit(".", 1)[0]))
                except psutil.Error:
                    pass
        return True

    user32.EnumWindows(visit, 0)
    return [w for w in found if w[1] != "Program Manager"]


def close_window(handle):
    """Same as clicking the X, so the app can still ask about unsaved work."""
    user32.PostMessageW(handle, 0x0010, 0, 0)


def _tap(key, times=1):
    for _ in range(times):
        user32.keybd_event(key, 0, 0, 0)
        user32.keybd_event(key, 0, 2, 0)
        time.sleep(0.005)


def volume_step(by):
    _tap(0xAF if by > 0 else 0xAE, abs(by) // 2)


def volume_set(level):
    _tap(0xAE, 50)
    _tap(0xAF, round(level / 2))


def mute():
    _tap(0xAD)


def screenshot(folder):
    from PIL import ImageGrab
    path = os.path.join(folder, datetime.now().strftime("Jarvis screenshot %Y-%m-%d %H-%M-%S.png"))
    ImageGrab.grab(all_screens=True).save(path)
    return path


def lock():
    user32.LockWorkStation()


def sleep():
    ctypes.WinDLL("powrprof").SetSuspendState(0, 0, 0)


def shutdown(restart=False):
    subprocess.run(["shutdown", "/r" if restart else "/s", "/t", "20"], creationflags=HIDDEN)


def battery():
    b = psutil.sensors_battery()
    return (round(b.percent), b.power_plugged) if b else None


def hotkey_loop(callback):
    """Ctrl+Alt+J from anywhere. Runs in its own thread."""
    if not user32.RegisterHotKey(None, 1, 0x0001 | 0x0002 | 0x4000, ord("J")):
        return False
    msg = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        if msg.message == 0x0312:
            callback()
    return True


class Voice:
    """Built-in Windows voices. Prefers an Indian English and a Hindi voice when installed."""

    def __init__(self):
        import win32com.client
        self.sp = win32com.client.Dispatch("SAPI.SpVoice")
        tokens = []
        for cat_id in (r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices",
                       r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices"):
            try:
                cat = win32com.client.Dispatch("SAPI.SpObjectTokenCategory")
                cat.SetId(cat_id, False)
                en = cat.EnumerateTokens()
                tokens += [en.Item(i) for i in range(en.Count)]
            except Exception:
                pass

        def pick(*langs):
            for lang in langs:
                for t in tokens:
                    try:
                        if t.GetAttribute("Language").split(";")[0].lower().lstrip("0") == lang:
                            return t
                    except Exception:
                        pass
        self.hindi = pick("439")
        self.english = pick("4009", "809", "409")

    def start(self, text):
        """Queues text and returns at once."""
        deva = any("\u0900" <= c <= "\u097f" for c in text)
        if deva and not self.hindi:
            from understand import romanise
            text = romanise(text)
        token = self.hindi if (deva and self.hindi) else self.english
        if token is not None and not self.busy():
            self.sp.Voice = token
        self.sp.Speak(text, 1 | 16)  # async, plain text

    def busy(self):
        return not self.sp.WaitUntilDone(1)

    def stop(self):
        self.sp.Speak("", 1 | 2)
