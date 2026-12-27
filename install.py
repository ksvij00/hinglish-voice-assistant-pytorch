"""Run by Setup.bat. Installs parts, downloads the offline models, adds shortcuts."""
import ctypes
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PKGS = ["openwakeword==0.6.0", "faster-whisper==1.2.1", "sounddevice", "pystray", "pillow", "psutil", "pywin32", "requests"]


def step(n, text):
    print(f"\n[{n}/5] {text}", flush=True)


def ram_gb():
    class M(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"x{i}", ctypes.c_ulonglong) for i in range(7)]
    m = M()
    m.len = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.x0 / 2**30


def ollama():
    exe = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
    return exe if os.path.exists(exe) else "ollama"


def have_ollama():
    try:
        return subprocess.run([ollama(), "--version"], capture_output=True).returncode == 0
    except OSError:
        return False


def shortcut(folder):
    q = lambda s: s.replace("'", "''")
    ps = (f"$d=[Environment]::GetFolderPath('{folder}'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut($d+'\\Jarvis.lnk');"
          f"$s.TargetPath='{q(os.path.join(HERE, 'venv', 'Scripts', 'pythonw.exe'))}';"
          f"$s.Arguments='\"{q(os.path.join(HERE, 'jarvis.py'))}\"'; $s.WorkingDirectory='{q(HERE)}'; $s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def main():
    step(1, "Installing Jarvis parts")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PKGS], check=True)

    ram = ram_gb()
    chat, speech = ("gemma3:4b", "small") if ram >= 11 else ("gemma2:2b", "small") if ram >= 7 else ("gemma3:1b", "base")
    print(f"      Memory: {ram:.0f} GB, so using {chat} and speech model '{speech}'.")

    step(2, "Downloading the Hey Jarvis wake word")
    from openwakeword.utils import download_models
    download_models(["hey_jarvis_v0.1"])

    step(3, "Downloading speech recognition (up to 500 MB)")
    from faster_whisper import download_model
    download_model(speech, output_dir=os.path.join(HERE, "models", "whisper-" + speech))

    step(4, "Setting up the offline AI (up to 3.5 GB)")
    if not have_ollama():
        subprocess.run(["winget", "install", "-e", "--id", "Ollama.Ollama", "--accept-source-agreements", "--accept-package-agreements"])
    if not have_ollama():
        sys.exit("Ollama did not install. Install it from https://ollama.com/download then run Setup again.")
    if subprocess.run([ollama(), "list"], capture_output=True).returncode:
        subprocess.Popen([ollama(), "serve"], creationflags=0x08000000)
        time.sleep(6)
    subprocess.run([ollama(), "pull", chat], check=True)

    step(5, "Adding a Desktop shortcut")
    from jarvis import DEFAULTS, load, save
    cfg = {**DEFAULTS, **load("config.json", {})}
    cfg.update(chat_model=chat, speech_model=speech)
    save("config.json", cfg)
    shortcut("Desktop")
    if input("      Start Jarvis automatically when Windows starts? (y/n): ").strip().lower().startswith("y"):
        shortcut("Startup")
    subprocess.Popen([os.path.join(HERE, "venv", "Scripts", "pythonw.exe"), os.path.join(HERE, "jarvis.py")], cwd=HERE)
    print("\nDone. Jarvis is starting; wait until it says it is ready (up to a minute the first time).")


if __name__ == "__main__":
    main()
