"""Run by Setup.bat. Installs parts, downloads the offline models, adds shortcuts."""
import ctypes
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHAT_MODEL = "prism-ml/Ternary-Bonsai-2-2B-mlx-2bit"
MODEL_DIR = "ternary-bonsai-2-2b-mlx-2bit"
PKGS = ["openwakeword==0.6.0", "faster-whisper==1.2.1", "sounddevice", "pystray", "pillow", "psutil", "pywin32", "requests",
        "torch>=2.4", "transformers>=5.5.0", "accelerate", "safetensors", "huggingface_hub", "jinja2"]


def step(n, text):
    print(f"\n[{n}/5] {text}", flush=True)


def ram_gb():
    class M(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"x{i}", ctypes.c_ulonglong) for i in range(7)]
    m = M()
    m.len = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.x0 / 2**30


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
    speech = "small" if ram >= 7 else "base"
    print(f"      Memory: {ram:.0f} GB, so using Bonsai-2:2b and speech model '{speech}'.")

    step(2, "Downloading the Hey Jarvis wake word")
    from openwakeword.utils import download_models
    download_models(["hey_jarvis_v0.1"])

    step(3, "Downloading speech recognition (up to 500 MB)")
    from faster_whisper import download_model
    download_model(speech, output_dir=os.path.join(HERE, "models", "whisper-" + speech))

    step(4, "Downloading the offline AI, Bonsai-2:2b (about 1.2 GB)")
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=CHAT_MODEL, local_dir=os.path.join(HERE, "models", MODEL_DIR))

    step(5, "Adding a Desktop shortcut")
    from jarvis import DEFAULTS, load, save
    cfg = {**DEFAULTS, **load("config.json", {})}
    cfg.update(chat_model=MODEL_DIR, chat_device="auto", speech_model=speech)
    save("config.json", cfg)
    shortcut("Desktop")
    if input("      Start Jarvis automatically when Windows starts? (y/n): ").strip().lower().startswith("y"):
        shortcut("Startup")
    subprocess.Popen([os.path.join(HERE, "venv", "Scripts", "pythonw.exe"), os.path.join(HERE, "jarvis.py")], cwd=HERE)
    print("\nDone. Jarvis is starting; wait until it says it is ready (up to a minute the first time).")


if __name__ == "__main__":
    main()
