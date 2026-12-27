# Hinglish Voice Assistant

An offline voice assistant for Windows that understands Hindi, English and Hinglish. Say **"Hey Jarvis"** or press **Ctrl+Alt+J**, then speak.

> **Early version.** The command logic has been tested in simulation, but the Windows controls, microphone and installer are still being tested. Bug reports are welcome.

## What it can do

| Say | What happens |
|---|---|
| "Chrome kholo", "Word band karo" | Opens and closes apps |
| "Volume 40 kar do", "mute karo" | Controls the volume |
| "Screenshot lo", "laptop lock karo" | Takes a screenshot, locks the laptop |
| "Laptop band karo" | Shuts down, after asking you first |
| "Partnership deed wali file kholo" | Finds and opens your files |
| "Kal subah 9 baje meeting yaad dilana" | Sets a reminder |
| "Good morning" | Reads the date, battery and today's reminders |
| "YouTube pe lofi music chalao" | Opens a YouTube search |
| Anything else | Answered by an AI model on your laptop |

## Setup

You need Windows 10 or 11, a microphone, about 8 GB of free space, and internet for the first setup.

1. Click **Code > Download ZIP** and extract it to a permanent folder, such as `C:\Jarvis`. Avoid folders that OneDrive syncs.
2. Double-click `Setup.bat`. It installs Python 3.12 if it is missing, installs PyTorch and the other parts, then downloads the models, including the Bonsai-2:2b AI model (about 1.2 GB).
3. In **Settings > Privacy & security > Microphone**, allow desktop apps to use the microphone.
4. Optional: for a natural Hindi voice, add **Hindi (India)** under **Settings > Time & language > Speech > Manage voices**, then restart the assistant.

## Tray icon

| Colour | Meaning |
|---|---|
| Blue | Waiting for "Hey Jarvis" |
| Grey | Mic off, hotkey only |
| Green | Listening |
| Orange | Thinking |
| Purple | Speaking |

Right-click it to turn listening on or off, or to quit.

## Privacy

- Audio is never saved. Speech recognition and AI answers run on your laptop.
- After setup, commands use the internet only to open a site or search when you ask.
- Reminders are stored in `reminders.json` in the assistant's folder.

## Settings

Edit `config.json` (created by setup), then restart the assistant.

- `wake_sensitivity`: raise to 0.7 if it wakes by mistake, lower to 0.3 if it misses you.
- `extra_folders`: more places to search for files, for example `["D:\\Work"]`.
- `chat_device`: `"auto"` uses an NVIDIA GPU if available, otherwise the CPU. Set it to `"cuda"` or `"cpu"` to force one, or `"mps"` on Apple Silicon.

## AI model

Answers come from [Bonsai-2:2b](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-mlx-2bit), a small ternary model, running locally through PyTorch and Transformers. `bonsai.py` unpacked its weights for PyTorch; the system prompt is in `jarvis.py`. The first answer after start can be slow while the model loads, and the assistant works offline after setup.

## Limitations

The AI model is small and offline. It can be confidently wrong and knows nothing about recent events, so don't rely on it for legal, medical or financial answers.

## Built with

[openWakeWord](https://github.com/dscripka/openWakeWord), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [PyTorch](https://pytorch.org) and [Transformers](https://github.com/huggingface/transformers) with [Bonsai-2:2b](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-mlx-2bit) by Prism ML.

These tools and the models downloaded during setup have their own licences. The Bonsai-2:2b model is Apache 2.0. The ready-made "Hey Jarvis" wake word model is licensed CC BY-NC-SA 4.0, which means **non-commercial use only**.

This is a personal project, not affiliated with or endorsed by Marvel or Disney.
