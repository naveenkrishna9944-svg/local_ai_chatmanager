"""Optional local voice input and text-to-speech support."""
from __future__ import annotations

import threading
import base64
import os
import subprocess
import tempfile
import wave
from collections.abc import Callable


class VoiceController:
    def __init__(self) -> None:
        self._listen_thread: threading.Thread | None = None
        self._stop_listening = threading.Event()
        self._tts_lock = threading.Lock()
        self._tts_engine = None

    def stt_available(self) -> bool:
        try:
            import sounddevice  # noqa: F401
            import numpy  # noqa: F401
        except Exception:
            return False
        return bool(os.environ.get("SystemRoot") and os.path.exists(os.environ["SystemRoot"] + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"))

    def tts_available(self) -> bool:
        try:
            import pyttsx3  # noqa: F401
        except Exception:
            return False
        return True

    def start_listening(
        self,
        on_text: Callable[[str], None],
        on_error: Callable[[str], None],
    ) -> bool:
        if self._listen_thread and self._listen_thread.is_alive():
            return False

        self._stop_listening.clear()
        self._listen_thread = threading.Thread(
            target=self._listen,
            args=(on_text, on_error),
            daemon=True,
            name="voice-speech-recognition",
        )
        self._listen_thread.start()
        return True

    def stop_listening(self) -> None:
        self._stop_listening.set()

    def is_listening(self) -> bool:
        return bool(self._listen_thread and self._listen_thread.is_alive())

    def _listen(
        self,
        on_text: Callable[[str], None],
        on_error: Callable[[str], None],
    ) -> None:
        try:
            import sounddevice as sd
            import numpy as np
        except Exception as exc:
            on_error(f"Speech input unavailable: {exc}")
            return

        try:
            sample_rate = 16000
            recording = sd.rec(
                int(10 * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
            )
            sd.wait()
            if self._stop_listening.is_set():
                return
            pcm = np.asarray(recording, dtype=np.int16)
        except Exception as exc:
            on_error(f"Could not access microphone: {exc}")
            return

        wav_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
                wav_path = wav_file.name
            with wave.open(wav_path, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(pcm.tobytes())

            script = (
                "Add-Type -AssemblyName System.Speech;"
                "$recognizer = New-Object System.Speech.Recognition.SpeechRecognitionEngine;"
                "$recognizer.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar));"
                f"$recognizer.SetInputToWaveFile({repr(wav_path)});"
                "$result = $recognizer.Recognize();"
                "if ($null -ne $result) { [Console]::Out.Write($result.Text) };"
            )
            encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
            result = subprocess.run(
                [
                    os.environ["SystemRoot"] + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-EncodedCommand",
                    encoded,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            text = result.stdout.strip()
            if text:
                on_text(text)
            else:
                on_error("No speech was recognized.")
        except Exception as exc:
            on_error(f"Speech recognition failed: {exc}")
        finally:
            if wav_path:
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass

    def speak(self, text: str) -> None:
        text = str(text or "").strip()
        if not text:
            return
        threading.Thread(
            target=self._speak,
            args=(text,),
            daemon=True,
            name="voice-text-to-speech",
        ).start()

    def _speak(self, text: str) -> None:
        try:
            import pyttsx3

            with self._tts_lock:
                if self._tts_engine is None:
                    self._tts_engine = pyttsx3.init()
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
        except Exception:
            return

    def stop_speaking(self) -> None:
        def _stop() -> None:
            with self._tts_lock:
                if self._tts_engine is not None:
                    try:
                        self._tts_engine.stop()
                    except Exception:
                        pass

        threading.Thread(target=_stop, daemon=True, name="voice-stop-speech").start()
