"""Local voice input and text-to-speech using Windows built-in System.Speech."""
from __future__ import annotations

import base64
import os
import queue
import re
import subprocess
import sys
import threading
from collections.abc import Callable

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _powershell_path() -> str | None:
    if sys.platform != "win32":
        return None
    root = os.environ.get("SystemRoot", "")
    path = os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    return path if root and os.path.exists(path) else None


def _ps_command(script: str) -> list[str]:
    ps = _powershell_path()
    if not ps:
        raise RuntimeError("Windows PowerShell is unavailable.")
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return [ps, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]


_STT_SCRIPT = r"""
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$r = New-Object System.Speech.Recognition.SpeechRecognitionEngine
$r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
$r.SetInputToDefaultAudioDevice()
$r.InitialSilenceTimeout = [TimeSpan]::FromSeconds(8)
$r.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(1200)
$r.BabbleTimeout = [TimeSpan]::FromSeconds(12)
Register-ObjectEvent -InputObject $r -EventName RecognizeCompleted -SourceIdentifier 'GemmaSttDone' | Out-Null
$r.RecognizeAsync([System.Speech.Recognition.RecognizeMode]::Single)
$e = Wait-Event -SourceIdentifier 'GemmaSttDone' -Timeout 15
if ($e) {
    $args = $e.SourceEventArgs
    if ($args.Error) {
        [Console]::Error.Write($args.Error.Message)
    } elseif ($args.Result -and $args.Result.Text) {
        [Console]::Out.Write($args.Result.Text)
    }
    Remove-Event -EventIdentifier $e.EventIdentifier
} else {
    $r.RecognizeAsyncCancel()
}
Unregister-Event -SourceIdentifier 'GemmaSttDone' -ErrorAction SilentlyContinue
$r.Dispose()
"""

_TTS_SCRIPT = r"""
$ProgressPreference = 'SilentlyContinue'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$text = [Console]::In.ReadToEnd()
if ($text) {
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $s.Speak($text)
    $s.Dispose()
}
"""


def _terminate_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        pass


class VoiceController:
    def __init__(self) -> None:
        self._listen_thread: threading.Thread | None = None
        self._listen_lock = threading.Lock()
        self._listen_proc: subprocess.Popen[str] | None = None
        self._stop_listening = threading.Event()
        self._tts_lock = threading.Lock()
        self._tts_proc: subprocess.Popen[str] | None = None
        self._tts_queue: queue.Queue[str] = queue.Queue()
        self._speech_buffer = ""
        threading.Thread(target=self._tts_worker, daemon=True, name="voice-text-to-speech").start()

    def stt_available(self) -> bool:
        return _powershell_path() is not None

    def tts_available(self) -> bool:
        return _powershell_path() is not None

    def start_listening(
        self,
        on_text: Callable[[str], None],
        on_error: Callable[[str], None],
    ) -> bool:
        if not self.stt_available():
            on_error("Speech input is only available on Windows.")
            return False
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
        with self._listen_lock:
            proc = self._listen_proc
        _terminate_proc(proc)

    def is_listening(self) -> bool:
        return bool(self._listen_thread and self._listen_thread.is_alive())

    def _listen(
        self,
        on_text: Callable[[str], None],
        on_error: Callable[[str], None],
    ) -> None:
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                _ps_command(_STT_SCRIPT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_NO_WINDOW,
            )
            with self._listen_lock:
                self._listen_proc = proc
            if self._stop_listening.is_set():
                _terminate_proc(proc)
                return
            stdout, stderr = proc.communicate(timeout=25)
        except subprocess.TimeoutExpired:
            _terminate_proc(proc)
            if not self._stop_listening.is_set():
                on_error("Listening timed out.")
            return
        except Exception as exc:
            if not self._stop_listening.is_set():
                on_error(f"Speech recognition failed: {exc}")
            return
        finally:
            with self._listen_lock:
                if self._listen_proc is proc:
                    self._listen_proc = None

        if self._stop_listening.is_set():
            return

        text = stdout.strip()
        if text:
            on_text(text)
            return
        err = stderr.strip()
        if err and not err.startswith("#< CLIXML"):
            on_error(f"Speech recognition failed: {err.splitlines()[0]}")
        else:
            on_error("No speech was recognized.")

    def speak(self, text: str) -> None:
        text = str(text or "").strip()
        if not text or not self.tts_available():
            return
        self._tts_queue.put(text)

    def speak_chunk(self, text: str) -> None:
        text = str(text or "")
        if not text:
            return
        self._speech_buffer += text
        boundary = re.search(r"[.!?,;:\n]", self._speech_buffer)
        if boundary:
            complete = self._speech_buffer[:boundary.end()].strip()
            self._speech_buffer = self._speech_buffer[boundary.end():].strip()
            if complete:
                self.speak(complete)
            return

        words = self._speech_buffer.split()
        if len(words) >= 8:
            complete = " ".join(words[:-2])
            remainder = " ".join(words[-2:])
            self._speech_buffer = remainder
            if complete:
                self.speak(complete)

    def flush_speech(self) -> None:
        text = self._speech_buffer.strip()
        self._speech_buffer = ""
        if text:
            self.speak(text)

    def _tts_worker(self) -> None:
        while True:
            text = self._tts_queue.get()
            self._speak(text)
            self._tts_queue.task_done()

    def _speak(self, text: str) -> None:
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                _ps_command(_TTS_SCRIPT),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=_NO_WINDOW,
            )
            with self._tts_lock:
                prev, self._tts_proc = self._tts_proc, proc
            _terminate_proc(prev)
            proc.communicate(input=text, timeout=120)
        except Exception:
            _terminate_proc(proc)
        finally:
            with self._tts_lock:
                if self._tts_proc is proc:
                    self._tts_proc = None

    def stop_speaking(self) -> None:
        self._speech_buffer = ""
        while True:
            try:
                self._tts_queue.get_nowait()
                self._tts_queue.task_done()
            except queue.Empty:
                break
        with self._tts_lock:
            proc, self._tts_proc = self._tts_proc, None
        _terminate_proc(proc)
