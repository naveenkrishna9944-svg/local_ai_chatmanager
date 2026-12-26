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
from collections import deque

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _clean_voice_text(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "").strip())
    words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", text)
    for size in range(4, 0, -1):
        i = 0
        cleaned: list[str] = []
        while i < len(words):
            first = [word.lower() for word in words[i:i + size]]
            second = [word.lower() for word in words[i + size:i + 2 * size]]
            if len(first) == size and first == second:
                cleaned.extend(words[i:i + size])
                i += 2 * size
            else:
                cleaned.append(words[i])
                i += 1
        words = cleaned
    return " ".join(words).strip()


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
$lang = if ($env:GEMMA_VOICE_LANG) { $env:GEMMA_VOICE_LANG } else { [System.Globalization.CultureInfo]::InstalledUICulture.Name }
try {
    $recognizer = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
        Where-Object { $_.Culture.Name -eq $lang } |
        Select-Object -First 1
    if (-not $recognizer) {
        $recognizer = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers() |
            Select-Object -First 1
    }
    if (-not $recognizer) { throw 'No Windows speech recognizer is installed.' }
    $r = New-Object System.Speech.Recognition.SpeechRecognitionEngine($recognizer.Id)
} catch {
    [Console]::Error.Write($_.Exception.Message)
    exit 2
}
$r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
try {
    $r.SetInputToDefaultAudioDevice()
    $r.InitialSilenceTimeout = [TimeSpan]::FromSeconds(10)
    $r.EndSilenceTimeout = [TimeSpan]::FromMilliseconds(700)
    $r.BabbleTimeout = [TimeSpan]::FromSeconds(20)
    Register-ObjectEvent -InputObject $r -EventName SpeechRecognized -SourceIdentifier 'GemmaSttResult' | Out-Null
    Register-ObjectEvent -InputObject $r -EventName AudioSignalProblem -SourceIdentifier 'GemmaSttProblem' | Out-Null
    $r.RecognizeAsync([System.Speech.Recognition.RecognizeMode]::Continuous)
    $deadline = [DateTime]::UtcNow.AddSeconds(55)
    while ([DateTime]::UtcNow -lt $deadline) {
        $e = Wait-Event -Timeout 1
        if (-not $e) { continue }
        if ($e.SourceIdentifier -eq 'GemmaSttResult') {
            $args = $e.SourceEventArgs
            if ($args.Result -and $args.Result.Text) {
                [Console]::Out.WriteLine($args.Result.Text)
                [Console]::Out.Flush()
            }
        } elseif ($e.SourceIdentifier -eq 'GemmaSttProblem') {
            [Console]::Error.WriteLine('Microphone audio problem.')
        }
        Remove-Event -EventIdentifier $e.EventIdentifier -ErrorAction SilentlyContinue
    }
    $r.RecognizeAsyncCancel()
} catch {
    [Console]::Error.Write($_.Exception.Message)
}
Unregister-Event -SourceIdentifier 'GemmaSttResult' -ErrorAction SilentlyContinue
Unregister-Event -SourceIdentifier 'GemmaSttProblem' -ErrorAction SilentlyContinue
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
    _shared_whisper_model = None
    _shared_whisper_lock = threading.Lock()
    _shared_whisper_model_name: str | None = None

    def __init__(self) -> None:
        self._listen_thread: threading.Thread | None = None
        self._listen_lock = threading.Lock()
        self._listen_proc: subprocess.Popen[str] | None = None
        self._stop_listening = threading.Event()
        self._whisper_model_name = os.environ.get("GEMMA_WHISPER_MODEL", "base.en")
        self._tts_lock = threading.Lock()
        self._tts_proc: subprocess.Popen[str] | None = None
        self._tts_queue: queue.Queue[str] = queue.Queue()
        self._speech_buffer = ""
        threading.Thread(target=self._tts_worker, daemon=True, name="voice-text-to-speech").start()
        threading.Thread(target=self._warm_whisper, daemon=True, name="voice-model-warmup").start()

    def _warm_whisper(self) -> None:
        try:
            import faster_whisper
            with type(self)._shared_whisper_lock:
                if (
                    type(self)._shared_whisper_model is None
                    or type(self)._shared_whisper_model_name != self._whisper_model_name
                ):
                    cpu_threads = max(1, min(8, os.cpu_count() or 1))
                    type(self)._shared_whisper_model = faster_whisper.WhisperModel(
                        self._whisper_model_name,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=cpu_threads,
                    )
                    type(self)._shared_whisper_model_name = self._whisper_model_name
        except Exception:
            pass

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
        try:
            import faster_whisper  # type: ignore
            import sounddevice as sd  # type: ignore
            import numpy as np  # type: ignore
        except ImportError:
            self._listen_windows(on_text, on_error)
            return

        self._listen_whisper(on_text, on_error, faster_whisper, sd, np)

    def _listen_whisper(
        self,
        on_text: Callable[[str], None],
        on_error: Callable[[str], None],
        faster_whisper: object,
        sd: object,
        np: object,
    ) -> None:
        model = None
        stream = None
        try:
            with type(self)._shared_whisper_lock:
                if type(self)._shared_whisper_model_name == self._whisper_model_name:
                    model = type(self)._shared_whisper_model
            if model is None:
                cpu_threads = max(1, min(8, os.cpu_count() or 1))
                model = faster_whisper.WhisperModel(
                    self._whisper_model_name,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=cpu_threads,
                )
                with type(self)._shared_whisper_lock:
                    type(self)._shared_whisper_model = model
                    type(self)._shared_whisper_model_name = self._whisper_model_name
            stream = sd.RawInputStream(
                samplerate=16000,
                blocksize=480,
                channels=1,
                dtype="int16",
            )
            stream.start()
            pre_roll = deque(maxlen=34)
            speech_chunks: list[object] = []
            speech_active = False
            silence_blocks = 0
            # End short phrases quickly, while retaining a small silence margin.
            silence_limit = 16
            recognized_any = False

            while not self._stop_listening.is_set():
                block, _ = stream.read(480)
                samples = np.frombuffer(block, dtype=np.int16)
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                pre_roll.append(block)

                if rms > 220:
                    if not speech_active:
                        speech_chunks.extend(pre_roll)
                    else:
                        speech_chunks.append(block)
                    speech_active = True
                    silence_blocks = 0
                elif speech_active:
                    speech_chunks.append(block)
                    silence_blocks += 1

                should_transcribe = speech_active and (
                    silence_blocks >= silence_limit
                    or len(speech_chunks) >= 1000
                )
                if not should_transcribe:
                    continue

                audio = np.concatenate([
                    np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                    for chunk in speech_chunks
                ])
                speech_chunks = []
                speech_active = False
                silence_blocks = 0
                if len(audio) < 8000:
                    continue

                segments, _ = model.transcribe(
                    audio,
                    language="en",
                    beam_size=1,
                    best_of=1,
                    temperature=0,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False,
                    no_speech_threshold=0.65,
                    log_prob_threshold=-1.0,
                    compression_ratio_threshold=2.2,
                )
                text = " ".join(segment.text.strip() for segment in segments).strip()
                text = _clean_voice_text(text)
                if text:
                    recognized_any = True
                    on_text(text)

            if not recognized_any and not self._stop_listening.is_set():
                on_error("No speech was recognized. Check that the microphone is enabled.")
        except Exception as exc:
            if not self._stop_listening.is_set():
                on_error(f"Speech recognition failed: {exc}")
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass

    def _listen_windows(
        self,
        on_text: Callable[[str], None],
        on_error: Callable[[str], None],
    ) -> None:
        proc: subprocess.Popen[str] | None = None
        recognized_any = False
        try:
            proc = subprocess.Popen(
                _ps_command(_STT_SCRIPT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_NO_WINDOW,
                env={**os.environ, "GEMMA_VOICE_LANG": os.environ.get("GEMMA_VOICE_LANG", "") or "en-US"},
            )
            with self._listen_lock:
                self._listen_proc = proc
            if self._stop_listening.is_set():
                _terminate_proc(proc)
                return
            assert proc.stdout is not None
            while not self._stop_listening.is_set():
                line = proc.stdout.readline()
                if not line:
                    break
                text = line.strip()
                if text:
                    recognized_any = True
                    on_text(text)
            proc.wait(timeout=5)
            stderr = proc.stderr.read().strip() if proc.stderr is not None else ""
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

        err = (stderr or "").strip()
        if err and not err.startswith("#< CLIXML"):
            on_error(f"Speech recognition failed: {err.splitlines()[0]}")
        elif not recognized_any:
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
        if len(words) >= 5:
            complete = " ".join(words[:-1])
            remainder = words[-1]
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
