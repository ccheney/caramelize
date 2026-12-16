"""Local streaming and turn-based speech recognition through macOS SpeechAnalyzer."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

from caramel_live.audio.resampler import float32_to_pcm16_bytes

# Coalesce 20 ms VAD frames into 40 ms chunks (640 samples @ 16 kHz) when
# streaming over the helper stdin pipe so live partials arrive as early as possible.
_STREAM_CHUNK_SAMPLES = 640


class AppleSpeechUnavailable(RuntimeError):
    pass


def _helper_binary() -> Path:
    helper = Path(os.environ.get("CARAMEL_APPLE_SPEECH_HELPER", ""))
    if not helper.is_file() or not os.access(helper, os.X_OK):
        raise AppleSpeechUnavailable("The bundled Apple Speech helper is missing or damaged.")
    return helper


class AppleSpeechStream:
    """One active streaming transcription turn over the warm Apple Speech helper."""

    def __init__(
        self,
        owner: AppleSpeechSTT,
        stream_id: int,
        on_partial: Callable[[str], None] | None,
    ):
        self._owner = owner
        self.stream_id = stream_id
        self._on_partial = on_partial
        self._partial = ""
        self._buf: list[np.ndarray] = []
        self._buf_samples = 0
        self._done: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._closed = False

    @property
    def partial(self) -> str:
        return self._partial

    @property
    def is_active(self) -> bool:
        return not self._closed and not self._done.done()

    def _handle_partial(self, text: str) -> None:
        if self._closed:
            return
        self._partial = text
        if self._on_partial is not None:
            self._on_partial(text)

    def _resolve(self, text: str) -> None:
        if not self._done.done():
            self._done.set_result(text.strip())

    def _fail(self, exc: Exception) -> None:
        if not self._done.done():
            self._done.set_exception(exc)

    async def push_audio(self, pcm_16k: np.ndarray) -> None:
        if self._closed or not pcm_16k.size:
            return
        arr = np.asarray(pcm_16k, dtype=np.float32)
        self._buf.append(arr)
        self._buf_samples += arr.size
        if self._buf_samples >= _STREAM_CHUNK_SAMPLES:
            await self._flush_buffer()

    async def _flush_buffer(self) -> None:
        if not self._buf:
            return
        chunk = self._buf[0] if len(self._buf) == 1 else np.concatenate(self._buf)
        self._buf.clear()
        self._buf_samples = 0
        await self._owner._send_command(
            {
                "cmd": "audio",
                "id": self.stream_id,
                "pcm": base64.b64encode(float32_to_pcm16_bytes(chunk)).decode("ascii"),
            }
        )

    async def finish(self) -> str:
        if self._closed:
            if self._done.done() and not self._done.cancelled():
                val = self._done.result()
                if val:
                    return val
            raise RuntimeError("Speech stream was closed before finishing.")
        self._closed = True
        try:
            await self._flush_buffer()
            await self._owner._send_command({"cmd": "finish", "id": self.stream_id})
            async with asyncio.timeout(30):
                return await self._done
        except BaseException:
            await self._owner._abort_stream(self.stream_id)
            raise
        finally:
            self._owner._release_stream(self.stream_id)

    async def cancel(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._buf.clear()
        self._buf_samples = 0
        await self._owner._abort_stream(self.stream_id)


class AppleSpeechSTT:
    """Keep a single on-device helper warm with live streaming and batch fallback."""

    label = "Apple Speech (English)"

    def __init__(self, binary: Path):
        self._binary = binary
        self._process: asyncio.subprocess.Process | None = None
        self._write_lock = asyncio.Lock()
        self._turn_lock = asyncio.Lock()
        self._reader_task: asyncio.Task[None] | None = None
        self._next_id = 0
        self._active_stream: AppleSpeechStream | None = None
        self._batch_future: asyncio.Future[str] | None = None

    @classmethod
    async def load(cls, *, install: bool = False) -> AppleSpeechSTT:
        try:
            instance = cls(await asyncio.to_thread(_helper_binary))
            await instance._start(install)
            return instance
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise AppleSpeechUnavailable("Could not start the Apple Speech helper.") from exc

    async def _start(self, install: bool = False) -> None:
        args = ["--install"] if install else []
        self._process = await asyncio.create_subprocess_exec(
            self._binary, *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
        )
        downloading = False
        try:
            assert self._process.stdout is not None
            # Match the desktop startup deadline, including the first model download.
            async with asyncio.timeout(1800 if install else 15):
                while True:
                    line = await self._process.stdout.readline()
                    if not line:
                        raise AppleSpeechUnavailable("The Apple Speech helper exited before it was ready.")
                    status = json.loads(line)
                    if not isinstance(status, dict):
                        raise AppleSpeechUnavailable("Invalid Apple Speech startup response.")
                    if install and status.get("status") == "downloading":
                        downloading = True
                        print("Downloading Apple Speech…", flush=True)
                        continue
                    if status.get("ready") is not True:
                        raise AppleSpeechUnavailable(status.get("error") or "Apple Speech unavailable.")
                    break
        except BaseException as exc:
            await self.close()
            if isinstance(exc, TimeoutError):
                if downloading:
                    raise AppleSpeechUnavailable(
                        "Apple Speech download timed out. Check your internet connection and retry."
                    ) from exc
                raise AppleSpeechUnavailable("Apple Speech startup timed out. Try again.") from exc
            raise
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _ensure_running(self) -> None:
        if self._process is None or self._process.returncode is not None:
            await self._start()

    async def _send_command(self, payload: dict[str, object]) -> None:
        async with self._write_lock:
            proc = self._process
            if proc is None or proc.returncode is not None or proc.stdin is None:
                raise AppleSpeechUnavailable("Apple Speech helper is not running.")
            proc.stdin.write((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
            await proc.stdin.drain()

    async def _read_loop(self) -> None:
        proc = self._process
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                kind = msg.get("type")
                if kind == "partial":
                    stream = self._active_stream
                    if stream is not None and msg.get("id") == stream.stream_id and isinstance(msg.get("text"), str):
                        stream._handle_partial(msg["text"])
                elif kind == "final":
                    stream = self._active_stream
                    if stream is not None and msg.get("id") == stream.stream_id:
                        stream._resolve(msg.get("text") if isinstance(msg.get("text"), str) else "")
                elif kind == "cancelled":
                    stream = self._active_stream
                    if stream is not None and msg.get("id") == stream.stream_id:
                        stream._resolve("")
                elif kind == "error":
                    stream = self._active_stream
                    err = RuntimeError(str(msg.get("error") or "Apple Speech could not transcribe this turn."))
                    if stream is not None and msg.get("id") == stream.stream_id:
                        stream._fail(err)
                    elif self._batch_future is not None and not self._batch_future.done():
                        self._batch_future.set_exception(err)
                else:
                    # Legacy single-line batch reply: {"text": "..."} or {"error": "..."}
                    fut = self._batch_future
                    if fut is not None and not fut.done():
                        if isinstance(msg.get("text"), str):
                            fut.set_result(msg["text"].strip())
                        else:
                            fut.set_exception(
                                RuntimeError(str(msg.get("error") or "Apple Speech could not transcribe this turn."))
                            )
        except asyncio.CancelledError:
            raise
        finally:
            exc = AppleSpeechUnavailable("The Apple Speech helper stopped unexpectedly.")
            if self._active_stream is not None:
                self._active_stream._fail(exc)
            if self._batch_future is not None and not self._batch_future.done():
                self._batch_future.set_exception(exc)

    def _release_stream(self, stream_id: int) -> None:
        if self._active_stream is not None and self._active_stream.stream_id == stream_id:
            self._active_stream = None

    async def _abort_stream(self, stream_id: int) -> None:
        try:
            if self._process is not None and self._process.returncode is None:
                await self._send_command({"cmd": "cancel", "id": stream_id})
        except Exception:  # noqa: BLE001
            pass
        finally:
            if self._active_stream is not None and self._active_stream.stream_id == stream_id:
                self._active_stream._resolve("")
                self._active_stream = None

    async def open_stream(
        self,
        *,
        on_partial: Callable[[str], None] | None = None,
        language: str = "en",
    ) -> AppleSpeechStream:
        if language != "en":
            raise ValueError("The local Apple Speech model is configured for English.")
        async with self._turn_lock:
            await self._ensure_running()
            if self._active_stream is not None:
                await self._active_stream.cancel()
            self._next_id += 1
            stream = AppleSpeechStream(self, self._next_id, on_partial)
            self._active_stream = stream
            await self._send_command({"cmd": "start", "id": stream.stream_id})
            return stream

    async def close(self) -> None:
        reader, self._reader_task = self._reader_task, None
        if reader is not None and not reader.done():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        self._active_stream = None
        proc, self._process = self._process, None
        if proc is None or proc.returncode is not None:
            return
        if proc.stdin is not None:
            proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 2)
        except TimeoutError:
            proc.kill()
            await proc.wait()

    async def transcribe(self, pcm_16k: np.ndarray, *, language: str = "en") -> str:
        if not pcm_16k.size:
            return ""
        if language != "en":
            raise ValueError("The local Apple Speech model is configured for English.")
        async with self._turn_lock:
            await self._ensure_running()
            if self._active_stream is not None:
                await self._active_stream.cancel()
            proc = self._process
            assert proc is not None and proc.stdin is not None
            fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            self._batch_future = fut
            try:
                async with asyncio.timeout(30):
                    async with self._write_lock:
                        proc.stdin.write(base64.b64encode(float32_to_pcm16_bytes(pcm_16k)) + b"\n")
                        await proc.stdin.drain()
                    return await fut
            except BaseException:
                # On cancellation, a late result must never leak into the next turn.
                await self.close()
                raise
            finally:
                if self._batch_future is fut:
                    self._batch_future = None
