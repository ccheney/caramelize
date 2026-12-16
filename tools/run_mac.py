"""Start the private voice service for the running Caramelize app."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path

from caramel_live.audio.apple_speech import AppleSpeechSTT, AppleSpeechUnavailable


def model_directories(chat_id: str) -> tuple[Path, Path, str, str]:
    # The Swift installer manages downloads and verifies checksums. Read the
    # same manifest here to avoid maintaining a second inventory of the models.
    root = Path(os.environ.get("CARAMEL_MODELS_DIR", ""))
    if not root.is_absolute():
        raise SystemExit("Model directory is missing or invalid. Please download again in Caramelize.")
    manifest = Path(__file__).resolve().parents[1] / "models.json"
    models = {model["id"]: model for model in json.loads(manifest.read_text())}
    chat = models.get(chat_id)
    if not chat or chat.get("family") not in ("lfm", "qwen"):
        raise SystemExit("Unknown chat model. Choose a model in Caramelize.")
    for name in (chat_id, "caramel-2"):
        model = models[name]
        for entry in model["files"]:
            path = root / name / entry["name"]
            try:
                if path.is_file() and path.stat().st_size == entry["bytes"]:
                    continue
            except OSError:
                pass
            raise SystemExit(f"Model file {name}/{path.name} is missing or damaged.")
    return root / "caramel-2", root / chat_id, chat["repo"], chat["family"]


async def serve(port: int, chat_id: str) -> None:
    key = os.environ.pop("CARAMEL_DESKTOP_API_KEY", "")
    instance = os.environ.pop("CARAMEL_DESKTOP_INSTANCE", "")
    if not key or not instance:
        raise SystemExit("Start the voice service from Caramelize.")
    voice, chat, model_name, family = model_directories(chat_id)

    async with AsyncExitStack() as cleanup:
        # Launch the native Apple Speech subprocess BEFORE importing heavy ML/web modules
        # so SpeechAnalyzer pre-warming overlaps Python imports + LFM + Caramel-2 loading.
        stt_task = asyncio.create_task(AppleSpeechSTT.load(install=True))
        await asyncio.sleep(0)

        def _load_runtime_modules():
            import mlx.core as mx
            import uvicorn
            from caramel_live.app import create_app
            from caramel_live.brain.lfm import LFMBackend
            from caramel_live.tts.mlx_scheduler import MLXTTSScheduler

            return mx, uvicorn, create_app, LFMBackend, MLXTTSScheduler

        try:
            mx, uvicorn, create_app, LFMBackend, MLXTTSScheduler = await asyncio.to_thread(
                _load_runtime_modules
            )
            if not mx.metal.is_available():
                raise SystemExit("Metal is unavailable. Use an Apple Silicon Mac.")
            working_set = int(mx.device_info().get("max_recommended_working_set_size", 8 * 1024**3))
            mx.set_memory_limit(int(working_set * 0.85))
            mx.set_cache_limit(min(2 * 1024**3, working_set // 8))
            mx.set_wired_limit(working_set)

            print(f"Loading chat model {model_name}…")
            try:
                brain = await asyncio.to_thread(LFMBackend, chat, family=family)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise SystemExit(f"Chat model failed to load on this Mac ({type(exc).__name__}).") from None
            cleanup.callback(brain.close)

            print("Loading Caramel-2 with MLX…")
            tts = MLXTTSScheduler(voice)
            cleanup.callback(tts.stop)
            try:
                await asyncio.to_thread(tts.start)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise SystemExit(f"Caramel-2 failed to load with MLX ({type(exc).__name__}).") from None
        except BaseException:
            stt_task.cancel()
            await asyncio.gather(stt_task, return_exceptions=True)
            raise

        print("Loading speech recognition…")
        try:
            stt = await stt_task
        except AppleSpeechUnavailable as exc:
            raise SystemExit(f"Apple Speech is unavailable. {exc}") from exc
        cleanup.push_async_callback(stt.close)
        print(f"Speech to text: {stt.label}")

        app = create_app(
            tts=tts, stt=stt, brain=brain, api_key=key, desktop_instance=instance, llm_model=model_name
        )
        config = uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False)
        await uvicorn.Server(config).serve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--chat-model", required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    asyncio.run(serve(args.port, args.chat_model))
