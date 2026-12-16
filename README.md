<h1 align="center">Caramelize</h1>

<p align="center">
  A local voice assistant for Apple Silicon built with <a href="https://cloudy.so/caramel">Caramel-2</a>.<br>
  Talk over a reply, connect your own tools, and inspect the words behind the voice.
</p>

<p align="center">
  <a href="https://github.com/ccheney/caramelize/releases/download/v0.1.0/Caramelize-0.1.0-arm64.dmg"><strong>Download v0.1.0 (.dmg)</strong></a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#chat-models">Chat models</a> &nbsp;·&nbsp;
  <a href="#conversation">Conversation</a> &nbsp;·&nbsp;
  <a href="#tools">Tools</a> &nbsp;·&nbsp;
  <a href="#build-the-app">Build the app</a>
</p>

https://github.com/user-attachments/assets/9de6fe8d-b8c0-4751-9be5-33c9e22de42f

Caramelize is a fully local, offline real-time voice assistant for macOS with live barge-in interruption and tool calling. Like ChatGPT Voice or Gemini Live, it streams spoken replies as you talk, using a cascaded 3-stage pipeline entirely on your Mac’s Apple Silicon GPU: **Apple Speech** for transcription, your choice of 4-bit **MLX** chat model (**LFM2.5** or **Qwen3**) for replies and tool calls, and **Cloudy’s Caramel-2** (MLX) for 48 kHz speech synthesis. After downloading the model weights, everything runs offline with no account, cloud API, or API key. Custom HTTP tools connect only to the endpoints you configure.

## Quickstart

Use an Apple Silicon Mac running macOS 26 or later.

### Download a signed release

Download **[Caramelize-0.1.0-arm64.dmg](https://github.com/ccheney/caramelize/releases/download/v0.1.0/Caramelize-0.1.0-arm64.dmg)** (or [Caramelize-0.1.0-arm64.zip](https://github.com/ccheney/caramelize/releases/download/v0.1.0/Caramelize-0.1.0-arm64.zip) / [all releases](https://github.com/ccheney/caramelize/releases/latest)), open the disk image, and drag **Caramelize** to **Applications**. Releases are Developer ID signed, notarized, and stapled for macOS Gatekeeper.

### Or build from source

Requires Xcode 26 or later:

```bash
git clone https://github.com/ccheney/caramelize.git
cd caramelize
./tools/build_and_run.sh
```

The [build script](tools/build_and_run.sh) opens `dist/Caramelize.app`. You can move the app to Applications. It includes the runtime and the compiled [Apple Speech helper](macOS/AppleSpeech.swift).

### First launch

The default pair is **LFM2.5 350M** for chat and **Caramel-2** for speech. Leave it selected for the smallest download, or choose another chat model from the menu. Choose **Download both models** to install the pair from Hugging Face. The default download is 2.62 GB, including 2.39 GB for Caramel-2. Setup shows the exact storage required for your selection, verifies each file’s SHA-256 checksum against the [bundled catalog](macOS/Assets/models.json), and caches verified file receipts (`.verified-receipts.json`) so subsequent launches start without re-hashing unchanged weights.

If English speech recognition is missing, Caramelize asks macOS to install it. Cancelling a download keeps completed files. On retry, the app checks the files and downloads only what’s missing or damaged.

## Chat models

After setup, end the conversation and open **Settings → Chat model**. Pick a model to see how much space it needs. Caramelize reuses the voice files and remembers your selection once it loads successfully. Models you’ve already installed stay on disk for quick switching. Only one chat model runs at a time.

| Chat model | Download | Notes |
| --- | ---: | --- |
| [LFM2.5 350M](https://huggingface.co/LiquidAI/LFM2.5-350M-MLX-4bit) | 227 MB | Default and smallest option |
| [LFM2.5 1.2B Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit) | 663 MB | Larger compact model |
| [Qwen3 4B Instruct 2507](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) | 2.28 GB | [Non-thinking Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| [LFM2 24B A2B](https://huggingface.co/LiquidAI/LFM2-24B-A2B-MLX-4bit) | 13.42 GB | [2B active parameters per token](https://huggingface.co/LiquidAI/LFM2-24B-A2B) |
| [Qwen3 30B A3B Instruct 2507](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit) | 17.20 GB | [3B active parameters per token](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) |

All five use 4-bit MLX weights and support tool calls. The two largest models use a subset of their parameters for each token, but still need memory for the full weights, conversation history and voice engine. Check the footer for generation speed on your Mac.

The models live in `~/Library/Application Support/Caramel Live/Models/`. Under **Settings → Downloaded storage**, you can delete individual chat models without removing Caramel-2 or your other installed chat models. Deleting an inactive model frees disk space immediately without restarting the active model; deleting the active chat model automatically switches to another installed chat model if one remains. Use **Delete all models** to remove every downloaded chat model and Caramel-2 together. Your tools, instructions and macOS speech files stay in place.

## Conversation

Click **Start conversation** to grant microphone access, or type a question. In **Hands-free**, Apple Speech streams live volatile transcripts as you talk while adaptive VAD tracks your room's noise floor and honors the configured silence window; interruptions require recognized words so coughs, throat clears, and backchannels don't cut off a reply. In **Push to talk**, hold Space while you speak and release to send—macOS voice processing stays off automatically in Push to talk (or when **Echo cancellation** is disabled for headphones under **Settings → Audio**) to preserve full 48 kHz studio playback. You can also pick specific CoreAudio microphone and speaker devices under **Settings → Audio**. The ribbon follows the audio from your microphone and speakers, and captions follow playback with aligned word timing.

| Workspace | What you can do |
| :--- | :--- |
| **Assistant** · ⌘1 | Speak or type, change voices, interrupt playback and inspect tool calls. |
| **Tools** · ⌘2 | Describe an endpoint, test it and choose which fields the assistant sees. |
| **Settings** · ⌘3 | Switch chat models, pick audio devices, manage storage and edit or preview the system prompt. |

The app runs a private loopback [Starlette/Uvicorn service](src/caramel_live/app.py) on a random `127.0.0.1` port with per-session Bearer authentication and an OpenAI Realtime–style `/v1/realtime` WebSocket protocol (with opt-in `?binary=1` raw PCM framing for the Mac client and full JSON compatibility for external clients), stopping the server when you close the window to release the models from memory. Its [MLX chat backend](src/caramel_live/brain/lfm.py) runs unified single-pass speech and tool calling on one KV cache for Qwen3 and a fast 1-token tool gate plus clean schema-free speech pass on LFM, with bounded conversation history and compiled GPU min-p/repetition-penalty sampling, alongside a dedicated [Caramel-2 MLX stream](src/caramel_live/tts/upstream_mlx.py) (unquantized `bfloat16` acoustic model, `float32` vocoder, 16-step flow matching, queued same-style clause coalescing behind a low-latency first clause, and real-time voice EQ/limiting at 48 kHz). Conversation history stays local; custom HTTP tools send data only to endpoints you configure.

### Edit the system prompt

Open **Settings → System prompt**. Edit the assistant’s behavior, tool selection rules and instructions for reporting results. Clear a section to omit its instructions.

**Preview** shows the prompt rendered with your enabled function schemas or without tools. Qwen3 shares one unified prompt and KV cache across speech, tool calls, and tool-result follow-ups; LFM isolates tool schemas in a fast 1-token gate so conversational speech stays clean. Only validated function calls can run. Edit custom schemas in **Tools** and use **Save prompt** (⌘S) to apply changes to the next response.

## Tools

### Built-in tools

Open **Tools** (⌘2) and select **Local time** or **Roll a die** under **Built-in**. Both run on your Mac. You can check the time in 24-hour `HH:mm` format or choose a die size and roll it without starting a chat. The **Enabled** switch takes effect immediately and is saved on this Mac.

### Add an HTTP tool

Open **Tools** (⌘2) and fill in the blank form. To add another endpoint, choose **New tool** (⇧⌘N).

1. In **Request**, give the tool a short function name and describe when to use it. Choose GET, POST, PUT, PATCH or DELETE. Put parameters such as `{{vehicle_id}}` in the path, query or JSON body. Put credentials in headers, whose values are stored in Keychain.
2. In **Inputs**, describe each argument, choose its type and mark required values. Use the JSON editor for nested structures.
3. In **Output**, select a response path and define the fields to return to the chat model. Paste a sample JSON response to infer its structure.
4. In **Test**, provide sample inputs. Enable the tool to send a real test request. Save the tool when ready.

**Enabled HTTP tools run automatically** when selected by the assistant. Check each tool’s description and input schema carefully. A model can choose the wrong tool or supply incorrect arguments. Disable and save a tool to remove it from the assistant’s available functions. Interrupting a reply discards pending results, but an endpoint may already have acted on a request.

Tool definitions live in `~/Library/Application Support/CaramelLive/tools.json`. Use headers for secrets because other fields, including the URL and JSON body, are part of the saved definition. The [tool runner](macOS/Sources/CaramelLive/Tools/ToolRunner.swift) accepts up to 1 MB per response and passes at most 16 KB of selected JSON to the model.

## Build the app

The script uses `uv` to prepare a temporary Python 3.12 environment with the [pinned Mac dependencies](tools/requirements.txt), fetching a verified copy of `uv` when needed. The [packager](tools/bundle_runtime.py) prunes unused runtime modules, precompiles Python `.pyc` bytecode and the Metal waveform shader (`Ribbon.metallib`), embeds the model manifest and licenses, verifies bundled imports for all supported model families, strips release Mach-O binaries, and keeps model weights outside the app bundle.

| Command | Result |
| --- | --- |
| `./tools/build_and_run.sh` | Build and open Caramelize |
| `./tools/build_and_run.sh --build` | Build `dist/Caramelize.app` without opening it |
| `./tools/build_and_run.sh --verify` | Build, open and verify the app stays running |
| `./tools/build_and_run.sh --archive` | Create an ad hoc signed `dist/Release/Caramelize.app` and `.zip` |
| `./tools/release.sh` | Developer ID sign (Hardened Runtime), notarize, staple and package `.dmg` + `.zip` |
| `PYTHONPATH=src pytest tests && swift test` | Run the Python backend and Swift audio/wire test suites |

Local builds from `build_and_run.sh` use an ad hoc signature. [release.sh](tools/release.sh) signs all nested Mach-O binaries inside-out with Hardened Runtime, notarizes and staples both `Caramelize.app` and the DMG, and verifies Gatekeeper acceptance.

## License

Caramelize is released under the [MIT License](LICENSE). Third-party model weights, architectures, and fonts retain their respective licenses below.

## Credits

| Component | Project / Author | License & Attribution |
| :--- | :--- | :--- |
| **Speech synthesis** | [Caramel-2](https://github.com/naklecha/caramel-2) by [Cloudy](https://cloudy.so/) ([weights](https://huggingface.co/naklecha/caramel-2)) | [Apache 2.0](macOS/Assets/Licenses/THIRD_PARTY_CARAMEL2_LICENSE) · [Notice](macOS/Assets/Licenses/THIRD_PARTY_CARAMEL2_NOTICE) |
| **Chat models (LFM)** | [Liquid AI](https://huggingface.co/LiquidAI) | [LFM License](macOS/Assets/Licenses/THIRD_PARTY_LFM_LICENSE) |
| **Chat models (Qwen3)** | [Qwen](https://huggingface.co/Qwen) · MLX conversion by [MLX Community](https://huggingface.co/mlx-community) | Apache 2.0 |
| **Typography** | [DM Sans](macOS/Assets/Licenses/dm-sans-OFL.txt) & [Fraunces](macOS/Assets/Licenses/fraunces-OFL.txt) | SIL Open Font License |
