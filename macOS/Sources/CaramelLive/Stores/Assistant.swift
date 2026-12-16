import Foundation
import Observation

@MainActor
@Observable
final class Assistant {
    typealias Frame = VoiceConnection.Frame
    let tools: ToolStore
    let calls: ToolCalls
    let audioDevices = AudioDeviceCatalog()
    @ObservationIgnored private let runtime = LocalRuntime()
    @ObservationIgnored private let wire = VoiceConnection()
    @ObservationIgnored private let audio = VoiceAudio()
    @ObservationIgnored private var liveUserLineID: UUID?
    @ObservationIgnored private var startTask: Task<Void, Never>?
    @ObservationIgnored private var microphoneTask: Task<Void, Never>?
    @ObservationIgnored private var handshake: Task<Void, Never>?
    @ObservationIgnored private var startupID = UUID()
    @ObservationIgnored private var activeResponse: String?
    @ObservationIgnored private var activeItem: String?
    @ObservationIgnored private var inputTime: Date?
    @ObservationIgnored private var pendingMessage = ""
    @ObservationIgnored private var requestMic = false
    @ObservationIgnored private var followups = 0
    @ObservationIgnored private var ignoreResponse = false

    private(set) var prompt = SystemPrompt.load()
    private static let chatPreference = "chatModelID"
    private let installer: ModelInstaller?
    let chatModels: [ChatModel]
    private(set) var chatModel: ChatModel
    private(set) var installedChatIDs: Set<String> = []
    private var lastReadyChat: ChatModel?
    private var setup: ModelSetup? { didSet { syncReady() } }
    private(set) var ready = false
    private(set) var modelBytes: Int64 = 0
    private(set) var modelBytesByID: [String: Int64] = [:]
    private(set) var deletingModel = false
    private(set) var removedModels = false
    private enum SetupAction {
        case inspect
        case download(ModelInstaller.Plan)
        case remove
        case removeChat(ChatModel)
    }

    var section = AppSection.assistant {
        didSet { audio.waveformEnabled = section == .assistant }
    }
    var voice = Voice(rawValue: UserDefaults.standard.string(forKey: "speaker") ?? "") ?? .female {
        didSet { UserDefaults.standard.set(voice.rawValue, forKey: "speaker"); updateSession() }
    }
    var pushToTalk = UserDefaults.standard.bool(forKey: "pushToTalk") {
        didSet {
            UserDefaults.standard.set(pushToTalk, forKey: "pushToTalk")
            audio.pushToTalk = pushToTalk
            updateMicrophoneMeter()
            updateSession()
        }
    }
    var echoCancellation = UserDefaults.standard.object(forKey: "echoCancellation") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(echoCancellation, forKey: "echoCancellation")
            audio.echoCancellation = echoCancellation
        }
    }
    var inputDeviceUID = UserDefaults.standard.string(forKey: "inputDeviceUID") ?? "" {
        didSet {
            UserDefaults.standard.set(inputDeviceUID, forKey: "inputDeviceUID")
            audio.inputDeviceUID = inputDeviceUID
        }
    }
    var outputDeviceUID = UserDefaults.standard.string(forKey: "outputDeviceUID") ?? "" {
        didSet {
            UserDefaults.standard.set(outputDeviceUID, forKey: "outputDeviceUID")
            audio.outputDeviceUID = outputDeviceUID
        }
    }
    var holding = false { didSet { updateMicrophoneMeter() } }
    var starting = false { didSet { syncReady() } }
    var progress = "Preparing Caramelize…"
    var baseURL: URL? { didSet { syncReady() } }
    var recognizer = ""
    var speed: Double?
    var firstAudioMS: Int?
    var connected = false { didSet { updateMicrophoneMeter() } }
    var connecting = false
    private(set) var disconnected = false
    var capturing = false { didSet { updateMicrophoneMeter() } }
    var requestingMic = false
    var generating = false
    var buffering = false
    var speaking = false
    private(set) var waveform = VoiceWaveform.silent
    var error: String? { didSet { syncReady() } }
    var draft = ""
    var lines: [Line] = [] {
        didSet {
            let empty = lines.isEmpty
            if hasTranscript == empty { hasTranscript = !empty }
        }
    }
    private(set) var hasTranscript = false
    var events: [WireEvent] = []
    var selectedInspector = Inspector.calls
    var started: Date?

    init() {
        let catalog = Bundle.main.url(forResource: "models", withExtension: "json")
            .flatMap { try? ModelInstaller(manifestURL: $0) }
        installer = catalog
        let choices = catalog?.chatModels ?? []
        chatModels = choices
        let saved = UserDefaults.standard.string(forKey: Self.chatPreference)
        chatModel = choices.first { $0.id == saved } ?? choices.first { $0.isDefault } ?? .unavailable
        let store = ToolStore()
        tools = store
        calls = ToolCalls(store: store)
        audio.pushToTalk = pushToTalk
        audio.echoCancellation = echoCancellation
        audio.inputDeviceUID = inputDeviceUID
        audio.outputDeviceUID = outputDeviceUID
        configureCallbacks()
    }

    var active: Bool { connected || connecting }
    var setupScreen: ModelSetup? {
        ModelSetup.screen(pending: setup, starting: starting, runtimeReady: baseURL != nil, error: error)
    }

    private func syncReady() {
        let next = setupScreen == nil
        if ready != next { ready = next }
    }
    var needsReconnect: Bool { !starting && (!ready || disconnected) }
    var reconnectTitle: String {
        guard ready else { return "Reconnect voice service" }
        return requestMic ? "Reconnect with microphone" : "Reconnect chat"
    }
    var canInterrupt: Bool { speaking || buffering || generating || calls.busy }
    var status: String {
        if starting { return progress }
        if !ready { return "Server unavailable" }
        if connecting { return "Connecting…" }
        if requestingMic { return "Waiting for microphone…" }
        if speaking { return "Caramelize is speaking" }
        if buffering { return "Buffering audio…" }
        if calls.busy { return "Running tools…" }
        if generating { return "Responding…" }
        if capturing { return pushToTalk && !holding ? "Hold to talk" : "Listening…" }
        if connected { return "Microphone off" }
        return "Ready"
    }

    private func updateMicrophoneMeter() {
        let active = capturing && (!pushToTalk || holding)
        audio.monitorMicrophone = active
        audio.sendMicrophone = connected && active
    }

    private static let quietEventTypes: Set<String> = [
        "response.output_audio.delta", "caramel.transcript.delta", "response.function_call_arguments.delta",
    ]

    private func configureCallbacks() {
        runtime.onProgress = { [weak self] in
            guard let self, progress != $0 else { return }
            progress = $0
        }
        runtime.onExit = { [weak self] message in
            self?.end()
            self?.baseURL = nil
            self?.error = message
        }
        wire.onFrame = { [weak self] in self?.receive($0) }
        wire.onFailure = { [weak self] message in
            self?.disconnect()
            self?.error = message
        }
        audio.onMicrophone = { [weak self] bytes in
            guard let self, connected, capturing, !pushToTalk || holding else { return }
            wire.sendMicrophonePCM(bytes)
        }
        audio.onWaveform = { [weak self] in
            guard let self, waveform != $0 else { return }
            waveform = $0
        }
        audio.onBuffering = { [weak self] in
            guard let self, !buffering else { return }
            buffering = true
        }
        audio.onPlaying = { [weak self] playing in
            guard let self else { return }
            if buffering { buffering = false }
            if speaking != playing { speaking = playing }
            if playing, let inputTime, firstAudioMS == nil {
                firstAudioMS = Int(-inputTime.timeIntervalSinceNow * 1000)
            }
        }
        audio.onCaption = { [weak self] in self?.appendCaption($0) }
        audio.onError = { [weak self] message in
            self?.capturing = false
            self?.error = message
        }
        calls.onChange = { [weak self] call in
            guard let self else { return }
            log(call.name, call.state.rawValue)
            if call.state == .complete || call.state == .failed {
                lines.append(Line(speaker: .tool, text: call.name + " · " + call.state.rawValue))
            }
        }
        calls.onResults = { [weak self] results in self?.continueWithTools(results) }
    }

    var canReturnToActiveModel: Bool {
        guard let lastReadyChat else { return false }
        return chatModel != lastReadyChat && installedChatIDs.contains(lastReadyChat.id)
    }

    func returnToActiveModel() {
        if canReturnToActiveModel, let lastReadyChat { chooseChatModel(lastReadyChat) }
    }

    func chooseChatModel(_ choice: ChatModel) {
        guard !starting, !deletingModel, !active, chatModel != choice, chatModels.contains(choice) else { return }
        chatModel = choice
        runSetup(.inspect)
    }

    func acceptDownload() {
        guard !starting, !deletingModel, setup?.phase == .reviewing, setup?.hasSpace == true,
              let plan = setup?.plan else { return }
        runSetup(.download(plan))
    }

    func cancelDownload() {
        guard setup?.phase == .installing else { return }
        progress = "Stopping download…"
        startTask?.cancel()
    }

    func fallbackChatModel(excluding removedID: String) -> ChatModel? {
        if let lastReadyChat, lastReadyChat.id != removedID, installedChatIDs.contains(lastReadyChat.id) {
            return lastReadyChat
        }
        if let def = chatModels.first(where: { $0.isDefault && $0.id != removedID && installedChatIDs.contains($0.id) }) {
            return def
        }
        return chatModels.first { $0.id != removedID && installedChatIDs.contains($0.id) }
    }

    func deleteChatModel(_ choice: ChatModel) {
        guard !starting, !deletingModel, !active,
              chatModels.contains(choice),
              (modelBytesByID[choice.id] ?? 0) > 0 else { return }
        // Deleting an inactive model while the app is ready requires no runtime restart.
        if choice.id != chatModel.id, baseURL != nil {
            deletingModel = true
            error = nil
            Task { [weak self] in
                guard let self else { return }
                defer { deletingModel = false }
                do {
                    guard let installer else { throw ModelInstaller.Failure.invalidManifest }
                    try await installer.removeModel(id: choice.id)
                    if lastReadyChat?.id == choice.id { lastReadyChat = nil }
                    let plan = try await installer.inspect(chatID: chatModel.id)
                    modelBytes = plan.onDiskBytes
                    modelBytesByID = plan.onDiskBytesByID
                    installedChatIDs = plan.installedChatIDs
                    log("Deleted model", choice.name)
                } catch {
                    self.error = error.localizedDescription
                }
            }
            return
        }
        runSetup(.removeChat(choice))
    }

    func deleteModels() {
        guard !starting, !deletingModel, !active, modelBytes > 0 else { return }
        runSetup(.remove)
    }

    func prepare(force: Bool = false) {
        guard !starting, force || baseURL == nil else { return }
        VoiceArtwork.warmUp()
        runSetup(.inspect)
    }

    private func runSetup(_ action: SetupAction) {
        end()
        startTask?.cancel()
        let request = UUID()
        let selection = chatModel
        startupID = request
        starting = true
        removedModels = false
        speed = nil
        firstAudioMS = nil
        baseURL = nil
        error = nil
        switch action {
        case .inspect:
            setup = ModelSetup(phase: .checking)
            progress = "Checking local models…"
        case .download(let plan):
            setup = ModelSetup(phase: .installing, plan: plan)
            progress = "Preparing the download…"
        case .remove:
            setup = ModelSetup(phase: .removing)
            section = .assistant
            progress = "Removing models…"
        case .removeChat(let removed):
            setup = ModelSetup(phase: .removing)
            if removed.id == selection.id { section = .assistant }
            progress = "Removing \(removed.name)…"
        }

        startTask = Task { [weak self] in
            guard let self else { return }
            defer { if request == startupID { starting = false } }
            do {
                guard let installer else { throw ModelInstaller.Failure.invalidManifest }
                switch action {
                case .inspect:
                    if runtime.model != selection.repo { try await runtime.stopAndWait() }
                case .download(let plan):
                    try await installer.install(plan) { [weak self] id, bytes in
                        await self?.trackDownload(request, id, bytes)
                    }
                    try Task.checkCancellation()
                    setup?.phase = .loading
                    progress = "Verifying models…"
                case .remove:
                    try await runtime.stopAndWait()
                    try Task.checkCancellation()
                    try await installer.removeModels()
                    lastReadyChat = nil
                    UserDefaults.standard.removeObject(forKey: Self.chatPreference)
                    chatModel = chatModels.first { $0.isDefault } ?? selection
                case .removeChat(let removed):
                    if runtime.model == removed.repo || removed.id == selection.id {
                        try await runtime.stopAndWait()
                    }
                    try Task.checkCancellation()
                    try await installer.removeModel(id: removed.id)
                    if lastReadyChat?.id == removed.id { lastReadyChat = nil }
                    if removed.id == selection.id {
                        let next = fallbackChatModel(excluding: removed.id)
                            ?? chatModels.first { $0.isDefault }
                            ?? selection
                        chatModel = next
                        if !installedChatIDs.contains(next.id) {
                            UserDefaults.standard.removeObject(forKey: Self.chatPreference)
                        }
                    }
                }
                let plan = try await installer.inspect(chatID: chatModel.id)
                guard request == startupID, !Task.isCancelled else { return }
                modelBytes = plan.onDiskBytes
                modelBytesByID = plan.onDiskBytesByID
                installedChatIDs = plan.installedChatIDs
                if case .remove = action { removedModels = modelBytes == 0 }
                if plan.requiredBytes > 0 {
                    setup = ModelSetup(phase: .reviewing, plan: plan)
                    return
                }

                setup = ModelSetup(phase: .loading, plan: plan)
                progress = "Starting the on-device models…"
                let address = try await runtime.start(chatModel: chatModel)
                guard request == startupID, !Task.isCancelled else { return }
                // A failed or cancelled install must not replace the last working choice.
                lastReadyChat = chatModel
                UserDefaults.standard.set(chatModel.id, forKey: Self.chatPreference)
                setup = nil
                baseURL = address
                recognizer = runtime.speechRecognition
                log("Ready", chatModel.name)
            } catch {
                guard request == startupID else { return }
                if Task.isCancelled {
                    // Recount completed files. Only a new acceptance can restart a transfer.
                    runSetup(.inspect)
                } else {
                    if setup?.phase != .loading, let plan = try? await installer?.inspect(chatID: chatModel.id),
                       request == startupID {
                        modelBytes = plan.onDiskBytes
                        modelBytesByID = plan.onDiskBytesByID
                        installedChatIDs = plan.installedChatIDs
                    }
                    guard request == startupID else { return }
                    setup = ModelSetup(phase: .failed, failure: error.localizedDescription)
                }
            }
        }
    }

    private func trackDownload(_ request: UUID, _ id: String, _ bytes: Int64) {
        guard request == startupID, setup?.phase == .installing else { return }
        if setup?.current != id { setup?.current = id }
        if setup?.transferred != bytes { setup?.transferred = bytes }
        let next = id == "caramel-2" ? "Downloading Caramel-2…" : "Downloading \(chatModel.name)…"
        if progress != next { progress = next }
    }

    func apply(prompt newPrompt: SystemPrompt) throws {
        try newPrompt.save()
        prompt = newPrompt
        if ready { updateSession() }
    }

    func previewTools(_ draft: SystemPrompt) async throws -> String {
        let defs = calls.definitions
        let text = chatModel.family == "qwen" ? draft.unified(hasTools: !defs.isEmpty) : draft.toolSelection
        return try await runtime.preview(instructions: text, tools: defs)
    }

    func log(_ name: String, _ detail: String = "") {
        events.append(WireEvent(name: name, detail: detail))
        if events.count > 350 { events.removeFirst(events.count - 350) }
    }

    func start(withMic: Bool) {
        guard let baseURL, ready, !active else { return }
        error = nil
        disconnected = false
        requestMic = withMic
        connecting = true
        ignoreResponse = false
        lines.removeAll()
        firstAudioMS = nil
        speed = nil
        log("Session opening", voice.rawValue)
        wire.connect(base: baseURL, key: runtime.sessionKey)
        handshake = Task { [weak self] in
            try? await Task.sleep(for: .seconds(12))
            guard !Task.isCancelled, let self, connecting else { return }
            disconnect()
            error = "The voice session timed out. Try again."
        }
    }

    private func disconnect() {
        // Preserve mute state and never automatically replay a failed turn.
        requestMic = capturing || requestingMic || (connecting && requestMic)
        end()
        disconnected = true
    }

    func reconnect() {
        guard needsReconnect else { return }
        if !ready { prepare(force: true) }
        else { start(withMic: requestMic) }
    }

    func updateSession() {
        guard active else { return }
        let inputFormat: Frame = ["type": "audio/pcm", "rate": VoicePCM.microphoneRate]
        let outputFormat: Frame = ["type": "audio/pcm", "rate": VoicePCM.playbackRate]
        let detection: Any = pushToTalk ? NSNull() : ["type": "semantic_vad", "silence_duration_ms": 600] as Frame
        let input: Frame = ["format": inputFormat, "turn_detection": detection]
        let output: Frame = ["format": outputFormat, "voice": voice.wireName]
        let defs = calls.definitions
        let isQwen = chatModel.family == "qwen"
        let config: Frame = [
            "type": "realtime",
            "instructions": isQwen ? prompt.unified(hasTools: !defs.isEmpty) : prompt.text(afterTool: false),
            "caramel_tool_instructions": isQwen ? "" : prompt.toolSelection,
            "tools": defs,
            "audio": ["input": input, "output": output]
        ]
        wire.send(["type": "session.update", "session": config])
    }

    func end() {
        handshake?.cancel()
        microphoneTask?.cancel()
        wire.close()
        audio.close()
        calls.cancel()
        if active { log("Session closed") }
        activeResponse = nil
        activeItem = nil
        liveUserLineID = nil
        connected = false
        connecting = false
        disconnected = false
        generating = false
        capturing = false
        requestingMic = false
        holding = false
        speaking = false
        buffering = false
        started = nil
        waveform = .silent
        pendingMessage = ""
        followups = 0
    }

    func shutdown() {
        startupID = UUID()
        startTask?.cancel()
        startTask = nil
        starting = false
        setup = nil
        error = nil
        progress = "Preparing Caramelize…"
        end()
        runtime.stop()
        baseURL = nil
    }

    func reset() {
        section = .assistant
        end()
        speed = nil
        firstAudioMS = nil
        lines.removeAll()
        calls.clear()
        events.removeAll()
        draft = ""
        error = nil
    }

    func toggleMic() {
        guard connected else { return }
        error = nil
        if capturing || requestingMic {
            finishHolding()
            microphoneTask?.cancel()
            audio.stopMicrophone()
            capturing = false
            requestingMic = false
            return
        }
        requestingMic = true
        microphoneTask = Task { [weak self] in
            guard let self else { return }
            do {
                try await audio.startMicrophone()
                guard !Task.isCancelled, connected else { return }
                capturing = true
                log("Microphone on", recognizer)
            } catch {
                guard !Task.isCancelled else { return }
                self.error = error.localizedDescription
            }
            requestingMic = false
        }
    }

    func hold() {
        guard pushToTalk, capturing, !holding else { return }
        if canInterrupt { interrupt() }
        holding = true
    }

    func finishHolding() {
        guard holding else { return }
        holding = false
        wire.send(["type": "input_audio_buffer.commit"])
    }

    func send(_ text: String) {
        let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard ready, !value.isEmpty, !connecting else { return }
        draft = ""
        if !connected {
            pendingMessage = value
            start(withMic: false)
            return
        }
        if canInterrupt { interrupt() }
        error = nil
        newQuestion(value, spoken: false)
        let item: Frame = ["type": "message", "role": "user", "content": [["type": "input_text", "text": value]]]
        wire.send(["type": "conversation.item.create", "item": item])
        wire.send(["type": "response.create"])
    }

    private func updateLiveUserTranscript(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            if let id = liveUserLineID, let idx = lines.firstIndex(where: { $0.id == id }) {
                lines.remove(at: idx)
            }
            liveUserLineID = nil
            return
        }
        if let id = liveUserLineID, let idx = lines.firstIndex(where: { $0.id == id }) {
            lines[idx].text = trimmed
        } else {
            let line = Line(speaker: .you, text: trimmed)
            lines.append(line)
            liveUserLineID = line.id
        }
    }

    private func newQuestion(_ text: String, spoken: Bool) {
        inputTime = Date()
        ignoreResponse = false
        generating = true
        followups = 0
        speed = nil
        firstAudioMS = nil
        if spoken, let id = liveUserLineID, let idx = lines.firstIndex(where: { $0.id == id }) {
            lines[idx].text = text
            liveUserLineID = nil
            return
        }
        liveUserLineID = nil
        if spoken && lines.last?.speaker == .you {
            lines[lines.count-1].text += " " + text
        } else {
            lines.append(Line(speaker: .you, text: text))
        }
    }

    private func appendCaption(_ words: PlayedWords) {
        let text = words.text
        // If a live streaming user bubble is already at the bottom while the
        // interrupted assistant's last word drains, append to the assistant line above it.
        if let liveID = liveUserLineID, lines.last?.id == liveID {
            let target = lines.count - 2
            if target >= 0 && lines[target].speaker == .caramel {
                let needsSpace = text.first?.isWhitespace == false && lines[target].text.last?.isWhitespace == false
                lines[target].text += (needsSpace ? " " : "") + text
                return
            }
        }
        if lines.last?.speaker == .caramel {
            let needsSpace = text.first?.isWhitespace == false && lines.last?.text.last?.isWhitespace == false
            lines[lines.count-1].text += (needsSpace ? " " : "") + text
        } else {
            lines.append(Line(speaker: .caramel, text: text.trimmingCharacters(in: .whitespaces)))
        }
    }

    func interrupt() {
        let heard = audio.flush()
        ignoreResponse = true
        if let item = activeItem {
            wire.send(["type": "conversation.item.truncate", "item_id": item,
                       "content_index": 0, "audio_end_ms": heard])
        }
        wire.send(["type": "response.cancel"])
        calls.cancel()
        activeResponse = nil
        activeItem = nil
        liveUserLineID = nil
        generating = false
        log("Interrupted", "\(heard) ms")
    }

    private func continueWithTools(_ records: [CallRecord]) {
        guard connected, !ignoreResponse else { return }
        followups += 1
        for record in records {
            let item: Frame = ["type": "function_call_output", "call_id": record.id,
                               "output": record.result ?? "{}"]
            wire.send(["type": "conversation.item.create", "item": item])
        }
        guard followups <= 4 else {
            error = "Paused after four rounds of tool calls. Ask a new question to continue."
            generating = false
            return
        }
        generating = true
        if chatModel.family == "qwen" {
            // Qwen shares one unified prompt and live KV cache across tool calls and follow-ups.
            wire.send(["type": "response.create"])
        } else {
            let override: Frame = ["instructions": prompt.text(afterTool: true)]
            wire.send(["type": "response.create", "response": override])
        }
    }

    private func receive(_ frame: Frame) {
        guard let type = frame["type"] as? String else { return }
        let response = frame["response"] as? Frame
        let id = (frame["response_id"] as? String) ?? (response?["id"] as? String)
        if !Self.quietEventTypes.contains(type) {
            log(type)
        }
        switch type {
        case "session.created": updateSession()
        case "session.updated":
            guard connecting else { return }
            handshake?.cancel()
            connected = true
            connecting = false
            started = Date()
            if requestMic { toggleMic() }
            if !pendingMessage.isEmpty {
                let text = pendingMessage
                pendingMessage = ""
                send(text)
            }
        case "input_audio_buffer.speech_started":
            // Two loud frames can trigger a candidate. Wait for a confirmed
            // server interruption or a new spoken turn before cutting audio.
            break
        case "conversation.item.input_audio_transcription.delta":
            updateLiveUserTranscript(frame["delta"] as? String ?? "")
        case "conversation.item.input_audio_transcription.completed":
            guard let text = frame["transcript"] as? String else { return }
            if canInterrupt { audio.flush(); calls.cancel() }
            newQuestion(text, spoken: true)
        case "response.created":
            guard !ignoreResponse else { return }
            activeResponse = id
            activeItem = nil
            generating = true
            audio.beginResponse(id ?? "")
        case "error":
            let code = (frame["error"] as? Frame)?["code"] as? String ?? ""
            switch code {
            case "brain_error": error = "Caramelize couldn’t complete this reply. Try again."
            case "stt_error": error = "Apple Speech couldn’t transcribe that turn. Try speaking again."
            case "tts_error": error = "Caramelize couldn’t synthesize the reply. Try again."
            default: error = "The session rejected a request. Check the settings and try again."
            }
            calls.cancel()
            generating = false
        default:
            guard !ignoreResponse, id != nil, id == activeResponse else { return }
            receiveOutput(frame, type: type)
        }
    }

    private func receiveOutput(_ frame: Frame, type: String) {
        switch type {
        case "caramel.transcript.delta":
            guard let text = frame["delta"] as? String else { return }
            audio.ingestTrace(text)
        case "caramel.generation.speed":
            speed = (frame["tokens_per_second"] as? NSNumber)?.doubleValue
        case "response.output_audio.delta":
            guard let data = (frame["_pcm"] as? Data) ?? (frame["delta"] as? String).flatMap({ Data(base64Encoded: $0) }) else { return }
            activeItem = frame["item_id"] as? String
            do { try audio.enqueue(data, caption: frame["caramel_caption"] as? String) }
            catch { self.error = error.localizedDescription }
        case "response.output_audio.done":
            audio.finishResponse()
        case "response.output_audio_transcript.delta":
            audio.align(frame["caramel_word_ms"] as? [Int] ?? [])
        case "response.function_call_arguments.done":
            guard let callID = frame["call_id"] as? String, let name = frame["name"] as? String else { return }
            calls.request(id: callID, name: name, arguments: frame["arguments"] as? String ?? "{}")
        case "response.done":
            generating = false
            let status = (frame["response"] as? Frame)?["status"] as? String
            if status == "completed" {
                calls.responseFinished()
            } else {
                audio.flush()
                calls.cancel()
                activeResponse = nil
                activeItem = nil
                log("Playback stopped", status ?? "Unknown response status")
            }
        default: break
        }
    }
}
