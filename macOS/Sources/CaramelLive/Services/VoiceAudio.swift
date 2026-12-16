import AVFoundation
import AudioToolbox
import CoreAudio
import Foundation
import Synchronization

/// Full-duplex audio for the Realtime wire format. All public callbacks run on
/// the main actor; device transitions and playback scheduling use a serial queue.
@MainActor
final class VoiceAudio {
    var onMicrophone: ((Data) -> Void)?
    var onWaveform: ((VoiceWaveform) -> Void)?
    var monitorMicrophone = false {
        didSet {
            guard oldValue != monitorMicrophone else { return }
            device.setMicrophoneMonitoring(monitorMicrophone)
            if !monitorMicrophone {
                device.resetMicrophoneMeter()
                if !playing { onWaveform?(.silent) }
            }
        }
    }
    var sendMicrophone = false {
        didSet {
            guard oldValue != sendMicrophone else { return }
            device.setMicrophoneSending(sendMicrophone)
        }
    }
    var waveformEnabled = true {
        didSet {
            guard oldValue != waveformEnabled else { return }
            device.setWaveformEnabled(waveformEnabled)
            if !waveformEnabled { onWaveform?(.silent) }
        }
    }
    var echoCancellation = true {
        didSet {
            guard oldValue != echoCancellation else { return }
            applyAudioRouteSettings()
        }
    }
    var pushToTalk = false {
        didSet {
            guard oldValue != pushToTalk else { return }
            applyAudioRouteSettings()
        }
    }
    var inputDeviceUID = "" {
        didSet {
            guard oldValue != inputDeviceUID else { return }
            applyAudioRouteSettings()
        }
    }
    var outputDeviceUID = "" {
        didSet {
            guard oldValue != outputDeviceUID else { return }
            applyAudioRouteSettings()
        }
    }
    var onPlaying: ((Bool) -> Void)?
    var onBuffering: (() -> Void)?
    var onCaption: ((PlayedWords) -> Void)?
    var onError: ((String) -> Void)?

    private lazy var device = VoiceDevice { [weak self] event in self?.receive(event) }
    private var captureID = 0
    private var playbackID = 0
    private var submitted = 0
    private var heard = 0
    private var responseStart = 0
    private var captions = VoiceCaptions()
    private var playing = false

    private func applyAudioRouteSettings() {
        device.updateRouting(
            voiceProcessing: !pushToTalk && echoCancellation,
            inputDeviceUID: inputDeviceUID,
            outputDeviceUID: outputDeviceUID
        )
    }

    func startMicrophone() async throws {
        captureID += 1
        let request = captureID
        let granted: Bool
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: granted = true
        case .notDetermined: granted = await AVCaptureDevice.requestAccess(for: .audio)
        default: granted = false
        }
        guard request == captureID, !Task.isCancelled else { throw CancellationError() }
        guard granted else { throw VoiceAudioError.microphoneDenied }
        try await device.capture(request)
        guard request == captureID else { throw CancellationError() }
        if Task.isCancelled {
            stopMicrophone()
            throw CancellationError()
        }
    }

    func stopMicrophone() {
        captureID += 1
        monitorMicrophone = false
        device.stopCapture()
    }

    /// A new response may be queued while an earlier tool acknowledgment plays.
    func beginResponse(_ id: String) {
        responseStart = submitted
        captions.beginResponse(id)
        device.beginResponse()
    }

    func ingestTrace(_ text: String) { captions.ingest(text) }

    func finishResponse() {
        captions.finish(at: submitted)
        showCaption()
        device.finishResponse()
    }

    func enqueue(_ pcm: Data, caption: String?) throws {
        guard !pcm.isEmpty, pcm.count.isMultiple(of: 2) else { throw VoiceAudioError.invalidPacket }
        if let caption { captions.start(caption, at: submitted) }
        let idle = submitted == heard
        device.enqueue(pcm, start: submitted, playbackID: playbackID)
        submitted += pcm.count / 2
        if idle { onBuffering?() }
    }

    func align(_ startsMS: [Int]) {
        captions.align(startsMS, end: submitted)
        showCaption()
    }

    @discardableResult
    func flush() -> Int {
        let milliseconds = VoicePCM.playedMilliseconds(heard: heard, responseStart: responseStart)
        let wasPlaying = submitted > heard
        playbackID += 1
        device.flush()
        captions = VoiceCaptions()
        submitted = 0
        heard = 0
        responseStart = 0
        playing = false
        if wasPlaying { onPlaying?(false) }
        onWaveform?(.silent)
        return milliseconds
    }

    func close() {
        captureID += 1
        monitorMicrophone = false
        flush()
        device.close()
    }

    private func showCaption() {
        for words in captions.playedWords(to: heard) { onCaption?(words) }
    }

    private func receive(_ event: VoiceDevice.Event) {
        switch event {
        case let .microphone(id, data):
            guard captureID == id else { return }
            onMicrophone?(data)
        case let .microphoneWaveform(id, frame):
            guard captureID == id, monitorMicrophone, waveformEnabled, !playing else { return }
            onWaveform?(frame)
        case let .progress(id, position, frame):
            guard playbackID == id, heard < submitted else { return }
            if position > heard && !playing {
                playing = true
                onPlaying?(true)
            }
            heard = min(submitted, max(heard, position))
            let done = heard == submitted
            showCaption()
            if done {
                playing = false
                onWaveform?(.silent)
                onPlaying?(false)
            } else if waveformEnabled, let frame {
                onWaveform?(frame)
            }
        case let .failure(id, description):
            guard playbackID == id else { return }
            close()
            onError?(description)
            return
        }
    }
}

/// Compare audio produced after the first packet with wall time. Native
/// synthesis sends a fast 160 ms first block followed by 320-640 ms blocks.
struct VoicePreroll {
    private var firstArrival: TimeInterval?
    private var firstFrames = 0
    private var refilling = false

    // Bound the wait from the first packet so short one-block clauses never sit silent.
    private var limit: TimeInterval { refilling ? 0.35 : 0.45 }

    func remainingWait(at now: TimeInterval) -> TimeInterval {
        max(0, limit - max(0, now - (firstArrival ?? now)))
    }

    mutating func drained() {
        firstArrival = nil
        refilling = true
    }

    mutating func ready(frames: Int, now: TimeInterval, complete: Bool) -> Bool {
        guard frames > 0 else { return false }
        if complete { return true }
        if firstArrival == nil {
            firstArrival = now
            firstFrames = frames
        }
        let elapsed = max(0, now - (firstArrival ?? now))
        let duration = Double(frames) / Double(VoicePCM.playbackRate)
        let received = Double(frames - firstFrames) / Double(VoicePCM.playbackRate)
        if elapsed >= limit { return true }
        if refilling { return duration >= 0.32 }
        // Fast Apple Silicon streams (>1.2x RT): start as soon as block 2 arrives (320-480 ms buffered).
        if duration >= 0.32 && received > 0 && elapsed * 1.15 <= received { return true }
        if duration >= 0.48 && received > 0 && elapsed * 1.25 <= received { return true }
        // Slower streams buffer a little more headroom before starting playback.
        return duration >= 0.64 && elapsed <= received * 1.10 || duration >= 0.80
    }
}

/// The queue owns the audio graph and its timeline. Callbacks enqueue work and
/// never stop a player or tear down a device from an audio-thread callback.
private final class VoiceDevice: @unchecked Sendable {
    enum Event: Sendable {
        case microphone(Int, Data)
        case microphoneWaveform(Int, VoiceWaveform)
        case progress(Int, Int, VoiceWaveform?)
        case failure(Int, String)
    }

    private struct Packet {
        let data: Data
        let start: Int
        let arrival: TimeInterval
        var end: Int { start + data.count / 2 }
    }

    private let queue = DispatchQueue(label: "CaramelLive.voice", qos: .userInitiated)
    private let onEvent: @MainActor (Event) -> Void
    private var engine: AVAudioEngine?
    private var microphoneEngine: AVAudioEngine?
    private var player: AVAudioPlayerNode?
    private var observers: [NSObjectProtocol] = []
    private var timer: DispatchSourceTimer?
    private var captureID: Int?
    private var playbackID = 0
    private var generation = 0
    private var pending: [Packet] = []
    private var origin = 0
    private var played = 0
    private let meter = VoiceWaveformMeter()
    private var resumeMicrophoneAt: TimeInterval = 0
    private var preroll = VoicePreroll()
    private var deadline: DispatchWorkItem?
    private var idlePause: DispatchWorkItem?
    private var cachedPresentationLatency: TimeInterval = 0
    private var complete = false
    private let sendingMic = Atomic<Bool>(false)
    private let monitoringMic = Atomic<Bool>(false)
    private let meteringEnabled = Atomic<Bool>(true)
    private var wantVoiceProcessing = true
    private var inputDeviceUID = ""
    private var outputDeviceUID = ""

    init(onEvent: @escaping @MainActor (Event) -> Void) {
        self.onEvent = onEvent
    }

    func setMicrophoneSending(_ active: Bool) {
        sendingMic.store(active, ordering: .relaxed)
    }

    func setMicrophoneMonitoring(_ active: Bool) {
        monitoringMic.store(active, ordering: .relaxed)
    }

    func setWaveformEnabled(_ enabled: Bool) {
        meteringEnabled.store(enabled, ordering: .relaxed)
    }

    func updateRouting(voiceProcessing: Bool, inputDeviceUID: String, outputDeviceUID: String) {
        queue.async { [self] in
            let changed = wantVoiceProcessing != voiceProcessing
                || self.inputDeviceUID != inputDeviceUID
                || self.outputDeviceUID != outputDeviceUID
            wantVoiceProcessing = voiceProcessing
            self.inputDeviceUID = inputDeviceUID
            self.outputDeviceUID = outputDeviceUID
            guard changed, engine != nil || captureID != nil else { return }
            do { try rebuild(capture: captureID) } catch { report(error) }
        }
    }

    private func emit(_ event: Event) {
        DispatchQueue.main.async { [onEvent] in onEvent(event) }
    }

    func capture(_ request: Int) async throws {
        try await withCheckedThrowingContinuation { continuation in
            queue.async { [self] in
                do {
                    try rebuild(capture: request)
                    continuation.resume()
                } catch {
                    // A missing microphone must not disable a typed conversation.
                    do { try rebuild(capture: nil) } catch { report(error) }
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    func stopCapture() {
        queue.async { [self] in
            guard captureID != nil else { return }
            do { try rebuild(capture: nil) } catch { report(error) }
        }
    }

    func measureMicrophone(_ data: Data, id: Int) {
        queue.async { [self] in
            // The speaker owns the display during duplex playback. Ignore
            // echoes while the output device drains, including after a cut.
            guard captureID == id, timer == nil,
                  ProcessInfo.processInfo.systemUptime >= resumeMicrophoneAt else { return }
            if let frame = meter.microphone(data) { emit(.microphoneWaveform(id, frame)) }
        }
    }

    func resetMicrophoneMeter() {
        queue.async { [self] in
            if timer == nil { meter.reset() }
        }
    }

    private func resetMeter() {
        if timer != nil { resumeMicrophoneAt = ProcessInfo.processInfo.systemUptime + 0.1 }
        meter.reset()
    }

    func beginResponse() {
        queue.async { [self] in
            idlePause?.cancel()
            idlePause = nil
            complete = false
            if pending.isEmpty { preroll = VoicePreroll() }
            // Pre-warm CoreAudio output while LLM/TTS generate so first packet has zero device-open stall.
            if engine == nil {
                do { try rebuild(capture: captureID, forceOutput: true) } catch { /* retry on enqueue */ }
            }
        }
    }

    func finishResponse() {
        queue.async { [self] in
            complete = true
            if pending.isEmpty {
                scheduleIdlePause()
            } else {
                do { try renderWhenReady() } catch { report(error) }
            }
        }
    }

    private func scheduleIdlePause() {
        guard captureID == nil else { return }
        idlePause?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.captureID == nil, self.pending.isEmpty, self.timer == nil else { return }
            self.engine?.pause()
        }
        idlePause = work
        queue.asyncAfter(deadline: .now() + 6, execute: work)
    }

    func enqueue(_ data: Data, start: Int, playbackID id: Int) {
        // Opening the output device can occupy this queue for a few hundred
        // milliseconds. Measure network arrivals before that delay, otherwise
        // the backlog looks like a burst from a much faster server.
        let packet = Packet(data: data, start: start, arrival: ProcessInfo.processInfo.systemUptime)
        queue.async { [self] in
            playbackID = id
            do {
                if engine == nil {
                    pending.append(packet)
                    try rebuild(capture: captureID)
                } else {
                    pending.append(packet)
                    try schedule(packet)
                    try renderWhenReady()
                }
            } catch { report(error) }
        }
    }

    func flush() {
        queue.async { [self] in
            generation += 1
            playbackID += 1
            resetMeter()
            timer?.cancel()
            timer = nil
            cancelPreroll()
            complete = false
            player?.stop()
            pending.removeAll()
            played = 0
            scheduleIdlePause()
        }
    }

    func close() {
        queue.async { [self] in
            removeGraph()
            captureID = nil
        }
    }

    private func report(_ error: Error) {
        emit(.failure(playbackID, error.localizedDescription))
    }

    private func removeGraph() {
        generation += 1
        idlePause?.cancel()
        idlePause = nil
        resetMeter()
        timer?.cancel()
        timer = nil
        cancelPreroll()
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
        observers.removeAll()
        microphoneEngine?.inputNode.removeTap(onBus: 0)
        if microphoneEngine !== engine { microphoneEngine?.stop() }
        microphoneEngine = nil
        player?.stop()
        engine?.stop()
        player = nil
        engine = nil
    }

    private func rebuild(capture: Int?, forceOutput: Bool = false) throws {
        let wasPlaying = timer != nil
        sampleClock()
        pending.removeAll { $0.end <= played }
        removeGraph()
        captureID = capture
        guard capture != nil || !pending.isEmpty || forceOutput else { return }
        let useVoiceProcessing = capture != nil && wantVoiceProcessing
        do {
            try configure(voiceProcessing: useVoiceProcessing)
        } catch {
            removeGraph()
            guard useVoiceProcessing else { throw error }
            // Some aggregate or external devices do not support voice processing.
            try configure(voiceProcessing: false)
        }
        for packet in pending { try schedule(packet) }
        if !pending.isEmpty {
            // A route or mute change has already interrupted playback.
            // Resume the unplayed suffix without another startup delay.
            if wasPlaying { try beginRendering() }
            else { try renderWhenReady() }
        }
    }

    private func applyDevice(_ deviceID: AudioDeviceID?, to unit: AudioUnit?) throws {
        guard let deviceID, let unit else { return }
        var id = deviceID
        let status = AudioUnitSetProperty(
            unit,
            kAudioOutputUnitProperty_CurrentDevice,
            kAudioUnitScope_Global,
            0,
            &id,
            UInt32(MemoryLayout<AudioDeviceID>.size)
        )
        guard status == noErr else { throw VoiceAudioError.missingOutput }
    }

    private func configure(voiceProcessing: Bool) throws {
        let graph = AVAudioEngine()
        engine = graph
        let output = graph.outputNode
        let desiredOut = AudioDeviceCatalog.deviceID(forUID: outputDeviceUID, input: false)
        let desiredIn = AudioDeviceCatalog.deviceID(forUID: inputDeviceUID, input: true)
        if !voiceProcessing {
            try? applyDevice(desiredOut, to: output.audioUnit)
        }
        if let captureID {
            // A plain duplex engine can bind to the input-only route while
            // macOS tears down a failed voice-processing aggregate. In that
            // fallback, let each engine follow its own system default.
            let capture = voiceProcessing ? graph : AVAudioEngine()
            let input = capture.inputNode
            if !voiceProcessing {
                try? applyDevice(desiredIn, to: input.audioUnit)
            }
            let hardware = input.inputFormat(forBus: 0)
            guard hardware.sampleRate > 0, hardware.channelCount > 0 else { throw VoiceAudioError.missingInput }
            let format: AVAudioFormat
            if voiceProcessing {
                try input.setVoiceProcessingEnabled(true)
                try? applyDevice(desiredOut, to: output.audioUnit)
                try? applyDevice(desiredIn, to: input.audioUnit)
                // VoiceProcessingIO rejects different client formats (-10875).
                // Keep the model at 48 kHz up to the mixer. Only the final
                // device conversion follows the negotiated duplex format.
                format = try VoicePCM.duplexFormat(for: input.outputFormat(forBus: 0))
                try checkOutput(output)
                try connect(graph.mainMixerNode, to: output, in: graph, format: format)
            } else {
                format = input.outputFormat(forBus: 0)
                guard format.sampleRate > 0, format.channelCount > 0 else { throw VoiceAudioError.missingInput }
            }
            try installMicrophone(input, format: format, id: captureID)
            microphoneEngine = capture
            if capture !== graph {
                try capture.start()
                observeConfiguration(of: capture)
            }
        }
        if !voiceProcessing { try checkOutput(output) }
        let node = AVAudioPlayerNode()
        player = node
        graph.attach(node)
        try connect(node, to: graph.mainMixerNode, in: graph, format: VoicePCM.format)
        try graph.start()
        cachedPresentationLatency = node.outputPresentationLatency
        observeConfiguration(of: graph)
    }

    private func checkOutput(_ node: AVAudioOutputNode) throws {
        let format = node.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw VoiceAudioError.missingOutput }
    }

    private func connect(_ source: AVAudioNode, to destination: AVAudioNode,
                         in graph: AVAudioEngine, format: AVAudioFormat) throws {
        #if compiler(>=6.4)
        if #available(macOS 27.0, *) {
            try graph.connectNode(source, to: destination, format: format)
            return
        }
        #endif
        graph.connect(source, to: destination, format: format)
    }

    private func observeConfiguration(of graph: AVAudioEngine) {
        let observer = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: graph, queue: nil
        ) { [weak self, weak graph] _ in
            self?.queue.async { [weak self, weak graph] in
                guard let self, let graph, graph === self.engine || graph === self.microphoneEngine,
                      !graph.isRunning else { return }
                do { try self.rebuild(capture: self.captureID) } catch { self.report(error) }
            }
        }
        observers.append(observer)
    }

    private func installMicrophone(_ input: AVAudioInputNode, format: AVAudioFormat, id: Int) throws {
        let mic = Mutex(try VoiceMicConverter(format: format))
        let process: @Sendable (AVAudioPCMBuffer) -> Void = { [weak self] buffer in
            guard let self else { return }
            // Skip conversion & 50 Hz dispatch completely when Push-to-Talk is idle!
            let wantSend = self.sendingMic.load(ordering: .relaxed)
            let wantMeter = self.monitoringMic.load(ordering: .relaxed) && self.meteringEnabled.load(ordering: .relaxed)
            guard wantSend || wantMeter else { return }
            do {
                var packets: [Data] = []
                try mic.withLock { converter in
                    try converter.consume(buffer) { packet in
                        if wantSend { self.emit(.microphone(id, packet)) }
                        if wantMeter { packets.append(packet) }
                    }
                }
                if !packets.isEmpty {
                    // Meter directly on VoiceDevice.queue (eliminating Audio->Main->Queue->Main double-bounce
                    // and coalescing bursty 100 ms tap deliveries into at most one FFT frame).
                    self.queue.async { [weak self] in
                        guard let self, self.captureID == id, self.timer == nil,
                              ProcessInfo.processInfo.systemUptime >= self.resumeMicrophoneAt else { return }
                        var latest: VoiceWaveform?
                        for packet in packets {
                            if let frame = self.meter.microphone(packet) { latest = frame }
                        }
                        if let latest { self.emit(.microphoneWaveform(id, latest)) }
                    }
                }
            } catch {
                self.queue.async { [weak self] in
                    guard let self, self.captureID == id else { return }
                    self.report(error)
                }
            }
        }
        let count = AVAudioFrameCount(format.sampleRate / 50)
        #if compiler(>=6.4)
        if #available(macOS 27.0, *) {
            try input.installAudioTap(onBus: 0, bufferSize: count, format: format) { buffer, _ in
                process(AVAudioPCMBuffer(copying: buffer))
            }
            return
        }
        #endif
        input.installTap(onBus: 0, bufferSize: count, format: format) { buffer, _ in process(buffer) }
    }

    private func schedule(_ packet: Packet) throws {
        guard let player else { throw VoiceAudioError.missingOutput }
        let buffer = try VoicePCM.playbackBuffer(packet.data, dropping: max(0, played - packet.start))
        let end = packet.end
        let version = generation
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            self?.queue.async { [weak self] in
                guard let self, version == self.generation else { return }
                var frame = self.advanceClock(to: end)
                self.pending.removeAll { $0.end <= end }
                if self.pending.isEmpty {
                    self.resetMeter()
                    frame = .silent
                    self.timer?.cancel()
                    self.timer = nil
                    self.player?.stop()
                    if self.complete {
                        self.scheduleIdlePause()
                    } else {
                        self.preroll.drained()
                    }
                }
                self.emit(.progress(self.playbackID, self.played, frame))
            }
        }
    }

    private func cancelPreroll() {
        deadline?.cancel()
        deadline = nil
        preroll = VoicePreroll()
    }

    private func renderWhenReady() throws {
        guard timer == nil, let last = pending.last else { return }
        if preroll.ready(frames: last.end - played, now: last.arrival, complete: complete) {
            try beginRendering()
        } else if deadline == nil {
            // A sparse stream must never leave a short tail queued forever.
            let task = DispatchWorkItem { [weak self] in
                guard let self, self.timer == nil, !self.pending.isEmpty else { return }
                do { try self.beginRendering() } catch { self.report(error) }
            }
            deadline = task
            let wait = preroll.remainingWait(at: ProcessInfo.processInfo.systemUptime)
            queue.asyncAfter(deadline: .now() + wait, execute: task)
        }
    }

    private func beginRendering() throws {
        guard let player, let engine else { throw VoiceAudioError.missingOutput }
        cancelPreroll()
        if !engine.isRunning { try engine.start() }
        origin = played
        #if compiler(>=6.4)
        if #available(macOS 27.0, *) {
            try player.playAudio()
        } else {
            player.play()
        }
        #else
        player.play()
        #endif
        let ticker = DispatchSource.makeTimerSource(queue: queue)
        ticker.schedule(deadline: .now(), repeating: .milliseconds(33), leeway: .milliseconds(3))
        ticker.setEventHandler { [weak self] in self?.sampleClock() }
        timer = ticker
        ticker.resume()
    }

    private func sampleClock() {
        guard timer != nil, let player, let end = pending.last?.end, let stamp = player.lastRenderTime,
              let time = player.playerTime(forNodeTime: stamp), time.sampleRate > 0 else { return }
        let rendered = VoicePCM.presentedFrames(sampleTime: time.sampleTime, sampleRate: time.sampleRate,
                                                latency: cachedPresentationLatency)
        let target = min(end, origin + rendered)
        guard target > played else { return }
        let frame = advanceClock(to: target)
        emit(.progress(playbackID, played, frame))
    }

    private func advanceClock(to position: Int) -> VoiceWaveform? {
        guard position > played else { return nil }
        let meterOn = meteringEnabled.load(ordering: .relaxed)
        if meterOn {
            // The timer and buffer completion callbacks share a monotonic clock.
            // Analyze only the newly audible slice, before retiring any packets.
            for packet in pending {
                if packet.start >= position { break }
                if packet.end <= played { continue }
                meter.playback(packet.data, start: packet.start, heard: played..<position)
            }
        }
        played = position
        return meterOn ? meter.snapshot() : nil
    }
}
