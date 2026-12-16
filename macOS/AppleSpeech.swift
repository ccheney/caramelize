// Streaming and turn-based speech recognition through macOS 26 SpeechAnalyzer.
// stdin: either a raw base64 mono 16 kHz PCM16 line (legacy batch mode) or
// NDJSON streaming commands: {"cmd":"start"|"audio"|"finish"|"cancel", "id":int, ...}.
// stdout: NDJSON lines.
import AVFoundation
import Foundation
import Speech

private actor StdoutWriter {
    private let encoder = JSONEncoder()

    func send<T: Encodable>(_ reply: T) throws {
        var data = try encoder.encode(reply)
        data.append(0x0A)
        try FileHandle.standardOutput.write(contentsOf: data)
    }
}

@main
enum AppleSpeech {
    private struct Reply: Encodable {
        var ready: Bool?
        var status: String?
        var type: String?
        var id: Int?
        var text: String?
        var error: String?
    }

    private struct Command: Decodable {
        let cmd: String
        let id: Int
        let pcm: String?
    }

    @available(macOS 26, *)
    private struct ActiveStream {
        let id: Int
        let analyzer: SpeechAnalyzer
        let continuation: AsyncStream<AnalyzerInput>.Continuation
        let readerTask: Task<String, Error>
    }

    static func main() async throws {
        let writer = StdoutWriter()
        guard #available(macOS 26, *), SpeechTranscriber.isAvailable,
              let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: "en-US"))
        else {
            try await writer.send(Reply(ready: false, error: "On-device English transcription is unavailable."))
            return
        }
        let module = makeTranscriber(locale: locale)
        // Query installed locales directly. A cold AssetInventory.status lookup
        // can report .supported even when this transcriber is already installed.
        if !(await SpeechTranscriber.installedLocales.contains(locale)) {
            guard CommandLine.arguments.contains("--install") else {
                try await writer.send(Reply(ready: false, error: "The Apple English speech model is not installed."))
                return
            }
            do {
                if let request = try await AssetInventory.assetInstallationRequest(supporting: [module]) {
                    try await writer.send(Reply(status: "downloading"))
                    try await request.downloadAndInstall()
                }
            } catch {
                let message = "macOS could not install the Apple Speech English model. \(error.localizedDescription)"
                try await writer.send(Reply(ready: false, error: message))
                return
            }
            guard await SpeechTranscriber.installedLocales.contains(locale) else {
                try await writer.send(Reply(ready: false, error: "Apple Speech could not prepare the English model."))
                return
            }
        }
        guard let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000,
                                         channels: 1, interleaved: false),
              await module.availableCompatibleAudioFormats.contains(format) else {
            try await writer.send(Reply(ready: false, error: "Apple Speech does not accept 16 kHz PCM."))
            return
        }

        // Pre-construct the first isolated SpeechAnalyzer using the validated module,
        // and immediately pre-create the next pair after every turn completes.
        var nextPair = makePair(locale: locale, first: module)
        var active: ActiveStream?
        var reusableBuffer: AVAudioPCMBuffer?
        let decoder = JSONDecoder()

        // Read stdin on a dedicated OS thread so blocking I/O never stalls Swift's
        // cooperative executor or SpeechAnalyzer's volatile result stream.
        let stdinLines = AsyncStream<String> { continuation in
            Thread.detachNewThread {
                while let line = readLine() {
                    continuation.yield(line)
                }
                continuation.finish()
            }
        }

        try await writer.send(Reply(ready: true))

        for await line in stdinLines {
            if line.first == "{" {
                guard let raw = line.data(using: .utf8),
                      let cmd = try? decoder.decode(Command.self, from: raw) else {
                    try await writer.send(Reply(error: "Invalid Apple Speech command."))
                    continue
                }
                switch cmd.cmd {
                case "start":
                    if let stale = active {
                        active = nil
                        stale.continuation.finish()
                        await stale.analyzer.cancelAndFinishNow()
                        stale.readerTask.cancel()
                        _ = try? await stale.readerTask.value
                    }
                    let (transcriber, analyzer) = nextPair
                    nextPair = makePair(locale: locale)
                    let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
                    let streamID = cmd.id
                    let readerTask = Task.detached(priority: .userInitiated) { () -> String in
                        var finalized = ""
                        var volatile = ""
                        var lastSent = ""
                        for try await result in transcriber.results {
                            if Task.isCancelled { break }
                            let piece = String(result.text.characters)
                            if result.isFinal {
                                finalized += piece
                                volatile = ""
                            } else {
                                volatile = piece
                            }
                            let combined = (finalized + volatile).trimmingCharacters(in: .whitespacesAndNewlines)
                            if combined != lastSent {
                                lastSent = combined
                                try? await writer.send(Reply(type: "partial", id: streamID, text: combined))
                            }
                        }
                        return (finalized + volatile).trimmingCharacters(in: .whitespacesAndNewlines)
                    }
                    do {
                        try await analyzer.start(inputSequence: stream)
                        active = ActiveStream(id: streamID, analyzer: analyzer,
                                              continuation: continuation, readerTask: readerTask)
                    } catch {
                        continuation.finish()
                        await analyzer.cancelAndFinishNow()
                        readerTask.cancel()
                        try await writer.send(Reply(type: "error", id: streamID, error: error.localizedDescription))
                    }

                case "audio":
                    guard let current = active, current.id == cmd.id,
                          let b64 = cmd.pcm, let data = Data(base64Encoded: b64),
                          !data.isEmpty, data.count.isMultiple(of: 2),
                          let frames = AVAudioFrameCount(exactly: data.count / 2),
                          let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames),
                          let samples = buffer.int16ChannelData?[0] else {
                        continue
                    }
                    buffer.frameLength = frames
                    data.copyBytes(to: UnsafeMutableRawBufferPointer(start: samples, count: data.count))
                    current.continuation.yield(AnalyzerInput(buffer: buffer))

                case "finish":
                    guard let current = active, current.id == cmd.id else {
                        try await writer.send(Reply(type: "final", id: cmd.id, text: ""))
                        continue
                    }
                    active = nil
                    current.continuation.finish()
                    do {
                        try await current.analyzer.finalizeAndFinishThroughEndOfInput()
                        let text = try await current.readerTask.value
                        try await writer.send(Reply(type: "final", id: cmd.id, text: text))
                    } catch {
                        await current.analyzer.cancelAndFinishNow()
                        current.readerTask.cancel()
                        try await writer.send(Reply(type: "error", id: cmd.id, error: error.localizedDescription))
                    }

                case "cancel":
                    if let current = active, current.id == cmd.id {
                        active = nil
                        current.continuation.finish()
                        await current.analyzer.cancelAndFinishNow()
                        current.readerTask.cancel()
                        _ = try? await current.readerTask.value
                    }
                    try await writer.send(Reply(type: "cancelled", id: cmd.id))

                default:
                    try await writer.send(Reply(type: "error", id: cmd.id, error: "Unknown command."))
                }
                continue
            }

            // Legacy single-line batch base64 mode
            guard let data = Data(base64Encoded: line), !data.isEmpty,
                  data.count.isMultiple(of: 2), let frames = AVAudioFrameCount(exactly: data.count / 2) else {
                try await writer.send(Reply(error: "Expected a nonempty PCM16 utterance."))
                continue
            }
            if reusableBuffer == nil || reusableBuffer!.frameCapacity < frames {
                reusableBuffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: max(frames, 16_000 * 5))
            }
            guard let buffer = reusableBuffer, let samples = buffer.int16ChannelData?[0] else {
                try await writer.send(Reply(error: "Expected a nonempty PCM16 utterance."))
                continue
            }
            buffer.frameLength = frames
            data.copyBytes(to: UnsafeMutableRawBufferPointer(start: samples, count: data.count))
            let (transcriber, analyzer) = nextPair
            nextPair = makePair(locale: locale)
            let reply: Reply
            do {
                let text = try await transcribeBatch(AnalyzerInput(buffer: buffer),
                                                     transcriber: transcriber, analyzer: analyzer)
                reply = Reply(text: text)
            } catch {
                reply = Reply(error: error.localizedDescription)
            }
            try await writer.send(reply)
        }

        if let stale = active {
            stale.continuation.finish()
            await stale.analyzer.cancelAndFinishNow()
            stale.readerTask.cancel()
        }
    }

    @available(macOS 26, *)
    private static func makeTranscriber(locale: Locale) -> SpeechTranscriber {
        SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults, .fastResults],
            attributeOptions: []
        )
    }

    @available(macOS 26, *)
    private static func makePair(locale: Locale, first: SpeechTranscriber? = nil) -> (SpeechTranscriber, SpeechAnalyzer) {
        let transcriber = first ?? makeTranscriber(locale: locale)
        let analyzer = SpeechAnalyzer(
            modules: [transcriber],
            options: .init(priority: .userInitiated, modelRetention: .processLifetime)
        )
        return (transcriber, analyzer)
    }

    @available(macOS 26, *)
    private static func transcribeBatch(
        _ input: AnalyzerInput,
        transcriber: SpeechTranscriber,
        analyzer: SpeechAnalyzer
    ) async throws -> String {
        async let transcript: String = {
            var finalized = ""
            var volatile = ""
            for try await result in transcriber.results {
                let piece = String(result.text.characters)
                if result.isFinal {
                    finalized += piece
                    volatile = ""
                } else {
                    volatile = piece
                }
            }
            return (finalized + volatile).trimmingCharacters(in: .whitespacesAndNewlines)
        }()
        let stream = AsyncStream<AnalyzerInput> { continuation in
            continuation.yield(input)
            continuation.finish()
        }
        do {
            try await analyzer.start(inputSequence: stream)
            try await analyzer.finalizeAndFinishThroughEndOfInput()
            return try await transcript
        } catch {
            await analyzer.cancelAndFinishNow()
            throw error
        }
    }
}
