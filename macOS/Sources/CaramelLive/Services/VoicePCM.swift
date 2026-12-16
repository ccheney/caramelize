import Accelerate
import AVFoundation
import Foundation

enum VoiceAudioError: LocalizedError {
    case microphoneDenied, missingInput, missingOutput, conversion, invalidPacket

    var errorDescription: String? {
        switch self {
        case .microphoneDenied: "Allow microphone access in System Settings → Privacy & Security → Microphone, or type a message."
        case .missingInput: "Caramelize couldn’t open the microphone. Try starting the mic again."
        case .missingOutput: "Caramelize couldn’t start playback on the current audio output. Try again."
        case .conversion: "This microphone format could not be converted to speech audio."
        case .invalidPacket: "The server sent invalid PCM audio."
        }
    }
}

enum VoicePCM {
    static let microphoneRate = 24_000
    static let playbackRate = 48_000
    static let framesPerMillisecond = playbackRate / 1_000
    static let format = AVAudioFormat(standardFormatWithSampleRate: Double(playbackRate), channels: 1)!
    private static let invScale: Float = 1.0 / 32768.0

    /// Map the player clock back to the source PCM timeline. Mixer and hardware
    /// sample rates may differ from the model's rate, especially in duplex mode.
    static func presentedFrames(sampleTime: Int64, sampleRate: Double, latency: TimeInterval) -> Int {
        guard sampleTime > 0, sampleRate > 0 else { return 0 }
        let rendered = Double(sampleTime) * Double(playbackRate) / sampleRate
        return max(0, Int(rendered - max(0, latency) * Double(playbackRate)))
    }

    static func playedMilliseconds(heard: Int, responseStart: Int) -> Int {
        max(0, heard - responseStart) / framesPerMillisecond
    }

    /// The voice processor may expose an aggregate of mic and echo-reference
    /// channels. Both client buses need the same single-channel voice format.
    static func duplexFormat(for input: AVAudioFormat) throws -> AVAudioFormat {
        guard input.sampleRate > 0, input.channelCount > 0,
              let mono = AVAudioFormat(standardFormatWithSampleRate: input.sampleRate, channels: 1)
        else { throw VoiceAudioError.missingInput }
        return mono
    }

    static func playbackBuffer(_ pcm: Data, dropping frames: Int = 0) throws -> AVAudioPCMBuffer {
        guard !pcm.isEmpty, pcm.count.isMultiple(of: 2), frames >= 0, frames < pcm.count / 2,
              let count = AVAudioFrameCount(exactly: pcm.count / 2 - frames),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count),
              let channel = buffer.floatChannelData?[0] else { throw VoiceAudioError.invalidPacket }
        buffer.frameLength = count
        let n = Int(count)
        let byteOffset = 2 * frames
        pcm.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            let start = base.advanced(by: byteOffset)
            // Apple Silicon is little-endian; use SIMD vDSP when 2-byte aligned (~7x faster).
            if Int(bitPattern: start) & 1 == 0 {
                let src = start.assumingMemoryBound(to: Int16.self)
                var scale = invScale
                vDSP_vflt16(src, 1, channel, 1, vDSP_Length(n))
                vDSP_vsmul(channel, 1, &scale, channel, 1, vDSP_Length(n))
            } else {
                for i in 0..<n {
                    let value = bytes.loadUnaligned(fromByteOffset: byteOffset + 2 * i, as: Int16.self)
                    channel[i] = Float(Int16(littleEndian: value)) * invScale
                }
            }
        }
        return buffer
    }

    static func level(_ pcm: Data, at start: Int = 0) -> Double {
        let end = min(start + microphoneRate / 50, pcm.count / 2)
        guard start >= 0, start < end else { return 0 }
        return pcm.withUnsafeBytes { bytes in
            var sum = 0.0
            for i in start..<end {
                let sample = Double(bytes.loadUnaligned(fromByteOffset: i * 2, as: Int16.self)) / 32768
                sum += sample * sample
            }
            return min(1, 6 * sqrt(sum / Double(end - start)))
        }
    }
}

/// One converter per tap preserves sample-rate conversion state across buffers,
/// including when the hardware (e.g. 44.1 kHz) has a fractional ratio to 24 kHz.
final class VoiceMicConverter {
    private static let packetBytes = 2 * VoicePCM.microphoneRate / 50  // 960 bytes (20 ms)
    private let converter: AVAudioConverter
    private var outputBuffer: AVAudioPCMBuffer?
    private var residual = [UInt8](repeating: 0, count: packetBytes)
    private var residualCount = 0

    init(format: AVAudioFormat) throws {
        guard format.sampleRate > 0, format.channelCount > 0,
              let output = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: Double(VoicePCM.microphoneRate),
                                         channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: format, to: output) else { throw VoiceAudioError.conversion }
        if format.channelCount > 1 { converter.channelMap = [0] }
        converter.primeMethod = .none
        self.converter = converter
        self.outputBuffer = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: 4096)
    }

    func reset() {
        converter.reset()
        residualCount = 0
    }

    func consume(_ buffer: AVAudioPCMBuffer, send: (Data) -> Void) throws {
        guard buffer.frameLength > 0 else { return }
        guard buffer.format == converter.inputFormat else { throw VoiceAudioError.conversion }
        let rateRatio = converter.outputFormat.sampleRate / buffer.format.sampleRate
        let neededFrames = AVAudioFrameCount(ceil(Double(buffer.frameLength) * rateRatio)) + 64
        if outputBuffer == nil || outputBuffer!.frameCapacity < neededFrames {
            outputBuffer = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: max(neededFrames, 4096))
        }
        guard let converted = outputBuffer else { throw VoiceAudioError.conversion }
        converted.frameLength = neededFrames
        var supplied = false
        var error: NSError?
        let result = converter.convert(to: converted, error: &error) { _, status in
            guard !supplied else {
                status.pointee = .noDataNow
                return nil
            }
            supplied = true
            status.pointee = .haveData
            return buffer
        }
        guard result != .error, let channel = converted.int16ChannelData?[0] else {
            throw error ?? VoiceAudioError.conversion
        }
        let totalNew = Int(converted.frameLength) * MemoryLayout<Int16>.size
        guard totalNew > 0 else { return }
        let src = UnsafeRawPointer(channel).assumingMemoryBound(to: UInt8.self)
        let pkt = Self.packetBytes
        var offset = 0

        // Complete any partial residual packet first without CoW Data slicing/memmove.
        if residualCount > 0 {
            let need = pkt - residualCount
            if totalNew < need {
                residual.withUnsafeMutableBytes { dst in
                    dst.baseAddress!.advanced(by: residualCount).copyMemory(from: src, byteCount: totalNew)
                }
                residualCount += totalNew
                return
            }
            var packet = Data(count: pkt)
            packet.withUnsafeMutableBytes { dst in
                let ptr = dst.baseAddress!
                residual.withUnsafeBytes { res in
                    ptr.copyMemory(from: res.baseAddress!, byteCount: residualCount)
                }
                ptr.advanced(by: residualCount).copyMemory(from: src, byteCount: need)
            }
            residualCount = 0
            offset = need
            send(packet)
        }

        while offset + pkt <= totalNew {
            send(Data(bytes: src.advanced(by: offset), count: pkt))
            offset += pkt
        }

        let tail = totalNew - offset
        if tail > 0 {
            residual.withUnsafeMutableBytes { dst in
                dst.baseAddress!.copyMemory(from: src.advanced(by: offset), byteCount: tail)
            }
            residualCount = tail
        }
    }
}

struct PlayedWords: Equatable {
    let responseID: String
    let text: String
}

/// The model can run ahead of playback. Match the spoken captions against
/// the trace only to recover line breaks and identify a trailing emoji.
private struct VoiceTrace {
    var source = ""
    private static let controlRegex = #/[\[<][^\[\]<>]*[\]>]?/#

    mutating func restoreLineBreaks(in words: inout [String]) {
        guard !source.isEmpty else { return }
        // Fast path: only decode angle entities when '&' is actually present.
        let decoded: String
        if source.contains("&") {
            decoded = source.replacingOccurrences(of: "&lt;", with: "<", options: .caseInsensitive)
                            .replacingOccurrences(of: "&gt;", with: ">", options: .caseInsensitive)
        } else {
            decoded = source
        }
        var tail = decoded[...]
        for index in words.indices {
            let word = words[index]
            var lineBreaks = 0
            for letter in word where !letter.isWhitespace {
                while let first = tail.first {
                    if first.isWhitespace {
                        if first.isNewline { lineBreaks += 1 }
                        tail.removeFirst()
                    } else if first != letter, first == "[" || first == "<",
                              let control = tail.prefixMatch(of: Self.controlRegex) {
                        tail = tail[control.range.upperBound...]
                    } else { break }
                }
                guard tail.first == letter else {
                    source = ""
                    return
                }
                tail.removeFirst()
            }
            // Clause boundaries may normalize a list or paragraph break to
            // a space. Restore only whitespace that precedes a matched caption.
            if lineBreaks > 0 {
                let body = word.drop(while: { $0.isWhitespace })
                words[index] = String(repeating: "\n", count: min(2, lineBreaks)) + body
            }
        }
        source = String(tail)
    }
}

/// Word positions are measured on the same 48 kHz timeline as the audio.
/// Initial estimates allow rendering before the server finishes alignment.
struct VoiceCaptions {
    private static let markupRegex = #/(?i)(?:\[|<|&lt;)\s*(?:tone|p|pause)\s*:\s*[a-z0-9]+\s*(?:\]|>|&gt;)/#
    private static let wordRegex = #/\s*\S+/#

    private struct Phrase {
        let start: Int
        let responseID: String
        let words: [String]
        var offsets: [Int]
        var shown = 0
        var aligned = false

        init(start: Int, responseID: String, words: [String]) {
            self.start = start
            self.responseID = responseID
            self.words = words
            var position = 0
            offsets = words.map { word in
                defer {
                    let count = word.trimmingCharacters(in: .whitespaces).count
                    let punctuation = word.last.map { ".,!?".contains($0) } ?? false
                    position += (105 + min(12, count) * 42 + (punctuation ? 95 : 0)) * VoicePCM.framesPerMillisecond
                }
                return position
            }
        }

        mutating func align(_ milliseconds: [Int], end: Int) {
            let duration = max(0, end - start)
            let valid = milliseconds.count == words.count && milliseconds.allSatisfy { $0 >= 0 }
            let scale = VoicePCM.framesPerMillisecond
            for i in offsets.indices {
                offsets[i] = valid ? min(milliseconds[i], duration / scale) * scale : duration * i / words.count
            }
            aligned = true
        }
    }

    private var phrases: [Phrase] = []
    private var responseID = ""
    private var trace = VoiceTrace()

    mutating func beginResponse(_ id: String) {
        responseID = id
        trace = VoiceTrace()
    }

    mutating func ingest(_ delta: String) {
        trace.source += delta
    }

    mutating func start(_ text: String, at frame: Int) {
        if !phrases.isEmpty, !phrases[phrases.count - 1].aligned { align([], end: frame) }
        // Legacy servers may include delivery markup in the caption itself.
        let clean = (text.contains("[") || text.contains("<") || text.contains("&"))
            ? text.replacing(Self.markupRegex, with: "")
            : text
        var words = clean.matches(of: Self.wordRegex).map { String($0.output) }
        guard !words.isEmpty else { return }
        trace.restoreLineBreaks(in: &words)
        phrases.append(Phrase(start: frame, responseID: responseID, words: words))
    }

    // An emoji arriving after the final sentence can be a silent clause.
    // Release it at playback completion, never other unplayed model text.
    mutating func finish(at frame: Int) {
        let tail = trace.source
        trace.source = ""
        guard !tail.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              tail.allSatisfy({ character in
                  character.isWhitespace || (!character.isASCII &&
                      character.unicodeScalars.contains(where: { $0.properties.isEmoji }))
              }) else { return }
        phrases.append(Phrase(start: frame - 1, responseID: responseID, words: [tail]))
    }

    mutating func align(_ milliseconds: [Int], end: Int) {
        guard !phrases.isEmpty else { return }
        phrases[phrases.count - 1].align(milliseconds, end: end)
    }

    mutating func playedWords(to frame: Int) -> [PlayedWords] {
        var result: [PlayedWords] = []
        while !phrases.isEmpty {
            let elapsed = frame - phrases[0].start
            guard elapsed > 0 else { break }
            let first = phrases[0].shown
            while phrases[0].shown < phrases[0].words.count,
                  phrases[0].offsets[phrases[0].shown] <= elapsed {
                phrases[0].shown += 1
            }
            let phrase = phrases[0]
            if phrase.shown > first {
                let range = first..<phrase.shown
                result.append(PlayedWords(responseID: phrase.responseID, text: phrase.words[range].joined()))
            }
            guard phrases[0].shown == phrases[0].words.count else { break }
            phrases.removeFirst()
        }
        return result
    }
}
