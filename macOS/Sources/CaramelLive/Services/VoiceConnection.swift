import Foundation

/// A single ordered writer keeps PCM packets, cancellation, and function results
/// in order. URLSession only talks to our private loopback process.
/// Binary PCM framing (`?binary=1`) avoids Base64/JSON churn on hot 24 kHz mic
/// and 48 kHz playback audio while keeping strict FIFO order with control JSON.
@MainActor
final class VoiceConnection {
    typealias Frame = [String: Any]
    private nonisolated static let binaryMicAudio: UInt8 = 0x01
    private nonisolated static let binaryTTSAudio: UInt8 = 0x02

    var onFrame: ((Frame) -> Void)?
    var onFailure: ((String) -> Void)?
    private var socket: URLSessionWebSocketTask?
    private var output: AsyncStream<URLSessionWebSocketTask.Message>.Continuation?
    private var writer: Task<Void, Never>?
    private var reader: Task<Void, Never>?
    private let encodeQueue = DispatchQueue(label: "CaramelLive.wire.encode", qos: .userInitiated)
    private let client: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.connectionProxyDictionary = [:]
        cfg.urlCache = nil
        cfg.httpCookieStorage = nil
        cfg.urlCredentialStorage = nil
        return URLSession(configuration: cfg)
    }()

    func connect(base: URL, key: String) {
        close()
        guard var url = URLComponents(url: base, resolvingAgainstBaseURL: false),
              url.host == "127.0.0.1", !key.isEmpty else {
            onFailure?("The private voice server is unavailable.")
            return
        }
        url.scheme = "ws"
        url.path = "/v1/realtime"
        url.queryItems = ["captions", "trace", "speed", "binary"].map { URLQueryItem(name: $0, value: "1") }
        guard let address = url.url else { return }
        var request = URLRequest(url: address)
        request.setValue("Bearer " + key, forHTTPHeaderField: "Authorization")
        let ws = client.webSocketTask(with: request)
        socket = ws
        let (stream, queue) = AsyncStream.makeStream(
            of: URLSessionWebSocketTask.Message.self,
            bufferingPolicy: .bufferingOldest(300)
        )
        output = queue
        ws.resume()

        // Run WebSocket send loop off @MainActor.
        writer = Task.detached(priority: .userInitiated) { [weak self] in
            do {
                for await message in stream {
                    try Task.checkCancellation()
                    try await ws.send(message)
                }
            } catch {
                await self?.connectionLost(ws)
            }
        }

        // Run WebSocket receive + JSON/binary decoding off @MainActor,
        // preserving strict FIFO delivery to MainActor via serial DispatchQueue.main.async.
        reader = Task.detached(priority: .userInitiated) { [weak self] in
            do {
                while !Task.isCancelled {
                    let packet = try await ws.receive()
                    guard let delivered = Self.decodePacket(packet) else { continue }
                    DispatchQueue.main.async { [weak self] in
                        guard let self, self.socket === ws else { return }
                        self.onFrame?(delivered)
                    }
                }
            } catch {
                await self?.connectionLost(ws)
            }
        }
    }

    nonisolated static func decodePacket(_ packet: URLSessionWebSocketTask.Message) -> Frame? {
        switch packet {
        case .string(let text):
            guard var frame = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? Frame else {
                return nil
            }
            if (frame["type"] as? String) == "response.output_audio.delta",
               let b64 = frame["delta"] as? String,
               let pcm = Data(base64Encoded: b64) {
                frame["_pcm"] = pcm
            }
            return frame

        case .data(let bytes):
            // Binary TTS audio frame: [0x02][uint16 BE headerLen][UTF-8 JSON meta][raw 48 kHz PCM16]
            if bytes.count >= 3, bytes[bytes.startIndex] == binaryTTSAudio {
                let b0 = Int(bytes[bytes.startIndex + 1])
                let b1 = Int(bytes[bytes.startIndex + 2])
                let headerLen = (b0 << 8) | b1
                let headerStart = bytes.startIndex + 3
                let pcmStart = headerStart + headerLen
                guard pcmStart <= bytes.endIndex,
                      var frame = (try? JSONSerialization.jsonObject(with: bytes[headerStart..<pcmStart])) as? Frame
                else {
                    return nil
                }
                frame["type"] = "response.output_audio.delta"
                frame["_pcm"] = Data(bytes[pcmStart..<bytes.endIndex])
                return frame
            }
            return (try? JSONSerialization.jsonObject(with: bytes)) as? Frame

        @unknown default:
            return nil
        }
    }

    func send(_ frame: Frame) {
        guard let output else { return }
        guard let data = try? JSONSerialization.data(withJSONObject: frame) else {
            onFailure?("Could not encode a session event.")
            return
        }
        let text = String(decoding: data, as: UTF8.self)
        let ws = socket
        encodeQueue.async { [weak self] in
            if case .dropped = output.yield(.string(text)) {
                DispatchQueue.main.async {
                    guard let self, self.socket === ws else { return }
                    self.onFailure?("The audio queue filled up. Reconnect to start a new conversation.")
                }
            }
        }
    }

    /// Fast path for 50 Hz microphone PCM packets: raw binary frame `[0x01][PCM16 24kHz]`,
    /// serialized on `encodeQueue` to stay strictly ordered with control frames from `send(_:)`.
    func sendMicrophonePCM(_ pcm: Data) {
        guard let output else { return }
        let ws = socket
        encodeQueue.async { [weak self] in
            var framed = Data(capacity: 1 + pcm.count)
            framed.append(Self.binaryMicAudio)
            framed.append(pcm)
            if case .dropped = output.yield(.data(framed)) {
                DispatchQueue.main.async {
                    guard let self, self.socket === ws else { return }
                    self.onFailure?("The audio queue filled up. Reconnect to start a new conversation.")
                }
            }
        }
    }

    private func connectionLost(_ ws: URLSessionWebSocketTask) {
        guard socket === ws else { return }
        close()
        onFailure?("Connection to the voice service was lost. Reconnect to start a new conversation.")
    }

    func close() {
        let old = socket
        socket = nil
        output?.finish()
        output = nil
        reader?.cancel()
        writer?.cancel()
        old?.cancel(with: .goingAway, reason: nil)
    }
}
