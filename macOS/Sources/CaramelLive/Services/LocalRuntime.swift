import Darwin
import Foundation

/// Owns one private, loopback-only backend. It never attaches to a user's web server.
@MainActor
final class LocalRuntime {
    var onProgress: ((String) -> Void)?
    var onExit: ((String) -> Void)?
    private(set) var baseURL: URL?
    private(set) var sessionKey = ""
    private(set) var speechRecognition = ""
    private(set) var model = ""

    private struct Health: Decodable {
        let desktop_instance: String
        let runtime: String
        let ready: Bool
        let llm_model: String
        let speech_recognition: String
        let device: String
        let tts_sample_rate: Int
    }

    private struct Failure: LocalizedError {
        let errorDescription: String?
        init(_ description: String) { errorDescription = description }
    }

    private var retiringGroup: pid_t?
    private var retiringKillWork: DispatchWorkItem?
    private var process: Process?
    private var lifetime: Pipe?
    private var pending: Task<URL, Error>?
    private var generation = UUID()
    private var diagnostic: String?
    private let noRedirects = NoRedirects()
    private lazy var loopbackSession: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.connectionProxyDictionary = [:]
        configuration.timeoutIntervalForRequest = 5
        configuration.timeoutIntervalForResource = 10
        return URLSession(configuration: configuration)
    }()

    deinit {
        try? lifetime?.fileHandleForWriting.close()
    }

    func start(chatModel: ChatModel) async throws -> URL {
        if let pending { return try await pending.value }
        if let baseURL, process?.isRunning == true, model == chatModel.repo { return baseURL }
        stop()
        let token = generation
        let task = Task { try await self.launch(token: token, chatModel: chatModel) }
        pending = task
        defer { if token == generation { pending = nil } }
        do {
            return try await withTaskCancellationHandler {
                let url = try await task.value
                try Task.checkCancellation()
                guard token == generation else { throw CancellationError() }
                return url
            } onCancel: {
                task.cancel()
            }
        } catch {
            if token == generation { stop() }
            throw error
        }
    }

    func stop() {
        generation = UUID()
        pending?.cancel()
        pending = nil
        baseURL = nil
        sessionKey = ""
        speechRecognition = ""
        model = ""
        diagnostic = nil
        if let child = process {
            process = nil
            child.terminationHandler = nil
            if child.isRunning {
                let pid = child.processIdentifier
                if pid > 1, getpgid(pid) == pid {
                    // The group also owns Python and the Apple Speech helper.
                    retiringGroup = pid
                    retiringKillWork?.cancel()
                    killpg(pid, SIGTERM)
                    let work = DispatchWorkItem {
                        if killpg(pid, 0) == 0 { killpg(pid, SIGKILL) }
                    }
                    retiringKillWork = work
                    DispatchQueue.global().asyncAfter(deadline: .now() + 5, execute: work)
                } else {
                    child.terminate()
                }
            }
        }
        try? lifetime?.fileHandleForWriting.close()
        lifetime = nil
    }

    func stopAndWait() async throws {
        stop()
        try await waitForExit()
    }

    /// Do not replace or delete model files while the previous process still maps them.
    private func waitForExit() async throws {
        if let group = retiringGroup {
            let deadline = ContinuousClock.now + .seconds(8)
            while killpg(group, 0) == 0 {
                guard ContinuousClock.now < deadline else {
                    throw Failure("The previous voice service is still closing. Try reconnecting.")
                }
                try await Task.sleep(for: .milliseconds(50))
            }
            if retiringGroup == group {
                retiringGroup = nil
                retiringKillWork?.cancel()
                retiringKillWork = nil
            }
        }
        try Task.checkCancellation()
    }

    private func launch(token: UUID, chatModel: ChatModel) async throws -> URL {
        try await waitForExit()
        guard let resources = Bundle.main.resourceURL else { throw Failure("App resources are missing.") }
        let runtime = resources.appendingPathComponent("Runtime", isDirectory: true)
        let python = runtime.appending(path: "bin/python3.12")
        let helper = runtime.appending(path: "bin/apple-speech")
        let runner = runtime.appending(path: "run_mac.py")
        let models = ModelInstaller.directory
        let files = FileManager.default
        guard files.isExecutableFile(atPath: python.path), files.isExecutableFile(atPath: helper.path),
              files.isReadableFile(atPath: runner.path) else {
            throw Failure("The bundled Caramelize runtime is incomplete. Rebuild the app and try again.")
        }
        let port = try Self.loopbackPort()
        let url = URL(string: "http://127.0.0.1:\(port)")!
        let marker = token.uuidString
        let key = UUID().uuidString + UUID().uuidString
        let child = Process()
        child.executableURL = URL(fileURLWithPath: "/bin/sh")
        child.currentDirectoryURL = runtime
        // Foundation gives the child its own process group. A watcher in that
        // group receives EOF even on a force quit, when stop() cannot run.
        let watcher = """
        exec 3<&0
        (read -r _ <&3 || kill -TERM -- "-$$") &
        exec 3<&-
        exec "$@" </dev/null
        """
        child.arguments = ["-c", watcher, "caramel-launch", python.path, "-I", "-B", "-u",
                           runner.path, "--port", String(port), "--chat-model", chatModel.id]

        // The runtime is fully bundled. Ignore shell Python installations,
        // model caches, credentials and proxy settings.
        var environment = ProcessInfo.processInfo.environment.filter {
            ["USER", "LOGNAME", "LANG", "TMPDIR"].contains($0.key)
        }
        environment["HOME"] = files.homeDirectoryForCurrentUser.path
        environment["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
        environment["HF_HUB_OFFLINE"] = "1"
        environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
        environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        environment["CARAMEL_APPLE_SPEECH_HELPER"] = helper.path
        environment["CARAMEL_MODELS_DIR"] = models.path
        environment["CARAMEL_DESKTOP_INSTANCE"] = marker
        environment["CARAMEL_DESKTOP_API_KEY"] = key
        child.environment = environment

        let input = Pipe()
        let output = Pipe()
        child.standardInput = input
        child.standardOutput = output
        child.standardError = output

        let pipeState = PipeScanner()
        let readySignal = ReadySignal()
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            // Parse lines on the background pipe queue so MainActor only wakes on real phase/error changes.
            let update = pipeState.ingest(data)
            if update.uvicornReady { readySignal.fire() }
            guard update.diagnostic != nil || update.progress != nil else { return }
            Task { @MainActor [weak self] in
                guard let self, self.generation == token else { return }
                if let diag = update.diagnostic { self.diagnostic = diag }
                if self.baseURL == nil, let prog = update.progress { self.onProgress?(prog) }
            }
        }
        child.terminationHandler = { [weak self] _ in
            readySignal.fire()
            Task { @MainActor [weak self] in
                guard let self, self.generation == token, self.baseURL != nil else { return }
                let description = self.diagnostic ?? "The voice service stopped. Reconnect to start it again."
                self.stop()
                self.onExit?(description)
            }
        }
        onProgress?("Starting the voice engine…")
        guard generation == token, !Task.isCancelled else { throw CancellationError() }
        try await Task.detached(priority: .userInitiated) { try child.run() }.value
        process = child
        lifetime = input

        let healthURL = url.appendingPathComponent("healthz")
        let deadline = ContinuousClock.now + .seconds(1800)
        while ContinuousClock.now < deadline {
            guard generation == token, !Task.isCancelled else { throw CancellationError() }
            guard child.isRunning else {
                throw Failure(diagnostic ?? "The local voice engine failed to start. Try rebuilding the app.")
            }
            var req = URLRequest(url: healthURL, timeoutInterval: 2)
            req.cachePolicy = .reloadIgnoringLocalCacheData
            if let (data, response) = try? await loopbackSession.data(for: req, delegate: noRedirects),
               (response as? HTTPURLResponse)?.statusCode == 200 {
                guard let status = try? JSONDecoder().decode(Health.self, from: data),
                      status.desktop_instance == marker, status.runtime == "mac",
                      status.device == "mlx", status.tts_sample_rate == VoicePCM.playbackRate else {
                    throw Failure("Could not verify the local voice engine. Try connecting again.")
                }
                if status.ready {
                    guard status.speech_recognition.hasPrefix("Apple Speech"),
                          status.llm_model == chatModel.repo else {
                        throw Failure("The voice service started with the wrong speech or chat model. Reconnect to try again.")
                    }
                    guard generation == token, child.isRunning, !Task.isCancelled else { throw CancellationError() }
                    model = status.llm_model
                    speechRecognition = status.speech_recognition
                    sessionKey = key
                    baseURL = url
                    return url
                }
            }
            // Wait up to 60 ms, waking immediately if Uvicorn announces bind on stdout.
            await readySignal.wait(milliseconds: 60)
        }
        throw Failure("The voice engine timed out during startup. Try reconnecting.")
    }

    /// Preview uses the same rendering and tool aliases as the running model.
    func preview(instructions: String, tools: [[String: Any]]) async throws -> String {
        guard let baseURL, baseURL.host == "127.0.0.1", !sessionKey.isEmpty else {
            throw Failure("Start the local models to preview tool definitions.")
        }
        var request = URLRequest(url: baseURL.appending(path: "desktop/prompt-preview"), timeoutInterval: 5)
        request.httpMethod = "POST"
        request.setValue("Bearer " + sessionKey, forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: ["instructions": instructions, "tools": tools])
        let (data, response) = try await loopbackSession.data(for: request, delegate: noRedirects)
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let value = try? JSONDecoder().decode([String: String].self, from: data)["prompt"] else {
            throw Failure("Couldn’t preview the local prompt. Reconnect and try again.")
        }
        return value
    }

    private static func loopbackPort() throws -> UInt16 {
        let socket = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard socket >= 0 else { throw Failure("Could not open a local socket.") }
        defer { Darwin.close(socket) }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = INADDR_LOOPBACK.bigEndian
        var size = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafeMutablePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { addr in
                Darwin.bind(socket, addr, size) == 0 && getsockname(socket, addr, &size) == 0
            }
        }
        guard bound else { throw Failure("Could not reserve an available loopback port.") }
        return UInt16(bigEndian: address.sin_port)
    }
}

private final class NoRedirects: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

private final class PipeScanner: @unchecked Sendable {
    struct Update: Sendable {
        var progress: String?
        var diagnostic: String?
        var uvicornReady = false
    }

    private let lock = NSLock()
    private var buffer = ""
    private var lastProgress = ""
    private var lastDiagnostic = ""

    func ingest(_ data: Data) -> Update {
        lock.lock()
        defer { lock.unlock() }
        buffer += String(decoding: data, as: UTF8.self)
        var update = Update()
        while let nl = buffer.firstIndex(of: "\n") {
            let line = String(buffer[..<nl])
            buffer.removeSubrange(...nl)
            scan(line, into: &update)
        }
        if buffer.count > 4096 {
            scan(buffer, into: &update)
            buffer.removeAll(keepingCapacity: true)
        } else if !buffer.isEmpty {
            scan(buffer, into: &update)
        }
        return update
    }

    private func scan(_ text: String, into update: inout Update) {
        if text.contains("Uvicorn running on") || text.contains("Application startup complete") {
            update.uvicornReady = true
        }
        var diag: String?
        if text.contains("No space left on device") {
            diag = "Free up disk space before starting Caramelize."
        } else if text.contains("Metal is unavailable") || text.contains("requires an Apple Silicon Mac") {
            diag = "Caramel-2 on this Mac requires Apple Silicon and Metal."
        } else if text.contains("Apple Speech") && (text.contains("Could not") || text.contains("unavailable")) {
            diag = "Couldn’t prepare Apple Speech. Check your internet connection and retry."
        } else if text.contains("Cannot bind port") {
            diag = "The local port is in use. Reconnect to try another port."
        } else if text.contains("Model directory is missing") || text.contains("Model file ") {
            diag = "The local model files are incomplete. Reconnect to check them again."
        } else if text.contains("Caramel-2 failed to load") {
            diag = "Couldn’t load the local voice model. Check available memory and retry."
        } else if text.contains("Chat model failed to load") {
            diag = "Couldn’t load the chat model. Try again or choose a smaller model."
        }
        if let diag, diag != lastDiagnostic {
            lastDiagnostic = diag
            update.diagnostic = diag
        }
        var prog: String?
        if text.contains("Downloading Apple Speech") {
            prog = "Downloading English speech recognition from Apple…"
        } else if text.contains("Loading chat model") {
            prog = "Loading the chat model…"
        } else if text.contains("Loading speech recognition") {
            prog = "Preparing Apple Speech…"
        } else if text.contains("Speech to text:") || text.contains("Loading Caramel-2") {
            prog = "Loading Caramel-2 on this Mac…"
        }
        if let prog, prog != lastProgress {
            lastProgress = prog
            update.progress = prog
        }
    }
}

private final class ReadySignal: @unchecked Sendable {
    private let lock = NSLock()
    private var signaled = false
    private var continuation: CheckedContinuation<Void, Never>?

    func fire() {
        lock.lock()
        signaled = true
        let cont = continuation
        continuation = nil
        lock.unlock()
        cont?.resume()
    }

    func wait(milliseconds: Int) async {
        let already: Bool = lock.withLock {
            if signaled { signaled = false; return true }
            return false
        }
        if already { return }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            let work = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.lock.lock()
                let pending = self.continuation
                self.continuation = nil
                self.lock.unlock()
                pending?.resume()
            }
            lock.lock()
            if signaled {
                signaled = false
                lock.unlock()
                cont.resume()
                return
            }
            continuation = cont
            lock.unlock()
            DispatchQueue.global(qos: .userInitiated).asyncAfter(
                deadline: .now() + .milliseconds(milliseconds),
                execute: work
            )
        }
    }
}
