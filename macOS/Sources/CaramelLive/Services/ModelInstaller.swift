import CryptoKit
import Darwin
import Foundation

/// Inspecting a bundled manifest is always offline. Only install(_:progress:)
/// is allowed to start transfers, and only for files in the approved plan.
struct ModelInstaller: Sendable {
    static let directory = URL.applicationSupportDirectory.appending(path: "Caramel Live/Models", directoryHint: .isDirectory)
    private static let voiceID = "caramel-2"
    private static let receiptFile = ".verified-receipts.json"
    let chatModels: [ChatModel]

    struct Item: Identifiable, Sendable {
        let id: String
        let totalBytes: Int64
        let missingBytes: Int64
        /// Actual size, including corrupt or incomplete files that need replacement.
        let onDiskBytes: Int64
    }

    struct Plan: Sendable {
        /// Only the selected chat model and shared voice are approved for transfer.
        let models: [Item]
        let availableBytes: Int64?
        /// Storage includes all known files, even partial or unselected models.
        let onDiskBytes: Int64
        /// Per-model bytes currently on disk (including partial downloads).
        let onDiskBytesByID: [String: Int64]
        /// Unselected models are checked by size until selected for use.
        let installedChatIDs: Set<String>
        var requiredBytes: Int64 { models.reduce(0) { $0 + $1.missingBytes } }
        fileprivate let groups: [[Entry]]
        fileprivate let missing: [Entry]
    }

    private struct Model: Decodable {
        struct File: Decodable {
            let name: String
            let bytes: Int64
            let sha256: String
        }
        let id: String
        let repo: String
        let revision: String
        let name: String?
        let detail: String?
        let family: String?
        let files: [File]
    }

    fileprivate struct Entry: Hashable, Sendable {
        let id: String
        let source: URL
        let target: URL
        let bytes: Int64
        let sha256: String

        var receiptKey: String { "\(id)/\(target.lastPathComponent)" }
    }

    private struct Receipt: Codable, Equatable, Sendable {
        let sha256: String
        let bytes: Int64
        let dev: Int32
        let ino: UInt64
        let mtimeSec: Int
        let mtimeNsec: Int

        func matches(_ st: stat, sha256 expected: String) -> Bool {
            sha256 == expected
                && bytes == st.st_size
                && dev == st.st_dev
                && ino == st.st_ino
                && mtimeSec == st.st_mtimespec.tv_sec
                && mtimeNsec == st.st_mtimespec.tv_nsec
        }

        init(stat st: stat, sha256: String) {
            self.sha256 = sha256
            self.bytes = st.st_size
            self.dev = st.st_dev
            self.ino = st.st_ino
            self.mtimeSec = st.st_mtimespec.tv_sec
            self.mtimeNsec = st.st_mtimespec.tv_nsec
        }
    }

    enum Failure: LocalizedError {
        case invalidManifest, unsafePath, lowDisk, invalidFile(String), http(Int)

        var errorDescription: String? {
            switch self {
            case .invalidManifest: return "The model manifest is missing or invalid. Reinstall Caramelize."
            case .unsafePath: return "A model path is a link or an unexpected file type. Check the Models folder."
            case .lowDisk: return "Free up space on this Mac and retry the model download."
            case .invalidFile(let name): return "The download of \(name) failed verification. Please retry."
            case .http(let status): return "The model download returned HTTP \(status). Please retry."
            }
        }
    }

    private let root: URL
    private let groups: [[Entry]]
    private let capacity: @Sendable (URL) throws -> Int64?
    private let sessionConfiguration: @Sendable () -> URLSessionConfiguration

    init(manifestURL: URL, directory: URL = Self.directory) throws {
        try self.init(manifestURL: manifestURL, directory: directory, capacity: { url in
            var existing = url
            while !FileManager.default.fileExists(atPath: existing.path) && existing.path != "/" {
                existing.deleteLastPathComponent()
            }
            let info = try existing.resourceValues(forKeys: [
                .volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey,
            ])
            return info.volumeAvailableCapacityForImportantUsage ?? info.volumeAvailableCapacity.map(Int64.init)
        }, configuration: {
            let config = URLSessionConfiguration.ephemeral
            config.urlCredentialStorage = nil
            config.httpCookieStorage = nil
            config.urlCache = nil
            return config
        })
    }

    init(
        manifestURL: URL, directory: URL,
        capacity: @escaping @Sendable (URL) throws -> Int64?,
        configuration: @escaping @Sendable () -> URLSessionConfiguration
    ) throws {
        guard manifestURL.isFileURL, directory.isFileURL,
              let data = try? Data(contentsOf: manifestURL),
              let models = try? JSONDecoder().decode([Model].self, from: data), !models.isEmpty
        else { throw Failure.invalidManifest }
        root = directory
        self.capacity = capacity
        sessionConfiguration = configuration
        func safeName(_ value: String) -> Bool {
            value.wholeMatch(of: #/[A-Za-z0-9_][A-Za-z0-9._-]*/#) != nil
        }
        var ids: Set<String> = []
        var total: Int64 = 0
        var chats: [ChatModel] = []
        groups = try models.map { model in
            let parts = model.repo.components(separatedBy: "/")
            guard safeName(model.id), ids.insert(model.id.lowercased()).inserted,
                  parts.count == 2, parts.allSatisfy(safeName), !model.files.isEmpty,
                  model.revision.wholeMatch(of: #/[0-9a-f]{40}/#) != nil
            else { throw Failure.invalidManifest }
            var names: Set<String> = []
            let start = total
            let files = try model.files.map { file in
                guard safeName(file.name), names.insert(file.name.lowercased()).inserted,
                      file.bytes > 0, file.bytes <= Int64.max - total,
                      file.sha256.wholeMatch(of: #/[A-Fa-f0-9]{64}/#) != nil,
                      let url = URL(string: "https://huggingface.co/\(model.repo)/resolve/\(model.revision)/\(file.name)")
                else { throw Failure.invalidManifest }
                total += file.bytes
                return Entry(id: model.id, source: url,
                             target: directory.appending(path: model.id).appending(path: file.name),
                             bytes: file.bytes, sha256: file.sha256.lowercased())
            }
            if model.id == Self.voiceID {
                guard model.name == nil, model.detail == nil, model.family == nil else { throw Failure.invalidManifest }
            } else {
                guard let name = model.name, let detail = model.detail, let family = model.family,
                      [name, detail, family].allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
                else { throw Failure.invalidManifest }
                chats.append(ChatModel(id: model.id, name: name, detail: detail, repo: model.repo,
                                       family: family, bytes: total - start))
            }
            return files
        }
        guard chats.contains(where: \.isDefault), models.contains(where: { $0.id == Self.voiceID })
        else { throw Failure.invalidManifest }
        chatModels = chats
    }

    private func loadReceipts() -> [String: Receipt] {
        let url = root.appending(path: Self.receiptFile)
        guard let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode([String: Receipt].self, from: data) else {
            return [:]
        }
        return decoded
    }

    private func saveReceipts(_ receipts: [String: Receipt]) {
        guard !receipts.isEmpty, FileManager.default.fileExists(atPath: root.path) else { return }
        let url = root.appending(path: Self.receiptFile)
        guard let data = try? JSONEncoder().encode(receipts) else { return }
        try? data.write(to: url, options: .atomic)
    }

    func inspect(chatID: String) async throws -> Plan {
        guard chatModels.contains(where: { $0.id == chatID }) else { throw Failure.invalidManifest }
        try checkDirectoryPath(root)
        var receipts = loadReceipts()
        var receiptsDirty = false

        var items: [Item] = []
        var missing: [Entry] = []
        var installed: Set<String> = []
        var bytesByID: [String: Int64] = [:]
        var totalOnDisk: Int64 = 0

        for files in groups {
            let id = files[0].id
            let selected = id == chatID || id == Self.voiceID
            try checkDirectoryPath(files[0].target.deletingLastPathComponent())

            // Verify all files in this group in parallel across P-cores (bounded concurrency = 4)
            // using zero-allocation POSIX read() and verified (dev, ino, size, mtime) receipts.
            let existingReceipts = receipts
            let states: [(Entry, Int64, Bool, Receipt?)] = try await withThrowingTaskGroup(
                of: (Int, Int64, Bool, Receipt?).self
            ) { group in
                var results = Array<(Int64, Bool, Receipt?)?>(repeating: nil, count: files.count)
                var nextIndex = 0
                let maxConcurrent = selected ? 4 : 1

                func enqueue(_ index: Int) {
                    let file = files[index]
                    let cached = selected ? existingReceipts[file.receiptKey] : nil
                    group.addTask(priority: .userInitiated) {
                        let res = try Self.inspectFileSync(file.target, against: file, verifyHash: selected, receipt: cached)
                        return (index, res.bytes, res.matches, res.newReceipt)
                    }
                }

                while nextIndex < min(maxConcurrent, files.count) {
                    enqueue(nextIndex)
                    nextIndex += 1
                }
                for try await (idx, bytes, matches, newReceipt) in group {
                    results[idx] = (bytes, matches, newReceipt)
                    if nextIndex < files.count {
                        enqueue(nextIndex)
                        nextIndex += 1
                    }
                }
                return files.enumerated().map { idx, entry in
                    let r = results[idx] ?? (0, false, nil)
                    return (entry, r.0, r.1, r.2)
                }
            }

            var needed: Int64 = 0
            var onDisk: Int64 = 0
            for (file, bytes, matches, newReceipt) in states {
                onDisk += bytes
                if matches {
                    if let newReceipt {
                        receipts[file.receiptKey] = newReceipt
                        receiptsDirty = true
                    }
                } else {
                    if selected { missing.append(file) }
                    needed += file.bytes
                }
            }
            totalOnDisk += onDisk
            if onDisk > 0 { bytesByID[id] = onDisk }
            if id != Self.voiceID && needed == 0 { installed.insert(id) }
            guard selected else { continue }
            items.append(Item(id: id, totalBytes: files.reduce(0) { $0 + $1.bytes },
                              missingBytes: needed, onDiskBytes: onDisk))
        }
        if receiptsDirty { saveReceipts(receipts) }
        try Task.checkCancellation()
        return try Plan(models: items, availableBytes: capacity(root), onDiskBytes: totalOnDisk,
                        onDiskBytesByID: bytesByID, installedChatIDs: installed, groups: groups, missing: missing)
    }

    /// Remove a single manifest model's files safely without touching other models.
    func removeModel(id: String) async throws {
        guard groups.contains(where: { $0[0].id == id }) else { throw Failure.invalidManifest }
        try await removeGroups(matching: [id])
    }

    /// Remove the bundled manifest's files as one selection. Never recurse into a
    /// folder: configuration files, caches and unrecognized entries must survive.
    func removeModels() async throws {
        try await removeGroups(matching: nil)
    }

    private func removeGroups(matching ids: Set<String>?) async throws {
        try Task.checkCancellation()
        // macOS spells its system temp directories using these two symlinks.
        // Reject links in every other path component, including the app folder.
        let path = root.standardizedFileURL.path
        let absolute = path.hasPrefix("/var/") || path.hasPrefix("/tmp/") ? "/private" + path : path
        guard let base = try Self.openDirectory(absolute, in: AT_FDCWD) else { return }
        var folders = [base]
        defer { for fd in folders { close(fd) } }

        let targetGroups = ids.map { wanted in groups.filter { wanted.contains($0[0].id) } } ?? groups

        // Validate the entire selection before unlinking any file. Keep directory
        // handles open so a replacement symlink cannot redirect the operation.
        var pending: [(folder: Int32, name: String, file: stat)] = []
        for files in targetGroups {
            guard let folder = try Self.openDirectory(files[0].id, in: base) else { continue }
            folders.append(folder)
            for entry in files {
                let name = entry.target.lastPathComponent
                if let file = try Self.regularFile(name, in: folder) {
                    pending.append((folder, name, file))
                }
            }
        }

        try Task.checkCancellation()
        for (folder, name, file) in pending {
            guard let current = try Self.regularFile(name, in: folder) else { continue }
            guard file.st_dev == current.st_dev, file.st_ino == current.st_ino else { throw Failure.unsafePath }
            if unlinkat(folder, name, 0) != 0 && errno != ENOENT {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
        }
        if let ids {
            var receipts = loadReceipts()
            let before = receipts.count
            receipts = receipts.filter { key, _ in
                !ids.contains(where: { key.hasPrefix("\($0)/") })
            }
            if receipts.count != before {
                if receipts.isEmpty {
                    try? FileManager.default.removeItem(at: root.appending(path: Self.receiptFile))
                } else {
                    saveReceipts(receipts)
                }
            }
        } else {
            try? FileManager.default.removeItem(at: root.appending(path: Self.receiptFile))
        }
    }

    private static func openDirectory(_ path: String, in parent: Int32) throws -> Int32? {
        let fd = openat(parent, path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW_ANY | O_CLOEXEC)
        if fd >= 0 { return fd }
        if errno == ENOENT { return nil }
        if errno == ELOOP || errno == ENOTDIR { throw Failure.unsafePath }
        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }

    private static func regularFile(_ name: String, in folder: Int32) throws -> stat? {
        var file = stat()
        if fstatat(folder, name, &file, AT_SYMLINK_NOFOLLOW) != 0 {
            if errno == ENOENT { return nil }
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        guard file.st_mode & S_IFMT == S_IFREG else { throw Failure.unsafePath }
        return file
    }

    func install(_ plan: Plan, progress: @escaping @Sendable (String, Int64) async -> Void) async throws {
        guard plan.groups == groups else { throw Failure.invalidManifest }
        try Task.checkCancellation()
        var receipts = loadReceipts()
        var receiptsDirty = false
        var remaining = plan.requiredBytes
        var completed: Int64 = 0
        for file in plan.missing {
            try Task.checkCancellation()
            try checkDirectory(for: file)
            let existing = try await fileState(file.target, against: file)
            if existing.matches {
                if let r = existing.newReceipt {
                    receipts[file.receiptKey] = r
                    receiptsDirty = true
                }
                remaining -= file.bytes
                continue
            }
            if let available = try capacity(root), available < remaining { throw Failure.lowDisk }
            let folder = file.target.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            var reported: Int64 = 0
            var lastReportAt: TimeInterval = 0
            for attempt in 0...2 {
                try Task.checkCancellation()
                let staging = folder.appending(path: ".\(UUID().uuidString).part")
                defer { try? FileManager.default.removeItem(at: staging) }
                do {
                    let transfer = Transfer(file: file, staging: staging)
                    let session = URLSession(configuration: sessionConfiguration(), delegate: transfer, delegateQueue: nil)
                    defer { session.invalidateAndCancel() }
                    session.downloadTask(with: file.source).resume()
                    for try await count in transfer.updates {
                        try Task.checkCancellation()
                        // Throttle by both bytes (256 KB) and time (80 ms / ~12 Hz) so fast
                        // links never flood @MainActor with hundreds of UI commits per second.
                        let now = ProcessInfo.processInfo.systemUptime
                        if count < file.bytes && (reported == 0 || (count - reported >= 256 * 1024 && now - lastReportAt >= 0.08)) {
                            reported = count
                            lastReportAt = now
                            await progress(file.id, completed + count)
                        }
                    }
                    try Task.checkCancellation()
                    guard try await fileState(staging, against: file).matches else {
                        throw Failure.invalidFile(file.target.lastPathComponent)
                    }
                    try Task.checkCancellation()
                    // Same-directory rename atomically publishes only verified bytes.
                    try checkDirectory(for: file)
                    if rename(staging.path, file.target.path) != 0 {
                        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                    }
                    if let st = try Self.regularFile(file.target.path, in: AT_FDCWD) {
                        receipts[file.receiptKey] = Receipt(stat: st, sha256: file.sha256)
                        receiptsDirty = true
                    }
                    break
                } catch {
                    try Task.checkCancellation()
                    guard attempt < 2 && Self.retryable(error) else { throw error }
                    try await Task.sleep(for: .seconds(1 << attempt))
                }
            }
            completed += file.bytes
            remaining -= file.bytes
            await progress(file.id, completed)
        }
        if receiptsDirty { saveReceipts(receipts) }
    }

    private static func retryable(_ error: Error) -> Bool {
        if case Failure.http(let status) = error { return [408, 429].contains(status) || status >= 500 }
        guard let network = error as? URLError else { return false }
        return [.timedOut, .networkConnectionLost, .cannotConnectToHost, .cannotFindHost, .dnsLookupFailed].contains(network.code)
    }

    private func checkDirectoryPath(_ url: URL) throws {
        var st = stat()
        if lstat(url.path, &st) == 0 {
            guard (st.st_mode & S_IFMT) == S_IFDIR else { throw Failure.unsafePath }
        }
    }

    private func checkDirectory(for file: Entry) throws {
        try checkDirectoryPath(root)
        try checkDirectoryPath(file.target.deletingLastPathComponent())
    }

    /// Zero-allocation POSIX SHA-256 verification. Eliminates FileHandle.read's multi-GB
    /// autoreleased NSData heap spike and avoids polluting the unified-memory page cache.
    private static func inspectFileSync(
        _ url: URL, against entry: Entry, verifyHash: Bool, receipt: Receipt?
    ) throws -> (bytes: Int64, matches: Bool, newReceipt: Receipt?) {
        try Task.checkCancellation()
        guard let file = try regularFile(url.path, in: AT_FDCWD) else { return (0, false, nil) }
        guard file.st_size == entry.bytes else { return (file.st_size, false, nil) }
        guard verifyHash else { return (file.st_size, true, nil) }
        if let receipt, receipt.matches(file, sha256: entry.sha256) {
            return (file.st_size, true, nil)
        }

        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            if errno == ELOOP { throw Failure.unsafePath }
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { close(fd) }
        _ = fcntl(fd, F_RDAHEAD, 1)
        _ = fcntl(fd, F_NOCACHE, 1)

        let chunkSize = 4 << 20  // 4 MiB reused buffer (constant RAM regardless of shard size)
        let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: chunkSize, alignment: 4096)
        defer { buffer.deallocate() }

        var digest = SHA256()
        while true {
            try Task.checkCancellation()
            let count = Darwin.read(fd, buffer.baseAddress, chunkSize)
            if count < 0 {
                if errno == EINTR { continue }
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            if count == 0 { break }
            digest.update(bufferPointer: UnsafeRawBufferPointer(start: buffer.baseAddress, count: count))
        }

        let final = digest.finalize()
        let hex = Self.hexString(final)
        guard hex == entry.sha256 else { return (file.st_size, false, nil) }
        return (file.st_size, true, Receipt(stat: file, sha256: hex))
    }

    private static func hexString(_ digest: SHA256.Digest) -> String {
        let table: [UInt8] = Array("0123456789abcdef".utf8)
        var out = [UInt8]()
        out.reserveCapacity(64)
        for byte in digest {
            out.append(table[Int(byte >> 4)])
            out.append(table[Int(byte & 0x0F)])
        }
        return String(decoding: out, as: UTF8.self)
    }

    private func fileState(
        _ url: URL, against entry: Entry, verifyHash: Bool = true
    ) async throws -> (bytes: Int64, matches: Bool, newReceipt: Receipt?) {
        try Task.checkCancellation()
        let worker = Task.detached(priority: .userInitiated) { () throws -> (Int64, Bool, Receipt?) in
            try Self.inspectFileSync(url, against: entry, verifyHash: verifyHash, receipt: nil)
        }
        return try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
    }

    /// URLSession owns the large temporary file. Hold only the newest byte
    /// count in memory while the UI processes progress at its own pace.
    private final class Transfer: NSObject, URLSessionDownloadDelegate {
        let file: Entry
        let staging: URL
        let (updates, sink) = AsyncThrowingStream<Int64, Error>.makeStream(bufferingPolicy: .bufferingNewest(1))

        init(file: Entry, staging: URL) {
            self.file = file
            self.staging = staging
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
            guard let url = request.url, url.scheme == "https", url.user == nil, url.password == nil else {
                completionHandler(nil)
                return
            }
            completionHandler(request)
        }

        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
                        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
            if let response = downloadTask.response as? HTTPURLResponse, response.statusCode != 200 {
                sink.finish(throwing: Failure.http(response.statusCode))
                downloadTask.cancel()
            } else if totalBytesWritten > file.bytes {
                sink.finish(throwing: Failure.invalidFile(file.target.lastPathComponent))
                downloadTask.cancel()
            } else {
                sink.yield(totalBytesWritten)
            }
        }

        func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                        didFinishDownloadingTo location: URL) {
            let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
            guard status == 200 else {
                sink.finish(throwing: Failure.http(status))
                return
            }
            do {
                try FileManager.default.moveItem(at: location, to: staging)
                if case .terminated = sink.yield(file.bytes) { try? FileManager.default.removeItem(at: staging) }
            } catch {
                sink.finish(throwing: error)
            }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            sink.finish(throwing: error)
        }
    }
}
