import Foundation
import Observation

@MainActor
@Observable
final class ToolStore {
    private(set) var tools: [HTTPTool] = [] {
        didSet { cachedRealtimeTools = nil }
    }
    @ObservationIgnored private var cachedRealtimeTools: [[String: Any]]?
    private(set) var loadError: String?
    private static let disabledKey = "disabledBuiltinTools"
    private let preferences: UserDefaults?
    private(set) var disabledBuiltins: Set<BuiltinTool>
    private let file: URL
    private let secrets: any ToolSecrets

    convenience init() {
        self.init(file: URL.applicationSupportDirectory.appending(path: "CaramelLive/tools.json"),
                  preferences: .standard)
    }

    init(file: URL, secrets: any ToolSecrets = KeychainToolSecrets(), preferences: UserDefaults? = nil) {
        self.preferences = preferences
        let names = preferences?.stringArray(forKey: Self.disabledKey) ?? []
        disabledBuiltins = Set(names.compactMap(BuiltinTool.init(rawValue:)))
        self.file = file
        self.secrets = secrets
        guard FileManager.default.fileExists(atPath: file.path) else { return }
        let saved: [HTTPTool]
        do {
            saved = try JSONDecoder().decode([HTTPTool].self, from: Data(contentsOf: file))
        } catch {
            loadError = "Could not read saved tools. Check \(file.path) before making changes."
            return
        }
        // Both retired templates used a private address. A user-defined HTTP
        // tool can share either name, so never migrate by name alone.
        tools = saved.filter { tool in
            !(tool.endpoint == "caramel://health" && tool.method == "GET" &&
              tool.headers.isEmpty && tool.body.isEmpty &&
              ["check_server", "check_assistant_status"].contains(tool.name))
        }
        if tools.count != saved.count {
            do {
                try persist(tools, update: nil)
            } catch {
                loadError = "Could not update saved tools. Check \(file.path) before making changes."
            }
        }
    }

    func isEnabled(_ tool: BuiltinTool) -> Bool {
        !disabledBuiltins.contains(tool)
    }

    func setEnabled(_ enabled: Bool, for tool: BuiltinTool) {
        guard isEnabled(tool) != enabled else { return }
        if enabled { disabledBuiltins.remove(tool) }
        else { disabledBuiltins.insert(tool) }
        preferences?.set(disabledBuiltins.map(\.rawValue).sorted(), forKey: Self.disabledKey)
    }

    var enabledCount: Int {
        BuiltinTool.allCases.count - disabledBuiltins.count + tools.count(where: \.enabled)
    }

    var realtimeTools: [[String: Any]] {
        if let cachedRealtimeTools { return cachedRealtimeTools }
        let built = tools.compactMap { tool -> [String: Any]? in
            guard tool.enabled, (try? tool.validate()) != nil else { return nil }
            return try? tool.realtimeDefinition()
        }
        cachedRealtimeTools = built
        return built
    }

    func save(_ draft: HTTPTool) throws {
        try draft.validate()
        guard !tools.contains(where: { $0.id != draft.id && $0.name == draft.name }) else {
            throw ToolError("Another tool already uses that name.")
        }
        var tool = draft
        let existing = tools.first { $0.id == tool.id }
        // Simply toggling a tool never requires reading its credentials.
        let updateSecrets = tool.headers != (existing?.headers ?? []) ||
            (!tool.headers.isEmpty && tool.endpoint != existing?.endpoint)
        tool.headerRevision = updateSecrets ? UUID() : existing?.headerRevision
        for i in tool.headers.indices {
            tool.headers[i].value = ""
            tool.headers[i].hasStoredValue = true
        }
        var next = tools
        if let index = next.firstIndex(where: { $0.id == tool.id }) {
            next[index] = tool
        } else {
            next.append(tool)
        }
        try persist(next, update: updateSecrets ? draft : nil)
    }

    func delete(_ tool: HTTPTool) throws {
        guard var current = tools.first(where: { $0.id == tool.id }) else { return }
        let removeSecrets = !current.headers.isEmpty
        current.headers = []
        try persist(tools.filter { $0.id != tool.id }, update: removeSecrets ? current : nil)
    }

    /// Test uses the unsaved draft, including any new header values.
    func test(_ tool: HTTPTool, arguments: String) async throws -> String {
        guard tool.enabled else { throw ToolError("This tool is disabled.") }
        return try await ToolRunner.run(tool, arguments: arguments, secrets: secrets)
    }

    func run(name: String, arguments: String) async throws -> String {
        guard let tool = tools.first(where: { $0.enabled && $0.name == name }) else {
            throw ToolError("This tool is unavailable or disabled.")
        }
        return try await ToolRunner.run(tool, arguments: arguments, secrets: secrets)
    }

    private func persist(_ next: [HTTPTool], update: HTTPTool?) throws {
        if let loadError { throw ToolError(loadError) }
        let data = try JSONEncoder().encode(next)
        try FileManager.default.createDirectory(
            at: file.deletingLastPathComponent(), withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        var previous: StoredToolHeaders?
        if let update {
            previous = try secrets.read(update.id)
            let resolved = try update.resolvingHeaders(previous)
            try resolved.validate()
            if resolved.headers.isEmpty {
                try secrets.write(nil, for: update.id)
            } else {
                var stored = StoredToolHeaders(origin: try ToolRunner.origin(update.endpoint), entries: [:])
                for header in resolved.headers {
                    stored.entries[header.id] = .init(name: header.name, value: header.value)
                }
                try secrets.write(stored, for: update.id)
            }
        }
        do {
            try data.write(to: file, options: .atomic)
            tools = next
        } catch {
            if let update { try secrets.write(previous, for: update.id) }
            throw ToolError("Could not save tools in Application Support.")
        }
    }
}
