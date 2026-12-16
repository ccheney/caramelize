import Foundation
import Observation

/// Run tools as their arguments arrive. Deliver one ordered batch after both
/// the model response and all of its calls finish.
@MainActor
@Observable
final class ToolCalls {
    typealias Runner = @MainActor (HTTPTool, String) async throws -> String

    private(set) var records: [CallRecord] = []
    private(set) var activeCount = 0
    var busy: Bool { activeCount > 0 }
    var onResults: (([CallRecord]) -> Void)?
    var onChange: ((CallRecord) -> Void)?
    private let store: ToolStore
    private let run: Runner
    private var batch: [String] = []
    private var batchSet: Set<String> = []
    private var finished = false
    private var jobs: [String: Task<Void, Never>] = [:]

    init(store: ToolStore, run: Runner? = nil) {
        self.store = store
        self.run = run ?? { tool, arguments in
            try await store.run(name: tool.name, arguments: arguments)
        }
    }

    var definitions: [[String: Any]] {
        store.realtimeTools + BuiltinTool.allCases.filter { store.isEnabled($0) }.map(\.definition)
    }

    func request(id: String, name: String, arguments: String) {
        guard !records.contains(where: { $0.id == id }) else { return }
        if batch.isEmpty { finished = false }
        let builtin = BuiltinTool(rawValue: name)
        let enabledBuiltin = builtin.flatMap { store.isEnabled($0) ? $0 : nil }
        let tool = builtin == nil ? store.tools.first { $0.name == name && $0.enabled } : nil
        let record = CallRecord(id: id, name: name, arguments: arguments, tool: tool, state: .running)
        batch.append(id)
        batchSet.insert(id)
        records.append(record)
        activeCount += 1
        jobs[id] = Task { [weak self, store, run] in
            do {
                try Task.checkCancellation()
                let result: String
                if let tool {
                    // An edit or deletion can occur before this task starts.
                    guard store.tools.contains(tool) else { throw ToolError("The tool changed before it could run.") }
                    result = try await run(tool, arguments)
                } else if let enabledBuiltin, store.isEnabled(enabledBuiltin) {
                    result = try enabledBuiltin.run(arguments: arguments)
                } else {
                    throw ToolError("This tool is unavailable or disabled.")
                }
                guard !Task.isCancelled else { return }
                self?.complete(record.id, .complete, result)
            } catch {
                guard !Task.isCancelled else { return }
                let message = (error as? ToolError)?.errorDescription ?? "The tool could not finish its request."
                let payload = (try? ToolJSON.encode(["error": message])) ?? #"{"error":"Request failed."}"#
                self?.complete(record.id, .failed, payload)
            }
        }
        onChange?(record)
    }

    private func complete(_ id: String, _ state: CallRecord.State, _ result: String) {
        guard batchSet.contains(id), let index = records.firstIndex(where: { $0.id == id }) else { return }
        jobs[id] = nil
        if records[index].state == .running { activeCount = max(0, activeCount - 1) }
        records[index].state = state
        records[index].result = result
        records[index].elapsed = Date().timeIntervalSince(records[index].started)
        onChange?(records[index])
        sendIfReady()
    }

    func responseFinished() {
        finished = true
        sendIfReady()
    }

    private func sendIfReady() {
        guard finished, !batch.isEmpty, !busy else { return }
        let results = records.filter { batchSet.contains($0.id) }
        batch.removeAll()
        batchSet.removeAll()
        finished = false
        onResults?(results)
    }

    func cancel() {
        jobs.values.forEach { $0.cancel() }
        jobs.removeAll()
        for index in records.indices where batchSet.contains(records[index].id) && records[index].result == nil {
            if records[index].state == .running { activeCount = max(0, activeCount - 1) }
            records[index].state = .cancelled
            onChange?(records[index])
        }
        batch.removeAll()
        batchSet.removeAll()
        activeCount = 0
        finished = false
    }

    func clear() {
        cancel()
        records.removeAll()
    }
}
