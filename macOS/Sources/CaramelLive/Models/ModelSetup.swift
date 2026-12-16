import Foundation

/// Setup stays in the main window. The installer cannot reach the network
/// until the user accepts the displayed plan.
struct ModelSetup {
    enum Phase { case checking, reviewing, installing, loading, removing, failed }
    var phase: Phase
    var plan: ModelInstaller.Plan?
    var current: String?
    var transferred: Int64 = 0
    var failure: String?

    /// A completed download is not a ready voice engine. Include the first
    /// frame before startup and a failed warm start in the setup flow.
    static func screen(pending: ModelSetup?, starting: Bool, runtimeReady: Bool, error: String?) -> ModelSetup? {
        if let pending { return pending }
        if starting { return ModelSetup(phase: .loading) }
        if runtimeReady { return nil }
        if let error { return ModelSetup(phase: .failed, failure: error) }
        return ModelSetup(phase: .checking)
    }

    func installed(_ item: ModelInstaller.Item) -> Bool {
        if item.missingBytes == 0 || phase == .loading { return true }
        guard phase == .installing, let plan else { return false }
        // Progress counts newly verified files in manifest order.
        let prior = plan.models.prefix { $0.id != item.id }.reduce(Int64.zero) { $0 + $1.missingBytes }
        return transferred >= prior + item.missingBytes
    }

    var hasSpace: Bool {
        guard let plan, let available = plan.availableBytes else { return true }
        return available >= plan.requiredBytes
    }

    var fraction: Double {
        guard let required = plan?.requiredBytes, required > 0 else { return 0 }
        return min(1, max(0, Double(transferred) / Double(required)))
    }

    private static let formatter: ByteCountFormatter = {
        let f = ByteCountFormatter()
        f.countStyle = .file
        return f
    }()

    static func size(_ bytes: Int64) -> String {
        if bytes >= 1_000_000_000 {
            return String(format: "%.2f GB", Double(bytes) / 1_000_000_000)
        }
        return formatter.string(fromByteCount: bytes)
    }
}
