/// A selectable chat model from the bundled catalog. The voice is shared.
struct ChatModel: Identifiable, Hashable, Sendable {
    static let defaultID = "lfm"
    static let unavailable = ChatModel(id: defaultID, name: "Chat model", detail: "Unavailable",
                                       repo: "", family: "", bytes: 0)

    let id: String
    let name: String
    let detail: String
    let repo: String
    let family: String
    let bytes: Int64

    var isDefault: Bool { id == Self.defaultID }
}
