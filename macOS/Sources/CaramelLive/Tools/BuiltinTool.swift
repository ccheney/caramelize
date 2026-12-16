import Foundation

/// Declaration order is the order supplied to the chat model after custom tools.
enum BuiltinTool: String, CaseIterable, Identifiable, Sendable {
    case clock = "get_current_time"
    case dice = "roll_dice"

    static let defaultSides = 6
    static let sidesRange = 2...1000

    var id: String { rawValue }

    var title: String {
        switch self {
        case .clock: "Local time"
        case .dice: "Roll a die"
        }
    }

    var description: String {
        switch self {
        case .clock: "Get the current local time in HH:mm format."
        case .dice: "Roll a fair die with the requested number of sides."
        }
    }

    var parameters: [String: Any] {
        switch self {
        case .clock: ["type": "object", "properties": [:] as [String: String]]
        case .dice: ["type": "object", "properties": ["sides": ["type": "integer"]]]
        }
    }

    var definition: [String: Any] {
        ["type": "function", "name": rawValue, "description": description, "parameters": parameters]
    }

    func run(arguments: String) throws -> String {
        switch self {
        case .clock:
            return Self.localTime(.now)
        case .dice:
            let args = try ToolJSON.decode(arguments, label: "Arguments") as? [String: Any]
            let requested = args?["sides"] as? Int ?? Self.defaultSides
            let sides = max(Self.sidesRange.lowerBound, min(requested, Self.sidesRange.upperBound))
            return try ToolJSON.encode(["sides": sides, "rolled": Int.random(in: 1...sides)])
        }
    }

    static func localTime(_ date: Date, in zone: TimeZone = .current) -> String {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = zone
        let parts = calendar.dateComponents([.hour, .minute], from: date)
        let h = parts.hour ?? 0
        let m = parts.minute ?? 0
        let digits: [UInt8] = [
            UInt8(48 + h / 10), UInt8(48 + h % 10),
            58,
            UInt8(48 + m / 10), UInt8(48 + m % 10),
        ]
        return String(decoding: digits, as: UTF8.self)
    }
}
