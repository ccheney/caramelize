import Foundation

enum AppSection: String, CaseIterable {
    case assistant = "Assistant"
    case tools = "Tools"
    case settings = "Settings"

    var icon: String {
        switch self {
        case .assistant: "waveform"
        case .tools: "wrench.and.screwdriver"
        case .settings: "gearshape"
        }
    }
}

enum Voice: String, CaseIterable {
    case female = "Female"
    case male = "Male"
    var wireName: String { "caramel-2-" + rawValue.lowercased() }
}

struct Line: Identifiable {
    enum Speaker: String { case you = "You", caramel = "Caramelize", tool = "Tool" }
    let id = UUID()
    let speaker: Speaker
    var text: String
}

struct WireEvent: Identifiable {
    private static let timeFormat = Date.FormatStyle(date: .omitted, time: .standard)

    let id = UUID()
    let at: Date
    let formattedTime: String
    let name: String
    let detail: String

    init(name: String, detail: String = "", at: Date = Date()) {
        self.at = at
        self.formattedTime = at.formatted(Self.timeFormat)
        self.name = name
        self.detail = detail
    }
}

enum Inspector: String, CaseIterable {
    case calls = "Tools"
    case events = "Events"
}

struct CallRecord: Identifiable {
    enum State: String {
        case running = "Running"
        case complete = "Complete"
        case failed = "Failed"
        case cancelled = "Cancelled"
    }

    let id: String
    let name: String
    let arguments: String
    let tool: HTTPTool?
    let started: Date
    let destination: String
    var state: State
    var result: String?
    var elapsed: TimeInterval?

    init(id: String, name: String, arguments: String, tool: HTTPTool?, state: State,
         started: Date = Date(), result: String? = nil, elapsed: TimeInterval? = nil) {
        self.id = id
        self.name = name
        self.arguments = arguments
        self.tool = tool
        self.started = started
        self.state = state
        self.result = result
        self.elapsed = elapsed
        if let tool, let host = URLComponents(string: tool.endpoint)?.host {
            self.destination = tool.method + " · " + host
        } else {
            self.destination = "On this Mac"
        }
    }
}
