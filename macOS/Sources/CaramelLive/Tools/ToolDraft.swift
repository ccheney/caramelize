import Foundation

/// Keep the editable form separate from the saved definition and its keychain entries.
struct ToolDraft: Equatable {
    struct Input: Identifiable, Equatable {
        let id = UUID()
        var name = ""
        var type = "string"
        var description = ""
        var required = true

        static let types = ["string", "integer", "number", "boolean", "object", "array"]
    }

    var tool: HTTPTool
    var inputs: [Input]
    var usesJSON: Bool
    private let original: HTTPTool
    private let initialInputs: [Input]

    init(_ tool: HTTPTool = HTTPTool()) {
        let fields = Self.simpleInputs(tool.inputSchema)
        self.tool = tool
        original = tool
        inputs = fields ?? []
        initialInputs = fields ?? []
        usesJSON = fields == nil
    }

    var changed: Bool { tool != original || inputs != initialInputs }

    // Only expose the row editor for schemas that round-trip without losing constraints.
    private static func simpleInputs(_ json: String) -> [Input]? {
        guard let schema = try? ToolJSON.decode(json, label: "Input") as? [String: Any],
              schema["type"] as? String == "object",
              Set(schema.keys).isSubset(of: ["type", "properties", "required", "additionalProperties"]),
              schema["additionalProperties"] as? Bool == false,
              let properties = schema["properties"] as? [String: [String: Any]],
              let required = (schema["required"] ?? [String]()) as? [String],
              Set(required).isSubset(of: properties.keys) else { return nil }

        var fields: [Input] = []
        for name in properties.keys.sorted() {
            guard let property = properties[name],
                  Set(property.keys).isSubset(of: ["type", "description"]),
                  let type = property["type"] as? String, Input.types.contains(type) else { return nil }
            fields.append(Input(name: name, type: type,
                                description: property["description"] as? String ?? "",
                                required: required.contains(name)))
        }
        return fields
    }

    var suggestions: [String] {
        let pattern = #/\{\{\s*([a-zA-Z_][a-zA-Z0-9_-]*)\s*\}\}/#
        let fields = [tool.endpoint, tool.body] + tool.headers.map(\.value)
        let names = fields.flatMap { $0.matches(of: pattern).map { String($0.output.1) } }
        return Set(names).subtracting(inputs.map(\.name)).sorted()
    }

    func definition() throws -> HTTPTool {
        guard !usesJSON, inputs != initialInputs || tool.inputSchema != original.inputSchema else { return tool }
        var properties: [String: Any] = [:]
        for input in inputs {
            guard !input.name.isEmpty, input.name == input.name.trimmingCharacters(in: .whitespacesAndNewlines)
            else { throw ToolError("Give each input a name without leading or trailing spaces.") }
            guard properties[input.name] == nil else { throw ToolError("Input names must be unique.") }
            properties[input.name] = ["type": input.type, "description": input.description]
        }
        let schema: [String: Any] = [
            "type": "object", "properties": properties, "additionalProperties": false,
            "required": inputs.filter(\.required).map(\.name)
        ]
        var result = tool
        result.inputSchema = try ToolJSON.encode(schema, pretty: true)
        return result
    }

    mutating func switchInputMode() throws {
        if usesJSON {
            guard let fields = Self.simpleInputs(tool.inputSchema) else {
                throw ToolError("This schema uses advanced constraints. Keep editing it in JSON to preserve them.")
            }
            inputs = fields
        } else {
            tool = try definition()
            tool.inputSchema = Self.formatted(tool.inputSchema)
        }
        usesJSON.toggle()
    }

    static func formatted(_ text: String) -> String {
        (try? ToolJSON.encode(ToolJSON.decode(text, label: "Response"), pretty: true)) ?? text
    }

    func arguments(_ values: [String: String]) throws -> String {
        var arguments: [String: Any] = [:]
        for input in inputs {
            let value = values[input.name] ?? ""
            if value.isEmpty {
                if input.required { throw ToolError("Enter a value for \(input.name).") }
                continue
            }
            if input.type == "string" {
                arguments[input.name] = value
            } else {
                guard let parsed = try? ToolJSON.decode(value, label: input.name)
                else { throw ToolError("Check \(input.name). Enter a valid JSON \(input.type).") }
                arguments[input.name] = parsed
            }
        }
        return try ToolJSON.encode(arguments)
    }
}
