import Foundation

struct ToolError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

struct ToolHeader: Identifiable, Codable, Equatable, Sendable {
    var id = UUID()
    var name = ""
    var value = ""
    var hasStoredValue = false

    // Header values belong exclusively in the Keychain, including when
    // someone encodes an unsaved draft.
    private enum CodingKeys: String, CodingKey { case id, name, hasStoredValue }
}

struct HTTPTool: Identifiable, Codable, Equatable, Sendable {
    var id = UUID()
    var name = ""
    var description = ""
    var enabled = true
    var method = "GET"
    var endpoint = ""
    var headers: [ToolHeader] = []
    // A credential change invalidates an in-flight tool definition without storing the secret.
    var headerRevision: UUID?
    var body = ""
    var inputSchema = #"{"type":"object","properties":{},"required":[],"additionalProperties":false}"#
    var responsePath = ""
    var outputSchema = ""
    var outputDescription = ""

    func validate() throws {
        guard name.wholeMatch(of: #/[A-Za-z_][A-Za-z0-9_-]{0,63}/#) != nil else {
            throw ToolError("Use a function name starting with a letter or underscore, up to 64 letters, digits, underscores or hyphens.")
        }
        guard BuiltinTool(rawValue: name) == nil else {
            throw ToolError("This name is reserved by a built-in tool. Choose a different name.")
        }
        guard !description.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ToolError("Describe when the assistant should use this tool.")
        }
        guard ["GET", "POST", "PUT", "PATCH", "DELETE"].contains(method) else {
            throw ToolError("Choose a supported HTTP method.")
        }
        let schema = try parameters()
        if !outputSchema.isEmpty { _ = try ToolJSON.schema(outputSchema, label: "Output") }
        try ToolRunner.validateTemplates(self, parameters: schema)
    }

    func parameters() throws -> [String: Any] {
        let schema = try ToolJSON.schema(inputSchema, label: "Input")
        guard schema["type"] as? String == "object" else {
            throw ToolError("Use an object as the input schema’s top-level type.")
        }
        return schema
    }

    /// Only semantic information is advertised to the model. Request templates,
    /// URLs and credentials remain on the device.
    func realtimeDefinition() throws -> [String: Any] {
        var purpose = description
        if !outputDescription.isEmpty { purpose += "\nReturns " + outputDescription }
        if !outputSchema.isEmpty {
            let schema = try ToolJSON.schema(outputSchema, label: "Output")
            purpose += "\nOutput schema\n" + (try ToolJSON.encode(schema))
        }
        return ["type": "function", "name": name, "description": purpose, "parameters": try parameters()]
    }

    static func inferSchema(from sample: String) throws -> String {
        let value = try ToolJSON.decode(sample, label: "Sample response")
        return try ToolJSON.encode(ToolJSON.infer(value), pretty: true)
    }
}

enum ToolJSON {
    typealias Object = [String: Any]

    static func decode(_ text: String, label: String) throws -> Any {
        guard let value = try? JSONSerialization.jsonObject(with: Data(text.utf8), options: [.fragmentsAllowed]) else {
            throw ToolError("\(label) must be valid JSON.")
        }
        return value
    }

    private static let allowedTypes: Set<String> = [
        "object", "array", "number", "integer", "boolean", "string", "null",
    ]

    static func encodeData(_ value: Any, pretty: Bool = false) throws -> Data {
        var options: JSONSerialization.WritingOptions = [.fragmentsAllowed, .sortedKeys, .withoutEscapingSlashes]
        if pretty { options.insert(.prettyPrinted) }
        return try JSONSerialization.data(withJSONObject: value, options: options)
    }

    static func encode(_ value: Any, pretty: Bool = false) throws -> String {
        String(decoding: try encodeData(value, pretty: pretty), as: UTF8.self)
    }

    static func schema(_ text: String, label: String) throws -> Object {
        guard let object = try decode(text, label: "\(label) schema") as? Object else {
            throw ToolError("\(label) schema must be a JSON object.")
        }
        try checkSchema(object, label: label)
        return object
    }

    private static func checkSchema(_ schema: Object, label: String) throws {
        if let value = schema["type"] {
            if let single = value as? String {
                guard allowedTypes.contains(single) else {
                    throw ToolError("Check the JSON type in \(label).")
                }
            } else if let types = value as? [String], !types.isEmpty, types.allSatisfy(allowedTypes.contains) {
                // valid union type
            } else {
                throw ToolError("Check the JSON type in \(label).")
            }
        }
        if let required = schema["required"], !(required is [String]) {
            throw ToolError("Use a list of property names for required in \(label).")
        }
        if let properties = schema["properties"] {
            guard let fields = properties as? [String: Object] else {
                throw ToolError("Each property of \(label) needs a schema object.")
            }
            for (name, field) in fields { try checkSchema(field, label: label + "." + name) }
        }
        if let items = schema["items"] as? Object { try checkSchema(items, label: label + "[]") }
    }

    private static func kind(_ value: Any) -> String {
        switch value {
        case is NSNull: return "null"
        case is Object: return "object"
        case is [Any]: return "array"
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() { return "boolean" }
            return number.doubleValue.rounded() == number.doubleValue ? "integer" : "number"
        default: return "string"
        }
    }

    static func infer(_ value: Any) -> Object {
        if let object = value as? Object {
            return ["type": "object", "properties": object.mapValues(infer)]
        }
        if let array = value as? [Any] {
            return ["type": "array", "items": array.first.map(infer) ?? [:]]
        }
        // A later sample might have a fractional value or replace a null.
        let valueKind = kind(value)
        switch valueKind {
        case "integer": return ["type": "number"]
        case "null": return [:]
        default: return ["type": valueKind]
        }
    }

    // An explicit output shape doubles as a field allowlist, recursively.
    static func project(_ value: Any, using schema: Object) -> Any {
        if let fields = schema["properties"] as? [String: Object], !fields.isEmpty,
           let object = value as? Object {
            var result: Object = [:]
            for (key, field) in fields {
                if let item = object[key] { result[key] = project(item, using: field) }
            }
            return result
        }
        if let item = schema["items"] as? Object, let array = value as? [Any] {
            return array.map { project($0, using: item) }
        }
        return value
    }

    /// Keep the complete JSON schema for the model. Enforce common value and
    /// shape constraints locally before making a request or returning a result.
    static func validate(_ value: Any, against schema: Object, at path: String) throws {
        let types = schema["type"] as? [String] ?? (schema["type"] as? String).map { [$0] } ?? []
        let actual = kind(value)
        if !types.isEmpty && !types.contains(actual) && !(types.contains("number") && actual == "integer") {
            throw ToolError("\(path) must be of type \(types.joined(separator: " or ")).")
        }
        if let choices = schema["enum"] as? [Any] {
            let matched: Bool
            if let str = value as? String {
                matched = choices.contains { ($0 as? String) == str }
            } else if let num = value as? NSNumber {
                matched = choices.contains {
                    guard let c = $0 as? NSNumber else { return false }
                    return CFGetTypeID(c) == CFGetTypeID(num) && c == num
                }
            } else {
                let encoded = try encode(value)
                matched = choices.contains { (try? encode($0)) == encoded }
            }
            guard matched else {
                throw ToolError("\(path) must match one of the allowed values.")
            }
        }
        if let object = value as? Object {
            let properties = schema["properties"] as? [String: Object] ?? [:]
            for name in schema["required"] as? [String] ?? [] where object[name] == nil {
                throw ToolError("\(path).\(name) is required.")
            }
            for (name, item) in object {
                if let field = properties[name] ?? schema["additionalProperties"] as? Object {
                    try validate(item, against: field, at: path + "." + name)
                } else if schema["additionalProperties"] as? Bool == false {
                    throw ToolError("\(path) has an unexpected property.")
                }
            }
        } else if let array = value as? [Any], let itemSchema = schema["items"] as? Object {
            for (index, item) in array.enumerated() {
                try validate(item, against: itemSchema, at: "\(path)[\(index)]")
            }
        } else if let number = value as? NSNumber, actual != "boolean" {
            if let min = schema["minimum"] as? Double, number.doubleValue < min {
                throw ToolError("\(path) must be at least \(min).")
            }
            if let max = schema["maximum"] as? Double, number.doubleValue > max {
                throw ToolError("\(path) must be at most \(max).")
            }
        } else if let string = value as? String {
            let minLen = schema["minLength"] as? Int
            let maxLen = schema["maxLength"] as? Int
            if minLen != nil || maxLen != nil {
                let len = string.count
                if let minLen, len < minLen { throw ToolError("\(path) is too short.") }
                if let maxLen, len > maxLen { throw ToolError("\(path) is too long.") }
            }
        }
    }
}
