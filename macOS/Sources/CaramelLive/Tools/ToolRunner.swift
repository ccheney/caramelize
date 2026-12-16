import Foundation

/// Handles no-redirect policy plus fast, bounded chunked Data accumulation (replacing
/// byte-by-byte AsyncBytes iteration) while sharing a single ephemeral URLSession for keep-alive/TLS reuse.
private final class ToolSessionDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let maxResponse: Int
    private let lock = NSLock()
    private var transfers: [Int: Transfer] = [:]

    private final class Transfer {
        var response: HTTPURLResponse?
        var data = Data()
        var continuation: CheckedContinuation<(Data, HTTPURLResponse), Error>?
        var failed: Error?

        func finish(_ result: Result<(Data, HTTPURLResponse), Error>) {
            guard let cont = continuation else { return }
            continuation = nil
            cont.resume(with: result)
        }
    }

    init(maxResponse: Int) {
        self.maxResponse = maxResponse
    }

    func fetch(_ request: URLRequest, on session: URLSession) async throws -> (Data, HTTPURLResponse) {
        let task = session.dataTask(with: request)
        let transfer = Transfer()
        lock.withLock { transfers[task.taskIdentifier] = transfer }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                lock.withLock {
                    if let err = transfer.failed {
                        cont.resume(throwing: err)
                    } else {
                        transfer.continuation = cont
                        task.resume()
                    }
                }
            }
        } onCancel: {
            task.cancel()
        }
    }

    func urlSession(
        _ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }

    func urlSession(
        _ session: URLSession, dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            fail(dataTask, with: ToolError("Expected an HTTP response."))
            completionHandler(.cancel)
            return
        }
        guard (200...299).contains(http.statusCode) else {
            fail(dataTask, with: ToolError("The endpoint returned HTTP \(http.statusCode)."))
            completionHandler(.cancel)
            return
        }
        guard response.expectedContentLength <= Int64(maxResponse) else {
            fail(dataTask, with: ToolError("Response exceeds 1 MB."))
            completionHandler(.cancel)
            return
        }
        lock.withLock {
            if let transfer = transfers[dataTask.taskIdentifier] {
                transfer.response = http
                if response.expectedContentLength > 0 {
                    transfer.data.reserveCapacity(min(Int(response.expectedContentLength), maxResponse))
                }
            }
        }
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunk: Data) {
        let exceeded: Bool = lock.withLock {
            guard let transfer = transfers[dataTask.taskIdentifier] else { return false }
            if transfer.data.count + chunk.count > maxResponse {
                transfer.failed = ToolError("Response exceeds 1 MB.")
                return true
            }
            transfer.data.append(chunk)
            return false
        }
        if exceeded {
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let transfer: Transfer? = lock.withLock { transfers.removeValue(forKey: task.taskIdentifier) }
        guard let transfer else { return }
        if let err = transfer.failed {
            transfer.finish(.failure(err))
        } else if let error {
            transfer.finish(.failure(error))
        } else if let response = transfer.response {
            transfer.finish(.success((transfer.data, response)))
        } else {
            transfer.finish(.failure(ToolError("Expected an HTTP response.")))
        }
    }

    private func fail(_ task: URLSessionTask, with error: Error) {
        lock.withLock {
            transfers[task.taskIdentifier]?.failed = error
        }
    }
}

enum ToolRunner {
    private typealias Object = ToolJSON.Object
    private static let token = #/\{\{\s*([A-Za-z_][A-Za-z0-9_-]*)\s*\}\}/#
    private static let headerNameRegex = #/[a-zA-Z0-9!#$%&'*+.^_`|~-]+/#
    private static let unreserved = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~")
    private static let forbiddenAuthority = CharacterSet(charactersIn: "{}@%")
    private static let maxResponse = 1_048_576
    private static let sessionDelegate = ToolSessionDelegate(maxResponse: maxResponse)
    private static let sharedSession: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.urlCredentialStorage = nil
        config.urlCache = nil
        config.timeoutIntervalForRequest = 15
        config.timeoutIntervalForResource = 30
        return URLSession(configuration: config, delegate: sessionDelegate, delegateQueue: nil)
    }()

    static func origin(_ endpoint: String) throws -> String {
        guard let separator = endpoint.range(of: "://"),
              !endpoint.contains("\\"), !endpoint.contains("#"),
              !endpoint.contains(where: { $0.isWhitespace || $0.isNewline }) else {
            throw ToolError("Enter an HTTP or HTTPS URL with a fixed host and no fragment.")
        }
        let authority = endpoint[separator.upperBound...].prefix { $0 != "/" && $0 != "?" }
        let scheme = endpoint[..<separator.lowerBound].lowercased()
        guard (scheme == "http" || scheme == "https"), !authority.isEmpty,
              authority.rangeOfCharacter(from: forbiddenAuthority) == nil,
              let parts = URLComponents(string: "\(scheme)://\(authority)"),
              let host = parts.host, !host.isEmpty else {
            throw ToolError("Keep the host fixed and put credentials in the headers.")
        }
        let lowerHost = host.lowercased()
        guard lowerHost != "api.example.com" else {
            throw ToolError("Enter your API’s endpoint URL.")
        }
        let port = parts.port ?? (scheme == "https" ? 443 : 80)
        guard (1...65535).contains(port) else { throw ToolError("Enter a valid port.") }
        return "\(scheme)://\(lowerHost):\(port)"
    }

    static func validateTemplates(_ tool: HTTPTool, parameters: [String: Any]) throws {
        _ = try validateTemplatesAndParse(tool, parameters: parameters)
    }

    private static func validateTemplatesAndParse(_ tool: HTTPTool, parameters: [String: Any]) throws -> (origin: String, parsedBody: Any?) {
        let baseOrigin = try origin(tool.endpoint)
        let fields = parameters["properties"] as? Object ?? [:]
        func check(_ text: String) throws {
            for match in text.matches(of: token) where fields[String(match.1)] == nil {
                throw ToolError("Define every placeholder in Inputs before saving.")
            }
            let rest = text.replacing(token, with: "")
            if rest.contains("{{") || rest.contains("}}") {
                throw ToolError("Use double braces around each field name, such as {{vehicle_id}}.")
            }
        }

        try check(tool.endpoint)
        guard URL(string: tool.endpoint.replacing(token, with: "value"), encodingInvalidCharacters: false) != nil else {
            throw ToolError("Check the spelling and encoding of the endpoint URL.")
        }
        var names = Set<String>()
        var ids = Set<UUID>()
        for header in tool.headers {
            let name = header.name.lowercased()
            guard header.name.wholeMatch(of: headerNameRegex) != nil,
                  !["host", "content-length", "transfer-encoding", "connection"].contains(name),
                  names.insert(name).inserted, ids.insert(header.id).inserted else {
                throw ToolError("Use unique, valid HTTP header names. Host and framing headers are managed automatically.")
            }
            guard header.hasStoredValue || !header.value.isEmpty else {
                throw ToolError("Enter a value for every header or remove unused rows.")
            }
            try check(header.value)
            try checkHeader(header.value)
        }
        var parsedBody: Any?
        if !tool.body.allSatisfy(\.isWhitespace) {
            guard tool.method != "GET" else { throw ToolError("Use URL parameters for a GET request.") }
            let body = try ToolJSON.decode(tool.body, label: "Body")
            func visit(_ value: Any) throws {
                if let text = value as? String { try check(text) }
                if let array = value as? [Any] { try array.forEach(visit) }
                if let object = value as? Object { try object.values.forEach(visit) }
            }
            try visit(body)
            parsedBody = body
        }
        return (baseOrigin, parsedBody)
    }

    private static func checkHeader(_ value: String) throws {
        guard value.rangeOfCharacter(from: .controlCharacters) == nil else {
            throw ToolError("Remove control characters or newlines from the header value.")
        }
    }

    private static func render(_ template: String, _ inputs: Object, encode: Bool = false) throws -> String? {
        guard template.contains("{{") else { return template }
        var result = ""
        var cursor = template.startIndex
        for match in template.matches(of: token) {
            guard let value = inputs[String(match.1)] else { return nil }
            guard !(value is Object || value is [Any] || value is NSNull) else {
                throw ToolError("Use text, numbers or booleans for URL and header placeholders.")
            }
            let text: String
            if let string = value as? String { text = string }
            else { text = try ToolJSON.encode(value) }
            result += template[cursor..<match.range.lowerBound]
            if encode {
                guard let escaped = text.addingPercentEncoding(withAllowedCharacters: unreserved) else {
                    throw ToolError("Could not encode the URL parameter.")
                }
                result += escaped
            } else {
                result += text
            }
            cursor = match.range.upperBound
        }
        return result + template[cursor...]
    }

    private static func bodyValue(_ value: Any, _ inputs: Object) throws -> Any? {
        if let template = value as? String {
            if let match = template.wholeMatch(of: token) { return inputs[String(match.1)] }
            return try render(template, inputs)
        }
        if let object = value as? Object { return try object.compactMapValues { try bodyValue($0, inputs) } }
        if let list = value as? [Any] { return try list.compactMap { try bodyValue($0, inputs) } }
        return value
    }

    static func request(_ tool: HTTPTool, arguments: String) throws -> URLRequest {
        try buildPrepared(tool, arguments: arguments).request
    }

    private static func buildPrepared(_ tool: HTTPTool, arguments: String) throws -> (request: URLRequest, outputSchema: Object?) {
        guard tool.name.wholeMatch(of: #/[A-Za-z_][A-Za-z0-9_-]{0,63}/#) != nil else {
            throw ToolError("Use a function name starting with a letter or underscore, up to 64 letters, digits, underscores or hyphens.")
        }
        guard BuiltinTool(rawValue: tool.name) == nil else {
            throw ToolError("This name is reserved by a built-in tool. Choose a different name.")
        }
        guard !tool.description.allSatisfy(\.isWhitespace) else {
            throw ToolError("Describe when the assistant should use this tool.")
        }
        guard ["GET", "POST", "PUT", "PATCH", "DELETE"].contains(tool.method) else {
            throw ToolError("Choose a supported HTTP method.")
        }
        // Parse inputSchema, outputSchema, origin, and body ONCE per execution.
        let schema = try tool.parameters()
        let outSchema = tool.outputSchema.isEmpty ? nil : try ToolJSON.schema(tool.outputSchema, label: "Output")
        let (baseOrigin, parsedBody) = try validateTemplatesAndParse(tool, parameters: schema)

        guard let inputs = try ToolJSON.decode(arguments, label: "Arguments") as? [String: Any] else {
            throw ToolError("Arguments must be a JSON object.")
        }
        try ToolJSON.validate(inputs, against: schema, at: "Input")
        let pieces = tool.endpoint.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false)
        guard var address = try render(String(pieces[0]), inputs, encode: true) else {
            throw ToolError("Provide all fields used in the URL path.")
        }
        if pieces.count == 2 {
            let pairs = try pieces[1].split(separator: "&").compactMap { try render(String($0), inputs, encode: true) }
            if !pairs.isEmpty { address += "?" + pairs.joined(separator: "&") }
        }
        guard let url = URL(string: address, encodingInvalidCharacters: false),
              try origin(address) == baseOrigin,
              !url.pathComponents.contains(".."), !url.pathComponents.contains(".") else {
            throw ToolError("The request would change the destination or traverse a directory.")
        }
        var request = URLRequest(url: url)
        request.httpMethod = tool.method
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if tool.method != "GET" {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            let payload: Any
            if let parsedBody {
                guard let body = try bodyValue(parsedBody, inputs) else { throw ToolError("Missing request body input.") }
                payload = body
            } else {
                let bound = Set(([tool.endpoint] + tool.headers.map(\.value)).flatMap { $0.matches(of: token).map { String($0.1) } })
                payload = inputs.filter { !bound.contains($0.key) }
            }
            request.httpBody = try ToolJSON.encodeData(payload)
        }
        for header in tool.headers {
            if let value = try render(header.value, inputs) {
                try checkHeader(value)
                request.setValue(value, forHTTPHeaderField: header.name)
            }
        }
        return (request, outSchema)
    }

    static func output(_ data: Data, tool: HTTPTool) throws -> String {
        let outSchema = tool.outputSchema.isEmpty ? nil : try ToolJSON.schema(tool.outputSchema, label: "Output")
        return try formatOutput(data, responsePath: tool.responsePath, outputSchema: outSchema)
    }

    private static func formatOutput(_ data: Data, responsePath: String, outputSchema: Object?) throws -> String {
        var selected: Any
        if data.isEmpty { selected = NSNull() }
        else if let json = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) {
            selected = json
        } else if let text = String(data: data, encoding: .utf8) { selected = text }
        else { throw ToolError("Expected JSON or UTF-8 text in the response.") }

        if !responsePath.isEmpty {
            for key in responsePath.split(separator: ".") {
                let keyStr = String(key)
                if let next = (selected as? Object)?[keyStr] { selected = next }
                else if let array = selected as? [Any], let index = Int(keyStr), array.indices.contains(index) {
                    selected = array[index]
                } else {
                    throw ToolError("The response path did not match the endpoint’s response.")
                }
            }
        }
        if let outputSchema {
            selected = ToolJSON.project(selected, using: outputSchema)
            try ToolJSON.validate(selected, against: outputSchema, at: "Output")
        }
        let result = try ToolJSON.encode(selected)
        guard result.utf8.count <= 16_384 else {
            throw ToolError("Choose a narrower response path to return less than 16 KB.")
        }
        return result
    }

    // Some diagnostic endpoints reflect request headers. Keep reflected
    // credentials out of both model context and the tool tester.
    static func rejectEchoedCredentials(in result: String, tool: HTTPTool, request: URLRequest) throws {
        for header in tool.headers {
            guard let value = request.value(forHTTPHeaderField: header.name), !value.isEmpty else { continue }
            let parts = value.split(separator: " ", maxSplits: 1)
            let name = header.name.lowercased()
            let auth = ["key", "token", "auth", "cookie", "secret"].contains { name.contains($0) }
            if !auth && (value.count < 8 || header.value.contains("{{")) { continue }
            var candidates = [value]
            if auth && parts.count == 2 { candidates.append(String(parts[1])) }
            for secret in candidates {
                let escaped = try ToolJSON.encode(secret).dropFirst().dropLast()
                if result.range(of: escaped, options: .literal) != nil {
                    throw ToolError("The response contains a private header value. Narrow the output fields.")
                }
            }
        }
    }

    static func run(_ draft: HTTPTool, arguments: String, secrets: any ToolSecrets) async throws -> String {
        let stored = draft.headers.contains(where: { $0.hasStoredValue && $0.value.isEmpty })
            ? try secrets.read(draft.id) : nil
        let tool = try draft.resolvingHeaders(stored)
        let prepared = try buildPrepared(tool, arguments: arguments)
        do {
            try Task.checkCancellation()
            let (data, _) = try await sessionDelegate.fetch(prepared.request, on: sharedSession)
            let result = try formatOutput(data, responsePath: tool.responsePath, outputSchema: prepared.outputSchema)
            try rejectEchoedCredentials(in: result, tool: tool, request: prepared.request)
            return result
        } catch let error as ToolError {
            throw error
        } catch {
            try Task.checkCancellation()
            throw ToolError("Couldn’t reach the endpoint. Check the URL, connection and timeout.")
        }
    }
}
