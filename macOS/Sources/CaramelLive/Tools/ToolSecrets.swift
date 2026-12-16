import Foundation
import Security

/// A credential is bound to its original scheme, host, port and header name.
/// Editing a destination or renaming a header requires re-entering its value.
struct StoredToolHeaders: Codable, Equatable, Sendable {
    struct Entry: Codable, Equatable, Sendable {
        let name: String
        let value: String
    }
    let origin: String
    var entries: [UUID: Entry]
}

protocol ToolSecrets: Sendable {
    func read(_ id: UUID) throws -> StoredToolHeaders?
    func write(_ headers: StoredToolHeaders?, for id: UUID) throws
}

struct KeychainToolSecrets: ToolSecrets {
    private func query(_ id: UUID) -> [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: "CaramelLive.HTTPTool.Headers",
            kSecAttrAccount as String: id.uuidString,
        ]
    }

    private func check(_ status: OSStatus) throws {
        if status != errSecSuccess {
            throw ToolError("Could not access this tool’s headers in Keychain (\(status)).")
        }
    }

    func read(_ id: UUID) throws -> StoredToolHeaders? {
        var request = query(id)
        request[kSecReturnData as String] = true
        request[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        let status = SecItemCopyMatching(request as CFDictionary, &item)
        if status == errSecItemNotFound { return nil }
        try check(status)
        guard let data = item as? Data,
              let stored = try? JSONDecoder().decode(StoredToolHeaders.self, from: data) else {
            throw ToolError("Could not read the saved headers. Enter their values again.")
        }
        return stored
    }

    func write(_ headers: StoredToolHeaders?, for id: UUID) throws {
        let request = query(id)
        guard let headers else {
            let status = SecItemDelete(request as CFDictionary)
            if status != errSecItemNotFound { try check(status) }
            return
        }
        let attributes = [kSecValueData as String: try JSONEncoder().encode(headers)]
        let status = SecItemUpdate(request as CFDictionary, attributes as CFDictionary)
        if status == errSecItemNotFound {
            var entry = request
            entry[kSecValueData as String] = attributes[kSecValueData as String]
            entry[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
            try check(SecItemAdd(entry as CFDictionary, nil))
        } else {
            try check(status)
        }
    }
}

extension HTTPTool {
    func resolvingHeaders(_ stored: StoredToolHeaders?) throws -> HTTPTool {
        var resolved = self
        for (index, header) in headers.enumerated() where header.value.isEmpty && header.hasStoredValue {
            guard let stored, let entry = stored.entries[header.id] else {
                throw ToolError("The saved header is missing from Keychain. Enter its value again.")
            }
            guard stored.origin == (try ToolRunner.origin(endpoint)),
                  entry.name.lowercased() == header.name.lowercased() else {
                throw ToolError("The destination or header name changed. Enter the header value again.")
            }
            resolved.headers[index].value = entry.value
        }
        return resolved
    }
}
