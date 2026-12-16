import Foundation
import SwiftUI

/// Only assistant captions are Markdown. Keep the source intact as more
/// words arrive, so a span can finish in a later playback update.
struct ReplyText: View, Equatable {
    let source: String

    private final class Box: @unchecked Sendable {
        let value: AttributedString
        init(_ value: AttributedString) { self.value = value }
    }

    private static let cache: NSCache<NSString, Box> = {
        let c = NSCache<NSString, Box>()
        c.countLimit = 128
        return c
    }()

    private static let blockRegex = #/(?m)^ {0,3}(?:#{1,6}\s|[-*+]\s|>\s|\d+\.\s|```|~~~)/#

    var body: some View {
        Text(Self.render(source))
    }

    /// Fast UTF-8 byte scan that ignores ordinary mid-word hyphens (e.g. "Caramel-2", "real-time")
    /// while catching inline Markdown markers and line-leading list/heading/blockquote syntax.
    private static func mayContainMarkdown(_ source: String) -> Bool {
        var atLineStart = true
        var leadingSpaces = 0
        var prevDigit = false
        for byte in source.utf8 {
            switch byte {
            case 0x2A, 0x5F, 0x7E, 0x60, 0x5B:  // * _ ~ ` [
                return true
            case 0x23, 0x3E:  // # >
                if atLineStart && leadingSpaces <= 3 { return true }
            case 0x2D, 0x2B:  // - + (only list/hr when at line start, NOT mid-word hyphens!)
                if atLineStart && leadingSpaces <= 3 { return true }
            case 0x2E:  // . after leading digit ("1. ")
                if atLineStart && prevDigit { return true }
            case 0x0A, 0x0D:  // \n \r
                atLineStart = true
                leadingSpaces = 0
                prevDigit = false
                continue
            case 0x20:  // space
                if atLineStart && !prevDigit {
                    leadingSpaces += 1
                    continue
                }
            case 0x30...0x39:  // 0-9
                if atLineStart && leadingSpaces <= 3 {
                    prevDigit = true
                    continue
                }
            default:
                break
            }
            atLineStart = false
            prevDigit = false
        }
        return false
    }

    static func render(_ source: String) -> AttributedString {
        guard mayContainMarkdown(source) else { return AttributedString(source) }

        let key = source as NSString
        if let hit = cache.object(forKey: key) { return hit.value }

        // While a bold phrase is playing, avoid flashing the opening **.
        // This affects only the current rendering, never the caption buffer.
        var text = source
        if text.contains("**") {
            let bold = text.ranges(of: "**")
            if let open = bold.last,
               text[open.upperBound...].first?.isWhitespace == false,
               text[..<open.lowerBound].last != "\\",
               bold.count % 2 == 1 {
                text += "**"
            }
        }

        let blocks = text.contains(blockRegex)
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: blocks ? .full : .inlineOnlyPreservingWhitespace,
            failurePolicy: .returnPartiallyParsedIfPossible
        )
        guard let parsed = try? AttributedString(markdown: text, options: options) else {
            return AttributedString(source)
        }

        // Fast path: inline-only Markdown with no links needs zero run rebuilding!
        if !blocks && !parsed.runs.contains(where: { $0.link != nil }) {
            cache.setObject(Box(parsed), forKey: key)
            return parsed
        }

        var result = AttributedString()
        var previousBlock: Int?
        for run in parsed.runs {
            var part = AttributedString(parsed[run.range])
            // A chat link may open a web page, never a local file or app URL.
            if let url = run.link, !["https", "http"].contains(url.scheme?.lowercased() ?? "") {
                part.link = nil
            }
            if let components = run.presentationIntent?.components, let block = components.first {
                let start = previousBlock != block.identity
                if start && previousBlock != nil { result += AttributedString("\n") }
                previousBlock = block.identity
                for component in components {
                    switch component.kind {
                    case .header:
                        part.inlinePresentationIntent = .stronglyEmphasized
                    case .codeBlock:
                        part.inlinePresentationIntent = .code
                    case .unorderedList where start:
                        result += AttributedString("• ")
                    case .orderedList where start:
                        for item in components {
                            if case .listItem(let ordinal) = item.kind {
                                result += AttributedString("\(ordinal). ")
                                break
                            }
                        }
                    case .blockQuote where start:
                        result += AttributedString("│ ")
                    default: break
                    }
                }
            }
            result += part
        }
        cache.setObject(Box(result), forKey: key)
        return result
    }
}
