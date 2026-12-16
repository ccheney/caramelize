import SwiftUI
import CoreText
import Synchronization

extension Color {
    private init(rgb value: Int) {
        self.init(.sRGB, red: Double(value >> 16) / 255, green: Double((value >> 8) & 255) / 255,
                  blue: Double(value & 255) / 255, opacity: 1)
    }

    static let ink = Color(rgb: 0xFCF6EE)
    static let paper = Color(rgb: 0x181717)
    static let panel = Color(rgb: 0x242323)
    static let controlFill = Color(rgb: 0x302E2E)
    static let peach = Color(rgb: 0xFFAE79)
    static let muted = Color(rgb: 0xB7B1AD)
    static let lavender = Color(rgb: 0xC9A7FF)
    static let hairline = Color.white.opacity(0.10)
    static let jade = Color(rgb: 0x8BD5AC)
    static let coral = Color(rgb: 0xFF9589)
}

extension Font {
    private static let displayCache = Mutex<[CGFloat: Font]>([:])

    static func dm(_ size: CGFloat, _ weight: Font.Weight = .regular) -> Font {
        .custom("DMSans9pt-Regular", fixedSize: size).weight(weight)
    }

    static func display(_ size: CGFloat) -> Font {
        displayCache.withLock { cache in
            if let cached = cache[size] { return cached }
            let face = CTFontCreateWithName("Fraunces-9ptBlack" as CFString, size, nil)
            // Fraunces' weight, optical size and softness axes match the playground.
            let axes: [Int: Double] = [0x77676874: 420, 0x6F70737A: 70, 0x534F4654: 40]
            let descriptor = CTFontDescriptorCreateCopyWithAttributes(
                CTFontCopyFontDescriptor(face), [kCTFontVariationAttribute: axes] as CFDictionary
            )
            let font = Font(CTFontCreateWithFontDescriptor(descriptor, size, nil))
            cache[size] = font
            return font
        }
    }
}

func loadBundledFonts() {
    for name in ["dm-sans", "fraunces"] {
        if let url = Bundle.main.url(forResource: name, withExtension: "ttf") {
            CTFontManagerRegisterFontsForURL(url as CFURL, .process, nil)
        }
    }
}

struct StudioButton: ButtonStyle {
    var primary = false
    var danger = false
    var compact = false
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.dm(compact ? 13 : 15, .semibold))
            .foregroundStyle(danger ? Color.coral : primary ? .paper : .ink)
            .padding(.horizontal, compact ? 12 : 17)
            .frame(minHeight: compact ? 34 : 46)
            .background(danger ? Color.coral.opacity(0.11) : primary ? .peach : .controlFill,
                        in: RoundedRectangle(cornerRadius: compact ? 10 : 13))
            .overlay(RoundedRectangle(cornerRadius: compact ? 10 : 13)
                .stroke(danger ? Color.coral.opacity(0.20) : Color.hairline))
            .contentShape(Rectangle())
            .opacity(enabled ? (configuration.isPressed ? 0.7 : 1) : 0.42)
    }
}

extension View {
    func studioPanel(radius: CGFloat = 23) -> some View {
        self.background(Color.panel, in: RoundedRectangle(cornerRadius: radius))
            .overlay(RoundedRectangle(cornerRadius: radius).stroke(Color.hairline))
    }
}
