import SwiftUI

/// A small, static print for the title bar and speaker picker.
struct VoiceMark: View {
    let male: Bool

    var body: some View {
        Image(decorative: male ? VoicePrint.violetMark : VoicePrint.peachMark, scale: 2)
            .resizable()
            .interpolation(.high)
            .aspectRatio(1, contentMode: .fit)
            .accessibilityHidden(true)
    }
}

/// Keep one cached rosette above the dynamic halftone field. The setup
/// screen and Reduce Motion use a still print without subscribing to audio.
struct VoiceArtwork: View, Equatable {
    let waveform: VoiceWaveform?
    let level: Double
    let male: Bool

    init(waveform: VoiceWaveform?, male: Bool) {
        self.waveform = waveform
        self.level = Double(waveform?.rms ?? 0)
        self.male = male
    }

    init(level: Double, male: Bool) {
        self.waveform = nil
        self.level = level
        self.male = male
    }

    static func warmUp() {
        Task.detached(priority: .utility) {
            _ = VoicePrint.peachDisc
            _ = VoicePrint.peachMark
            _ = VoicePrint.violetDisc
            _ = VoicePrint.violetMark
            _ = RibbonPrinter.shared
        }
    }

    var body: some View {
        ZStack {
            if let waveform, let printer = RibbonPrinter.shared {
                SignalRibbon(snapshot: waveform, printer: printer)
            } else {
                VoiceWaves().equatable()
            }
            Image(decorative: male ? VoicePrint.violetDisc : VoicePrint.peachDisc, scale: 2)
                .resizable()
                .interpolation(.high)
                .aspectRatio(1, contentMode: .fit)
                .scaleEffect(0.76 * (1 + 0.065 * level))
                .rotationEffect(.degrees(4 * level))
                .animation(waveform == nil ? nil : .easeOut(duration: 0.065), value: level)
        }
        .clipped()
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

/// Static fallback for Macs without a Metal device.
private struct VoiceWaves: View, Equatable {
    var body: some View {
        Canvas(rendersAsynchronously: true) { context, size in
            guard size.width > 0, size.height > 0 else { return }
            let center = CGPoint(x: size.width / 2, y: size.height / 2)
            drawWaves(in: &context, size: size, center: center)
        }
    }

    private static let tones: [UInt32] = [
        0x9374ff00, 0xbb83ffa5, 0xf27dc0f4, 0xff8654fa, 0xffcf7bb3, 0xff875800,
        0xffbe7ab3, 0xff7f76fa, 0xfb879ef4, 0xc9a1ffa5, 0x9872ef00,
    ]
    private static let ink = Gradient(colors: tones.map { rgba in
        let red = Double(rgba >> 24) / 255
        let green = Double(rgba >> 16 & 255) / 255
        let blue = Double(rgba >> 8 & 255) / 255
        return Color(.sRGB, red: red, green: green, blue: blue, opacity: Double(rgba & 255) / 255)
    })

    private func drawWaves(in context: inout GraphicsContext, size: CGSize, center: CGPoint) {
        let pitch = size.width < 680 ? 3.5 : 5.0
        let sweep = min(center.x, 850)
        let amplitude = min(size.height, size.width * 0.38) * 0.34
        let gradient = GraphicsContext.Shading.linearGradient(
            Self.ink, startPoint: CGPoint(x: center.x - sweep, y: center.y),
            endPoint: CGPoint(x: center.x + sweep, y: center.y)
        )

        struct Column {
            let x, height, sinPos, cosPos, sin2Pos, cos2Pos, modulation: Double
        }
        let innerDisc = min(size.height * 0.28, sweep * 0.55)
        let firstDx = max(pitch, floor(innerDisc / pitch) * pitch)
        var columns: [Column] = []
        columns.reserveCapacity(Int((sweep - firstDx) / pitch) * 2 + 4)
        for dx in stride(from: firstDx, to: sweep, by: pitch) {
            let u = dx / sweep
            let height = amplitude * pow(sin(.pi * u), 1.04)
            for direction in [-1.0, 1.0] {
                let t = u * (size.width < 680 ? 9 : 11) + (direction > 0 ? 1.4 : -1.6)
                columns.append(Column(x: center.x + direction * dx, height: height,
                                      sinPos: sin(t), cosPos: cos(t),
                                      sin2Pos: sin(2 * t), cos2Pos: cos(2 * t),
                                      modulation: 0.88 + 0.13 * cos(t * 0.8)))
            }
        }

        // Each row of halftone dots uses one gradient fill.
        for row in 0..<36 {
            let v = Double(row) / 35
            let strength = pow(sin(.pi * v), 0.7)
            let r = pitch * (0.14 + 0.097 * strength)
            let d = 2 * r
            let sinV37 = sin(v * 3.7), cosV37 = cos(v * 3.7)
            let sinV = sin(v), cosV = cos(v)
            let vBias = (v - 0.5) * 0.33
            var dots = Path()
            for c in columns {
                let wave = (c.sinPos * cosV37 + c.cosPos * sinV37) * c.modulation
                    + (c.cos2Pos * cosV - c.sin2Pos * sinV) * 0.13
                let y = center.y + c.height * (wave + vBias)
                dots.addEllipse(in: CGRect(x: c.x - r, y: y - r, width: d, height: d))
            }
            context.opacity = 0.28 + 0.65 * strength
            context.fill(dots, with: gradient)
        }
        context.opacity = 1
    }
}

/// Each speaker's rings and paper grain are printed once, never per audio frame.
private enum VoicePrint {
    // Precompute unit-circle and harmonic trig tables once (replaces 228k trig calls with angle-addition).
    private struct TrigTable {
        let cosT: [Double]
        let sinT: [Double]
        let sin14: [Double]
        let cos14: [Double]
        let cos5: [Double]
        let sin5: [Double]

        init(steps: Int = 360) {
            let n = steps + 1
            var cT = [Double](repeating: 0, count: n)
            var sT = [Double](repeating: 0, count: n)
            var s14 = [Double](repeating: 0, count: n)
            var c14 = [Double](repeating: 0, count: n)
            var c5 = [Double](repeating: 0, count: n)
            var s5 = [Double](repeating: 0, count: n)
            let step = 2.0 * Double.pi / Double(steps)
            for i in 0...steps {
                let t = Double(i) * step
                cT[i] = cos(t)
                sT[i] = sin(t)
                s14[i] = sin(14.0 * t)
                c14[i] = cos(14.0 * t)
                c5[i] = cos(5.0 * t)
                s5[i] = sin(5.0 * t)
            }
            cosT = cT; sinT = sT; sin14 = s14; cos14 = c14; cos5 = c5; sin5 = s5
        }
    }

    private static let steps = 360
    private static let trig = TrigTable(steps: steps)
    static let peachMark = make(male: false, small: true)
    static let violetMark = make(male: true, small: true)
    static let peachDisc = make(male: false)
    static let violetDisc = make(male: true)

    static func make(male: Bool, small: Bool = false) -> CGImage {
        let palette = male
            ? [0xc5b1ff, 0x7c60d2, 0x513a89, 0xffa1b4, 0xffcf8f, 0xf47857, 0x602d58]
            : [0xffb891, 0xff734e, 0xae395b, 0xff97ac, 0xffd291, 0xfc713f, 0x6b2f44]
        let side = small ? 112 : 640
        let radius = Double(side) / 2
        let info = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
        let ctx = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8,
                            bytesPerRow: 4 * side, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: info)!
        ctx.translateBy(x: radius, y: radius)
        ctx.scaleBy(x: radius, y: -radius)
        let tbl = trig
        let steps = Self.steps
        var pts = [CGPoint](repeating: .zero, count: steps + 1)

        func trace(_ rBase: Double, _ ripple: Double, _ phase: Double) {
            let cosP = cos(phase)
            let sinP = sin(phase)
            // Angle-addition identities match sin(14t+phase) & cos(5t-phase) with zero per-vertex trig!
            for i in 0...steps {
                let s14 = tbl.sin14[i] * cosP + tbl.cos14[i] * sinP
                let c5 = tbl.cos5[i] * cosP + tbl.sin5[i] * sinP
                let r = rBase + ripple * (s14 + 0.18 * c5)
                pts[i] = CGPoint(x: tbl.cosT[i] * r, y: tbl.sinT[i] * r)
            }
            ctx.addLines(between: pts)
            ctx.closePath()
        }

        func ring(_ rBase: Double, _ ripple: Double, _ phase: Double, _ color: Int, alpha: Double = 1) {
            ctx.setFillColor(red: Double(color >> 16) / 255, green: Double(color >> 8 & 255) / 255,
                             blue: Double(color & 255) / 255, alpha: alpha)
            if ripple == 0 {
                ctx.fillEllipse(in: CGRect(x: -rBase, y: -rBase, width: 2 * rBase, height: 2 * rBase))
                return
            }
            trace(rBase, ripple, phase)
            ctx.fillPath()
        }

        if small {
            ring(0.92, 0.060, 1, palette[1])
            ring(0.71, 0.052, 0.45, palette[0])
            ring(0.49, 0.040, 0, palette[2])
            ring(0.29, 0, 0, palette[4])
        } else {
            ctx.setLineWidth(0.004)
            for (index, color) in palette.enumerated() {
                let r = 0.95 - Double(index) * 0.107
                let phase = 1.2 - Double(index) * 0.82
                let ripple = 0.038 - Double(index) * 0.002
                ring(r, ripple, phase, color)
                // Stroke the 5 narrow grooves in one pass instead of 10 full-disc overpaint fills.
                ctx.setStrokeColor(red: 0x40 / 255.0, green: 0x14 / 255.0, blue: 0x25 / 255.0, alpha: 0.145)
                for groove in 1...5 {
                    let offset = r - Double(groove) * 0.016 - 0.002
                    let shift = phase - Double(groove) * 0.11
                    trace(offset, ripple, shift)
                }
                ctx.strokePath()
            }
            ring(0.294, 0, 0, 0xffdfb3)
            ring(0.266, 0, 0, 0x241c20)
            ctx.setLineWidth(0.032)
            ctx.setLineCap(.round)
            ctx.setStrokeColor(red: 1, green: 233.0 / 255, blue: 203.0 / 255, alpha: 1)
            for (index, height) in [0.033, 0.088, 0.142, 0.076, 0.03].enumerated() {
                let x = Double(index - 2) * 0.071
                ctx.move(to: CGPoint(x: x, y: -height))
                ctx.addLine(to: CGPoint(x: x, y: height))
                ctx.strokePath()
            }
        }
        // Deterministic monochrome noise. Clamp to alpha to keep the
        // anti-aliased edge premultiplied and the surrounding pixels clear.
        let pixels = ctx.data!.assumingMemoryBound(to: UInt8.self)
        let totalBytes = side * side * 4
        var seed: UInt32 = 697
        var i = 0
        while i < totalBytes {
            let alpha = Int(pixels[i + 3])
            if alpha > 0 {
                seed = 1664525 &* seed &+ 1013904223
                let speck = Int(seed >> 16) % 53 - 26
                let r = Int(pixels[i]) + speck
                let g = Int(pixels[i + 1]) + speck
                let b = Int(pixels[i + 2]) + speck
                pixels[i] = UInt8(r < 0 ? 0 : (r >= alpha ? alpha : r))
                pixels[i + 1] = UInt8(g < 0 ? 0 : (g >= alpha ? alpha : g))
                pixels[i + 2] = UInt8(b < 0 ? 0 : (b >= alpha ? alpha : b))
            }
            i += 4
        }
        return ctx.makeImage()!
    }
}
