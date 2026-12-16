import MetalKit
import SwiftUI

/// Draw only when the audio device reports a new frame or the view resizes.
/// Each draw uploads 256 signed PCM samples and 32 band levels, no textures.
struct SignalRibbon: NSViewRepresentable {
    let snapshot: VoiceWaveform
    let printer: RibbonPrinter

    func makeNSView(context: Context) -> MTKView {
        let view = TransparentView(frame: .zero, device: printer.device)
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        view.layer?.isOpaque = false
        view.clearColor = MTLClearColorMake(0, 0, 0, 0)
        view.delegate = context.coordinator
        return view
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(printer: printer, snapshot: snapshot)
    }

    func updateNSView(_ view: MTKView, context: Context) {
        context.coordinator.snapshot = snapshot
        view.needsDisplay = true
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: MTKView, context: Context) -> CGSize? {
        proposal.replacingUnspecifiedDimensions()
    }

    private final class TransparentView: MTKView {
        override var isOpaque: Bool { false }
    }

    @MainActor final class Coordinator: NSObject, MTKViewDelegate {
        let printer: RibbonPrinter
        var snapshot: VoiceWaveform

        init(printer: RibbonPrinter, snapshot: VoiceWaveform) {
            self.printer = printer
            self.snapshot = snapshot
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            view.needsDisplay = true
        }

        func draw(in view: MTKView) {
            guard let pass = view.currentRenderPassDescriptor,
                  let drawable = view.currentDrawable,
                  let command = printer.draw(snapshot, size: view.bounds.size, into: pass)
            else { return }
            command.present(drawable)
            command.commit()
        }
    }
}

/// Render the ribbon as a single point primitive per dot. The GPU computes
/// its own sample position, light, size and color for every point.
struct RibbonPrinter {
    static let shared = try? RibbonPrinter()

    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState

    private init?() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.queue = queue

        let library: MTLLibrary
        if let url = Bundle.main.url(forResource: "Ribbon", withExtension: "metallib"),
           let precompiled = try? device.makeLibrary(URL: url) {
            library = precompiled
        } else {
            library = try device.makeLibrary(source: Self.source, options: nil)
        }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "ribbonDot")
        descriptor.fragmentFunction = library.makeFunction(name: "printInk")
        descriptor.inputPrimitiveTopology = .point
        let color = descriptor.colorAttachments[0]!
        color.pixelFormat = .bgra8Unorm
        color.isBlendingEnabled = true
        color.sourceRGBBlendFactor = .one
        color.sourceAlphaBlendFactor = .one
        color.destinationRGBBlendFactor = .oneMinusSourceAlpha
        color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
    }

    func draw(_ frame: VoiceWaveform, size: CGSize, into pass: MTLRenderPassDescriptor) -> MTLCommandBuffer? {
        guard size.width > 0, size.height > 0,
              let target = pass.colorAttachments[0].texture,
              let command = queue.makeCommandBuffer(),
              let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return nil }
        let width = Float(size.width)
        let height = Float(size.height)
        let pitch: Float = width < 680 ? 3.5 : 5
        let sweep = min(width * 0.5, 850)
        var canvas = SIMD4<Float>(width, height, Float(target.width) / width, pitch)
        var audio = SIMD4<Float>(frame.rms, frame.source == .microphone ? 1 : 0,
                                 Float(frame.waveform.count), Float(frame.bands.count))
        encoder.setRenderPipelineState(pipeline)
        encoder.setVertexBytes(&canvas, length: 16, index: 0)
        encoder.setVertexBytes(&audio, length: 16, index: 1)
        // Even a silent reset binds two valid buffers for Metal validation.
        var zero: Float = 0
        if frame.waveform.isEmpty {
            encoder.setVertexBytes(&zero, length: 4, index: 2)
        } else {
            frame.waveform.withUnsafeBytes { bytes in
                encoder.setVertexBytes(bytes.baseAddress!, length: bytes.count, index: 2)
            }
        }
        if frame.bands.isEmpty {
            encoder.setVertexBytes(&zero, length: 4, index: 3)
        } else {
            frame.bands.withUnsafeBytes { bytes in
                encoder.setVertexBytes(bytes.baseAddress!, length: bytes.count, index: 3)
            }
        }
        // Skip inner columns completely occluded behind the opaque central rosette.
        let innerDisc = min(height * 0.28, sweep * 0.55)
        let startCol = max(0, Int(floor(innerDisc / pitch)) - 1)
        let totalCols = max(0, Int(ceil(sweep / pitch)) - 1)
        let countCols = max(0, totalCols - startCol)
        if countCols > 0 {
            encoder.drawPrimitives(type: .point, vertexStart: startCol * 72, vertexCount: countCols * 72)
        }
        encoder.endEncoding()
        return command
    }

    // The visible portions on either side of the rosette form one continuous
    // chronological waveform. The central two rows follow the signed signal;
    // outer strands fan out by frequency and trail it by a few sample frames.
    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct Dot {
        float4 position [[position]];
        float size [[point_size]];
        half4 ink;
        half2 rim;
    };

    float readAt(constant float *data, float count, float coordinate) {
        if (count < 1) return 0;
        float x = saturate(coordinate) * (count - 1);
        uint low = uint(x);
        return mix(data[low], data[min(low + 1, uint(count) - 1)], fract(x));
    }

    // The same eleven ink stops as the static print, in sRGB.
    constant float4 inks[] = {
        {147,116,255,0}, {187,131,255,165}, {242,125,192,244}, {255,134,84,250},
        {255,207,123,179}, {255,135,88,0}, {255,190,122,179}, {255,127,118,250},
        {251,135,158,244}, {201,161,255,165}, {152,114,239,0}
    };

    vertex Dot ribbonDot(uint id [[vertex_id]], constant float4 &canvas [[buffer(0)]],
                         constant float4 &audio [[buffer(1)]], constant float *pcm [[buffer(2)]],
                         constant float *bands [[buffer(3)]]) {
        float w = canvas.x, h = canvas.y, scale = canvas.z, pitch = canvas.w;
        float direction = (id / 36) % 2 ? 1.0 : -1.0;
        float v = float(id % 36) / 35;
        float strand = v * 2 - 1;
        float strength = pow(max(0.0, sin(M_PI_F * v)), 0.7);
        float sweep = min(w * 0.5, 850.0);
        float x = (1 + id / 72) * pitch;
        float u = x / sweep;
        float spread = pow(max(0.0, sin(M_PI_F * u)), 1.04);
        float t = u * (w < 680 ? 9.0 : 11.0) + (direction > 0 ? 1.4 : -1.6);
        float field = sin(t + v * 3.7) * (0.88 + 0.13 * cos(t * 0.8)) + cos(2*t + v) * 0.13;
        float base = spread * (field + strand * 0.165) * 0.34;

        float energy = saturate(audio.x);
        float disc = min(h * 0.36, sweep * 0.65);
        float distance = saturate((x - disc) / (sweep - disc));
        float time = 0.5 + direction * distance * 0.5;
        float ridge = exp(-10.0 * strand * strand);
        // Filter in display space. Spread each outer dot over a few more
        // neighbouring columns, keeping the leading edge of the trace crisp.
        float location = time - 0.016 * strand;
        float spacing = pitch * (0.52 + 0.55 * abs(strand)) / (sweep - disc);
        float signal = readAt(pcm, audio.z, location);
        float signedSample = 0.38 * signal;
        signedSample += 0.245 * (readAt(pcm, audio.z, location - spacing) +
                                readAt(pcm, audio.z, location + spacing));
        signedSample += 0.065 * (readAt(pcm, audio.z, location - 2 * spacing) +
                                readAt(pcm, audio.z, location + 2 * spacing));
        float spectral = readAt(bands, audio.w, 0.56 * distance + 0.44 * abs(strand));
        float tail = 1.0 - smoothstep(0.75, 1.0, distance);
        float pulse = smoothstep(0.005, 0.50, energy);
        float shape = mix(base, base * 0.18, pulse * ridge);
        shape -= signedSample * (0.072 + 0.19 * ridge) * tail * pulse;
        shape += strand * spectral * spread * energy * 0.095;
        shape = clamp(shape, -0.474, 0.474);

        float stop = (1 + direction * u) * 5 + signedSample * 0.46 * pulse * strength;
        stop = clamp(stop, 0.0, 9.999);
        float4 pigment = mix(inks[uint(stop)], inks[uint(stop)+1], fract(stop)) / 255;
        float bright = pulse * tail * (0.42 * abs(signal) + 0.58 * spectral);
        float spark = smoothstep(0.86, 1.0, ridge) * pulse * tail;
        float3 light = mix(float3(1.0,0.93,0.76), float3(0.87,0.81,1.0), audio.y);
        float3 color = mix(pigment.rgb, light, saturate(0.24 * bright + 0.62 * spark));
        float intensity = pigment.a * (0.28 + 0.65 * strength);
        intensity = saturate(intensity + (0.34 * bright + 0.24 * spark) * strength);

        float radius = pitch * (0.14 + 0.097 * strength + 0.074 * bright + 0.06 * spark) * scale;
        float halo = max(bright * ridge, spark);
        Dot dot;
        dot.position = float4(direction * x * 2 / w, -shape * 2 * min(h, w * 0.38) / h, 0, 1);
        dot.size = 2 * (radius + 0.5 + halo * 3 * scale);
        dot.ink = half4(half3(color), half(intensity));
        dot.rim = half2(half(radius / dot.size), half(halo));
        return dot;
    }

    fragment half4 printInk(Dot ink [[stage_in]], float2 uv [[point_coord]]) {
        half d = half(length(uv - 0.5));
        half aa = half(0.5 * fwidth(float(d)));
        half core = 1.0h - smoothstep(ink.rim.x - aa, ink.rim.x + aa, d);
        half halo = 0.2h * ink.rim.y * (1.0h - smoothstep(ink.rim.x, 0.50h, d));
        half alpha = max(core, halo) * ink.ink.a;
        return half4(ink.ink.rgb * alpha, alpha);
    }
    """
}
