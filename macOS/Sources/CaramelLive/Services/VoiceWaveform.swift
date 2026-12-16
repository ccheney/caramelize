import Accelerate
import Foundation

/// A display frame, never a copy of queued speech. All magnitudes are 0...1,
/// except the time-domain trace which preserves the PCM's sign.
struct VoiceWaveform: Equatable, Sendable {
    enum Source: Sendable { case idle, microphone, playback }

    let waveform: [Float]
    let bands: [Float]
    let rms: Float
    let source: Source

    static let silent = VoiceWaveform(waveform: .init(repeating: 0, count: 256),
                                      bands: .init(repeating: 0, count: 32), rms: 0, source: .idle)
}

/// Used only on the device's serial queue, never inside the audio tap. The
/// rolling 42.7 ms window crosses packet boundaries without peeking ahead.
final class VoiceWaveformMeter {
    /// Doubling the FFT size for 48 kHz playback preserves both the time
    /// window and the 23.4375 Hz bin spacing of the 24 kHz microphone.
    private struct Window {
        let exponent: vDSP_Length
        let hop: Int
        let weights: [Float]

        init(rate: Int, exponent: vDSP_Length) {
            self.exponent = exponent
            hop = rate / 30
            let size = 1 << exponent
            weights = (0..<size).map { i in
                0.5 - 0.5 * cos(2 * .pi * Float(i) / Float(size))
            }
        }
    }

    private static let mic = Window(rate: VoicePCM.microphoneRate, exponent: 10)
    private static let speaker = Window(rate: VoicePCM.playbackRate, exponent: 11)
    private static let inv32768: Float = 1.0 / 32768.0
    private var window: Window { source == .playback ? Self.speaker : Self.mic }
    private let fft = vDSP_create_fftsetup(speaker.exponent, FFTRadix(kFFTRadix2))
    // Share each FFT bin between adjacent bands on a log-frequency axis.
    private let bins: [(index: Int, weight: Float)] = (1...409).map { bin in
        let frequency = Float(bin * VoicePCM.playbackRate) / Float(speaker.weights.count)
        let center = max(0, 31 * log(frequency / 70) / log(Float(9_600) / 70))
        let index = min(Int(center), 30)
        return (index, min(1, center - Float(index)))
    }
    private var history = [Float](repeating: 0, count: speaker.weights.count)
    private var linear = [Float](repeating: 0, count: speaker.weights.count)
    private var windowed = [Float](repeating: 0, count: speaker.weights.count)
    private var splitReal = [Float](repeating: 0, count: speaker.weights.count / 2)
    private var splitImag = [Float](repeating: 0, count: speaker.weights.count / 2)
    private var mags = [Float](repeating: 0, count: speaker.weights.count / 2)
    private var cursor = 0
    private var untilNext = 1
    private var source = VoiceWaveform.Source.idle
    private var previous = VoiceWaveform.silent

    deinit {
        if let fft { vDSP_destroy_fftsetup(fft) }
    }

    func reset() {
        source = .idle
        previous = .silent
        cursor = 0
        untilNext = 1
        vDSP_vclr(&history, 1, vDSP_Length(history.count))
    }

    func microphone(_ pcm: Data) -> VoiceWaveform? {
        append(pcm, frames: 0..<(pcm.count / 2), source: .microphone)
        return snapshot()
    }

    /// Intersect this packet with the interval the playback clock just crossed.
    func playback(_ pcm: Data, start: Int, heard: Range<Int>) {
        let lower = max(0, heard.lowerBound - start)
        let upper = min(pcm.count / 2, heard.upperBound - start)
        guard lower < upper else { return }
        append(pcm, frames: lower..<upper, source: .playback)
    }

    private func append(_ data: Data, frames: Range<Int>, source next: VoiceWaveform.Source) {
        guard !frames.isEmpty else { return }
        if next != source {
            if source != .idle { reset() }
            source = next
        }
        untilNext -= frames.count
        let count = window.weights.count
        let slice = frames.suffix(count)
        let total = slice.count
        data.withUnsafeBytes { buffer in
            guard let base = buffer.baseAddress else { return }
            let startPtr = base.advanced(by: slice.lowerBound * 2)
            if Int(bitPattern: startPtr) & 1 == 0 {
                // Vectorized ring-buffer copy in at most two contiguous vDSP segments.
                let src = startPtr.assumingMemoryBound(to: Int16.self)
                let firstPart = min(total, count - cursor)
                var scale = Self.inv32768
                history.withUnsafeMutableBufferPointer { hist in
                    let dst0 = hist.baseAddress!.advanced(by: cursor)
                    vDSP_vflt16(src, 1, dst0, 1, vDSP_Length(firstPart))
                    vDSP_vsmul(dst0, 1, &scale, dst0, 1, vDSP_Length(firstPart))
                    let secondPart = total - firstPart
                    if secondPart > 0 {
                        let dst1 = hist.baseAddress!
                        vDSP_vflt16(src.advanced(by: firstPart), 1, dst1, 1, vDSP_Length(secondPart))
                        vDSP_vsmul(dst1, 1, &scale, dst1, 1, vDSP_Length(secondPart))
                    }
                }
                cursor = (cursor + total) & (count - 1)
            } else {
                for i in slice {
                    let raw = buffer.loadUnaligned(fromByteOffset: i * 2, as: Int16.self)
                    history[cursor] = Float(Int16(littleEndian: raw)) * Self.inv32768
                    cursor = (cursor + 1) & (count - 1)
                }
            }
        }
    }

    /// At most one frame per callback, averaging 30 Hz on the audio clock.
    func snapshot() -> VoiceWaveform? {
        guard untilNext <= 0 else { return nil }
        let window = self.window
        let count = window.weights.count
        let half = count / 2
        untilNext = window.hop + untilNext % window.hop

        // Two-segment ring unwrap + vectorized DC removal, RMS, and peak via vDSP.
        var mean: Float = 0
        vDSP_meanv(history, 1, &mean, vDSP_Length(count))
        var negMean = -mean
        let tailLen = count - cursor
        history.withUnsafeBufferPointer { hist in
            linear.withUnsafeMutableBufferPointer { dst in
                vDSP_vsadd(hist.baseAddress!.advanced(by: cursor), 1, &negMean, dst.baseAddress!, 1, vDSP_Length(tailLen))
                if cursor > 0 {
                    vDSP_vsadd(hist.baseAddress!, 1, &negMean, dst.baseAddress!.advanced(by: tailLen), 1, vDSP_Length(cursor))
                }
            }
        }

        var rms: Float = 0
        var peak: Float = 0
        vDSP_rmsqv(linear, 1, &rms, vDSP_Length(count))
        vDSP_maxmgv(linear, 1, &peak, vDSP_Length(count))

        let floor: Float = source == .microphone ? 0.004 : 0.0008
        let envelope = min(1, sqrt(max(0, rms - floor) * 5))
        let level = smooth(previous.rms, envelope)
        if level < 0.005 && envelope == 0 {
            previous = .silent
            return .silent
        }

        // Trigger near a rising zero crossing to steady voiced vowels. Average
        // the latest ~21 ms into the same 256 points for either source.
        var start = half
        let searchMin = count * 5 / 16
        var idx = start
        while idx >= searchMin {
            if linear[idx - 1] <= 0 && linear[idx] > 0 {
                start = idx
                break
            }
            idx -= 1
        }
        let gain = envelope == 0 ? 0 : min(14, 0.98 / max(peak, 0.001))
        var trace = [Float](repeating: 0, count: 256)
        let stride = count / (2 * 256)
        let invStrideGain = gain / Float(stride)
        linear.withUnsafeBufferPointer { lin in
            let base = lin.baseAddress!
            if stride == 2 {
                for i in 0..<256 {
                    let o = start + i * 2
                    trace[i] = (base[o] + base[o + 1]) * invStrideGain
                }
            } else if stride == 4 {
                for i in 0..<256 {
                    let o = start + i * 4
                    trace[i] = (base[o] + base[o + 1] + base[o + 2] + base[o + 3]) * invStrideGain
                }
            } else {
                for i in 0..<256 {
                    let offset = start + i * stride
                    var sum: Float = 0
                    for j in 0..<stride { sum += base[offset + j] }
                    trace[i] = sum * invStrideGain
                }
            }
        }

        var energies = [Float](repeating: 0, count: 32)
        if envelope > 0, let fft {
            // Apply Hann window + real-to-complex FFT (vDSP_fft_zrip, ~2x faster than complex FFT).
            vDSP_vmul(linear, 1, window.weights, 1, &windowed, 1, vDSP_Length(count))
            windowed.withUnsafeBytes { raw in
                let complexPtr = raw.baseAddress!.assumingMemoryBound(to: DSPComplex.self)
                splitReal.withUnsafeMutableBufferPointer { r in
                    splitImag.withUnsafeMutableBufferPointer { im in
                        var split = DSPSplitComplex(realp: r.baseAddress!, imagp: im.baseAddress!)
                        vDSP_ctoz(complexPtr, 2, &split, 1, vDSP_Length(half))
                        vDSP_fft_zrip(fft, &split, 1, window.exponent, FFTDirection(FFT_FORWARD))
                        // Squared magnitude for bins 0..<half (vDSP_fft_zrip scales by 2x).
                        vDSP_zvmags(&split, 1, &mags, 1, vDSP_Length(410))
                    }
                }
            }
            for (offset, bin) in bins.enumerated() {
                let energy = mags[offset + 1]
                energies[bin.index] += energy * (1 - bin.weight)
                energies[bin.index + 1] += energy * bin.weight
            }
        }
        // Account for vDSP_fft_zrip's 2x scaling (4x in squared magnitude -> divide sqrt by 2*count).
        let invNorm: Float = 1.0 / Float(2 * count)
        for i in 0..<32 {
            let amplitude = sqrt(energies[i]) * invNorm
            energies[i] = smooth(previous.bands[i], min(1, sqrt(amplitude * 20)))
        }
        previous = VoiceWaveform(waveform: trace, bands: energies, rms: level, source: source)
        return previous
    }

    private func smooth(_ before: Float, _ next: Float) -> Float {
        before + (next - before) * (next > before ? 0.8 : 0.3)
    }
}
