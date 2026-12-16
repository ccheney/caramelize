import CoreAudio
import Foundation
import Observation

struct AudioDeviceOption: Identifiable, Hashable, Sendable {
    let id: AudioDeviceID
    let uid: String
    let name: String
    let hasInput: Bool
    let hasOutput: Bool
}

/// Enumerate CoreAudio input/output hardware and refresh live on hot-plug events.
@MainActor
@Observable
final class AudioDeviceCatalog {
    private(set) var inputs: [AudioDeviceOption] = []
    private(set) var outputs: [AudioDeviceOption] = []
    @ObservationIgnored private var listenerBlock: AudioObjectPropertyListenerBlock?

    init() {
        refresh()
        installListener()
    }

    deinit {
        if let block = listenerBlock {
            var address = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDevices,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            AudioObjectRemovePropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject),
                &address,
                DispatchQueue.main,
                block
            )
        }
    }

    func refresh() {
        let all = Self.enumerateDevices()
        inputs = all.filter(\.hasInput)
        outputs = all.filter(\.hasOutput)
    }

    private func installListener() {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            Task { @MainActor [weak self] in self?.refresh() }
        }
        listenerBlock = block
        AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            DispatchQueue.main,
            block
        )
    }

    nonisolated static func deviceID(forUID uid: String, input: Bool) -> AudioDeviceID? {
        guard !uid.isEmpty else { return nil }
        return enumerateDevices().first { $0.uid == uid && (input ? $0.hasInput : $0.hasOutput) }?.id
    }

    nonisolated static func enumerateDevices() -> [AudioDeviceOption] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        let sys = AudioObjectID(kAudioObjectSystemObject)
        guard AudioObjectGetPropertyDataSize(sys, &address, 0, nil, &size) == noErr, size > 0 else {
            return []
        }
        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        var ids = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(sys, &address, 0, nil, &size, &ids) == noErr else {
            return []
        }

        var result: [AudioDeviceOption] = []
        for id in ids {
            guard let uid = stringProperty(id, selector: kAudioDevicePropertyDeviceUID),
                  let name = stringProperty(id, selector: kAudioObjectPropertyName),
                  !uid.isEmpty, !name.isEmpty,
                  !name.hasPrefix("CADefaultDeviceAggregate"),
                  !uid.contains("VPIOAggregate") else {
                continue
            }
            let hasIn = channelCount(id, scope: kAudioDevicePropertyScopeInput) > 0
            let hasOut = channelCount(id, scope: kAudioDevicePropertyScopeOutput) > 0
            guard hasIn || hasOut else { continue }
            result.append(AudioDeviceOption(id: id, uid: uid, name: name, hasInput: hasIn, hasOutput: hasOut))
        }
        return result.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }

    private nonisolated static func stringProperty(_ id: AudioDeviceID, selector: AudioObjectPropertySelector) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(id, &address, 0, nil, &size, &value) == noErr,
              let cfString = value?.takeRetainedValue() else {
            return nil
        }
        return cfString as String
    }

    private nonisolated static func channelCount(_ id: AudioDeviceID, scope: AudioObjectPropertyScope) -> Int {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &address, 0, nil, &size) == noErr, size > 0 else {
            return 0
        }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(id, &address, 0, nil, &size, raw) == noErr else {
            return 0
        }
        let buffers = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
        return buffers.reduce(0) { $0 + Int($1.mNumberChannels) }
    }
}
