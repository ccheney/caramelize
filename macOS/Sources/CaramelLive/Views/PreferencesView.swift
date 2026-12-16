import SwiftUI

struct PreferencesView: View {
    let model: Assistant
    @State private var draft: SystemPrompt?
    @State private var saved = false
    @State private var previewing = false
    @State private var previewMode = PreviewMode.spoken
    @State private var saveError: String?

    private enum PreviewMode: Hashable { case spoken, selection, afterTool }

    private var value: SystemPrompt { draft ?? model.prompt }
    private var changed: Bool { value != model.prompt }

    private var prompt: Binding<SystemPrompt> {
        Binding(get: { value }, set: {
            draft = $0
            saved = false
            saveError = nil
        })
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                HStack(spacing: 16) {
                    Text("Settings").font(.display(39)).tracking(-1)
                    Spacer()
                    if let saveError {
                        Text(saveError).foregroundStyle(Color.coral)
                    } else if saved && !changed {
                        Label("Saved", systemImage: "checkmark").foregroundStyle(Color.jade)
                    }
                    if changed {
                        Button("Revert") { draft = nil; saveError = nil }
                            .buttonStyle(.plain).foregroundStyle(Color.muted)
                    }
                    Button("Save prompt", action: save)
                        .buttonStyle(StudioButton(primary: true, compact: true))
                        .disabled(!changed)
                        .keyboardShortcut("s", modifiers: .command)
                }
                HStack(alignment: .top, spacing: 20) {
                    VStack(alignment: .leading, spacing: 16) {
                        localModels
                        audioSettings
                    }
                    .frame(width: 308)
                    VStack(alignment: .leading, spacing: 16) {
                        HStack {
                            Label("System prompt", systemImage: "text.alignleft")
                                .font(.dm(18, .semibold))
                            Spacer()
                            Picker("Prompt view", selection: $previewing) {
                                Text("Edit").tag(false)
                                Text("Preview").tag(true)
                            }
                            .labelsHidden().pickerStyle(.segmented).controlSize(.regular).frame(width: 162)
                        }
                        if previewing {
                            Picker("Preview turn", selection: $previewMode) {
                                Text("Spoken reply").tag(PreviewMode.spoken)
                                Text("Tool selection").tag(PreviewMode.selection)
                                Text("After a tool").tag(PreviewMode.afterTool)
                            }
                            .labelsHidden().pickerStyle(.segmented).controlSize(.regular)
                            if previewMode == .selection {
                                ToolSelectionPreview(model: model, prompt: value)
                            } else {
                                PromptText(content: value.text(afterTool: previewMode == .afterTool))
                            }
                        } else {
                            editor("Spoken reply", "person.wave.2", .peach, prompt.instructions, height: 90)
                            editor("When to use tools", "wrench.and.screwdriver", .jade, prompt.toolSelection, height: 90)
                            editor("After a tool returns", "arrow.turn.down.right", .jade, prompt.toolResults, height: 90)
                            HStack {
                                Button("Restore defaults") { prompt.wrappedValue = .defaults }
                                    .buttonStyle(.plain).foregroundStyle(Color.peach)
                                    .disabled(value == .defaults)
                                Spacer()
                                Text("Saves apply to the next reply.").foregroundStyle(Color.muted)
                            }
                            .font(.dm(13))
                        }
                    }
                    .padding(22).frame(maxWidth: .infinity, alignment: .leading).studioPanel()
                }
            }
            .frame(maxWidth: 1050)
            .padding(.top, 20).padding(.horizontal, 32).padding(.bottom, 24)
            .frame(maxWidth: .infinity)
        }
        .font(.dm(14)).foregroundStyle(Color.ink).tint(Color.peach)
    }

    private func editor(_ label: String, _ icon: String, _ color: Color,
                        _ text: Binding<String>, height: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Label(label, systemImage: icon).font(.dm(14, .semibold)).foregroundStyle(color)
            TextEditor(text: text)
                .accessibilityLabel(label)
                .font(.dm(15)).lineSpacing(2)
                .scrollContentBackground(.hidden)
                .padding(.vertical, 9).padding(.horizontal, 7)
                .frame(height: height)
                .background(Color.paper.opacity(0.85), in: RoundedRectangle(cornerRadius: 11))
        }
    }

    private var localModels: some View {
        VStack(alignment: .leading, spacing: 16) {
            Label("On this Mac", systemImage: "laptopcomputer").font(.dm(18, .semibold))
            Divider()
            component("mic", .jade, "Apple Speech", "Transcription · English")
            ChatModelPicker(model: model, compact: true)
                .disabled(changed)
            component("waveform", .peach, "Caramel-2", "Voice · MLX · 48 kHz")
            Group {
                if changed {
                    Text("Save or revert your prompt before changing models.")
                } else if model.active {
                    Text("End the conversation to change or delete models.")
                } else {
                    Text("Only the selected chat model runs alongside Caramel-2.")
                }
            }
            .font(.dm(13)).foregroundStyle(changed ? Color.peach : .muted)
            .fixedSize(horizontal: false, vertical: true)
            Divider()
            ModelRemovalControls(model: model)
                .disabled(changed)
        }
        .padding(21).frame(maxWidth: .infinity, alignment: .leading).studioPanel()
    }

    private var audioSettings: some View {
        @Bindable var assistant = model
        return VStack(alignment: .leading, spacing: 14) {
            Label("Audio", systemImage: "speaker.wave.2").font(.dm(18, .semibold))
            Divider()
            VStack(alignment: .leading, spacing: 6) {
                Text("Microphone").font(.dm(13, .medium)).foregroundStyle(Color.muted)
                Picker("Microphone", selection: $assistant.inputDeviceUID) {
                    Text("System Default").tag("")
                    ForEach(model.audioDevices.inputs) { device in
                        Text(device.name).tag(device.uid)
                    }
                    if !model.inputDeviceUID.isEmpty && !model.audioDevices.inputs.contains(where: { $0.uid == model.inputDeviceUID }) {
                        Text("Disconnected (using default)").tag(model.inputDeviceUID)
                    }
                }
                .labelsHidden().pickerStyle(.menu).frame(maxWidth: .infinity, alignment: .leading)
            }
            VStack(alignment: .leading, spacing: 6) {
                Text("Speaker").font(.dm(13, .medium)).foregroundStyle(Color.muted)
                Picker("Speaker", selection: $assistant.outputDeviceUID) {
                    Text("System Default").tag("")
                    ForEach(model.audioDevices.outputs) { device in
                        Text(device.name).tag(device.uid)
                    }
                    if !model.outputDeviceUID.isEmpty && !model.audioDevices.outputs.contains(where: { $0.uid == model.outputDeviceUID }) {
                        Text("Disconnected (using default)").tag(model.outputDeviceUID)
                    }
                }
                .labelsHidden().pickerStyle(.menu).frame(maxWidth: .infinity, alignment: .leading)
            }
            Divider()
            Toggle(isOn: $assistant.echoCancellation) {
                Text("Echo cancellation").font(.dm(14, .medium))
            }
            .toggleStyle(.switch)
            .disabled(model.pushToTalk)
            Text(
                model.pushToTalk
                    ? "Off automatically in Push to talk for full 48 kHz studio playback."
                    : "Turn off with headphones for full 48 kHz studio playback."
            )
            .font(.dm(12.5)).foregroundStyle(Color.muted)
            .fixedSize(horizontal: false, vertical: true)
        }
        .padding(21).frame(maxWidth: .infinity, alignment: .leading).studioPanel()
    }

    private func component(_ icon: String, _ color: Color, _ name: String, _ detail: String) -> some View {
        HStack(spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 17, weight: .medium)).foregroundStyle(color)
                .frame(width: 38, height: 38)
                .background(color.opacity(0.11), in: RoundedRectangle(cornerRadius: 12))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(name).font(.dm(15, .semibold))
                Text(detail).font(.dm(13)).foregroundStyle(Color.muted)
            }
        }.accessibilityElement(children: .combine)
    }

    private func save() {
        do {
            try model.apply(prompt: value)
            draft = nil
            saved = true
        } catch { saveError = "Couldn’t save the prompt." }
    }
}

private struct PromptText: View {
    let content: String

    var body: some View {
        Text(content.isEmpty ? "Empty system prompt" : content)
            .font(.system(size: 13, design: .monospaced)).lineSpacing(4)
            .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            .padding(16).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.paper, in: RoundedRectangle(cornerRadius: 12))
    }
}

private struct ToolSelectionPreview: View {
    let model: Assistant
    let prompt: SystemPrompt
    @State private var rendered: String?
    @State private var failure: String?

    private struct Request: Equatable {
        let text: String
        let definitions: [HTTPTool]
        let disabledBuiltins: Set<BuiltinTool>
        let baseURL: URL?
        let visible: Bool
    }

    var body: some View {
        let request = Request(text: prompt.unified(hasTools: !model.calls.definitions.isEmpty),
                              definitions: model.tools.tools,
                              disabledBuiltins: model.tools.disabledBuiltins,
                              baseURL: model.baseURL, visible: model.ready && model.section == .settings)
        VStack(alignment: .leading, spacing: 12) {
            if let failure {
                Label(failure, systemImage: "info.circle").foregroundStyle(Color.peach)
            } else if rendered == nil {
                ProgressView().controlSize(.small)
            }
            if let rendered { PromptText(content: rendered) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .task(id: request) {
            guard !Task.isCancelled else { return }
            rendered = nil
            failure = nil
            guard request.visible else { return }
            do {
                let result = try await model.previewTools(prompt)
                guard !Task.isCancelled else { return }
                rendered = result
            } catch {
                guard !Task.isCancelled else { return }
                failure = "Local preview is unavailable. Check that the models are running."
            }
        }
    }
}
