import SwiftUI

struct ContentView: View {
    @Bindable var model: Assistant
    @AppStorage("showInspector") private var showInspector = false
    @Environment(\.controlActiveState) private var windowState
    @State private var visitedTools = false
    @State private var visitedSettings = false

    private var inSession: Bool { model.active || model.hasTranscript }

    var body: some View {
        VStack(spacing: 0) {
            if model.ready {
                bar
                if let error = model.error { errorMessage(error) }
            }
            ZStack {
                if model.ready {
                    assistant.appPage(model.section == .assistant)
                }
                // Mount Tools and Settings lazily on first visit, then keep edits
                // and test results alive while navigating.
                if visitedTools {
                    ToolLibraryView(store: model.tools)
                        .clipShape(RoundedRectangle(cornerRadius: 21))
                        .overlay(RoundedRectangle(cornerRadius: 21).stroke(Color.hairline))
                        .padding(.horizontal, 24).padding(.top, 12)
                        .appPage(model.ready && model.section == .tools)
                }
                if visitedSettings {
                    PreferencesView(model: model)
                        .appPage(model.ready && model.section == .settings)
                }
                SetupOverlay(model: model)
            }
            if model.ready { DiagnosticsBar(model: model) }
        }
        .frame(minWidth: 932, minHeight: 670)
        .background(Color.paper.ignoresSafeArea())
        .font(.dm(14)).foregroundStyle(Color.ink).tint(Color.peach)
        .onChange(of: windowState) { if windowState == .inactive { model.finishHolding() } }
        .onChange(of: model.ready) {
            if !model.ready { NSApp.keyWindow?.makeFirstResponder(nil) }
        }
        .onChange(of: model.section) {
            if model.section == .tools { visitedTools = true }
            if model.section == .settings { visitedSettings = true }
            model.finishHolding()
            NSApp.keyWindow?.makeFirstResponder(nil)
        }
    }

    private var assistant: some View {
        GeometryReader { area in
            let compact = area.size.height < 600
            VStack(spacing: 0) {
                Spacer(minLength: 2)
                if !inSession {
                    Text("Caramelize").font(.display(compact ? 46 : 64)).tracking(-2)
                        .accessibilityAddTraits(.isHeader)
                }
                AssistantArtwork(model: model)
                    .frame(height: min(inSession ? 188 : 222, area.size.height * (inSession ? 0.235 : 0.325)))
                    .accessibilityHidden(true)
                HStack(alignment: .top, spacing: 19) {
                    ConversationView(model: model)
                        .frame(maxWidth: showInspector ? .infinity : 690)
                    if showInspector {
                        InspectorView(model: model)
                            .frame(width: min(410, area.size.width * 0.346))
                    }
                }
                .frame(maxWidth: 1130)
                .frame(height: inSession ? min(550, area.size.height * 0.69) : 224)
                .padding(.horizontal, compact ? 24 : 34)
                .padding(.top, compact ? 7 : 14)
                Spacer(minLength: 2)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var bar: some View {
        HStack(spacing: 13) {
            Button { model.reset() } label: { Label("New chat", systemImage: "square.and.pencil") }
                .buttonStyle(.plain).font(.dm(13, .medium))
                .foregroundStyle(Color.muted).help("New conversation (⌘N)")
            Spacer()
            if model.active && model.section != .assistant {
                Button { model.section = .assistant } label: {
                    Label(model.capturing ? "Mic on" : "In chat", systemImage: model.capturing ? "mic.fill" : "waveform")
                }.buttonStyle(.plain).foregroundStyle(Color.jade)
                Button("End") { model.end() }.buttonStyle(StudioButton(danger: true, compact: true))
            } else if model.section == .assistant {
                Button { showInspector.toggle() } label: {
                    Image(systemName: "sidebar.right").frame(width: 26, height: 32)
                }.buttonStyle(.plain).foregroundStyle(showInspector ? Color.peach : .muted)
                    .help("Toggle event log").accessibilityLabel("Toggle event log")
                    .keyboardShortcut("i", modifiers: [.command, .option])
            }
        }
        .frame(height: 46)
        .overlay { navigation }
        .font(.dm(14, .medium)).padding(.horizontal, 28).padding(.vertical, 6)
    }

    private var navigation: some View {
        HStack(spacing: 3) {
            ForEach(AppSection.allCases, id: \.self) { section in
                let selected = model.section == section
                Button { model.section = section } label: {
                    HStack(spacing: 7) {
                        Image(systemName: section.icon).foregroundStyle(selected ? Color.peach : .muted)
                        Text(section.rawValue).font(.dm(13, .semibold))
                        if section == .tools {
                            Text("\(model.tools.enabledCount)")
                                .font(.dm(12, .semibold)).foregroundStyle(Color.peach)
                        }
                    }
                    .foregroundStyle(selected ? Color.ink : .muted)
                    .padding(.horizontal, 16).frame(height: 34)
                    .background(selected ? Color.controlFill : Color.clear, in: Capsule())
                    .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(section.rawValue)
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
        .padding(4).background(Color.panel, in: Capsule())
        .overlay(Capsule().stroke(Color.hairline))
    }

    private func errorMessage(_ error: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.circle.fill").foregroundStyle(Color.coral)
            Text(error).font(.dm(13)).foregroundStyle(Color.ink)
            Spacer()
            Button { model.error = nil } label: { Image(systemName: "xmark") }
                .buttonStyle(.plain).accessibilityLabel("Dismiss")
        }
        .padding(12).studioPanel(radius: 12).padding(.horizontal, 24)
    }
}

/// Isolate setup / download progress updates so ContentView never re-evaluates during downloads.
private struct SetupOverlay: View {
    let model: Assistant

    var body: some View {
        if let setup = model.setupScreen {
            ModelSetupView(model: model, setup: setup)
        }
    }
}

/// Isolate live turn metrics (`speed`, `firstAudioMS`) so updating them never re-evaluates ContentView.
private struct DiagnosticsBar: View {
    let model: Assistant

    var body: some View {
        HStack(spacing: 14) {
            Label("Apple Speech", systemImage: "mic").help(model.recognizer)
            Divider().frame(height: 13)
            Label("\(model.chatModel.name) · 4-bit MLX", systemImage: "text.bubble").help(model.chatModel.repo)
            Divider().frame(height: 13)
            Label("Caramel-2", systemImage: "waveform")
            Spacer()
            if let speed = model.speed { Text(String(format: "%.1f tokens/s", speed)).foregroundStyle(Color.jade) }
            if let first = model.firstAudioMS { Text("\(first) ms to audio") }
        }.font(.dm(12)).monospacedDigit().foregroundStyle(Color.muted)
        .padding(.horizontal, 32).frame(height: 45)
    }
}

// Keep observation of the high-frequency microphone/playback meter inside
// this leaf view. The conversation, controls and inspector don't need it.
private struct AssistantArtwork: View {
    let model: Assistant
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VoiceArtwork(waveform: reduceMotion ? nil : model.waveform, male: model.voice == .male)
            .equatable()
    }
}

private extension View {
    func appPage(_ selected: Bool) -> some View {
        opacity(selected ? 1 : 0)
            .disabled(!selected)
            .allowsHitTesting(selected)
            .accessibilityHidden(!selected)
    }
}
