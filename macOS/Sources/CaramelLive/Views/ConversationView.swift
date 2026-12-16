import SwiftUI

struct ConversationView: View {
    @Bindable var model: Assistant
    @FocusState private var typing: Bool
    private var expanded: Bool { model.active || model.hasTranscript }

    var body: some View {
        VStack(spacing: 16) {
            ConversationChoicesBar(model: model, expanded: expanded)
            if expanded { ConversationTranscriptView(model: model) }
            ConversationControlsBar(model: model)
            ConversationComposerView(model: model, typing: $typing)
        }
        .padding(22).frame(maxWidth: .infinity, maxHeight: .infinity)
        .studioPanel()
        .onKeyPress(.space, phases: [.down, .up, .repeat]) { key in
            guard model.section == .assistant, !typing, model.pushToTalk, model.capturing else { return .ignored }
            if key.phase == .up { model.finishHolding() }
            else if key.phase == .down { model.hold() }
            return .handled
        }
        .onChange(of: model.capturing) { if model.capturing { typing = false } }
    }
}

private struct ConversationChoicesBar: View {
    let model: Assistant
    let expanded: Bool

    var body: some View {
        HStack(spacing: 11) {
            if expanded {
                Circle().fill(model.needsReconnect ? Color.coral : model.canInterrupt ? .peach : .jade)
                    .frame(width: 7, height: 7)
                Text(model.needsReconnect ? "Disconnected" : model.active ? model.status : "Ended").font(.dm(13, .medium))
                    .foregroundStyle(Color.muted).lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            Menu {
                ForEach(Voice.allCases, id: \.self) { item in
                    Button { model.voice = item } label: {
                        if item == model.voice { Label(item.rawValue, systemImage: "checkmark") }
                        else { Text(item.rawValue) }
                    }
                }
            } label: {
                choiceLabel(model.voice.rawValue) {
                    VoiceMark(male: model.voice == .male)
                }
            }
            .frame(width: expanded ? 164 : nil)
            .help("Voice")
            Menu {
                Button { model.pushToTalk = false } label: { Label("Hands-free", systemImage: "mic") }
                Button { model.pushToTalk = true } label: { Label("Push to talk", systemImage: "hand.tap") }
            } label: {
                choiceLabel(model.pushToTalk ? "Push to talk" : "Hands-free") {
                    Image(systemName: model.pushToTalk ? "hand.tap" : "mic")
                }
            }
            .frame(width: expanded ? 184 : nil)
            .help("Microphone mode")
        }.menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
            .font(.dm(14, .medium)).disabled(model.connecting || model.canInterrupt || model.holding)
    }

    private func choiceLabel(_ title: String, @ViewBuilder icon: () -> some View) -> some View {
        HStack(spacing: 8) {
            icon().frame(width: 22, height: 22)
            Text(title)
                .lineLimit(1).fixedSize(horizontal: true, vertical: false)
                .frame(maxWidth: .infinity, alignment: .leading)
            Image(systemName: "chevron.down").font(.caption)
        }
        .padding(.horizontal, 12)
        .frame(height: expanded ? 35 : 42)
        .background(Color.controlFill, in: RoundedRectangle(cornerRadius: 11))
    }
}

private struct ConversationControlsBar: View {
    let model: Assistant

    var body: some View {
        if model.active {
            HStack(spacing: 8) {
                Button { model.toggleMic() } label: {
                    Label(model.capturing ? "Mute" : "Start mic", systemImage: model.capturing ? "mic.slash" : "mic")
                        .frame(maxWidth: .infinity)
                }.buttonStyle(StudioButton()).disabled(!model.connected)
                if model.pushToTalk && model.capturing {
                    Text(model.holding ? "Release" : "Hold to talk")
                        .font(.dm(14, .semibold)).foregroundStyle(Color.paper)
                        .frame(maxWidth: .infinity, minHeight: 46)
                        .background(model.holding ? Color.jade : .peach, in: RoundedRectangle(cornerRadius: 13))
                        .gesture(DragGesture(minimumDistance: 0).onChanged { _ in model.hold() }.onEnded { _ in model.finishHolding() })
                        .help("Hold to speak, then release to send")
                }
                Button { model.interrupt() } label: {
                    Label("Interrupt", systemImage: "stop.fill").frame(maxWidth: .infinity)
                }.buttonStyle(StudioButton()).disabled(!model.canInterrupt)
                Button { model.end() } label: {
                    Label("End", systemImage: "phone.down.fill").frame(maxWidth: .infinity)
                }.buttonStyle(StudioButton(danger: true))
            }.lineLimit(1).minimumScaleFactor(0.8)
        } else if model.needsReconnect {
            Button(action: model.reconnect) {
                Label(model.reconnectTitle, systemImage: "arrow.clockwise").frame(maxWidth: .infinity)
            }.buttonStyle(StudioButton(primary: true))
        } else {
            Button { model.start(withMic: true) } label: {
                Label("Start conversation", systemImage: "phone.fill").frame(maxWidth: .infinity)
            }.buttonStyle(StudioButton(primary: true)).disabled(!model.ready)
                .help("Start speaking with Caramelize (⌘K)")
        }
    }
}

/// Isolate $model.draft observation so typing never re-diffs the conversation transcript.
private struct ConversationComposerView: View {
    @Bindable var model: Assistant
    var typing: FocusState<Bool>.Binding

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "keyboard").foregroundStyle(Color.muted)
            TextField("Ask Caramelize anything…", text: $model.draft)
                .font(.dm(15)).textFieldStyle(.plain).focused(typing)
                .onSubmit { model.send(model.draft) }
            Button { model.send(model.draft) } label: {
                Image(systemName: "arrow.up").font(.system(size: 16, weight: .bold))
                    .frame(width: 31, height: 31)
                    .foregroundStyle(Color.paper).background(Color.peach, in: Circle())
            }
            .accessibilityLabel("Send message").buttonStyle(.plain)
            .disabled(!model.ready || model.connecting || model.draft.allSatisfy(\.isWhitespace))
        }
        .padding(.horizontal, 12).frame(height: 52)
        .background(Color.paper.opacity(0.75), in: RoundedRectangle(cornerRadius: 13))
        .overlay(RoundedRectangle(cornerRadius: 13).stroke(typing.wrappedValue ? Color.peach.opacity(0.7) : .hairline))
    }
}

/// Isolate transcript observation so status/draft toggles never re-evaluate ForEach(model.lines).
private struct ConversationTranscriptView: View {
    let model: Assistant

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 14) {
                    ForEach(model.lines) { line in
                        switch line.speaker {
                        case .you:
                            Text(line.text).font(.dm(15)).padding(.vertical, 9).padding(.horizontal, 14)
                                .background(Color.controlFill, in: RoundedRectangle(cornerRadius: 13))
                                .frame(maxWidth: .infinity, alignment: .trailing)
                        case .caramel:
                            ReplyText(source: line.text).equatable()
                                .font(.dm(17)).lineSpacing(4).foregroundStyle(Color.peach)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        case .tool:
                            Label(line.text, systemImage: "wrench").foregroundStyle(Color.lavender).font(.dm(12))
                        }
                    }
                    Color.clear.frame(height: 1).id("latest")
                }.textSelection(.enabled).padding(.trailing, 5)
            }
            .overlay {
                if !model.hasTranscript {
                    Text(model.capturing ? "Say something to get started." : model.status).foregroundStyle(Color.muted)
                }
            }
            .onAppear { proxy.scrollTo("latest", anchor: .bottom) }
            .onChange(of: model.lines.last?.text) {
                proxy.scrollTo("latest", anchor: .bottom)
            }
        }
    }
}
