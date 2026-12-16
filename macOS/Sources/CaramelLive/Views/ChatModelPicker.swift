import SwiftUI

/// The same choice appears before the first download and in Settings.
/// Changing a selection starts a local check. Only setup can start a download.
struct ChatModelPicker: View {
    let model: Assistant
    var item: ModelInstaller.Item?
    var compact = false

    @Environment(\.isEnabled) private var enabled
    @State private var hovering = false

    private static let memory = ProcessInfo.processInfo.physicalMemory
    private var selected: ChatModel { model.chatModel }
    private var locked: Bool { model.active || model.starting || model.deletingModel || !enabled }

    // The file size is a rough guide to memory pressure. Keep every choice available.
    private func large(_ choice: ChatModel) -> Bool {
        choice.bytes >= Int64(Self.memory / 2)
    }

    private func installed(_ choice: ChatModel) -> Bool {
        if let item, item.id == choice.id { return item.missingBytes == 0 }
        return model.installedChatIDs.contains(choice.id)
    }

    private func status(_ choice: ChatModel) -> String {
        if installed(choice) { return "Installed · " + ModelSetup.size(choice.bytes) }
        let bytes = choice.id == item?.id ? item?.missingBytes : nil
        return "Download " + ModelSetup.size(bytes ?? choice.bytes)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: compact ? 12 : 14) {
                Image(systemName: "text.bubble")
                    .font(.system(size: compact ? 17 : 19, weight: .medium))
                    .frame(width: compact ? 38 : 44, height: compact ? 38 : 44)
                    .foregroundStyle(Color.lavender)
                    .background(Color.lavender.opacity(0.11), in: RoundedRectangle(cornerRadius: 12))
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 7) {
                        Text("Chat model").font(.dm(13, .medium)).foregroundStyle(Color.muted)
                        if selected.isDefault {
                            Text("Default").font(.dm(12, .semibold)).foregroundStyle(Color.lavender)
                        }
                    }
                    menu
                    Text(selected.detail)
                        .font(.dm(13)).foregroundStyle(Color.muted)
                        .fixedSize(horizontal: false, vertical: true)
                    if compact {
                        Text(status(selected)).font(.dm(12, .medium))
                            .foregroundStyle(installed(selected) ? Color.jade : .muted)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                if !compact {
                    if installed(selected) {
                        Label("Installed", systemImage: "checkmark.circle.fill").foregroundStyle(Color.jade)
                    } else {
                        Text(ModelSetup.size(item?.missingBytes ?? selected.bytes))
                            .font(.dm(14, .semibold)).monospacedDigit()
                            .accessibilityLabel(status(selected))
                    }
                }
            }
            if large(selected) {
                Label("Large for this Mac’s \(Self.memory >> 30) GB of memory. A smaller model may respond faster.",
                      systemImage: "memorychip")
                    .font(.dm(13)).foregroundStyle(Color.peach)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var menu: some View {
        Menu {
            ForEach(model.chatModels) { choice in
                Button {
                    guard !locked, choice.id != selected.id else { return }
                    model.chooseChatModel(choice)
                } label: {
                    Text(choice.name + (choice.isDefault ? " (default)" : ""))
                    Text(choice.detail + " · " + status(choice) + (large(choice) ? " · High memory use" : ""))
                    if choice.id == selected.id { Image(systemName: "checkmark") }
                }
            }
        } label: {
            HStack(spacing: 8) {
                Text(selected.name).font(.dm(compact ? 14 : 15, .semibold))
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 12, weight: .semibold)).foregroundStyle(Color.lavender)
            }
            .padding(.vertical, 8).padding(.horizontal, 11)
            .background(Color.controlFill, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10)
                .stroke(hovering && !locked ? Color.lavender.opacity(0.65) : Color.hairline))
            .contentShape(Rectangle())
            .opacity(locked ? 0.65 : 1)
        }
        .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
        .onHover { hovering = $0 }
        .disabled(locked)
        .accessibilityLabel("Chat model")
        .accessibilityValue(selected.name + ", " + status(selected))
        .help("Choose the local model for replies and tool calls")
    }
}
