import SwiftUI

struct ModelSetupView: View {
    let model: Assistant
    let setup: ModelSetup

    private var heading: String {
        switch setup.phase {
        case .checking: "Preparing Caramelize"
        case .removing: "Removing models"
        case .reviewing: model.canReturnToActiveModel ? "Switch chat model" : "Set up Caramelize"
        case .installing: "Downloading model files"
        case .loading: "Getting ready"
        case .failed: "Setup paused"
        }
    }

    private var reviewing: Bool { setup.phase == .reviewing || setup.phase == .failed }
    private var canChoose: Bool { reviewing && !model.chatModels.isEmpty }

    var body: some View {
        GeometryReader { geometry in
            ScrollView {
                VStack(spacing: 14) {
                    VoiceArtwork(level: 0.12, male: model.voice == .male)
                        .frame(height: min(155, geometry.size.height * (model.modelBytes > 0 ? 0.15 : 0.19)))
                    Text(heading).font(.display(43)).tracking(-1)
                    if model.removedModels {
                        Label("Local models deleted", systemImage: "checkmark.circle")
                            .font(.dm(15)).foregroundStyle(Color.jade)
                    } else if canChoose || setup.phase == .installing {
                        Text("Your selected chat model and the Caramel-2 voice run together on your Mac.")
                            .font(.dm(15)).foregroundStyle(Color.muted).multilineTextAlignment(.center)
                    }
                    VStack(alignment: .leading, spacing: 14) {
                        if canChoose {
                            let selected = setup.plan?.models.first { $0.id == model.chatModel.id }
                            ChatModelPicker(model: model, item: selected)
                        }
                        if let plan = setup.plan {
                            ForEach(plan.models) { item in
                                if item.id == "caramel-2" || !canChoose { row(item) }
                            }
                        }
                        if canChoose || setup.plan != nil { Divider() }
                        switch setup.phase {
                        case .reviewing:
                            if let plan = setup.plan { consent(plan) }
                        case .installing:
                            if let plan = setup.plan { download(plan) }
                        case .checking, .loading, .removing:
                            HStack(spacing: 12) {
                                ProgressView().controlSize(.small)
                                Text(model.progress).foregroundStyle(Color.jade)
                            }
                        case .failed:
                            Label(setup.failure ?? "Couldn’t prepare the models.", systemImage: "exclamationmark.circle")
                                .foregroundStyle(Color.coral).fixedSize(horizontal: false, vertical: true)
                            HStack {
                                backOrQuit
                                Spacer()
                                Button("Retry") { model.prepare(force: true) }
                                    .buttonStyle(StudioButton(primary: true, compact: true))
                            }
                        }
                        if reviewing && model.modelBytes > 0 {
                            Divider()
                            ModelRemovalControls(model: model)
                        }
                    }
                    .font(.dm(14)).padding(24).frame(maxWidth: 588, alignment: .leading)
                    .studioPanel().padding(.top, 6)
                }
                .frame(maxWidth: .infinity, minHeight: geometry.size.height - 32)
                .padding(.vertical, 16).padding(.horizontal, 32)
            }
        }
    }

    @ViewBuilder private var backOrQuit: some View {
        if model.canReturnToActiveModel {
            Button("Back to current model") { model.returnToActiveModel() }
                .buttonStyle(.plain).foregroundStyle(Color.muted)
                .disabled(model.starting)
        } else {
            Button("Quit") { NSApp.terminate(nil) }
                .buttonStyle(.plain).foregroundStyle(Color.muted)
        }
    }

    private func row(_ item: ModelInstaller.Item) -> some View {
        let chat = item.id != "caramel-2"
        let color = chat ? Color.lavender : Color.peach
        return HStack(spacing: 14) {
            Image(systemName: chat ? "text.bubble" : "waveform")
                .font(.system(size: 19, weight: .medium))
                .frame(width: 44, height: 44).foregroundStyle(color)
                .background(color.opacity(0.12), in: RoundedRectangle(cornerRadius: 13))
            VStack(alignment: .leading, spacing: 4) {
                Text(chat ? model.chatModel.name : "Caramel-2").font(.dm(16, .semibold))
                Text(chat ? model.chatModel.detail : "Voice · MLX · 48 kHz")
                    .font(.dm(13)).foregroundStyle(Color.muted)
            }
            Spacer()
            if setup.installed(item) {
                Label("Installed", systemImage: "checkmark.circle.fill").foregroundStyle(Color.jade)
            } else {
                Text(ModelSetup.size(item.missingBytes)).font(.dm(14, .semibold)).monospacedDigit()
                    .foregroundStyle(setup.current == item.id ? color : .ink)
            }
        }
    }

    private func downloadTitle(_ plan: ModelInstaller.Plan) -> String {
        let missing = plan.models.filter { $0.missingBytes > 0 }
        if missing.count > 1 { return "Download both models" }
        return missing.first?.id == "caramel-2" ? "Download Caramel-2" : "Download chat model"
    }

    @ViewBuilder private func consent(_ plan: ModelInstaller.Plan) -> some View {
        if plan.requiredBytes > 0 {
            HStack {
                Label(ModelSetup.size(plan.requiredBytes) + " required", systemImage: "internaldrive")
                    .font(.dm(14, .semibold))
                Spacer()
                if let free = plan.availableBytes {
                    Text(ModelSetup.size(free) + " available")
                        .foregroundStyle(setup.hasSpace ? Color.muted : Color.coral)
                }
            }
            Text(setup.hasSpace
                 ? "Missing files download from Hugging Face. macOS may also download English speech files."
                 : "Free up disk space on your Mac, then check again.")
                .font(.dm(13)).lineSpacing(2).foregroundStyle(Color.muted)
                .fixedSize(horizontal: false, vertical: true)
        }
        HStack(spacing: 14) {
            backOrQuit
            Spacer()
            if plan.requiredBytes == 0 {
                Button("Use model") { model.prepare(force: true) }
                    .buttonStyle(StudioButton(primary: true))
            } else if setup.hasSpace {
                Button(action: model.acceptDownload) {
                    Label(downloadTitle(plan), systemImage: "arrow.down.circle.fill")
                }
                .buttonStyle(StudioButton(primary: true))
            } else {
                Button("Check space again") { model.prepare(force: true) }
                    .buttonStyle(StudioButton(primary: true))
            }
        }
        .disabled(model.starting)
    }

    @ViewBuilder private func download(_ plan: ModelInstaller.Plan) -> some View {
        HStack {
            Text(model.progress).font(.dm(14, .semibold))
            Spacer()
            Text(setup.fraction.formatted(.percent.precision(.fractionLength(0)))).monospacedDigit()
        }
        ProgressView(value: setup.fraction).tint(Color.peach)
        HStack {
            Text(ModelSetup.size(setup.transferred) + " of " + ModelSetup.size(plan.requiredBytes))
                .monospacedDigit().foregroundStyle(Color.muted)
            Spacer()
            Button("Cancel", action: model.cancelDownload)
                .buttonStyle(.plain).foregroundStyle(Color.peach)
        }
    }
}

/// A failed or cancelled install can leave verified files on disk. Keep
/// per-model and full removal actions available in both Settings and Setup.
struct ModelRemovalControls: View {
    let model: Assistant
    @State private var confirmation: RemovalTarget?

    private enum RemovalTarget: Equatable {
        case chat(ChatModel)
        case all
    }

    private var downloadedChats: [(chat: ChatModel, bytes: Int64)] {
        model.chatModels.compactMap { chat in
            guard let bytes = model.modelBytesByID[chat.id], bytes > 0 else { return nil }
            return (chat, bytes)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            if model.modelBytes > 0 {
                switch confirmation {
                case .chat(let chat):
                    confirmChat(chat)
                case .all:
                    confirmAll
                case nil:
                    summaryList
                }
            }
        }
        .disabled(model.active || model.starting || model.deletingModel)
        .onChange(of: model.chatModel.id) { confirmation = nil }
        .onChange(of: model.section) { confirmation = nil }
        .onChange(of: model.ready) { confirmation = nil }
    }

    private var summaryList: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text("Downloaded storage").foregroundStyle(Color.muted)
                Spacer()
                Text(ModelSetup.size(model.modelBytes)).monospacedDigit()
            }
            .font(.dm(13))

            if !downloadedChats.isEmpty {
                VStack(spacing: 6) {
                    ForEach(downloadedChats, id: \.chat.id) { entry in
                        chatRow(entry.chat, bytes: entry.bytes)
                    }
                }
            }

            HStack {
                Spacer()
                Button { confirmation = .all } label: {
                    Label("Delete all models", systemImage: "trash")
                }
                .buttonStyle(StudioButton(danger: true, compact: true))
                .accessibilityLabel("Delete all downloaded models")
            }
            .padding(.top, 2)
        }
    }

    private func chatRow(_ chat: ChatModel, bytes: Int64) -> some View {
        let isActive = model.ready && chat.id == model.chatModel.id
        let isInstalled = model.installedChatIDs.contains(chat.id)
        let detail = ModelSetup.size(bytes)
            + (isActive ? " · Active" : (isInstalled ? "" : " · Partial"))
        return HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                Text(chat.name)
                    .font(.dm(13, .medium))
                    .foregroundStyle(Color.ink)
                    .lineLimit(1)
                Text(detail)
                    .font(.dm(12))
                    .monospacedDigit()
                    .foregroundStyle(isActive ? Color.jade : .muted)
            }
            Spacer(minLength: 4)
            Button { confirmation = .chat(chat) } label: {
                Image(systemName: "trash")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color.coral)
                    .frame(width: 28, height: 28)
                    .background(Color.coral.opacity(0.10), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.coral.opacity(0.18)))
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Delete \(chat.name)")
            .help("Delete \(chat.name)")
        }
        .padding(.vertical, 6).padding(.horizontal, 10)
        .background(Color.paper.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.hairline))
    }

    private func confirmChat(_ chat: ChatModel) -> some View {
        let bytes = model.modelBytesByID[chat.id] ?? chat.bytes
        let isCurrent = chat.id == model.chatModel.id
        let fallback = isCurrent ? model.fallbackChatModel(excluding: chat.id) : nil
        let message: String
        if isCurrent, let fallback {
            message = "Removes \(chat.name) (\(ModelSetup.size(bytes))) and switches to \(fallback.name). Caramel-2 and your other models stay on this Mac."
        } else if isCurrent {
            message = "Removes \(chat.name) (\(ModelSetup.size(bytes))). Caramel-2 stays on this Mac."
        } else {
            message = "Removes \(chat.name) (\(ModelSetup.size(bytes))). Your active chat model and Caramel-2 stay on this Mac."
        }
        return VStack(alignment: .leading, spacing: 10) {
            Text("Delete \(chat.name)?").font(.dm(14, .semibold))
            Text(message)
                .font(.dm(13)).foregroundStyle(Color.muted).lineSpacing(2)
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Button("Cancel") { confirmation = nil }
                    .buttonStyle(.plain).foregroundStyle(Color.muted)
                Spacer()
                Button("Delete", role: .destructive) {
                    confirmation = nil
                    model.deleteChatModel(chat)
                }
                .buttonStyle(StudioButton(danger: true, compact: true))
            }
        }
        .padding(12).background(Color.coral.opacity(0.07), in: RoundedRectangle(cornerRadius: 12))
    }

    private var confirmAll: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Delete all downloaded models?").font(.dm(14, .semibold))
            Text("Removes Caramel-2 and every downloaded chat model ("
                 + ModelSetup.size(model.modelBytes)
                 + "). Your prompt, tools and Apple Speech stay on this Mac.")
                .font(.dm(13)).foregroundStyle(Color.muted).lineSpacing(2)
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Button("Cancel") { confirmation = nil }
                    .buttonStyle(.plain).foregroundStyle(Color.muted)
                Spacer()
                Button("Delete all", role: .destructive) {
                    confirmation = nil
                    model.deleteModels()
                }
                .buttonStyle(StudioButton(danger: true, compact: true))
            }
        }
        .padding(12).background(Color.coral.opacity(0.07), in: RoundedRectangle(cornerRadius: 12))
    }
}
