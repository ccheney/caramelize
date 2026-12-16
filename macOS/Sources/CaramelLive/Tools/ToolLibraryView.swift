import SwiftUI

enum ToolDestination {
    case editor(ToolDraft)
    case builtin(BuiltinTool)
}

/// The assistant reads saved definitions only. A half-finished request never goes live.
struct ToolLibraryView: View {
    let store: ToolStore

    @State private var selection = ToolDestination.editor(ToolDraft())
    @State private var pending: ToolEditorView.PendingChange?
    @State private var sample: String?

    private enum Row: Hashable {
        case builtin(BuiltinTool)
        case custom(UUID)
    }

    private var selectedRow: Binding<Row?> {
        Binding(get: {
            switch selection {
            case .builtin(let tool): return .builtin(tool)
            case .editor(let draft):
                return store.tools.contains { $0.id == draft.tool.id } ? .custom(draft.tool.id) : nil
            }
        }, set: { row in
            switch row {
            case .builtin(let tool): select(.builtin(tool))
            case .custom(let id):
                if let tool = store.tools.first(where: { $0.id == id }) {
                    select(.editor(ToolDraft(tool)))
                }
            case nil: break
            }
        })
    }

    private func select(_ destination: ToolDestination) {
        guard pending == nil, sample == nil else { return }
        if case .editor(let current) = selection {
            if case .editor(let next) = destination, next.tool.id == current.tool.id { return }
            if current.changed {
                pending = .replace(destination)
                return
            }
        }
        selection = destination
    }

    var body: some View {
        HStack(spacing: 0) {
            sidebar
                .frame(width: 214)
                .background(Color.panel)
                .disabled(pending != nil || sample != nil)
            Divider()
            switch selection {
            case .builtin(let tool):
                BuiltinToolView(tool: tool, store: store)
                    .id(tool)
            case .editor(let draft):
                editor(draft)
            }
        }
        .background(Color.paper)
        .foregroundStyle(Color.ink)
        .tint(Color.peach)
        .frame(minWidth: 836, minHeight: 500, maxHeight: .infinity)
    }

    private func editor(_ draft: ToolDraft) -> some View {
        // Ignore late updates from an editor that has already been replaced.
        let active = Binding<ToolDraft>(get: {
            guard case .editor(let current) = selection, current.tool.id == draft.tool.id else { return draft }
            return current
        }, set: { next in
            guard case .editor(let current) = selection, current.tool.id == draft.tool.id else { return }
            selection = .editor(next)
        })
        return ToolEditorView(store: store, draft: active, pending: $pending, sample: $sample) { destination in
            guard case .editor(let current) = selection, current.tool.id == draft.tool.id else { return }
            selection = destination
        }
        .id(draft.tool.id)
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 9) {
                Image(systemName: "wrench.and.screwdriver")
                    .foregroundStyle(Color.peach)
                    .font(.system(size: 17, weight: .medium))
                Text("Tools").font(.display(28))
            }
            .padding(.horizontal, 20)
            .padding(.top, 20)

            Button {
                select(.editor(ToolDraft()))
            } label: {
                Label("New tool", systemImage: "plus")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(StudioButton(primary: true, compact: true))
            .padding(.horizontal, 16)
            .keyboardShortcut("n", modifiers: [.command, .shift])

            if let error = store.loadError {
                Text(error).font(.dm(12)).foregroundStyle(.red).padding(.horizontal, 16)
            }
            List(selection: selectedRow) {
                Section("Built-in") {
                    ForEach(BuiltinTool.allCases) { tool in
                        row(title: tool.title, detail: tool.rawValue, icon: tool.icon,
                            tint: tool.tint, enabled: store.isEnabled(tool))
                            .tag(Row.builtin(tool))
                            .help(tool.description)
                    }
                }
                if !store.tools.isEmpty {
                    Section("Custom") {
                        ForEach(store.tools) { tool in
                            row(title: tool.name, detail: tool.method,
                                icon: tool.method == "GET" ? "arrow.down.circle" : "arrow.up.right.circle",
                                tint: .peach, enabled: tool.enabled)
                                .tag(Row.custom(tool.id))
                                .help(tool.description)
                        }
                    }
                }
            }
            .listStyle(.sidebar)
            .scrollContentBackground(.hidden)
        }
    }

    private func row(title: String, detail: String, icon: String, tint: Color, enabled: Bool) -> some View {
        HStack(spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .medium))
                .frame(width: 23)
                .foregroundStyle(enabled ? tint : .muted)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.dm(14, .medium)).lineLimit(1)
                Text(enabled ? detail : "Off").font(.dm(11)).foregroundStyle(Color.muted)
            }
        }
        .padding(.vertical, 5)
    }
}
