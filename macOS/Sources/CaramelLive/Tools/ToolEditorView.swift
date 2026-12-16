import SwiftUI

extension View {
    func toolEntry(mono: Bool = false) -> some View {
        self
            .textFieldStyle(.plain)
            .autocorrectionDisabled(mono)
            .font(mono ? .system(size: 13, design: .monospaced) : .dm(14))
            .padding(.horizontal, 11)
            .padding(.vertical, 9)
            .background(Color.controlFill, in: RoundedRectangle(cornerRadius: 9))
            .overlay(RoundedRectangle(cornerRadius: 9).stroke(Color.hairline))
    }

    func toolHint() -> some View {
        font(.dm(12)).foregroundStyle(Color.muted).fixedSize(horizontal: false, vertical: true)
    }

    func toolCodeEditor(_ label: String, height: CGFloat) -> some View {
        scrollContentBackground(.hidden)
            .accessibilityLabel(label)
            .frame(minHeight: height)
            .toolEntry(mono: true)
    }
}

struct ToolField<Content: View>: View {
    let label: String
    let content: Content

    init(_ label: String, @ViewBuilder content: () -> Content) {
        self.label = label
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(label).font(.dm(13, .semibold))
            content
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct ToolConfirmation: View {
    let message: String
    let action: String
    var cancellation = "Cancel"
    let cancel: () -> Void
    let confirm: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: "exclamationmark.circle")
                .foregroundStyle(Color.coral)
            Text(message)
                .font(.dm(13, .medium))
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            Button(cancellation, action: cancel)
                .buttonStyle(StudioButton(compact: true))
            Button(action, role: .destructive, action: confirm)
                .buttonStyle(StudioButton(danger: true, compact: true))
        }
        .padding(12)
        .background(Color.coral.opacity(0.06), in: RoundedRectangle(cornerRadius: 13))
    }
}

struct ToolEditorView: View {
    enum PendingChange {
        case replace(ToolDestination)
        case delete
    }

    enum Page: String, CaseIterable {
        case request = "Request"
        case inputs = "Inputs"
        case output = "Output"
        case test = "Test"
    }

    let store: ToolStore
    @Binding var draft: ToolDraft
    @Binding var pending: PendingChange?
    @Binding var sample: String?
    let switchTo: (ToolDestination) -> Void

    @State private var page: Page = .request
    @State private var errorText: String?
    @State private var isRunning = false
    @State private var testResult: String?
    @State private var testArguments: [String: String] = [:]
    @State private var rawTestArguments = "{}"

    private var existing: HTTPTool? { store.tools.first { $0.id == draft.tool.id } }
    private var title: String { existing?.name ?? "New tool" }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            editor.disabled(pending != nil)
            if sample == nil { Divider() }
            if let pending {
                confirmChange(pending)
                    .padding(.horizontal, 20)
                    .padding(.vertical, 10)
            } else if sample == nil {
                if let errorText {
                    HStack(spacing: 10) {
                        Image(systemName: "exclamationmark.circle")
                        Text(errorText).font(.dm(13, .medium)).fixedSize(horizontal: false, vertical: true)
                        Spacer()
                        Button { self.errorText = nil } label: { Image(systemName: "xmark") }
                            .buttonStyle(.plain).accessibilityLabel("Dismiss error")
                    }
                    .foregroundStyle(Color.coral)
                    .padding(.horizontal, 24)
                    .padding(.vertical, 10)
                    .background(Color.coral.opacity(0.05))
                }
                footer
            }
        }
        .onChange(of: draft) { _, _ in
            errorText = nil
            testResult = nil
        }
        .onChange(of: page) { _, _ in errorText = nil }
    }

    private var editor: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(title).font(.display(27)).lineLimit(1)
                Spacer()
                Toggle("Enabled", isOn: $draft.tool.enabled)
                    .font(.dm(13, .medium))
                    .toggleStyle(.switch)
                    .controlSize(.small)
            }
            .padding(.horizontal, 24)
            .padding(.top, 18)
            .disabled(sample != nil)
            Picker("Tool settings", selection: $page) {
                ForEach(Page.allCases, id: \.self) { option in
                    Text(option.rawValue).tag(option)
                }
            }
            .labelsHidden()
            .pickerStyle(.segmented)
            .disabled(sample != nil)
            .controlSize(.large)
            .padding(.horizontal, 24)
            .padding(.vertical, 14)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    switch page {
                    case .request: ToolRequestView(tool: $draft.tool)
                    case .inputs: ToolInputsView(draft: $draft, errorText: $errorText)
                    case .output: ToolOutputView(tool: $draft.tool, sample: $sample)
                    case .test:
                        ToolTestView(store: store, draft: draft, running: $isRunning,
                                     arguments: $testArguments, rawArguments: $rawTestArguments,
                                     result: $testResult, errorText: $errorText) { schema in
                            draft.tool.outputSchema = schema
                            sample = nil
                            page = .output
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 24)
                .padding(.vertical, 18)
            }
            .id(page)
            .id(sample != nil)
        }
    }

    @ViewBuilder
    private func confirmChange(_ change: PendingChange) -> some View {
        switch change {
        case .replace(let destination):
            ToolConfirmation(message: "Discard your unsaved changes?", action: "Discard changes",
                             cancellation: "Keep editing", cancel: { pending = nil }) {
                pending = nil
                sample = nil
                switchTo(destination)
            }
        case .delete:
            ToolConfirmation(message: "Delete this tool and its saved headers from this Mac?",
                             action: "Delete tool", cancel: { pending = nil }) {
                pending = nil
                guard let existing else { return }
                do {
                    try store.delete(existing)
                    switchTo(.editor(ToolDraft()))
                } catch {
                    errorText = error.localizedDescription
                }
            }
        }
    }

    private var footer: some View {
        let current = existing
        let isChanged = draft.changed
        return HStack(spacing: 14) {
            if current != nil {
                Button(role: .destructive) { pending = .delete } label: {
                    Image(systemName: "trash").frame(width: 28, height: 28)
                }
                .buttonStyle(.plain).foregroundStyle(Color.muted)
                .help("Delete tool").accessibilityLabel("Delete tool")
                .disabled(isRunning)
            }
            if current != nil && !isChanged {
                Label("Saved", systemImage: "checkmark").font(.dm(13)).foregroundStyle(Color.peach)
            } else if isChanged {
                Text("Unsaved changes").toolHint()
            }
            Spacer()
            Button(current == nil ? "Clear" : "Revert") {
                pending = .replace(.editor(ToolDraft(current ?? HTTPTool())))
            }
            .buttonStyle(.plain)
            .disabled(isRunning || !isChanged)
            Button("Save tool", action: save)
                .buttonStyle(StudioButton(primary: true, compact: true))
                .keyboardShortcut("s", modifiers: [.command])
                .disabled(isRunning || sample != nil || !isChanged)
        }
        .padding(.vertical, 12)
        .padding(.horizontal, 24)
        .background(Color.panel)
    }

    private func save() {
        do {
            let tool = try draft.definition()
            try store.save(tool)
            if let savedTool = store.tools.first(where: { $0.id == tool.id }) {
                draft = ToolDraft(savedTool)
            }
        } catch {
            errorText = error.localizedDescription
        }
    }
}

private struct ToolRequestView: View {
    @Binding var tool: HTTPTool

    var body: some View {
        ToolField("Tool name") {
            TextField("vehicle_battery", text: $tool.name)
                .toolEntry(mono: true).accessibilityLabel("Tool name")
            Text("Use a short name with letters and underscores.").toolHint()
        }
        ToolField("When should Caramelize use it?") {
            TextField("Check the remaining charge when I ask about my car.", text: $tool.description, axis: .vertical)
                .lineLimit(2...5).toolEntry().accessibilityLabel("When to use this tool")
        }
        ToolField("API endpoint") {
            HStack(spacing: 10) {
                Picker("Method", selection: $tool.method) {
                    ForEach(["GET", "POST", "PUT", "PATCH", "DELETE"], id: \.self) { method in
                        Text(method).tag(method)
                    }
                }
                .labelsHidden().controlSize(.large).frame(width: 108)
                TextField("https://api.example.com/vehicles/{{vehicle_id}}", text: $tool.endpoint)
                    .toolEntry(mono: true).accessibilityLabel("Endpoint URL")
            }
            Text("Put {{vehicle_id}} in the path or query to use a value from Inputs. Keep credentials in headers.")
                .toolHint()
        }
        ToolField("Headers") {
            ForEach($tool.headers) { $header in
                HStack(spacing: 9) {
                    TextField("Authorization", text: $header.name).toolEntry(mono: true)
                        .accessibilityLabel("Header name").frame(maxWidth: 195)
                    SecureField(header.hasStoredValue ? "Saved in Keychain" : "Header value", text: $header.value)
                        .toolEntry(mono: true).accessibilityLabel("Header value")
                    Button { [id = header.id] in tool.headers.removeAll { $0.id == id } } label: {
                        Image(systemName: "minus.circle")
                    }
                    .buttonStyle(.plain).help("Remove header").accessibilityLabel("Remove header")
                }
            }
            HStack(spacing: 12) {
                Button {
                    tool.headers.append(ToolHeader(name: tool.headers.isEmpty ? "Authorization" : ""))
                } label: {
                    Label("Add header", systemImage: "plus")
                }
                .buttonStyle(.plain).foregroundStyle(Color.peach).font(.dm(13, .medium))
                Text("Values are saved in Keychain. For a bearer token, include the Bearer prefix.").toolHint()
            }
        }
        if tool.method != "GET" || !tool.body.isEmpty {
            ToolField("JSON body") {
                TextEditor(text: $tool.body).toolCodeEditor("JSON body", height: 86)
                if tool.method == "GET" {
                    Text("Clear the body to use GET. Put any inputs in the URL.").toolHint()
                } else {
                    Text("Leave empty to send remaining inputs, or map a field like \"id\": \"{{vehicle_id}}\" inside a JSON object.").toolHint()
                }
            }
        }
    }
}
