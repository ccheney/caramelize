import SwiftUI

struct ToolTestView: View {
    let store: ToolStore
    let draft: ToolDraft
    @Binding var running: Bool
    @Binding var arguments: [String: String]
    @Binding var rawArguments: String
    @Binding var result: String?
    @Binding var errorText: String?
    let useSchema: (String) -> Void

    @State private var task: Task<Void, Never>?
    @State private var replacementSchema: String?
    @State private var formattedResult: String = ""

    var body: some View {
        ToolField("Test this request") {
            HStack(spacing: 12) {
                Text(draft.tool.method).font(.dm(13, .bold)).foregroundStyle(Color.peach)
                Text(draft.tool.endpoint.isEmpty ? "Add an endpoint in Request" : draft.tool.endpoint)
                    .font(.system(size: 13, design: .monospaced))
                    .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
            Text("This sends a real request using the current draft. The assistant will not receive the test result.")
                .toolHint()
        }

        if draft.usesJSON {
            ToolField("Test inputs") {
                TextEditor(text: $rawArguments).toolCodeEditor("Test inputs as JSON", height: 100)
                    .disabled(running)
            }
        } else {
            ForEach(draft.inputs) { input in
                ToolField(input.name.isEmpty ? "Unnamed parameter" : input.name) {
                    TextField("\(input.type.capitalized)\(input.required ? "" : " (optional)")",
                              text: Binding(
                                  get: { arguments[input.name] ?? "" },
                                  set: { arguments[input.name] = $0 }
                              ))
                        .accessibilityLabel(input.name)
                        .toolEntry(mono: true)
                        .disabled(running)
                }
            }
        }

        VStack {
            if let schema = replacementSchema {
                ToolConfirmation(
                    message: "Replace the current output schema with the test result's structure?",
                    action: "Replace schema", cancel: { replacementSchema = nil }
                ) {
                    replacementSchema = nil
                    useSchema(schema)
                }
            } else {
                testActions
            }
        }
        .onDisappear(perform: cancelTest)
        .onChange(of: arguments) { _, _ in inputsChanged() }
        .onChange(of: rawArguments) { _, _ in inputsChanged() }
        .onAppear { if let result { formattedResult = ToolDraft.formatted(result) } }
        .onChange(of: result) { _, next in formattedResult = next.map(ToolDraft.formatted) ?? "" }
        if result != nil {
            ToolField("Result") {
                Text(formattedResult)
                    .font(.system(size: 13, design: .monospaced))
                    .textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
                    .padding(14)
                    .background(Color.panel, in: RoundedRectangle(cornerRadius: 12))
            }
        }
    }

    private var testActions: some View {
        HStack {
            if running {
                ProgressView().controlSize(.small)
                Button("Cancel test", action: cancelTest).buttonStyle(StudioButton(compact: true))
            } else {
                Button(action: send) {
                    Label("Send test request", systemImage: "play.fill")
                }
                .buttonStyle(StudioButton(primary: true, compact: true))
                .disabled(!draft.tool.enabled || draft.tool.endpoint.isEmpty)
            }
            Spacer()
            if let result {
                Button("Use as output schema") {
                    do {
                        let schema = try HTTPTool.inferSchema(from: result)
                        if draft.tool.outputSchema.isEmpty { useSchema(schema) }
                        else { replacementSchema = schema }
                    } catch {
                        errorText = error.localizedDescription
                    }
                }
                .buttonStyle(.plain).foregroundStyle(Color.peach)
            }
        }
    }

    private func inputsChanged() {
        errorText = nil
        replacementSchema = nil
        result = nil
    }

    private func cancelTest() {
        task?.cancel()
        task = nil
        running = false
    }

    private func send() {
        running = true
        result = nil
        task = Task {
            defer { if !Task.isCancelled { running = false } }
            do {
                let value = try draft.usesJSON ? rawArguments : draft.arguments(arguments)
                let response = try await store.test(draft.definition(), arguments: value)
                if !Task.isCancelled { result = response }
            } catch {
                if !Task.isCancelled { errorText = error.localizedDescription }
            }
        }
    }
}
