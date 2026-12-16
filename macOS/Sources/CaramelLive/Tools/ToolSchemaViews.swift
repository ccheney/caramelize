import SwiftUI

struct ToolInputsView: View {
    @Binding var draft: ToolDraft
    @Binding var errorText: String?

    var body: some View {
        HStack {
            Text("Input parameters").font(.dm(17, .semibold))
            Spacer()
            Button(draft.usesJSON ? "Edit as fields" : "Edit JSON schema") {
                do { try draft.switchInputMode() }
                catch { errorText = error.localizedDescription }
            }
            .buttonStyle(.plain).foregroundStyle(Color.peach)
        }
        if draft.usesJSON {
            Text("Describe the arguments as a JSON Schema object with named properties.").toolHint()
            TextEditor(text: $draft.tool.inputSchema).toolCodeEditor("Input schema", height: 250)
        } else {
            Text("Each input is a value Caramelize can supply from the conversation. Use its name in double braces in the request, like {{vehicle_id}}.")
                .toolHint()
            let suggestions = draft.suggestions
            if !suggestions.isEmpty {
                HStack {
                    Text("Found in the request").font(.dm(13, .medium))
                    Text(suggestions.joined(separator: ", ")).lineLimit(1).font(.system(.callout, design: .monospaced))
                        .foregroundStyle(Color.lavender)
                    Spacer()
                    Button("Add fields") {
                        let fields = suggestions.map { ToolDraft.Input(name: $0) }
                        draft.inputs += fields
                    }
                    .buttonStyle(StudioButton(compact: true))
                }
                .padding(12)
                .background(Color.panel, in: RoundedRectangle(cornerRadius: 12))
            }
            ForEach($draft.inputs) { $input in
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 10) {
                        TextField("Parameter name", text: $input.name)
                            .accessibilityLabel("Input name").toolEntry(mono: true)
                        Picker("Type", selection: $input.type) {
                            ForEach(ToolDraft.Input.types, id: \.self) { type in
                                Text(type == "string" ? "Text" : type.capitalized).tag(type)
                            }
                        }
                        .labelsHidden().controlSize(.large).frame(width: 118)
                        Toggle("Required", isOn: $input.required).font(.dm(13))
                        Button { [id = input.id] in
                            draft.inputs.removeAll { $0.id == id }
                        } label: {
                            Image(systemName: "minus.circle")
                        }
                        .buttonStyle(.plain).help("Remove input").accessibilityLabel("Remove input")
                    }
                    TextField("Describe the value Caramelize should provide", text: $input.description)
                        .accessibilityLabel("Input description").toolEntry()
                }
                .padding(14)
                .background(Color.panel, in: RoundedRectangle(cornerRadius: 12))
            }
            Button {
                draft.inputs.append(ToolDraft.Input())
            } label: {
                Label("Add input", systemImage: "plus")
            }
            .buttonStyle(StudioButton(compact: true))
            if draft.inputs.isEmpty {
                Text("No inputs are required for a fixed request.").toolHint()
            }
        }
    }
}

struct ToolOutputView: View {
    @Binding var tool: HTTPTool
    @Binding var sample: String?
    @State private var editingSchema = false
    @State private var cachedFields: [(name: String, type: String)] = []

    private static func parseFields(_ schemaText: String) -> [(name: String, type: String)] {
        guard !schemaText.isEmpty,
              let schema = try? ToolJSON.schema(schemaText, label: "Output"),
              let props = schema["properties"] as? [String: ToolJSON.Object] else { return [] }
        return props.keys.sorted().map { name in
            (name: name, type: props[name]?["type"] as? String ?? "any")
        }
    }

    var body: some View {
        Group {
            if let value = sample {
                // Preserve the previous value while SwiftUI tears down the old editor.
                SampleView(schema: $tool.outputSchema, sample: Binding(
                    get: { sample ?? value },
                    set: { if sample != nil { sample = $0 } }
                )) {
                    editingSchema = false
                    sample = nil
                }
            } else {
                output
            }
        }
        .onAppear { cachedFields = Self.parseFields(tool.outputSchema) }
        .onChange(of: tool.outputSchema) { _, next in cachedFields = Self.parseFields(next) }
    }

    @ViewBuilder
    private var output: some View {
        ToolField("Response path") {
            TextField("Leave empty for the entire response", text: $tool.responsePath)
                .toolEntry(mono: true).accessibilityLabel("Response path")
            Text("Return only what the assistant needs. For a nested field, use a path like data.battery_percent.")
                .toolHint()
        }
        ToolField("What does the response mean?") {
            TextField("Describe the result and its units.", text: $tool.outputDescription, axis: .vertical)
                .lineLimit(2...4).toolEntry().accessibilityLabel("Output description")
        }
        ToolField("Output schema") {
            Text("Infer fields from a sample or edit JSON Schema directly. List the fields to share with your chat model. Leaving this blank shares the whole selected result.")
                .toolHint()
            HStack(spacing: 15) {
                Button { sample = "" } label: {
                    Label("Infer from sample", systemImage: "wand.and.stars")
                }
                .buttonStyle(StudioButton(compact: true))
                if !cachedFields.isEmpty {
                    Button(editingSchema ? "Preview fields" : "Edit JSON") { editingSchema.toggle() }
                        .buttonStyle(.plain)
                        .foregroundStyle(Color.peach)
                }
            }
            .padding(.vertical, 5)
            if editingSchema || cachedFields.isEmpty {
                TextEditor(text: Binding(
                    get: { tool.outputSchema },
                    set: { tool.outputSchema = $0; editingSchema = true }
                ))
                .toolCodeEditor("Output schema", height: 142)
            } else {
                schemaPreview(cachedFields)
            }
        }
    }

    private func schemaPreview(_ properties: [(name: String, type: String)]) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(properties, id: \.name) { entry in
                HStack(spacing: 12) {
                    Image(systemName: "arrow.turn.down.right").foregroundStyle(Color.muted)
                    Text(entry.name).font(.system(size: 13, design: .monospaced)).textSelection(.enabled)
                    Spacer()
                    Text(entry.type)
                        .font(.dm(13, .medium)).foregroundStyle(Color.lavender)
                }
            }
        }
        .padding(14)
        .studioPanel(radius: 12)
    }

    private struct SampleView: View {
        @Binding var schema: String
        @Binding var sample: String
        let close: () -> Void
        @State private var errorText: String?

        var body: some View {
            VStack(alignment: .leading, spacing: 14) {
                Text("Sample response").font(.dm(17, .semibold))
                Text("Paste the JSON after applying your response path. Only the structure is saved.").toolHint()
                TextEditor(text: $sample).toolCodeEditor("Sample JSON", height: 154)
                    .onChange(of: sample) { _, _ in errorText = nil }
                if let errorText { Text(errorText).font(.dm(13)).foregroundStyle(Color.peach) }
                HStack {
                    Button("Cancel", action: close).buttonStyle(StudioButton(compact: true))
                    Spacer()
                    Button(schema.isEmpty ? "Generate schema" : "Replace schema") {
                        do {
                            schema = try HTTPTool.inferSchema(from: sample)
                            close()
                        } catch {
                            errorText = error.localizedDescription
                        }
                    }
                    .buttonStyle(StudioButton(primary: true, compact: true))
                    .disabled(sample.allSatisfy(\.isWhitespace))
                }
            }
        }
    }
}
