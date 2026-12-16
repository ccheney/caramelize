import SwiftUI

extension BuiltinTool {
    var icon: String { self == .clock ? "clock" : "die.face.3" }
    var tint: Color { self == .clock ? .lavender : .peach }
}

struct BuiltinToolView: View {
    let tool: BuiltinTool
    let store: ToolStore

    @State private var sides = String(BuiltinTool.defaultSides)
    @State private var result: String?
    @State private var error: String?

    private var enabled: Binding<Bool> {
        Binding(get: { store.isEnabled(tool) }, set: { store.setEnabled($0, for: tool) })
    }

    private var validSides: Int? {
        guard let value = Int(sides), BuiltinTool.sidesRange.contains(value) else { return nil }
        return value
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 14) {
                Image(systemName: tool.icon)
                    .font(.system(size: 23, weight: .medium))
                    .foregroundStyle(tool.tint)
                    .frame(width: 48, height: 48)
                    .background(tool.tint.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
                VStack(alignment: .leading, spacing: 3) {
                    Text(tool.title).font(.display(27))
                    Text(tool.rawValue).font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(Color.muted).textSelection(.enabled)
                }
                Spacer()
                Toggle("Enabled", isOn: enabled)
                    .font(.dm(13, .medium)).toggleStyle(.switch).controlSize(.small)
            }
            .padding(.horizontal, 24).padding(.vertical, 20)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 23) {
                    Text(tool.description).font(.dm(15))
                    ToolField("Inputs") {
                        if tool == .clock {
                            Text("None").font(.dm(14)).foregroundStyle(Color.muted)
                        } else {
                            diceInput
                        }
                    }
                    ToolField("Output") {
                        VStack(spacing: 10) {
                            if tool == .clock {
                                outputRow("HH:mm", "Local time on this Mac, in 24-hour format")
                            } else {
                                outputRow("rolled", "Number rolled, starting at 1")
                                Divider()
                                outputRow("sides", "Number of sides on the die")
                            }
                        }
                        .padding(15).studioPanel(radius: 13)
                    }
                    HStack {
                        Button(action: test) {
                            Label(tool == .clock ? "Get time" : "Roll die", systemImage: "play.fill")
                        }
                        .buttonStyle(StudioButton(primary: true, compact: true))
                        .disabled(!enabled.wrappedValue || (tool == .dice && validSides == nil))
                        Spacer()
                        Label("On this Mac", systemImage: "laptopcomputer")
                            .font(.dm(13)).foregroundStyle(Color.muted)
                    }
                    if let error {
                        Text(error).font(.dm(13)).foregroundStyle(Color.coral)
                    } else if let result {
                        ToolField("Result") {
                            Text(result).font(.system(size: 15, weight: .medium, design: .monospaced))
                                .foregroundStyle(Color.jade).textSelection(.enabled)
                                .padding(15).frame(maxWidth: .infinity, alignment: .leading)
                                .studioPanel(radius: 13)
                        }
                    }
                }.padding(24).frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .onChange(of: sides) { clearResult() }
        .onChange(of: enabled.wrappedValue) { clearResult() }
    }

    private var diceInput: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Sides").font(.dm(14, .medium))
                Text("Whole number from 2 to 1,000. Defaults to 6.").toolHint()
            }
            Spacer()
            TextField("6", text: $sides).toolEntry(mono: true)
                .frame(width: 76).accessibilityLabel("Number of sides")
            Stepper("Sides", value: Binding(
                get: { validSides ?? BuiltinTool.defaultSides },
                set: { sides = String($0) }
            ), in: BuiltinTool.sidesRange)
            .labelsHidden()
        }
        .padding(15).studioPanel(radius: 13)
        .disabled(!enabled.wrappedValue)
    }

    private func outputRow(_ name: String, _ detail: String) -> some View {
        HStack(spacing: 14) {
            Text(name).font(.system(size: 13, weight: .medium, design: .monospaced))
                .foregroundStyle(tool.tint).frame(width: 68, alignment: .leading)
            Text(detail).font(.dm(14)).foregroundStyle(Color.muted)
        }.frame(maxWidth: .infinity, alignment: .leading)
    }

    private func clearResult() {
        result = nil
        error = nil
    }

    private func test() {
        guard store.isEnabled(tool) else { return }
        clearResult()
        do {
            var arguments = "{}"
            if tool == .dice {
                guard let validSides else { return }
                arguments = try ToolJSON.encode(["sides": validSides])
            }
            result = try tool.run(arguments: arguments)
        } catch {
            self.error = error.localizedDescription
        }
    }
}
