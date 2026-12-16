import SwiftUI

struct InspectorView: View {
    @Bindable var model: Assistant

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 9) {
                Image(systemName: "terminal").foregroundStyle(Color.peach)
                Text("Event log").font(.dm(17, .semibold))
                Spacer()
                Button {
                    model.events.removeAll()
                    model.calls.clear()
                } label: {
                    Text("Clear").font(.dm(12, .medium)).foregroundStyle(Color.muted)
                }.disabled(model.canInterrupt).buttonStyle(.plain)
            }
            HStack(spacing: 19) {
                ForEach(Inspector.allCases, id: \.self) { tab in
                    let selected = tab == model.selectedInspector
                    Button {
                        model.selectedInspector = tab
                    } label: {
                        HStack(spacing: 5) {
                            Text(tab.rawValue)
                            if tab == .calls && !model.calls.records.isEmpty {
                                Text("\(model.calls.records.count)").font(.dm(11, .semibold)).foregroundStyle(Color.lavender)
                            }
                        }
                        .font(.dm(13, .semibold))
                        .foregroundStyle(selected ? Color.peach : .muted)
                        .padding(.bottom, 10).padding(.top, 4)
                        .overlay(alignment: .bottom) {
                            Rectangle().fill(selected ? Color.peach : .clear).frame(height: 2)
                        }
                    }.buttonStyle(.plain)
                }
                Spacer(minLength: 0)
            }.overlay(alignment: .bottom) { Divider() }
            switch model.selectedInspector {
            case .calls: toolLog
            case .events: events
            }
        }
        .padding(21)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .studioPanel()
    }

    private var toolLog: some View {
        VStack(alignment: .leading) {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    ForEach(model.calls.records.reversed()) { record in
                        DisclosureGroup {
                            VStack(alignment: .leading, spacing: 6) {
                                Text(record.destination)
                                Text(record.arguments)
                                if let result = record.result { Text(result) }
                            }.font(.system(size: 12, design: .monospaced)).textSelection(.enabled)
                            .foregroundStyle(Color.muted).frame(maxWidth: .infinity, alignment: .leading)
                        } label: {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(record.name).font(.dm(13, .semibold))
                                HStack {
                                    Text(record.state.rawValue)
                                    if let elapsed = record.elapsed { Text(String(format: "%.2f s", elapsed)) }
                                }.font(.dm(12)).foregroundStyle(record.state == .failed ? Color.coral : .lavender)
                            }
                        }
                        Divider()
                    }
                }.padding(.leading, 3)
            }
            Button("Manage tools") { model.section = .tools }
                .buttonStyle(.plain).foregroundStyle(Color.peach).font(.dm(13, .medium))
        }
    }

    private var events: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 9) {
                ForEach(model.events.reversed()) { event in
                    HStack(alignment: .firstTextBaseline, spacing: 9) {
                        Text(event.formattedTime)
                            .foregroundStyle(Color.lavender).fixedSize()
                        Text(event.detail.isEmpty ? event.name : "\(event.name) \(event.detail)")
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .font(.system(size: 11, design: .monospaced)).textSelection(.enabled)
                }
            }
        }
    }
}
