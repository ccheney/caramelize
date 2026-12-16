import SwiftUI

final class DesktopDelegate: NSObject, NSApplicationDelegate {
    @MainActor var assistant: Assistant?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    @MainActor func applicationWillTerminate(_ notification: Notification) {
        assistant?.shutdown()
    }
}

@main
struct CaramelApp: App {
    @NSApplicationDelegateAdaptor(DesktopDelegate.self) private var delegate
    @State private var model = Assistant()

    init() { loadBundledFonts() }

    var body: some Scene {
        Window("Caramelize", id: "assistant") {
            ContentView(model: model)
                .task {
                    delegate.assistant = model
                    model.prepare()
                }
                .onDisappear { model.shutdown() }
                .onChange(of: model.tools.tools) { model.updateSession() }
                .onChange(of: model.tools.disabledBuiltins) { model.updateSession() }
                .preferredColorScheme(.dark)
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 932, height: 670)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .newItem) {
                if model.ready {
                    Button("New conversation") { model.reset() }.keyboardShortcut("n")
                }
            }
            CommandGroup(replacing: .appSettings) {
                if model.ready {
                    Button("Settings") { model.section = .settings }.keyboardShortcut(",")
                }
            }
            CommandGroup(after: .sidebar) {
                if model.ready {
                    Button("Assistant") { model.section = .assistant }.keyboardShortcut("1")
                    Button("Tools") { model.section = .tools }.keyboardShortcut("2")
                    Button("Settings") { model.section = .settings }.keyboardShortcut("3")
                }
            }
            CommandMenu("Conversation") {
                if model.ready {
                    Button("Manage tools") { model.section = .tools }.keyboardShortcut("t", modifiers: [.command, .shift])
                    Divider()
                    Button(model.active ? "End conversation" : "Start conversation") {
                        model.section = .assistant
                        if model.active { model.end() } else { model.start(withMic: true) }
                    }
                    .keyboardShortcut("k")
                    Button(model.capturing ? "Mute microphone" : "Start microphone") { model.toggleMic() }
                        .disabled(!model.connected).keyboardShortcut("m", modifiers: [.command, .shift])
                    Button("Interrupt") { model.interrupt() }.disabled(!model.canInterrupt)
                        .keyboardShortcut(".", modifiers: .command)
                }
            }
        }
    }
}
