// App entry point, macOS activation/quit hooks, and menu keyboard shortcuts.

import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var state: AppState?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let state else { return .terminateNow }
        return state.confirmQuit() ? .terminateNow : .terminateCancel
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        state?.shutdown()
    }
}

@main
struct fMRIPipelineApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var state = AppState()

    var body: some Scene {
        Window("fMRIPipeline", id: "main") {
            MainView()
                .environment(state)
                .frame(minWidth: 1080, minHeight: 700)
                .onAppear {
                    delegate.state = state
                    state.bootstrap()
                }
        }
        .defaultSize(width: 1320, height: 840)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Participant") {
                    state.resetWizard()
                }
                .keyboardShortcut("n", modifiers: .command)
                .disabled(state.isExecutingLaunch)
            }
            CommandGroup(after: .toolbar) {
                Button("Refresh Subjects & Health") {
                    Task {
                        await state.refreshSubjects()
                        await state.refreshConnectivity()
                    }
                }
                .keyboardShortcut("r", modifiers: .command)
            }
            CommandGroup(replacing: .appSettings) {
                Button("Settings & Profiles…") {
                    state.selectedSection = .settings
                }
                .keyboardShortcut(",", modifiers: .command)
            }
        }
    }
}
