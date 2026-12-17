// App entry point, menu shortcuts, and window close/keyboard hooks.

import AppKit
import SwiftUI

// Keeps the app active when launched directly and confirms before quitting with unsaved targets.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var state: AppState?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        state?.confirmDiscard() == false ? .terminateCancel : .terminateNow
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        state?.closeStudy()
    }
}

@main
struct fMRIViewerApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var state = AppState()

    var body: some Scene {
        Window("fMRIViewer", id: "main") {
            ContentView()
                .environment(state)
                .preferredColorScheme(.light)
                .background(WindowGuard(state: state))
                .frame(minWidth: 960, minHeight: 620)
                .onAppear {
                    delegate.state = state
                    state.warmUp()
                }
        }
        .defaultSize(width: 1280, height: 800)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Import fMRI Folder…") { state.openImportPanel() }
                    .keyboardShortcut("o", modifiers: .command)
                    .disabled(state.isBusy)
                if state.tmsMode {
                    Button("Export Project…") { state.exportProject() }
                        .keyboardShortcut("e", modifiers: .command)
                        .disabled(!state.canExport)
                }
            }
            CommandGroup(after: .toolbar) {
                Button("Reset View") { state.triggerCamera(.overview) }
                    .keyboardShortcut("0", modifiers: .command)
                    .disabled(state.loaded == nil || state.isBusy)
            }
        }
    }
}

// Keep SwiftUI's original delegate for state restoration and toolbar handling.
// Intercept only the close decision, before the single window is destroyed.
private struct WindowGuard: NSViewRepresentable {
    let state: AppState

    func makeNSView(context: Context) -> Attachment {
        let view = Attachment()
        view.guardDelegate.state = state
        return view
    }

    func updateNSView(_ view: Attachment, context: Context) {
        view.window?.isDocumentEdited = state.hasUnsavedTargets
    }

    final class Attachment: NSView {
        let guardDelegate = CloseDelegate()
        private var monitor: Any?

        override func viewWillMove(toWindow newWindow: NSWindow?) {
            if let monitor { NSEvent.removeMonitor(monitor); self.monitor = nil }
            if let window, window.delegate === guardDelegate { window.delegate = guardDelegate.original }
            super.viewWillMove(toWindow: newWindow)
        }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            guard let window, window.delegate !== guardDelegate else { return }
            guardDelegate.original = window.delegate
            window.delegate = guardDelegate
            // Delete/Forward-delete removes the selected target; keys 1-4 arm the four fiducial landmarks.
            monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                guard let self, let state = guardDelegate.state, let window = self.window,
                      event.window === window, window.attachedSheet == nil, window.isKeyWindow,
                      !(window.firstResponder is NSTextView), state.tmsMode, !state.isBusy,
                      event.modifierFlags.intersection([.command, .control, .option, .shift]).isEmpty else { return event }
                if event.keyCode == 51 || event.keyCode == 117 {
                    guard let id = state.selectedTargetID, state.placingLandmark == nil, state.preview == nil else { return event }
                    if !event.isARepeat { state.deleteTarget(id) }
                    return nil
                }
                if let text = event.charactersIgnoringModifiers, let index = Int(text),
                   (1...4).contains(index), state.loaded != nil {
                    if !event.isARepeat { state.armLandmark(state.landmarks[index - 1].name) }
                    return nil
                }
                return event
            }
        }
    }

    @MainActor
    final class CloseDelegate: WindowForwarder, NSWindowDelegate {
        weak var state: AppState?

        func windowShouldClose(_ sender: NSWindow) -> Bool {
            guard original?.windowShouldClose?(sender) != false, state?.confirmDiscard() != false else { return false }
            state?.dirty = false
            return true
        }
    }
}

// Forwards all other NSWindowDelegate calls back to SwiftUI's original delegate.
private class WindowForwarder: NSObject {
    weak var original: (any NSWindowDelegate)?

    override func responds(to selector: Selector!) -> Bool {
        super.responds(to: selector) || original?.responds(to: selector) == true
    }

    override func forwardingTarget(for selector: Selector!) -> Any? {
        original
    }
}
