// TinyTracks Fn-key helper (macOS only).
//
// Watches the Fn (Globe) key with an NSEvent global monitor on flagsChanged, the same approach
// OpenWhispr uses. Unlike an event tap, this does not need the Input Monitoring permission.
// Prints "down" or "up" on each change, one per line, to stdout.
//
// Reads commands from stdin, one per line:
//   paste  — presses Cmd+V in the frontmost app. Needs Accessibility permission; prints
//            "pasted" on success, or "accessibility-denied" to stderr.
import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

var fnHeld = false

func pasteCommandV() {
    guard AXIsProcessTrusted() else {
        FileHandle.standardError.write(Data("accessibility-denied\n".utf8))
        return
    }
    let source = CGEventSource(stateID: .combinedSessionState)
    let vKey: CGKeyCode = 9 // ANSI V
    let down = CGEvent(keyboardEventSource: source, virtualKey: vKey, keyDown: true)
    let up = CGEvent(keyboardEventSource: source, virtualKey: vKey, keyDown: false)
    down?.flags = .maskCommand
    up?.flags = .maskCommand
    down?.post(tap: .cgSessionEventTap)
    up?.post(tap: .cgSessionEventTap)
    print("pasted")
    fflush(stdout)
}

// Commands arrive on stdin. Read them on a background thread so the main run loop keeps running.
let commandReader = Thread(block: {
    while let line = readLine() {
        if line.trimmingCharacters(in: .whitespaces) == "paste" { pasteCommandV() }
    }
    // stdin closed: the app quit, so the helper quits too.
    exit(0)
})
commandReader.start()

// Fn is reported as a modifier flag. Only the change matters, so repeated flag events are ignored.
let fnMonitor = NSEvent.addGlobalMonitorForEvents(matching: .flagsChanged) { event in
    let held = event.modifierFlags.contains(.function)
    if held != fnHeld {
        fnHeld = held
        print(held ? "down" : "up")
        fflush(stdout)
    }
}
if fnMonitor == nil {
    FileHandle.standardError.write(Data("monitor-failed\n".utf8))
    exit(2)
}

// NSEvent global monitors are delivered by the AppKit run loop. Run it without a Dock icon.
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
app.run()
