import Foundation

// The three networks, as the pipeline sees them. `ChopstickRuntimes` implements
// these with Moonshine, llama.cpp and Phonon; tests implement them with fakes.
// Every call blocks its caller; the pipeline runs them on its own threads.

public enum RecognizerEvent: Sendable {
    /// The user started a new stretch of speech.
    case started
    /// The in-progress transcript of the current stretch; it will change.
    case partial
    /// The stretch ended at a pause; its text is final.
    case completed
}

public protocol Recognizer: AnyObject {
    /// Transcribe a whole recording.
    func transcribe(_ pcm: [Float], sampleRate: Int) throws -> String
    /// Start listening to one live audio source. Any number can be open at once.
    func open(onEvent: @escaping (RecognizerEvent, String) -> Void) throws -> RecognizerStream
}

public protocol RecognizerStream: AnyObject {
    /// Add mono audio at any sample rate. Events fire from inside this call.
    func feed(_ pcm: [Float], sampleRate: Int)
    func close()
}

public struct ChatMessage: Sendable, Equatable {
    public var role: String
    public var content: String
    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

public protocol Reasoner: AnyObject {
    /// Write a reply, calling `onToken` with each piece of text as it is produced.
    /// Returns early, without error, once `cancel` is set. Concurrent callers queue.
    func generate(
        messages: [ChatMessage], cancel: CancelFlag?, maxTokens: Int?,
        onToken: (String) -> Void
    ) throws
}

public protocol Speaker: AnyObject {
    var sampleRate: Int { get }
    /// Names accepted as `voice`.
    var voices: [String] { get }
    /// Speak one chunk of text, calling `onAudio` with mono PCM as it is decoded.
    /// Stops early once `cancel` is set. `voice == nil` means the default voice.
    func speak(
        _ text: String, voice: String?, cancel: CancelFlag?,
        onAudio: @escaping ([Float]) -> Void
    ) throws
}

/// A thread-safe "stop now" switch.
public final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    public init() {}
    public var isSet: Bool {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
    public func set() {
        lock.lock()
        value = true
        lock.unlock()
    }
}

/// A queue one thread can wait on with a timeout.
final class BlockingQueue<Element>: @unchecked Sendable {
    private let condition = NSCondition()
    private var items: [Element] = []

    func put(_ item: Element) {
        condition.lock()
        items.append(item)
        condition.signal()
        condition.unlock()
    }

    /// The next item, or nil if none arrives within `timeout` seconds (nil = wait forever).
    func get(timeout: Double? = nil) -> Element? {
        condition.lock()
        defer { condition.unlock() }
        let deadline = timeout.map { Date().addingTimeInterval($0) }
        while items.isEmpty {
            if let deadline {
                if !condition.wait(until: deadline) && items.isEmpty { return nil }
            } else {
                condition.wait()
            }
        }
        return items.removeFirst()
    }
}

/// Monotonic seconds.
@inline(__always) func now() -> Double { ProcessInfo.processInfo.systemUptime }
