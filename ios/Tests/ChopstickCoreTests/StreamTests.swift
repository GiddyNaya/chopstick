import XCTest

@testable import ChopstickCore

// Conversation behaviour, with stand-ins for the three networks so the tests are
// fast and exact: the recognizer says what the test tells it to, the reasoner
// writes a fixed reply, and the speaker makes silence of a length that depends
// on the text.

private final class FakeRecognizer: Recognizer {
    var handler: ((RecognizerEvent, String) -> Void)?
    func transcribe(_ pcm: [Float], sampleRate: Int) throws -> String { "What time is it?" }
    func open(onEvent: @escaping (RecognizerEvent, String) -> Void) throws -> RecognizerStream {
        handler = onEvent
        return FakeRecognizerStream()
    }
    func say(_ kind: RecognizerEvent, _ text: String = "") { handler?(kind, text) }
}

private final class FakeRecognizerStream: RecognizerStream {
    func feed(_ pcm: [Float], sampleRate: Int) {}
    func close() {}
}

private final class FakeReasoner: Reasoner {
    var reply = "It is noon. Have a nice day."
    private let lock = NSLock()
    private var calls: [[ChatMessage]] = []
    var prompts: [[ChatMessage]] {
        lock.lock()
        defer { lock.unlock() }
        return calls
    }
    func generate(
        messages: [ChatMessage], cancel: CancelFlag?, maxTokens: Int?, onToken: (String) -> Void
    ) throws {
        lock.lock()
        calls.append(messages)
        lock.unlock()
        for word in reply.split(separator: " ", omittingEmptySubsequences: false) {
            if cancel?.isSet == true { return }
            onToken(word + " ")
        }
    }
}

private final class FakeSpeaker: Speaker {
    let sampleRate = 24_000
    let voices = ["default", "Zoey"]
    static let secondsPerCharacter = 0.05
    func speak(
        _ text: String, voice: String?, cancel: CancelFlag?, onAudio: @escaping ([Float]) -> Void
    ) throws {
        let total = Int(Double(text.count) * Self.secondsPerCharacter * Double(sampleRate))
        var sent = 0
        while sent < total {
            if cancel?.isSet == true { return }
            let count = min(1920, total - sent)  // 80 ms
            onAudio([Float](repeating: 0, count: count))
            sent += count
        }
    }
}

private final class Recorder: @unchecked Sendable {
    private let condition = NSCondition()
    private var events: [ChopstickEvent] = []

    func record(_ event: ChopstickEvent) {
        condition.lock()
        events.append(event)
        condition.broadcast()
        condition.unlock()
    }

    var all: [ChopstickEvent] {
        condition.lock()
        defer { condition.unlock() }
        return events
    }

    /// Wait until `count` events satisfy `match`; false on timeout.
    @discardableResult
    func wait(_ count: Int = 1, timeout: Double = 5, for match: (ChopstickEvent) -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        condition.lock()
        defer { condition.unlock() }
        while events.filter(match).count < count {
            if !condition.wait(until: deadline) { return events.filter(match).count >= count }
        }
        return true
    }

    var userTurns: [String] {
        all.compactMap { if case .user(let text) = $0 { text } else { nil } }
    }
    var replies: [(text: String, interrupted: Bool)] {
        all.compactMap {
            if case .done(let text, let interrupted, _) = $0 { (text, interrupted) } else { nil }
        }
    }
    var audioSeconds: Double {
        Double(all.reduce(0) { if case .audio(let pcm) = $1 { $0 + pcm.count } else { $0 } }) / 24_000
    }
}

private func isDone(_ event: ChopstickEvent) -> Bool { if case .done = event { true } else { false } }
private func isAudio(_ event: ChopstickEvent) -> Bool { if case .audio = event { true } else { false } }
private func isUser(_ event: ChopstickEvent) -> Bool { if case .user = event { true } else { false } }
private func isInterrupted(_ event: ChopstickEvent) -> Bool {
    if case .interrupted = event { true } else { false }
}

final class StreamTests: XCTestCase {
    private var recognizer: FakeRecognizer!
    private var reasoner: FakeReasoner!
    private var model: Chopstick!
    private var recorder: Recorder!

    override func setUp() {
        recognizer = FakeRecognizer()
        reasoner = FakeReasoner()
        model = Chopstick(
            config: ChopstickConfig(), recognizer: recognizer, reasoner: reasoner, speaker: FakeSpeaker())
        recorder = Recorder()
    }

    private func open(realtime: Bool) throws -> ChopstickStream {
        let recorder = recorder!
        let stream = try model.stream(realtime: realtime) { recorder.record($0) }
        // 0.2 s of silence, so the stream knows the microphone is quiet.
        stream.send([Float](repeating: 0, count: 3200), sampleRate: 16_000)
        return stream
    }

    func testQuestionIsAnswered() throws {
        let stream = try open(realtime: false)
        defer { stream.close() }
        recognizer.say(.started)
        recognizer.say(.partial, "What time")
        recognizer.say(.completed, "What time is it?")
        XCTAssertTrue(recorder.wait(for: isDone))

        XCTAssertEqual(recorder.userTurns, ["What time is it?"])
        XCTAssertEqual(recorder.replies.map(\.text), ["It is noon. Have a nice day."])
        XCTAssertEqual(recorder.replies.map(\.interrupted), [false])
        XCTAssertGreaterThan(recorder.audioSeconds, 1.0)
        XCTAssertEqual(
            stream.history,
            [
                ChatMessage(role: "user", content: "What time is it?"),
                ChatMessage(role: "assistant", content: "It is noon. Have a nice day."),
            ])
        // The prompt is system + user, and the next one includes the history.
        XCTAssertEqual(reasoner.prompts[0].map(\.role), ["system", "user"])
        recognizer.say(.completed, "Thanks!")
        XCTAssertTrue(recorder.wait(2, for: isDone))
        XCTAssertEqual(reasoner.prompts[1].map(\.role), ["system", "user", "assistant", "user"])
    }

    func testPauseMidSentenceIsJoined() throws {
        let stream = try open(realtime: false)
        defer { stream.close() }
        recognizer.say(.started)
        recognizer.say(.completed, "I want to book a flight to")
        Thread.sleep(forTimeInterval: 0.3)  // well inside the 1.5 s hold for an unfinished thought
        XCTAssertEqual(recorder.userTurns, [])
        recognizer.say(.started)
        recognizer.say(.completed, "Paris.")
        XCTAssertTrue(recorder.wait(for: isDone))
        XCTAssertEqual(recorder.userTurns, ["I want to book a flight to Paris."])
    }

    func testTalkingOverAReplyCutsItAndRemembersOnlyWhatWasHeard() throws {
        reasoner.reply =
            "The Roman Empire was founded long ago. It lasted for many centuries. "
            + "It then declined slowly over time."
        let stream = try open(realtime: true)
        defer { stream.close() }
        recognizer.say(.completed, "Tell me about Rome?")
        XCTAssertTrue(recorder.wait(for: isAudio))
        XCTAssertTrue(stream.isResponding)
        Thread.sleep(forTimeInterval: 1.0)  // the first sentence takes 1.9 s to play

        recognizer.say(.started)
        recognizer.say(.partial, "Stop that")
        XCTAssertTrue(recorder.wait(for: isInterrupted))
        XCTAssertTrue(recorder.wait(for: isDone))

        XCTAssertEqual(recorder.replies.map(\.interrupted), [true])
        XCTAssertEqual(recorder.replies[0].text, "The Roman Empire was founded long ago.")
        XCTAssertEqual(stream.history.last?.content, "The Roman Empire was founded long ago.")
        XCTAssertFalse(stream.isResponding)
        // Synthesis stayed about one second ahead of playback, not the whole 5 s reply.
        XCTAssertLessThan(recorder.audioSeconds, 3.0)
    }

    func testAReplyNobodyHeardIsDroppedAndTheTurnsAreMerged() throws {
        let stream = try open(realtime: true)
        defer { stream.close() }
        recognizer.say(.completed, "I was thinking?")
        XCTAssertTrue(recorder.wait(for: isAudio))
        // The user carries on straight away, well before 0.6 s of the reply was heard.
        recognizer.say(.started)
        recognizer.say(.partial, "about lunch")
        XCTAssertTrue(recorder.wait(for: isDone))
        XCTAssertEqual(recorder.replies[0].text, "")
        XCTAssertTrue(recorder.replies[0].interrupted)
        XCTAssertEqual(stream.history, [])

        recognizer.say(.completed, "about lunch?")
        XCTAssertTrue(recorder.wait(2, for: isUser))
        XCTAssertEqual(recorder.userTurns, ["I was thinking?", "I was thinking? about lunch?"])
        XCTAssertTrue(recorder.wait(2, timeout: 8, for: isDone))
        XCTAssertEqual(stream.history.first?.content, "I was thinking? about lunch?")
    }

    func testInterruptAndReset() throws {
        let stream = try open(realtime: true)
        defer { stream.close() }
        stream.sendText("What time is it?")
        XCTAssertTrue(recorder.wait(for: isAudio))
        Thread.sleep(forTimeInterval: 0.7)
        stream.interrupt()
        XCTAssertTrue(recorder.wait(for: isDone))
        XCTAssertTrue(recorder.replies[0].interrupted)
        XCTAssertEqual(stream.history.count, 2)
        stream.reset()
        stream.sendText("Hello")
        XCTAssertTrue(recorder.wait(2, timeout: 8, for: isDone))
        XCTAssertEqual(stream.history.first?.content, "Hello")
    }

    func testVoices() throws {
        XCTAssertEqual(model.voices, ["default", "Zoey"])
        XCTAssertThrowsError(try model.stream(voice: "Nobody"))
        let stream = try model.stream(voice: "Zoey")
        defer { stream.close() }
        XCTAssertEqual(stream.voice, "Zoey")
        XCTAssertThrowsError(try stream.setVoice("Nobody"))
        XCTAssertThrowsError(try model.generate([], sampleRate: 16_000, voice: "Nobody"))
    }

    func testGenerate() throws {
        var streamed = 0
        let out = try model.generate([Float](repeating: 0, count: 16_000), sampleRate: 16_000) {
            streamed += $0.count
        }
        XCTAssertEqual(out.userText, "What time is it?")
        XCTAssertEqual(out.text, "It is noon. Have a nice day.")
        XCTAssertEqual(out.sampleRate, 24_000)
        XCTAssertEqual(out.audio.count, streamed)
        XCTAssertGreaterThan(out.audio.count, 24_000)
        XCTAssertEqual(out.history.map(\.role), ["user", "assistant"])
        XCTAssertNotNil(out.timingsMs["first_audio"])

        let next = try model.generate([], sampleRate: 16_000, history: out.history)
        XCTAssertEqual(next.history.count, 4)
    }

    func testEventsStreamWhenNoCallbackIsGiven() async throws {
        let stream = try model.stream(realtime: false)
        stream.sendText("What time is it?")
        var sawDone = false
        for await event in stream.events {
            if case .done(let text, _, _) = event {
                XCTAssertEqual(text, "It is noon. Have a nice day.")
                sawDone = true
                break
            }
        }
        XCTAssertTrue(sawDone)
        stream.close()
    }
}
