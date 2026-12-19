import Foundation

// A live, full-duplex conversation with the model. A port of `chopstick/stream.py`.
//
// Push audio in with `send()` whenever it arrives; the model decides when the
// speaker's turn is over, and the reply comes back as events while it is still
// being generated. Talking over a reply cancels it. Nothing here touches an
// audio device.

public enum ChopstickEvent: Sendable {
    /// A chunk of the spoken reply: mono PCM at the model's output sample rate.
    case audio([Float])
    /// The user started talking.
    case speechStart
    /// In-progress transcript of the user's turn; it will change.
    case partial(String)
    /// Final text of the user's turn.
    case user(String)
    /// A piece of the reply's text, as it is written.
    case text(String)
    /// The reply was cut off: stop playback and drop queued audio.
    case interrupted
    /// The reply ended. `text` is what was actually heard.
    case done(text: String, interrupted: Bool, timings: ReplyTimings)
    /// A model component failed while replying.
    case failed(String)
}

/// Milliseconds after the user stopped talking.
public struct ReplyTimings: Sendable, Equatable {
    public var turnEnd: Int
    public var firstToken: Int?
    public var firstAudio: Int?
}

public final class ChopstickStream: @unchecked Sendable {
    private enum Input {
        case recognizer(RecognizerEvent, text: String, at: Double, spokeUntil: Double)
        case text(String)
        case interrupt
        case reset
        case stop
    }

    private let model: Chopstick
    private let config: ChopstickConfig
    private let realtime: Bool
    private let emit: (ChopstickEvent) -> Void
    private let turns: AdaptiveTurnDetector
    private let inbox = BlockingQueue<Input>()
    private let lock = NSLock()

    // Guarded by `lock`.
    private var quiet = QuietTracker()
    private var historyStore: [ChatMessage] = []
    private var voiceStore: String?
    private var responding = false
    private var closed = false

    // Only touched by the turn-taking thread.
    private var carry = ""  // what the user said before a reply nobody heard
    private var reply: Thread?
    private var replyDone = DispatchSemaphore(value: 1)
    private var cancel = CancelFlag()

    private var recognizerStream: RecognizerStream?
    private var brain: Thread?
    private let brainDone = DispatchSemaphore(value: 0)

    /// Events are also available here when no `onEvent` closure was given.
    public let events: AsyncStream<ChopstickEvent>

    init(
        model: Chopstick, realtime: Bool, voice: String?,
        onEvent: ((ChopstickEvent) -> Void)?
    ) throws {
        self.model = model
        self.config = model.config
        self.realtime = realtime
        self.turns = AdaptiveTurnDetector(model.config.turn)
        self.voiceStore = try model.checkVoice(voice)

        let (stream, continuation) = AsyncStream<ChopstickEvent>.makeStream()
        self.events = stream
        if let onEvent {
            continuation.finish()
            self.emit = onEvent
        } else {
            self.emit = { continuation.yield($0) }
            self.finishEvents = { continuation.finish() }
        }

        recognizerStream = try model.recognizer.open { [weak self] kind, text in
            self?.recognizerEvent(kind, text)
        }
        let thread = Thread { [weak self] in
            self?.run()
            self?.brainDone.signal()
        }
        thread.name = "chopstick-turns"
        brain = thread
        thread.start()
    }

    private var finishEvents: () -> Void = {}

    // ------------------------------------------------------------------ input

    /// Push mono audio from the user. Call from one thread.
    public func send(_ pcm: [Float], sampleRate: Int = ChopstickConfig.inputSampleRate) {
        lock.lock()
        quiet.push(pcm, sampleRate: sampleRate)
        let open = !closed
        lock.unlock()
        if open { recognizerStream?.feed(pcm, sampleRate: sampleRate) }
    }

    /// Skip speech recognition and treat `text` as a finished user turn.
    public func sendText(_ text: String) { inbox.put(.text(text)) }

    /// Stop the current reply.
    public func interrupt() { inbox.put(.interrupt) }

    /// Stop talking and forget the conversation.
    public func reset() { inbox.put(.reset) }

    /// The voice replies are spoken in. Setting it takes effect from the next sentence.
    public var voice: String? {
        lock.lock()
        defer { lock.unlock() }
        return voiceStore
    }

    public func setVoice(_ name: String?) throws {
        let checked = try model.checkVoice(name)
        lock.lock()
        voiceStore = checked
        lock.unlock()
    }

    /// True from the end of the user's turn until the reply has been heard.
    public var isResponding: Bool {
        lock.lock()
        defer { lock.unlock() }
        return responding
    }

    /// The conversation so far, as the model remembers it.
    public var history: [ChatMessage] {
        lock.lock()
        defer { lock.unlock() }
        return historyStore
    }

    public func close() {
        lock.lock()
        let wasClosed = closed
        closed = true
        lock.unlock()
        if wasClosed { return }
        recognizerStream?.close()
        inbox.put(.stop)
        brainDone.wait()
        finishEvents()
    }

    deinit { close() }

    // ------------------------------------------------------ turn-taking loop

    private func recognizerEvent(_ kind: RecognizerEvent, _ text: String) {
        let at = now()
        lock.lock()
        let quietFor = quiet.quietFor
        lock.unlock()
        inbox.put(
            .recognizer(
                kind, text: text.trimmingCharacters(in: .whitespacesAndNewlines), at: at,
                spokeUntil: at - quietFor))
    }

    private func run() {
        var pending: [String] = []  // finished segments of the turn in progress
        var spokeUntil = 0.0
        var deadline: Double?
        var extended = 0.0

        while true {
            let timeout = deadline.map { max(0.0, $0 - now()) }
            guard let input = inbox.get(timeout: timeout) else {
                lock.lock()
                let quietFor = quiet.quietFor
                lock.unlock()
                if quietFor < 0.1 && extended < 0.6 {
                    // The input is loud again, before the VAD has caught up.
                    deadline = now() + 0.15
                    extended += 0.15
                    continue
                }
                let text = pending.joined(separator: " ")
                pending = []
                deadline = nil
                beginResponse(text, spokeUntil: spokeUntil)
                continue
            }

            switch input {
            case .stop:
                stopResponse()
                return
            case .interrupt:
                stopResponse()
            case .reset:
                stopResponse()
                lock.lock()
                historyStore.removeAll()
                lock.unlock()
                carry = ""
                pending = []
                deadline = nil
            case .text(let text):
                pending = []
                deadline = nil
                beginResponse(text, spokeUntil: now())
            case .recognizer(.started, _, _, _):
                deadline = nil  // the user is talking again: keep the turn open
                emit(.speechStart)
            case .recognizer(.partial, let text, _, _):
                emit(.partial((pending + [text]).joined(separator: " ")))
                if isResponding && text.count >= config.turn.bargeInMinChars {
                    stopResponse()  // barge-in
                }
            case .recognizer(.completed, let text, let closedAt, let spoke):
                if text.split(whereSeparator: \.isWhitespace).count >= config.turn.minWords {
                    pending.append(text)
                    spokeUntil = spoke
                }
                if !pending.isEmpty {
                    let hold = turns.holdFor(pending.joined(separator: " "))
                    deadline = max(closedAt, spokeUntil + hold)
                    extended = 0.0
                }
            }
        }
    }

    // --------------------------------------------------------------- replies

    private func stopResponse() {
        guard reply != nil else { return }
        reply = nil
        cancel.set()
        replyDone.wait()
        replyDone.signal()
    }

    private func beginResponse(_ text: String, spokeUntil: Double) {
        stopResponse()
        var text = text
        if !carry.isEmpty {
            text = "\(carry) \(text)"
            carry = ""
        }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return }
        emit(.user(text))

        let cancel = CancelFlag()
        self.cancel = cancel
        lock.lock()
        responding = true
        lock.unlock()
        let committed = now()
        replyDone.wait()
        let thread = Thread { [self] in
            respond(userText: text, spokeUntil: spokeUntil, committed: committed, cancel: cancel)
            replyDone.signal()
        }
        thread.name = "chopstick-reply"
        reply = thread
        thread.start()
    }

    private func respond(userText: String, spokeUntil: Double, committed: Double, cancel: CancelFlag) {
        let tts = config.tts
        let rate = Double(model.outputSampleRate)
        let marks = Marks()
        let chunks = BlockingQueue<String?>()
        let speaking = DispatchSemaphore(value: 0)

        // Seconds of delivered audio that have not been played yet.
        func ahead() -> Double {
            guard marks.firstAudio != nil else { return 0 }
            return marks.playEnd - now()
        }

        let voiceThread = Thread { [self] in
            defer { speaking.signal() }
            while let next = chunks.get() {
                guard let chunk = next else { break }
                if cancel.isSet { continue }  // drain the queue
                marks.starts.append((marks.samples, chunk))
                do {
                    try model.speaker.speak(chunk, voice: voice, cancel: cancel) { [self] pcm in
                        if cancel.isSet { return }
                        let at = now()
                        if marks.firstAudio == nil { marks.firstAudio = at }
                        marks.samples += pcm.count
                        marks.playEnd = max(at, marks.playEnd) + Double(pcm.count) / rate
                        emit(.audio(pcm))
                        while realtime && !cancel.isSet && ahead() > tts.lookahead {
                            Thread.sleep(forTimeInterval: 0.02)
                        }
                    }
                } catch {
                    marks.failure = "\(error)"
                }
            }
            // The reply is over when it has been heard.
            while realtime && marks.samples > 0 && !cancel.isSet && ahead() > 0 {
                Thread.sleep(forTimeInterval: 0.02)
            }
        }
        voiceThread.name = "chopstick-tts"
        voiceThread.start()

        var chunker = SpeechChunker(firstMinChars: tts.firstChunkMinChars, maxChars: tts.chunkMaxChars)
        var replyText = ""
        do {
            try model.reasoner.generate(
                messages: model.messages(history: history, userText: userText),
                cancel: cancel, maxTokens: nil
            ) { delta in
                if marks.firstToken == nil { marks.firstToken = now() }
                replyText += delta
                emit(.text(delta))
                for chunk in chunker.push(delta) { chunks.put(chunk) }
            }
            if !cancel.isSet {
                for chunk in chunker.flush() { chunks.put(chunk) }
            }
        } catch {
            marks.failure = "\(error)"
        }
        chunks.put(nil)
        speaking.wait()

        let interrupted = cancel.isSet
        if interrupted {
            emit(.interrupted)
            // Remember only what the user actually heard.
            // Seconds of the reply that have come out of the speaker.
            let heard = marks.firstAudio == nil ? -1 : Double(marks.samples) / rate - max(0, ahead())
            if heard < config.turn.minHeard {
                replyText = ""
            } else {
                replyText = marks.starts
                    .filter { Double($0.0) < heard * rate }
                    .map(\.1)
                    .joined(separator: " ")
            }
        }
        replyText = replyText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !replyText.isEmpty {
            lock.lock()
            historyStore.append(ChatMessage(role: "user", content: userText))
            historyStore.append(ChatMessage(role: "assistant", content: replyText))
            lock.unlock()
        } else {
            // Cut off before it was heard: the user was still mid-thought, so
            // what they said belongs to their next turn.
            carry = userText
        }

        func ms(_ mark: Double?) -> Int? { mark.map { Int((($0 - spokeUntil) * 1000).rounded()) } }
        lock.lock()
        responding = false
        lock.unlock()
        if let failure = marks.failure { emit(.failed(failure)) }
        emit(
            .done(
                text: replyText, interrupted: interrupted,
                timings: ReplyTimings(
                    turnEnd: Int(((committed - spokeUntil) * 1000).rounded()),
                    firstToken: ms(marks.firstToken), firstAudio: ms(marks.firstAudio))))
    }
}

/// What one reply's threads share. The reply thread reads it only after the voice
/// thread has finished, except for the marks, which are written once.
private final class Marks: @unchecked Sendable {
    var firstToken: Double?
    var firstAudio: Double?
    var samples = 0
    /// When the speaker will have played everything delivered so far. Audio that arrives
    /// after the speaker ran dry starts playing when it arrives, so gaps between sentences
    /// on a slow device do not make the reply count as heard while it is still playing.
    var playEnd = 0.0
    var starts: [(Int, String)] = []  // (first sample, text) of each chunk
    var failure: String?
}
