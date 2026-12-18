import Foundation

// Adaptive turn detection. A port of `chopstick/turn.py`.
//
// Moonshine's VAD closes a segment as soon as the speaker pauses. A pause is not
// always the end of a turn ("I'd like to book a flight to ... um ..."), and
// waiting a fixed second after every pause makes the assistant feel slow. The
// detector looks at what was said and adapts how long to hold before the reply
// starts. If speech resumes during the hold, the segments are joined into one turn.

/// Words that almost never end a turn.
private let dangling: Set<String> = Set(
    """
    a an the and but or nor so because although though while if unless until
    when where which who whom whose that than then as since whether
    to of in on at by for with from into onto about over under between through
    during without within is are was were am be been being do does did have
    has had will would can could should shall may might must
    my your his her its our their this these those some any every each
    i we you he she they it not very really just also plus like
    um uh er ah hmm mm erm well
    """.split(whereSeparator: { $0 == " " || $0 == "\n" }).map(String.init)
)

/// Short utterances that are complete on their own.
private let closed: Set<String> = Set(
    """
    yes yeah yep yup no nope nah ok okay sure thanks please stop cancel hello hi
    hey bye goodbye right correct exactly maybe definitely absolutely continue
    """.split(whereSeparator: { $0 == " " || $0 == "\n" }).map(String.init)
)

private let wordPattern = try! NSRegularExpression(pattern: "[a-z0-9']+")

func words(in text: String) -> [String] {
    let lower = text.lowercased() as NSString
    return wordPattern.matches(in: lower as String, range: NSRange(location: 0, length: lower.length))
        .map { lower.substring(with: $0.range) }
}

public enum TurnState: String, Sendable {
    case complete, incomplete, neutral
}

public struct AdaptiveTurnDetector: Sendable {
    public var config: ChopstickConfig.Turn

    public init(_ config: ChopstickConfig.Turn = .init()) {
        self.config = config
    }

    /// Whether the turn so far reads as finished, unfinished, or can't tell.
    public func classify(_ text: String) -> TurnState {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let found = words(in: text)
        guard let last = found.last else { return .incomplete }

        for ending in ["...", "…", ",", "-", "—", ":", ";"] where text.hasSuffix(ending) {
            return .incomplete
        }
        if dangling.contains(last) && !text.hasSuffix("?") {
            // "What is it?" ends on a dangling word but is a finished question.
            return .incomplete
        }
        if text.hasSuffix("?") || text.hasSuffix("!") { return .complete }
        if found.count <= 2 && found.allSatisfy(closed.contains) { return .complete }
        if text.hasSuffix(".") && found.count >= 3 { return .complete }
        return .neutral
    }

    /// A question or a one-word answer: safe to reply to without waiting.
    public func isClearlyFinished(_ text: String) -> Bool {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard classify(text) == .complete else { return false }
        return text.hasSuffix("?") || text.hasSuffix("!") || words(in: text).allSatisfy(closed.contains)
    }

    /// Seconds of silence after which the turn so far counts as over.
    public func holdFor(_ text: String) -> Double {
        if isClearlyFinished(text) { return config.holdQuestion }
        switch classify(text) {
        case .complete: return config.holdComplete
        case .neutral: return config.holdNeutral
        case .incomplete: return config.holdIncomplete
        }
    }
}

/// How long the microphone has been quiet, from signal energy alone.
///
/// Much faster than a neural VAD (no smoothing window) and much less reliable, so
/// it only measures the silence, and Moonshine's VAD decides what is speech.
public struct QuietTracker: Sendable {
    private var floor: Double
    private let minFloor: Double
    /// Seconds since the last loud block.
    public private(set) var quietFor = 0.0

    public init(floor: Double = 0.003) {
        self.floor = floor
        self.minFloor = floor
    }

    public mutating func push(_ pcm: [Float], sampleRate: Int) {
        guard !pcm.isEmpty else { return }
        var sum = 0.0
        for sample in pcm { sum += Double(sample) * Double(sample) }
        let rms = (sum / Double(pcm.count)).squareRoot()
        let seconds = Double(pcm.count) / Double(sampleRate)
        if rms > max(floor * 3.0, 0.008) {
            quietFor = 0.0
            // Drift up slowly, so steady noise stops counting as speech.
            floor += (rms - floor) * min(1.0, seconds / 30.0)
        } else {
            quietFor += seconds
            floor = max(minFloor, floor + (rms - floor) * min(1.0, seconds / 0.5))
        }
    }
}
