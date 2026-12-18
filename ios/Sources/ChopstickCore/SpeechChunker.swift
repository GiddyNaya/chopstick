import Foundation

// Cutting a token stream into speakable chunks. A port of the chunker in
// `chopstick/tts.py`.

private let abbreviations = ["mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "etc.", "no."]
private let sentenceEnd = try! NSRegularExpression(pattern: "[.!?]+[\"')\\]]*\\s")
private let clauseEnd = try! NSRegularExpression(pattern: "[,;:—–]\\s")
/// Anything a small model might emit that should not be read aloud.
private let unspeakable = try! NSRegularExpression(
    pattern: "[*_#`~|<>\\[\\]{}\\\\]|[\\x{1F000}-\\x{1FAFF}\\x{2600}-\\x{27BF}]")
private let whitespaceRun = try! NSRegularExpression(pattern: "\\s+")

public func cleanForSpeech(_ text: String) -> String {
    func replace(_ regex: NSRegularExpression, in text: String, with replacement: String) -> String {
        regex.stringByReplacingMatches(
            in: text, range: NSRange(location: 0, length: (text as NSString).length),
            withTemplate: replacement)
    }
    let stripped = replace(unspeakable, in: text, with: "")
    return replace(whitespaceRun, in: stripped, with: " ").trimmingCharacters(in: .whitespacesAndNewlines)
}

/// Sentences are the unit, because a synthesizer fed word by word sounds like a
/// list. The first chunk may end at a clause so that audio starts sooner.
public struct SpeechChunker {
    private var buffer = ""
    private var first = true
    private let firstMinChars: Int
    private let maxChars: Int

    public init(firstMinChars: Int = 24, maxChars: Int = 220) {
        self.firstMinChars = firstMinChars
        self.maxChars = maxChars
    }

    /// Add text; returns the chunks that are now ready to be spoken.
    public mutating func push(_ delta: String) -> [String] {
        buffer += delta
        var out: [String] = []
        while let cut = findCut() {
            let whole = buffer as NSString
            let chunk = cleanForSpeech(whole.substring(to: cut))
            buffer = whole.substring(from: cut)
            if !chunk.isEmpty {
                out.append(chunk)
                first = false
            }
        }
        return out
    }

    /// Whatever is left when the text ends.
    public mutating func flush() -> [String] {
        let chunk = cleanForSpeech(buffer)
        buffer = ""
        return chunk.isEmpty ? [] : [chunk]
    }

    /// Offset (UTF-16) to cut the buffer at, if there is a good place yet.
    private func findCut() -> Int? {
        let whole = buffer as NSString
        let all = NSRange(location: 0, length: whole.length)

        for match in sentenceEnd.matches(in: buffer, range: all) {
            let end = match.range.location + match.range.length
            let head = whole.substring(to: end)
                .trimmingTrailingWhitespace()
                .lowercased()
            if !abbreviations.contains(where: head.hasSuffix) { return end }
        }
        if first {
            for match in clauseEnd.matches(in: buffer, range: all) {
                let end = match.range.location + match.range.length
                if end >= firstMinChars { return end }
            }
        }
        if whole.length > maxChars {
            let space = whole.range(
                of: " ", options: .backwards, range: NSRange(location: 0, length: maxChars))
            return space.location != NSNotFound && space.location > 0 ? space.location + 1 : maxChars
        }
        return nil
    }
}

extension String {
    fileprivate func trimmingTrailingWhitespace() -> String {
        var view = self[...]
        while let last = view.last, last.isWhitespace { view = view.dropLast() }
        return String(view)
    }
}
