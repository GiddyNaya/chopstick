import XCTest

@testable import ChopstickCore

/// The same cases as `tests/test_logic.py`.
final class LogicTests: XCTestCase {
    func testTurnDetector() {
        let atd = AdaptiveTurnDetector()
        let cases: [(String, TurnState)] = [
            ("What's the weather like today?", .complete),
            ("What is it?", .complete),
            ("Tell me a joke.", .complete),
            ("Yes.", .complete),
            ("Okay", .complete),
            ("I want to book a flight to", .incomplete),
            ("I was thinking that, um", .incomplete),
            ("So I went to the store and", .incomplete),
            ("Well,", .incomplete),
            ("Let me think...", .incomplete),
            ("", .incomplete),
            ("the red one", .neutral),
            ("Paris", .neutral),
        ]
        for (text, want) in cases {
            XCTAssertEqual(atd.classify(text), want, "\"\(text)\"")
        }
        XCTAssertLessThan(atd.holdFor("What time is it?"), atd.holdFor("Tell me a joke."))
        XCTAssertLessThan(atd.holdFor("Tell me a joke."), atd.holdFor("Paris"))
        XCTAssertLessThan(atd.holdFor("Paris"), atd.holdFor("I want to"))
        // Only questions and one-word answers are answered without any extra wait.
        XCTAssertTrue(atd.isClearlyFinished("What time is it?"))
        XCTAssertTrue(atd.isClearlyFinished("Yes."))
        XCTAssertFalse(atd.isClearlyFinished("I've been feeling tired all week."))
        XCTAssertFalse(atd.isClearlyFinished("Is it because of the"))
    }

    private func chunks(_ text: String) -> [String] {
        var chunker = SpeechChunker(firstMinChars: 24, maxChars: 220)
        var out: [String] = []
        let characters = Array(text)
        var index = 0
        while index < characters.count {  // token-ish deltas
            out += chunker.push(String(characters[index..<min(index + 3, characters.count)]))
            index += 3
        }
        return out + chunker.flush()
    }

    func testChunker() {
        XCTAssertEqual(chunks("Hello there. How are you?"), ["Hello there.", "How are you?"])
        // Decimals and abbreviations do not end a sentence.
        XCTAssertEqual(
            chunks("Pi is 3.14 roughly. Dr. Smith agrees."),
            ["Pi is 3.14 roughly.", "Dr. Smith agrees."])
        // The first chunk is cut at a clause so audio can start early; later ones are not.
        XCTAssertEqual(
            chunks("The sky looks blue during the day, because air scatters light, mostly blue. Yes."),
            ["The sky looks blue during the day,", "because air scatters light, mostly blue.", "Yes."])
        // Nothing is lost or reordered.
        let text = "One. Two! Three? Four, five and six"
        XCTAssertEqual(chunks(text).joined(separator: " "), text)
        let long = String(repeating: "word ", count: 100)
        XCTAssertTrue(chunks(long).allSatisfy { $0.count <= 220 })
        XCTAssertEqual(cleanForSpeech("**Sure!** Here's a `list`:\n# One 😀"), "Sure! Here's a list: One")
    }

    func testQuietTracker() {
        var quiet = QuietTracker()
        let loud = [Float](repeating: 0.2, count: 1600)
        let silent = [Float](repeating: 0, count: 1600)
        quiet.push(silent, sampleRate: 16_000)
        XCTAssertEqual(quiet.quietFor, 0.1, accuracy: 1e-9)
        quiet.push(loud, sampleRate: 16_000)
        XCTAssertEqual(quiet.quietFor, 0)
        for _ in 0..<5 { quiet.push(silent, sampleRate: 16_000) }
        XCTAssertEqual(quiet.quietFor, 0.5, accuracy: 1e-9)
    }

    /// The repository's own config.json parses to the same values Python reads.
    func testRepositoryConfig() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let config = try ChopstickConfig.load(modelDirectory: root)
        XCTAssertEqual(config.asr.arch, "small-streaming")
        XCTAssertEqual(config.asr.vadWindow, 0.5)
        XCTAssertEqual(config.turn.holdComplete, 0.6)
        XCTAssertEqual(config.turn.bargeInMinChars, 4)
        XCTAssertEqual(config.llm.path, "llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
        XCTAssertEqual(config.llm.maxTokens, 120)
        XCTAssertEqual(config.llm.systemPrompt, ChopstickConfig.defaultSystemPrompt)
        XCTAssertNil(config.tts.voice)
        XCTAssertEqual(config.tts.lookahead, 1.0)
    }
}
