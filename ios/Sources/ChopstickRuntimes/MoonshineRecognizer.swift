import ChopstickCore
import Foundation
import MoonshineVoice

/// Speech recognition with Moonshine Small (streaming, quantized, ONNX Runtime). A port of
/// `chopstick/asr.py`. One recognizer holds the network; any number of streams
/// can listen through it at the same time, each from its own thread.
public final class MoonshineRecognizer: Recognizer {
    fileprivate let transcriber: Transcriber
    fileprivate let updateInterval: Double
    private let oneShot = NSLock()

    public init(config: ChopstickConfig.Asr, modelDirectory: URL) throws {
        let archs: [String: ModelArch] = [
            "small-streaming": .smallStreaming, "tiny-streaming": .tinyStreaming,
            "medium-streaming": .mediumStreaming, "tiny": .tiny,
        ]
        guard let arch = archs[config.arch] else {
            throw ChopstickError("asr arch must be one of \(archs.keys.sorted()), got \"\(config.arch)\"")
        }
        let path = modelDirectory.appendingPathComponent(config.path).path
        guard FileManager.default.fileExists(atPath: path) else {
            throw ChopstickError("\(path) is missing")
        }
        var options = [TranscriberOption(name: "vad_window_duration", value: String(config.vadWindow))]
        if let threshold = config.vadThreshold {
            options.append(TranscriberOption(name: "vad_threshold", value: String(threshold)))
        }
        transcriber = try Transcriber(modelPath: path, modelArch: arch, options: options)
        updateInterval = config.updateInterval
    }

    public func transcribe(_ pcm: [Float], sampleRate: Int) throws -> String {
        oneShot.lock()
        defer { oneShot.unlock() }
        let transcript = try transcriber.transcribeWithoutStreaming(
            audioData: pcm, sampleRate: Int32(sampleRate))
        return transcript.lines
            .map { $0.text.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }

    public func open(onEvent: @escaping (RecognizerEvent, String) -> Void) throws -> RecognizerStream {
        try MoonshineRecognizerStream(self, onEvent: onEvent)
    }
}

private final class MoonshineRecognizerStream: RecognizerStream {
    private let stream: MoonshineVoice.Stream
    private let interval: Double
    private var sinceUpdate = 0.0
    private var lastPass = 0.0
    private var isOpen = true

    init(_ recognizer: MoonshineRecognizer, onEvent: @escaping (RecognizerEvent, String) -> Void) throws {
        // The library's own update timer is coarse (about twice a second), which
        // adds up to half a second to every endpoint. Updates are driven from
        // feed() instead, so its timer is switched off here.
        stream = try recognizer.transcriber.createStream(updateInterval: 1e9)
        interval = recognizer.updateInterval
        stream.addListener { event in
            switch event {
            case let started as LineStarted: onEvent(.started, started.line.text)
            case let changed as LineTextChanged: onEvent(.partial, changed.line.text)
            case let completed as LineCompleted: onEvent(.completed, completed.line.text)
            default: break
            }
        }
        try stream.start()
    }

    func feed(_ pcm: [Float], sampleRate: Int) {
        guard isOpen, !pcm.isEmpty else { return }
        do {
            try stream.addAudio(pcm, sampleRate: Int32(sampleRate))
            sinceUpdate += Double(pcm.count) / Double(sampleRate)
            // A pass must cover at least as much audio as the last one took to
            // compute, so a busy device batches instead of falling behind.
            if sinceUpdate >= max(interval, lastPass) {
                let started = ProcessInfo.processInfo.systemUptime
                try stream.updateTranscription(flags: TranscribeStreamFlags.flagForceUpdate)
                lastPass = ProcessInfo.processInfo.systemUptime - started
                sinceUpdate = 0
            }
        } catch {
            // A failed block is dropped; the next one carries on.
        }
    }

    func close() {
        guard isOpen else { return }
        isOpen = false
        try? stream.stop()
        stream.close()
    }
}
