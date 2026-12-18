import ChopstickCore
import Foundation
import PhononTTS

/// Streaming speech synthesis with Gradium Phonon 31m. A port of the `Speaker` in
/// `chopstick/tts.py`, on Phonon's Swift runtime.
///
/// On Apple devices Phonon runs as Core ML models (on the Neural Engine), not
/// from the GGUF file the other platforms use, so it loads Gradium's Core ML
/// bundle `phonon-31m-en-coreml`, which carries the same 42 named voices.
///
/// One Phonon instance speaks one utterance at a time, so replies from several
/// conversations queue here.
public final class PhononSpeaker: Speaker {
    public let sampleRate = Int(Phonon.sampleRate)
    public let voices: [String]
    private let tts: Phonon
    private let defaultVoice: String
    private let busy = NSLock()

    /// `models` is the unpacked Core ML bundle. It must be writable: Core ML keeps
    /// compiled models beside the packages (see `PhononModels.install`).
    public init(config: ChopstickConfig.Tts, models: URL, computeUnit: ComputeUnit = .neuralEngine) throws {
        guard FileManager.default.fileExists(atPath: models.appendingPathComponent("bundle.json").path) else {
            throw ChopstickError("\(models.path) is not a Phonon Core ML bundle (no bundle.json)")
        }
        let tts = try blocking { try await Phonon.load(models: models, language: .english, computeUnit: computeUnit) }
        self.tts = tts
        voices = tts.voices
        if let wanted = config.voice {
            guard voices.contains(wanted) else {
                throw ChopstickError("unknown voice \"\(wanted)\" in config; the bundle has \(voices.count) voices")
            }
            defaultVoice = wanted
        } else {
            defaultVoice = voices.contains("default") ? "default" : tts.voice
        }
    }

    public func warmUp() throws {
        try speak("Hi.", voice: nil, cancel: nil, onAudio: { _ in })
    }

    public func speak(
        _ text: String, voice: String?, cancel: CancelFlag?, onAudio: @escaping ([Float]) -> Void
    ) throws {
        while !busy.try() {
            if cancel?.isSet == true { return }
            Thread.sleep(forTimeInterval: 0.01)
        }
        defer { busy.unlock() }

        let tts = self.tts
        let wanted = voice ?? defaultVoice
        let deliver = Unchecked(onAudio)
        let finished = DispatchSemaphore(value: 0)
        let failure = Unchecked<Error?>(nil, mutable: true)
        let task = Task {
            do {
                // Switching voice re-conditions the model, which takes 0.3-0.8 s, so a
                // conversation that keeps one voice never pays it.
                if tts.voice != wanted { try await tts.setVoice(wanted) }
                try await tts.speak(text) { deliver.value($0) }
            } catch is CancellationError {
            } catch {
                failure.value = error
            }
            finished.signal()
        }
        // Cancelling the task stops generation at the next 80 ms chunk.
        while finished.wait(timeout: .now() + .milliseconds(20)) == .timedOut {
            if cancel?.isSet == true { task.cancel() }
        }
        if let error = failure.value, cancel?.isSet != true { throw error }
    }
}

/// Run async work to completion from a thread that is not part of Swift's
/// cooperative pool (the pipeline's own threads, or app start-up).
func blocking<T>(_ work: @escaping @Sendable () async throws -> T) throws -> T {
    let done = DispatchSemaphore(value: 0)
    let result = Unchecked<Result<T, Error>?>(nil, mutable: true)
    Task.detached {
        do { result.value = .success(try await work()) } catch { result.value = .failure(error) }
        done.signal()
    }
    done.wait()
    return try result.value!.get()
}

/// Carries a value across a concurrency boundary that the compiler cannot see is safe.
final class Unchecked<Value>: @unchecked Sendable {
    var value: Value
    init(_ value: Value, mutable: Bool = false) { self.value = value }
}
