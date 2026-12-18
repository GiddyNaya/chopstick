@_exported import ChopstickCore
import Foundation
import PhononTTS

extension Chopstick {
    /// Load Chopstick v1 with its three networks.
    ///
    /// - Parameters:
    ///   - modelDirectory: the model folder: `config.json`, `asr/` and `llm/` (the
    ///     same files as the Hugging Face repository; `tts/` is not used on Apple
    ///     devices).
    ///   - phononModels: Gradium's unpacked Core ML bundle `phonon-31m-en-coreml`,
    ///     in a writable location. In an app, pass the URL that
    ///     `PhononModels.install(bundled:)` returns.
    ///   - voiceComputeUnit: where Phonon runs. The Neural Engine is the fast path
    ///     on iPhone; `.cpu` is a fallback.
    ///   - configure: change settings before the networks load, for example
    ///     `{ $0.llm.systemPrompt = "..." ; $0.tts.voice = "Zoey" }`.
    ///
    /// Loading blocks for a second or two (about ten more the first time, while
    /// Core ML compiles the voice for the device), so call it off the main thread.
    public static func load(
        modelDirectory: URL,
        phononModels: URL,
        voiceComputeUnit: ComputeUnit = .neuralEngine,
        configure: (inout ChopstickConfig) -> Void = { _ in }
    ) throws -> Chopstick {
        var config = try ChopstickConfig.load(modelDirectory: modelDirectory)
        configure(&config)

        let recognizer = try MoonshineRecognizer(config: config.asr, modelDirectory: modelDirectory)
        let reasoner = try LlamaReasoner(config: config.llm, modelDirectory: modelDirectory)
        try reasoner.warmUp()
        let speaker = try PhononSpeaker(
            config: config.tts, models: phononModels, computeUnit: voiceComputeUnit)
        try speaker.warmUp()
        return Chopstick(config: config, recognizer: recognizer, reasoner: reasoner, speaker: speaker)
    }
}
