import AVFoundation
import ChopstickCore

/// A spoken conversation through the device's microphone and speaker.
///
/// This is not part of the model, which only takes and returns audio samples. It
/// is the usual way to connect it on Apple devices: one `AVAudioEngine` with
/// voice processing switched on, so the system's echo canceller removes the
/// model's own voice from the microphone and the user can talk over a reply on
/// the loudspeaker.
///
///     let audio = try LiveAudio(model: model) { event in
///         if case .user(let text) = event { print("You:", text) }
///     }
///     ...
///     audio.stop()
///
/// The app needs `NSMicrophoneUsageDescription` in its Info.plist.
public final class LiveAudio {
    public let stream: ChopstickStream
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    // Speech recognition runs inside `send`, so it must not run on the audio thread.
    private let feeding = DispatchQueue(label: "chopstick-microphone")
    private var running = true

    /// - Parameter echoCancellation: route audio through the system's voice
    ///   processing, so the microphone does not pick up the reply. Leave it on
    ///   unless the user is wearing headphones.
    public init(
        model: Chopstick, voice: String? = nil, echoCancellation: Bool = true,
        onEvent: ((ChopstickEvent) -> Void)? = nil
    ) throws {
        guard
            let format = AVAudioFormat(
                standardFormatWithSampleRate: Double(model.outputSampleRate), channels: 1)
        else { throw ChopstickError("could not make a playback format") }
        self.format = format

        #if os(iOS)
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(
                .playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker, .allowBluetooth])
            try session.setActive(true)
        #endif
        if echoCancellation { try engine.inputNode.setVoiceProcessingEnabled(true) }
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)

        let player = self.player
        stream = try model.stream(voice: voice) { event in
            switch event {
            case .audio(let pcm):
                guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count))
                else { break }
                buffer.frameLength = AVAudioFrameCount(pcm.count)
                pcm.withUnsafeBufferPointer { source in
                    buffer.floatChannelData![0].update(from: source.baseAddress!, count: pcm.count)
                }
                player.scheduleBuffer(buffer)
            case .interrupted:
                player.stop()  // drops everything scheduled
                player.play()
            default: break
            }
            onEvent?(event)
        }

        let input = engine.inputNode
        let inputFormat = input.outputFormat(forBus: 0)
        let rate = Int(inputFormat.sampleRate)
        input.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { [weak self] buffer, _ in
            guard let channels = buffer.floatChannelData else { return }
            // Voice processing can deliver several channels; the first is the voice.
            let pcm = Array(UnsafeBufferPointer(start: channels[0], count: Int(buffer.frameLength)))
            self?.feeding.async { [weak self] in
                guard let self, self.running else { return }
                self.stream.send(pcm, sampleRate: rate)
            }
        }
        engine.prepare()
        try engine.start()
        player.play()
    }

    /// Stop listening and speaking, and end the conversation.
    public func stop() {
        feeding.sync { running = false }
        engine.inputNode.removeTap(onBus: 0)
        player.stop()
        engine.stop()
        stream.close()
    }
}
