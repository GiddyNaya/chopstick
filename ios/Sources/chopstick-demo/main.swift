// A command-line check of the Swift port on a Mac: runs the real model on a WAV file.
//
//   swift run -c release chopstick-demo <model folder> <phonon Core ML folder> <question.wav> <answer.wav>
//   swift run -c release chopstick-demo <model folder> <phonon Core ML folder> --live [seconds]
//
// The first form answers the recording once with `generate`, then again through a
// live stream, feeding the audio at real-time pace the way a microphone would.
// The second talks through this Mac's microphone and speakers.

import ChopstickRuntimes
import Foundation

func readWav(_ path: String) throws -> (pcm: [Float], sampleRate: Int) {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    func u16(_ at: Int) -> Int { Int(data[at]) | Int(data[at + 1]) << 8 }
    func u32(_ at: Int) -> Int { u16(at) | u16(at + 2) << 16 }
    guard data.count > 44, String(decoding: data[0..<4], as: UTF8.self) == "RIFF" else {
        throw ChopstickError("\(path) is not a WAV file")
    }
    var offset = 12
    var channels = 1
    var rate = 16_000
    var bits = 16
    while offset + 8 <= data.count {
        let id = String(decoding: data[offset..<offset + 4], as: UTF8.self)
        let size = u32(offset + 4)
        let body = offset + 8
        if id == "fmt " {
            channels = u16(body + 2)
            rate = u32(body + 4)
            bits = u16(body + 14)
        } else if id == "data" {
            guard bits == 16 else { throw ChopstickError("only 16-bit PCM WAV files are supported") }
            let frames = min(size, data.count - body) / (2 * channels)
            var pcm = [Float](repeating: 0, count: frames)
            for frame in 0..<frames {
                var sum = 0
                for channel in 0..<channels {
                    let at = body + (frame * channels + channel) * 2
                    sum += Int(Int16(truncatingIfNeeded: u16(at)))
                }
                pcm[frame] = Float(sum) / Float(channels) / 32768
            }
            return (pcm, rate)
        }
        offset = body + size + (size & 1)
    }
    throw ChopstickError("\(path) has no audio data")
}

func writeWav(_ path: String, _ pcm: [Float], sampleRate: Int) throws {
    var data = Data()
    func put<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
    data.append(contentsOf: Array("RIFF".utf8))
    put(UInt32(36 + pcm.count * 2))
    data.append(contentsOf: Array("WAVEfmt ".utf8))
    put(UInt32(16)); put(UInt16(1)); put(UInt16(1))
    put(UInt32(sampleRate)); put(UInt32(sampleRate * 2)); put(UInt16(2)); put(UInt16(16))
    data.append(contentsOf: Array("data".utf8))
    put(UInt32(pcm.count * 2))
    for sample in pcm { put(Int16(max(-1, min(1, sample)) * 32767)) }
    try data.write(to: URL(fileURLWithPath: path))
}

let arguments = CommandLine.arguments
guard arguments.count == 5 else {
    print("usage: chopstick-demo <model folder> <phonon Core ML folder> <question.wav> <answer.wav>")
    exit(2)
}

do {
    var started = Date()
    let model = try Chopstick.load(
        modelDirectory: URL(fileURLWithPath: arguments[1]),
        phononModels: URL(fileURLWithPath: arguments[2]))
    print(String(format: "loaded in %.1f s; %d voices", Date().timeIntervalSince(started), model.voices.count))

    if arguments[3] == "--live" {
        let seconds = Double(arguments[4]) ?? 60
        let echoCancellation = ProcessInfo.processInfo.environment["CHOPSTICK_NO_AEC"] == nil
        let audio = try LiveAudio(model: model, echoCancellation: echoCancellation) { event in
            switch event {
            case .user(let text): print("You:   \(text)")
            case .done(let text, let interrupted, let timings):
                print("Model: \(text)\(interrupted ? " (interrupted)" : "")  [first audio \(timings.firstAudio ?? -1) ms]")
            case .failed(let message): print("FAILED: \(message)")
            default: break
            }
        }
        print("Listening for \(Int(seconds)) s. Just talk.")
        Thread.sleep(forTimeInterval: seconds)
        audio.stop()
        print("stopped")
        exit(0)
    }

    let (pcm, rate) = try readWav(arguments[3])

    // ---- one utterance in, one reply out
    let out = try model.generate(pcm, sampleRate: rate)
    try writeWav(arguments[4], out.audio, sampleRate: out.sampleRate)
    print("\ngenerate()")
    print("  heard: \(out.userText)")
    print("  said:  \(out.text)")
    print("  timings (ms): \(out.timingsMs.sorted { $0.value < $1.value }.map { "\($0.key) \($0.value)" }.joined(separator: ", "))")
    print(String(format: "  wrote %@ (%.1f s)", arguments[4], Double(out.audio.count) / Double(out.sampleRate)))

    // ---- the same again, continuing the conversation
    let next = try model.generate(pcm, sampleRate: rate, history: out.history)
    print("  again, with history (\(next.history.count) messages): \(next.text)")
    print("  timings (ms): first_audio \(next.timingsMs["first_audio"] ?? -1), total \(next.timingsMs["total"] ?? -1)")

    // ---- live stream, audio fed at real-time pace
    print("\nstream()")
    let finished = DispatchSemaphore(value: 0)
    let samples = NSLock()
    var received = 0
    let stream = try model.stream { event in
        switch event {
        case .audio(let chunk):
            samples.lock(); received += chunk.count; samples.unlock()
        case .user(let text): print("  heard: \(text)")
        case .interrupted: print("  (reply cut off)")
        case .failed(let message): print("  FAILED: \(message)")
        case .done(let text, let interrupted, let timings):
            print("  said:  \(text)\(interrupted ? " (interrupted)" : "")")
            print("  after the user stopped: turn ended \(timings.turnEnd) ms, first token \(timings.firstToken ?? -1) ms, first audio \(timings.firstAudio ?? -1) ms")
            finished.signal()
        default: break
        }
    }
    started = Date()
    let block = rate / 25  // 40 ms
    var position = 0
    var done = false
    while !done && Date().timeIntervalSince(started) < 30 {
        let end = min(position + block, pcm.count)
        stream.send(position < pcm.count ? Array(pcm[position..<end]) : [Float](repeating: 0, count: block), sampleRate: rate)
        position += block
        done = finished.wait(timeout: .now() + .milliseconds(40)) == .success
    }
    stream.close()
    samples.lock()
    print(String(format: "  reply audio received: %.1f s", Double(received) / Double(model.outputSampleRate)))
    samples.unlock()
    if !done { print("  NO REPLY within 30 s"); exit(1) }

    // ---- another voice (switching voice takes a moment on Apple's runtime)
    let zoey = try model.generate(pcm, sampleRate: rate, voice: "Zoey")
    print("\nas Zoey: \(zoey.text) (first audio \(zoey.timingsMs["first_audio"] ?? -1) ms, including the voice switch)")
} catch {
    print("error: \(error)")
    exit(1)
}
