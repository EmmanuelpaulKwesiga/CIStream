import AVFoundation
import Foundation

/// Which processing runs on the live stream.
nonisolated enum ProcessingMode: String, CaseIterable, Identifiable, Sendable {
    case unprocessed = "Unprocessed"
    case wiener      = "Wiener"
    case convTasNet  = "Conv-TasNet"

    var id: String { rawValue }

    var detail: String {
        switch self {
        case .unprocessed: return "Microphone signal passed through unchanged"
        case .wiener:      return "Classic Wiener noise suppression (SNR Engine settings below)"
        case .convTasNet:  return "Trained causal Conv-TasNet removes noise and competing voices"
        }
    }
}

/// Current mode, read by the audio thread.
nonisolated final class ModeBox: @unchecked Sendable {
    nonisolated(unsafe) var mode: ProcessingMode = .wiener
}

/// Output gain followed by a safety limiter. Runs last, in every mode.
///
/// Gain: user setting in dB. Limiter: no sample can exceed the ceiling;
/// gain reduction is instant when a peak would exceed it and recovers
/// smoothly (release time constant `releaseMS`).
nonisolated final class OutputStage: @unchecked Sendable {

    nonisolated(unsafe) var gainDB: Float = 0
    let ceilingDBFS: Float = -3
    let releaseMS: Float = 80

    /// Gain reduction applied by the limiter in the last block, in dB (<= 0).
    nonisolated(unsafe) private(set) var limiterReductionDB: Float = 0
    nonisolated(unsafe) private var limGain: Float = 1

    nonisolated func process(_ input: AVAudioPCMBuffer) -> AVAudioPCMBuffer {
        guard let out = AVAudioPCMBuffer(pcmFormat: input.format, frameCapacity: input.frameCapacity),
              let src = input.floatChannelData, let dst = out.floatChannelData
        else { return input }
        out.frameLength = input.frameLength
        let n = Int(input.frameLength)
        let channels = Int(input.format.channelCount)
        let gain = powf(10, gainDB / 20)
        let ceiling = powf(10, ceilingDBFS / 20)
        let release = 1 - expf(-1 / (releaseMS / 1000 * Float(input.format.sampleRate)))
        var minGain: Float = 1

        for i in 0..<n {
            var peak: Float = 0
            for c in 0..<channels { peak = max(peak, abs(src[c][i] * gain)) }
            let target: Float = peak > ceiling ? ceiling / peak : 1
            if target < limGain { limGain = target }                    // attack: instant
            else { limGain += (target - limGain) * release }            // release: smooth
            minGain = min(minGain, limGain)
            let g = gain * limGain
            for c in 0..<channels { dst[c][i] = src[c][i] * g }
        }
        limiterReductionDB = 20 * log10f(max(minGain, 1e-6))
        return out
    }
}

/// Frames scheduled on the player but not yet played. Used to drop blocks when
/// processing falls behind, so the delay cannot build up.
nonisolated final class PlaybackBacklog: @unchecked Sendable {
    private let lock = NSLock()
    private var frames = 0
    private var dropped = 0

    func add(_ n: Int) { lock.lock(); frames += n; lock.unlock() }
    func done(_ n: Int) { lock.lock(); frames = max(0, frames - n); lock.unlock() }
    func drop() { lock.lock(); dropped += 1; lock.unlock() }
    var pending: Int { lock.lock(); defer { lock.unlock() }; return frames }
    var droppedBlocks: Int { lock.lock(); defer { lock.unlock() }; return dropped }
    func reset() { lock.lock(); frames = 0; dropped = 0; lock.unlock() }
}

/// Lets the audio tap run only while open. Closing waits for a block that is
/// still running, so Stop never meets a buffer being handed to the player.
nonisolated final class TapGate: @unchecked Sendable {
    private let lock = NSLock()
    private var isOpen = false

    func open() { lock.lock(); isOpen = true; lock.unlock() }
    /// Waits for a running tap block to finish, then keeps new blocks out.
    func close() { lock.lock(); isOpen = false; lock.unlock() }
    func run(_ body: () -> Void) {
        lock.lock(); defer { lock.unlock() }
        if isOpen { body() }
    }
}
