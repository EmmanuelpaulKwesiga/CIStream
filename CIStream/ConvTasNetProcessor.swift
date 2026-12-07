import AVFoundation
import CoreML
import Foundation

/// Causal Conv-TasNet speech enhancement for the live stream.
///
/// Device audio (any rate, channel 0) -> 16 kHz -> Core ML model in 256-sample
/// chunks (16 ms) -> device rate. The model's memory is passed from call to
/// call as `state_in` / `state_out`. Output buffers have the same length as the
/// input buffers; the processor adds a fixed delay of about one chunk.
nonisolated final class ConvTasNetProcessor: @unchecked Sendable {

    static let modelRate: Double = 16_000
    static let chunk = 256                      // samples at 16 kHz per model call
    static let stateSize = 783_539              // must match the exported model

    /// cLN history in seconds (encoder frames are 1 ms). Set from the main thread.
    nonisolated(unsafe) var historySeconds: Float = 4
    /// Set from the main thread; the audio thread clears the state before the next block.
    nonisolated(unsafe) var resetRequested = true

    private(set) var loadError: String?
    /// Mean model time per 16 ms chunk, in ms (audio thread writes, UI reads).
    nonisolated(unsafe) private(set) var modelMSPerChunk: Double = 0

    private let model: MLModel?
    private let audioIn: MLMultiArray
    private let maxFrames: MLMultiArray
    nonisolated(unsafe) private var state: MLMultiArray

    private let modelFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                            sampleRate: ConvTasNetProcessor.modelRate,
                                            channels: 1, interleaved: false)!
    nonisolated(unsafe) private var deviceFormat: AVAudioFormat?
    nonisolated(unsafe) private var down: AVAudioConverter?
    nonisolated(unsafe) private var up: AVAudioConverter?

    nonisolated(unsafe) private var in16: [Float] = []      // waiting for the model
    nonisolated(unsafe) private var outDev: [Float] = []    // cleaned, at device rate
    nonisolated(unsafe) private var primed = false

    init() {
        audioIn   = try! MLMultiArray(shape: [1, NSNumber(value: Self.chunk)], dataType: .float32)
        maxFrames = try! MLMultiArray(shape: [1], dataType: .float32)
        state     = try! MLMultiArray(shape: [1, NSNumber(value: Self.stateSize)], dataType: .float32)

        var loaded: MLModel? = nil
        if let url = Bundle.main.url(forResource: "ConvTasNetStream", withExtension: "mlmodelc") {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndGPU          // model is float32; the Neural Engine runs float16
            do { loaded = try MLModel(contentsOf: url, configuration: cfg) }
            catch { loadError = "Model failed to load: \(error.localizedDescription)" }
        } else {
            loadError = "ConvTasNetStream model not found in the app bundle"
        }
        model = loaded
    }

    var isAvailable: Bool { model != nil }

    // MARK: - Audio thread

    nonisolated func process(_ input: AVAudioPCMBuffer) -> AVAudioPCMBuffer {
        guard let model,
              let src = input.floatChannelData?[0],
              let out = AVAudioPCMBuffer(pcmFormat: input.format, frameCapacity: input.frameCapacity)
        else { return input }
        let n = Int(input.frameLength)
        out.frameLength = input.frameLength

        if resetRequested || deviceFormat?.sampleRate != input.format.sampleRate {
            reset(deviceRate: input.format.sampleRate)
            resetRequested = false
        }
        guard let deviceFormat, let down, let up else { return input }

        // 1. device rate -> 16 kHz
        if let mono = AVAudioPCMBuffer(pcmFormat: deviceFormat, frameCapacity: AVAudioFrameCount(n)) {
            mono.frameLength = AVAudioFrameCount(n)
            memcpy(mono.floatChannelData![0], src, n * MemoryLayout<Float>.stride)
            in16.append(contentsOf: convert(mono, with: down, to: modelFormat))
        }

        // 2. model, one 256-sample chunk at a time
        var cleaned16: [Float] = []
        while in16.count >= Self.chunk {
            if let y = runModel(model, samples: in16[0..<Self.chunk]) { cleaned16.append(contentsOf: y) }
            in16.removeFirst(Self.chunk)
        }

        // 3. 16 kHz -> device rate
        if !cleaned16.isEmpty,
           let buf = AVAudioPCMBuffer(pcmFormat: modelFormat, frameCapacity: AVAudioFrameCount(cleaned16.count)) {
            buf.frameLength = AVAudioFrameCount(cleaned16.count)
            cleaned16.withUnsafeBufferPointer {
                memcpy(buf.floatChannelData![0], $0.baseAddress!, cleaned16.count * MemoryLayout<Float>.stride)
            }
            outDev.append(contentsOf: convert(buf, with: up, to: deviceFormat))
        }

        // 4. fixed-delay output: start once one chunk of reserve has built up
        let chunkDev = Int((Double(Self.chunk) * deviceFormat.sampleRate / Self.modelRate).rounded(.up))
        if !primed && outDev.count >= n + chunkDev { primed = true }
        let maxBacklog = n + 3 * chunkDev                    // keep the delay bounded
        if outDev.count > maxBacklog { outDev.removeFirst(outDev.count - maxBacklog) }

        let channels = Int(out.format.channelCount)
        for c in 0..<channels {
            let dst = out.floatChannelData![c]
            if primed && outDev.count >= n {
                outDev.withUnsafeBufferPointer { memcpy(dst, $0.baseAddress!, n * MemoryLayout<Float>.stride) }
            } else {
                memset(dst, 0, n * MemoryLayout<Float>.stride)
            }
        }
        if primed && outDev.count >= n { outDev.removeFirst(n) }
        return out
    }

    nonisolated private func runModel(_ model: MLModel, samples: ArraySlice<Float>) -> [Float]? {
        let p = audioIn.dataPointer.assumingMemoryBound(to: Float.self)
        for (i, v) in samples.enumerated() { p[i] = v }
        maxFrames[0] = NSNumber(value: max(historySeconds, 0.5) * 1000)

        let t0 = CFAbsoluteTimeGetCurrent()
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
                "audio": MLFeatureValue(multiArray: audioIn),
                "state_in": MLFeatureValue(multiArray: state),
                "max_frames": MLFeatureValue(multiArray: maxFrames)]),
              let result = try? model.prediction(from: provider),
              let y = result.featureValue(for: "enhanced")?.multiArrayValue,
              let s = result.featureValue(for: "state_out")?.multiArrayValue
        else { return nil }
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000
        modelMSPerChunk = modelMSPerChunk == 0 ? ms : 0.95 * modelMSPerChunk + 0.05 * ms

        state = s
        return y.withUnsafeBufferPointer(ofType: Float.self) { Array($0.prefix(Self.chunk)) }
    }

    nonisolated private func reset(deviceRate: Double) {
        let p = state.dataPointer.assumingMemoryBound(to: Float.self)
        memset(p, 0, Self.stateSize * MemoryLayout<Float>.stride)
        in16.removeAll(keepingCapacity: true)
        outDev.removeAll(keepingCapacity: true)
        primed = false
        let dev = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: deviceRate,
                                channels: 1, interleaved: false)!
        deviceFormat = dev
        down = AVAudioConverter(from: dev, to: modelFormat)
        up   = AVAudioConverter(from: modelFormat, to: dev)
    }

    /// Streaming sample-rate conversion; the converter keeps its filter state between calls.
    nonisolated private func convert(_ buffer: AVAudioPCMBuffer, with converter: AVAudioConverter,
                                     to format: AVAudioFormat) -> [Float] {
        let ratio = format.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio + 64)
        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return [] }
        nonisolated(unsafe) var fed = false
        var error: NSError?
        _ = converter.convert(to: out, error: &error) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true
            status.pointee = .haveData
            return buffer
        }
        guard error == nil, out.frameLength > 0 else { return [] }
        return Array(UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
    }
}
