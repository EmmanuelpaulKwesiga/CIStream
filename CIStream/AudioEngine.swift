import AVFoundation
import Observation
import Foundation

struct PendingSession: Identifiable {
    let id                  = UUID()
    let scene:              String
    let suppressionStrength: Float
    let sceDepth:           Float
    let trebleBoost:        Float
    let durationSeconds:    Double
    let estimatedSNRdB:     Float?
    let noiseFloorDB:       Float?
    let minSNRdB:           Float?
    let maxSNRdB:           Float?
    let mode:               String
    let outputGainDB:       Float
    let takeID:             String?
}

@Observable
@MainActor
final class AudioEngine {

    // MARK: - Observable state

    enum Status: Equatable {
        case stopped
        case running
        case error(String)
    }

    private(set) var status: Status = .stopped
    private(set) var micPermission: Bool? = nil
    private(set) var inputLevelDB: Float = -80
    private(set) var inputPortName  = "—"
    private(set) var outputPortName = "—"
    private(set) var latencyMS: Double = 0
    private(set) var modelMSPerChunk: Double = 0      // Conv-TasNet compute time per 16 ms chunk
    private(set) var limiterReductionDB: Float = 0     // safety limiter activity (0 = idle)
    private(set) var droppedBlocks = 0                 // blocks skipped because processing fell behind

    /// Model chunk (256 = 16 ms, 512 = 32 ms) and compute units. Changed only while stopped.
    var modelChunk: Int = 512 {
        didSet { if !isRunning { tasnet.configure(chunk: modelChunk, compute: modelCompute) } }
    }
    var modelCompute: ModelCompute = .cpuGPU {
        didSet { if !isRunning { tasnet.configure(chunk: modelChunk, compute: modelCompute) } }
    }
    var modelChunkMS: Double { Double(tasnet.chunk) / 16.0 }
    var modelError: String? { tasnet.loadError }
    var modelAvailable: Bool { tasnet.isAvailable }

    var processingMode: ProcessingMode = .convTasNet {
        didSet {
            modeBox.mode = processingMode
            if processingMode == .convTasNet { tasnet.resetRequested = true }
        }
    }
    var outputGainDB: Float = 0 {
        didSet { output.gainDB = outputGainDB }
    }
    var pendingSession: PendingSession? = nil

    // Recording of takes (mic input + streamed output) for offline SI-SNR analysis
    var recordTakes = false
    var takeType: TakeType = .mix
    private(set) var recordingTakeID: String? = nil
    private(set) var takeCount = TakeRecorder.takeCount
    private(set) var recordError: String? = nil
    var isRecordingTake: Bool { recordingTakeID != nil }
    private var currentTake: TakeInfo? = nil
    private var lastRestart = Date.distantPast

    private var sessionStart: Date? = nil

    var suppressionStrength: Float = 0 {
        didSet { processor.parameters.suppressionStrength = suppressionStrength }
    }
    var sceDepth: Float = 0 {
        didSet { processor.parameters.sceDepth = sceDepth }
    }
    var trebleBoost: Float = 0 {
        didSet { processor.parameters.trebleBoost = trebleBoost }
    }

    private(set) var currentScene: SceneProfile = .quiet

    func setScene(_ scene: SceneProfile) {
        currentScene        = scene
        suppressionStrength = scene.defaultSuppression
        sceDepth            = scene.defaultSCE
        trebleBoost         = scene.defaultTreble
        processor.resetNoiseEstimate()
    }

    var isRunning: Bool { status == .running }

    // MARK: - Audio objects (audio-thread accessible)
    // avEngine and player lack Sendable conformance, marked nonisolated(unsafe).
    // processor is a Sendable final class — no annotation needed.

    nonisolated(unsafe) private let avEngine = AVAudioEngine()
    nonisolated(unsafe) private let player   = AVAudioPlayerNode()
    private              let processor       = DSPProcessor()
    private              let tasnet          = ConvTasNetProcessor()
    private              let output          = OutputStage()
    private              let modeBox         = ModeBox()
    private              let recorder        = TakeRecorder()
    private              let backlog         = PlaybackBacklog()
    private              let tapGate         = TapGate()

    // MARK: - Notification observer tokens
    // Held in a plain (nonisolated) box so deinit can remove them
    // without crossing the @MainActor boundary.
    private let tokens = ObserverTokens()

    init() {
        if !tasnet.isAvailable { processingMode = .wiener }
        modeBox.mode = processingMode
        observeSystemEvents()
    }

    // MARK: - Public API

    func requestMicPermission() async {
        micPermission = await AVAudioApplication.requestRecordPermission()
    }

    func start() {
        guard status != .running, micPermission == true else { return }
        do {
            try activateSession()
            try buildGraph()
            startTakeIfNeeded()
            try avEngine.start()
            player.play()
            status       = .running
            sessionStart = Date()
            processor.resetSessionSNRStats()
            tasnet.resetRequested = true
            droppedBlocks = 0
            refreshRouteAndLatency()
        } catch {
            let msg = (error as NSError).code == 561_017_449
                ? "Cannot start during a phone call"
                : error.localizedDescription
            status = .error(msg)
            if let t = currentTake {
                _ = recorder.stop()
                try? FileManager.default.removeItem(at: TakeRecorder.folder.appendingPathComponent(t.inputFile))
                try? FileManager.default.removeItem(at: TakeRecorder.folder.appendingPathComponent(t.outputFile))
                currentTake = nil
                recordingTakeID = nil
            }
        }
    }

    private func startTakeIfNeeded() {
        recordError = nil
        guard recordTakes else { return }
        let rate = avEngine.inputNode.outputFormat(forBus: 0).sampleRate
        let id = TakeRecorder.newID(scene: currentScene.rawValue,
                                    mode: processingMode.rawValue, type: takeType)
        guard recorder.start(id: id, sampleRate: rate) else {
            recordError = "Could not create the recording files"
            return
        }
        currentTake = TakeInfo(id: id, start: Date(), scene: currentScene.rawValue,
                               mode: processingMode.rawValue, takeType: takeType,
                               outputGainDB: outputGainDB, suppression: suppressionStrength,
                               sceDepth: sceDepth, trebleBoost: trebleBoost, sampleRate: rate)
        recordingTakeID = id
    }

    func stop() {
        guard status == .running else { return }
        teardownGraph()
        status       = .stopped
        inputLevelDB = -80

        let duration = Date().timeIntervalSince(sessionStart ?? Date())
        sessionStart = nil
        let snr = processor.sessionSNRSummary()

        var takeID: String? = nil
        var referenceTake = false              // speech-only / noise-only takes are not rated
        if var t = currentTake {
            referenceTake = t.takeType != .mix
            t.durationSeconds = recorder.stop()
            t.outputGainDB = outputGainDB
            TakeRecorder.appendToManifest(t)
            takeID = t.id
            takeCount = TakeRecorder.takeCount
            currentTake = nil
            recordingTakeID = nil
        }

        if duration >= 5 && !referenceTake {
            pendingSession = PendingSession(
                scene:               currentScene.rawValue,
                suppressionStrength: suppressionStrength,
                sceDepth:            sceDepth,
                trebleBoost:         trebleBoost,
                durationSeconds:     duration,
                estimatedSNRdB:      snr.meanSNRdB,
                noiseFloorDB:        snr.noiseFloorDB,
                minSNRdB:            snr.minSNRdB,
                maxSNRdB:            snr.maxSNRdB,
                mode:                processingMode.rawValue,
                outputGainDB:        outputGainDB,
                takeID:              takeID
            )
        }
    }

    func clearPendingSession() { pendingSession = nil }

    func deleteAllTakes() {
        guard !isRunning else { return }
        TakeRecorder.deleteAll()
        takeCount = 0
    }

    // MARK: - Private — session

    private func activateSession() throws {
        #if os(iOS)
        let s = AVAudioSession.sharedInstance()
        // .allowBluetooth    → HFP/SCO profile used by MFi CI processors
        // .allowBluetoothA2DP → A2DP stereo streaming
        try s.setCategory(.playAndRecord,
                          mode: .measurement,
                          options: [.allowBluetooth, .allowBluetoothA2DP, .mixWithOthers])
        try s.setPreferredIOBufferDuration(256.0 / 44_100.0)   // ~5.8 ms
        try s.setActive(true)
        #endif
    }

    // MARK: - Private — graph

    private func buildGraph() throws {
        let input  = avEngine.inputNode
        let format = input.outputFormat(forBus: 0)

        if player.engine == nil { avEngine.attach(player) }
        avEngine.connect(player, to: avEngine.mainMixerNode, format: format)

        // Capture nonisolated references for the audio-thread tap block.
        let playerRef    = player
        let processorRef = processor
        let tasnetRef    = tasnet
        let outputRef    = output
        let modeRef      = modeBox
        let recorderRef  = recorder
        let backlogRef   = backlog
        let gateRef      = tapGate
        backlogRef.reset()
        // Most audio that may wait for playback: 150 ms, at least two blocks.
        let maxPending = max(Int(format.sampleRate * 0.15), 2 * 256)

        input.installTap(onBus: 0, bufferSize: 256, format: format) { buffer, _ in
          gateRef.run {
            let level     = AudioEngine.rmsDB(buffer)
            processorRef.trackLevel(level)
            let processed: AVAudioPCMBuffer
            switch modeRef.mode {
            case .unprocessed: processed = buffer
            case .wiener:      processed = processorRef.process(buffer)
            case .convTasNet:  processed = tasnetRef.process(buffer)
            }
            let streamed = outputRef.process(processed)
            let n = Int(streamed.frameLength)
            if backlogRef.pending + n > max(maxPending, 2 * n) {
                backlogRef.drop()                       // behind real time: skip this block
            } else {
                backlogRef.add(n)
                playerRef.scheduleBuffer(streamed) { backlogRef.done(n) }
            }
            recorderRef.write(input: buffer, output: streamed)
            let dropped = backlogRef.droppedBlocks
            let modelMS = tasnetRef.modelMSPerChunk
            let limDB   = outputRef.limiterReductionDB
            Task { @MainActor [weak self] in
                self?.inputLevelDB       = level
                self?.modelMSPerChunk    = modelMS
                self?.limiterReductionDB = limDB
                self?.droppedBlocks      = dropped
            }
          }
        }
        gateRef.open()
    }

    // MARK: - Private — metering

    nonisolated private static func rmsDB(_ buffer: AVAudioPCMBuffer) -> Float {
        guard let data = buffer.floatChannelData?[0],
              buffer.frameLength > 0 else { return -80 }
        let n = Int(buffer.frameLength)
        var sum: Float = 0
        for i in 0..<n { sum += data[i] * data[i] }
        let rms = sqrtf(sum / Float(n))
        return rms > 0 ? max(-80, 20 * log10f(rms)) : -80
    }

    // MARK: - Private — route / latency

    private func refreshRouteAndLatency() {
        #if os(iOS)
        let s = AVAudioSession.sharedInstance()
        inputPortName  = s.currentRoute.inputs.first?.portName  ?? "—"
        outputPortName = s.currentRoute.outputs.first?.portName ?? "—"
        let ioMs  = (s.inputLatency + s.outputLatency) * 1_000
        let bufMs =  s.ioBufferDuration * 2 * 1_000
        latencyMS = ioMs + bufMs
        #endif
    }

    // MARK: - Private — system notifications

    /// Removes the tap and stops engine and player, in an order that cannot block.
    private func teardownGraph() {
        tapGate.close()                          // waits for a running tap block to finish
        avEngine.inputNode.removeTap(onBus: 0)
        player.stop()
        avEngine.stop()
        backlog.reset()
    }

    /// Rebuilds the audio graph while a session keeps running, e.g. after earphones
    /// were plugged in or removed or Bluetooth reconnected (iOS stops the engine then).
    private func restartGraph() {
        guard status == .running,
              Date().timeIntervalSince(lastRestart) > 0.5 else { return }   // no restart loops
        lastRestart = Date()
        teardownGraph()
        do {
            try activateSession()
            try buildGraph()
            try avEngine.start()
            player.play()
            tasnet.resetRequested = true
            refreshRouteAndLatency()
        } catch {
            status = .error("Audio restart failed: \(error.localizedDescription)")
        }
    }

    private func observeSystemEvents() {
        let nc = NotificationCenter.default
        tokens.config = nc.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: avEngine, queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in self?.restartGraph() }
        }
        #if os(iOS)
        tokens.route = nc.addObserver(
            forName: AVAudioSession.routeChangeNotification,
            object: nil, queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in self?.refreshRouteAndLatency() }
        }

        tokens.interruption = nc.addObserver(
            forName: AVAudioSession.interruptionNotification,
            object: nil, queue: .main
        ) { [weak self] note in
            guard
                let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                raw == AVAudioSession.InterruptionType.ended.rawValue
            else { return }
            Task { @MainActor [weak self] in self?.restartGraph() }
        }
        #endif
    }
}

// MARK: - Observer token container
// A plain nonisolated class so its deinit can call NotificationCenter
// without crossing the @MainActor boundary of AudioEngine.

private final class ObserverTokens {
    var route: NSObjectProtocol?
    var interruption: NSObjectProtocol?
    var config: NSObjectProtocol?

    deinit {
        if let o = route        { NotificationCenter.default.removeObserver(o) }
        if let o = interruption { NotificationCenter.default.removeObserver(o) }
        if let o = config       { NotificationCenter.default.removeObserver(o) }
    }
}
