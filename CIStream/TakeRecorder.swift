import AVFoundation
import Foundation

/// What is playing in the lab during a recorded take.
nonisolated enum TakeType: String, CaseIterable, Identifiable, Sendable {
    case mix        = "Speech + noise"
    case speechOnly = "Speech only"
    case noiseOnly  = "Noise only"

    var id: String { rawValue }

    /// Short tag used in file names and the manifest.
    var tag: String {
        switch self {
        case .mix:        return "mix"
        case .speechOnly: return "speech"
        case .noiseOnly:  return "noise"
        }
    }
}

/// Settings of one recorded take, written as a row of recordings.csv.
nonisolated struct TakeInfo: Sendable {
    let id: String
    let start: Date
    let scene: String
    let mode: String
    let takeType: TakeType
    var outputGainDB: Float
    var suppression: Float
    var sceDepth: Float
    var trebleBoost: Float
    var sampleRate: Double = 0
    var durationSeconds: Double = 0
    var inputFile: String { "\(id)_input.wav" }
    var outputFile: String { "\(id)_output.wav" }
}

/// Records the microphone input and the streamed output (after gain and limiter)
/// of a take into two mono 16-bit WAV files of equal length.
/// start/stop run on the main thread, write runs on the audio tap thread.
nonisolated final class TakeRecorder: @unchecked Sendable {

    static var folder: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("Recordings", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
    static var manifestURL: URL { folder.appendingPathComponent("recordings.csv") }

    private let lock = NSLock()
    private var inFile: AVAudioFile?
    private var outFile: AVAudioFile?
    private var mono: AVAudioFormat?
    private var framesWritten: Int64 = 0

    /// Opens the two files. Returns false if they could not be created.
    func start(id: String, sampleRate: Double) -> Bool {
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
        ]
        let dir = Self.folder
        do {
            let i = try AVAudioFile(forWriting: dir.appendingPathComponent("\(id)_input.wav"),
                                    settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            let o = try AVAudioFile(forWriting: dir.appendingPathComponent("\(id)_output.wav"),
                                    settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            lock.lock()
            inFile = i; outFile = o
            mono = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate,
                                 channels: 1, interleaved: false)
            framesWritten = 0
            lock.unlock()
            return true
        } catch {
            return false
        }
    }

    /// Audio thread: append one block of input and the matching output block.
    func write(input: AVAudioPCMBuffer, output: AVAudioPCMBuffer) {
        lock.lock(); defer { lock.unlock() }
        guard let inFile, let outFile, let mono,
              input.format.sampleRate == mono.sampleRate else { return }
        let n = Int(min(input.frameLength, output.frameLength))
        guard n > 0,
              let a = channel0(input, n: n, format: mono),
              let b = channel0(output, n: n, format: mono) else { return }
        try? inFile.write(from: a)
        try? outFile.write(from: b)
        framesWritten += Int64(n)
    }

    /// Closes the files and returns the recorded duration in seconds.
    func stop() -> Double {
        lock.lock(); defer { lock.unlock() }
        let seconds = mono.map { Double(framesWritten) / $0.sampleRate } ?? 0
        inFile = nil      // AVAudioFile finalises the WAV header when released
        outFile = nil
        mono = nil
        return seconds
    }

    private func channel0(_ buf: AVAudioPCMBuffer, n: Int, format: AVAudioFormat) -> AVAudioPCMBuffer? {
        guard let src = buf.floatChannelData?[0],
              let m = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { return nil }
        m.frameLength = AVAudioFrameCount(n)
        memcpy(m.floatChannelData![0], src, n * MemoryLayout<Float>.stride)
        return m
    }

    // MARK: - Manifest and export (main thread)

    static func appendToManifest(_ t: TakeInfo, estimatedSNRdB: Float?) {
        let header = "take_id,start_time,scene,mode,take_type,output_gain_db,wiener_suppression,"
                   + "wiener_sce_depth,wiener_treble_boost,sample_rate,duration_s,estimated_input_snr_db,"
                   + "input_file,output_file\n"
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        let snr = estimatedSNRdB.map { String(format: "%.2f", $0) } ?? ""
        let row = [t.id, fmt.string(from: t.start), t.scene, t.mode, t.takeType.tag,
                   String(format: "%.1f", t.outputGainDB),
                   String(format: "%.3f", t.suppression), String(format: "%.3f", t.sceDepth),
                   String(format: "%.3f", t.trebleBoost),
                   String(format: "%.0f", t.sampleRate), String(format: "%.2f", t.durationSeconds),
                   snr, t.inputFile, t.outputFile].joined(separator: ",") + "\n"
        let url = manifestURL
        if !FileManager.default.fileExists(atPath: url.path) {
            try? header.write(to: url, atomically: true, encoding: .utf8)
        }
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile()
            h.write(row.data(using: .utf8)!)
            try? h.close()
        }
    }

    static var takeCount: Int {
        guard let text = try? String(contentsOf: manifestURL, encoding: .utf8) else { return 0 }
        return max(0, text.split(separator: "\n").count - 1)
    }

    /// Writes sessions.csv into the folder and zips the folder for sharing.
    static func exportZip(sessionsCSV: String) -> URL? {
        let dir = folder
        try? sessionsCSV.write(to: dir.appendingPathComponent("sessions.csv"), atomically: true, encoding: .utf8)
        let stamp = DateFormatter()
        stamp.dateFormat = "yyyyMMdd_HHmm"
        let dest = FileManager.default.temporaryDirectory
            .appendingPathComponent("CIStream_\(stamp.string(from: Date())).zip")
        try? FileManager.default.removeItem(at: dest)

        var result: URL?
        var err: NSError?
        NSFileCoordinator().coordinate(readingItemAt: dir, options: .forUploading, error: &err) { zip in
            if (try? FileManager.default.copyItem(at: zip, to: dest)) != nil { result = dest }
        }
        return result
    }

    static func deleteAll() {
        try? FileManager.default.removeItem(at: folder)
    }

    static func newID(scene: String, mode: String, type: TakeType) -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd_HHmmss"
        let clean = { (s: String) in s.replacingOccurrences(of: " ", with: "").replacingOccurrences(of: "-", with: "") }
        return "take_\(f.string(from: Date()))_\(clean(scene))_\(clean(mode))_\(type.tag)"
    }
}
