//  SoundClassifier.swift
//  Microphone -> 1 s windows at 16 kHz -> Frontend model -> SoundCNN model -> label.
//
//  The numbers below MUST match prepare_data.py (16 kHz mono, 1 s window).
//  The log-mel itself is computed by Frontend.mlpackage, so there is no DSP here.

import AVFoundation
import Combine
import CoreML
import Foundation

nonisolated final class SoundClassifier: ObservableObject, @unchecked Sendable {

    // Same order as CLASSES in prepare_data.py
    static let classes = ["speech", "clapping", "keyboard", "noise", "silence"]
    static let sampleRate = 16_000.0
    static let windowSamples = 16_000   // 1 second
    static let hopSamples = 8_000       // classify again every 0.5 s

    // Values shown on screen (always updated on the main thread)
    @Published var label = "…"
    @Published var confidence = 0.0
    @Published var probs = [Double](repeating: 0, count: 5)
    @Published var classifierMs = 0.0   // SoundCNN only
    @Published var totalMs = 0.0        // Frontend + SoundCNN
    @Published var status = "starting…"

    private let engine = AVAudioEngine()
    // One background queue does all buffering and inference, in order.
    private let queue = DispatchQueue(label: "sound.inference")

    // Everything below is only touched on `queue`.
    private var frontend: MLModel?
    private var classifier: MLModel?
    private var samples: [Float] = []        // the most recent 1 s of audio
    private var newSamples = 0               // samples received since last inference
    private var recentClassifierMs: [Double] = []
    private var recentTotalMs: [Double] = []

    // MARK: - Models

    /// variant: "fp32", "fp16" or "int8". Called again whenever a picker changes.
    func loadModels(variant: String, useNeuralEngine: Bool) {
        queue.async {
            do {
                // Feature extraction always runs on the CPU in float32.
                self.frontend = try Self.load("Frontend", units: .cpuOnly)
                self.classifier = try Self.load(
                    "SoundCNN_\(variant)",
                    units: useNeuralEngine ? .cpuAndNeuralEngine : .cpuOnly)
                self.recentClassifierMs = []
                self.recentTotalMs = []
                self.setStatus("SoundCNN_\(variant) · \(useNeuralEngine ? "CPU + Neural Engine" : "CPU only")")
            } catch {
                self.setStatus("model load failed: \(error.localizedDescription)")
            }
        }
    }

    /// Xcode compiles each .mlpackage into a .mlmodelc folder inside the app.
    private static func load(_ name: String, units: MLComputeUnits) throws -> MLModel {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            throw NSError(domain: "SoundApp", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "\(name) is not in the app bundle"])
        }
        let config = MLModelConfiguration()
        config.computeUnits = units
        return try MLModel(contentsOf: url, configuration: config)
    }

    // MARK: - Microphone

    func start() {
        AVAudioApplication.requestRecordPermission { granted in
            if granted {
                self.queue.async { self.startEngine() }
            } else {
                self.setStatus("microphone permission denied")
            }
        }
    }

    private func startEngine() {
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .default)
            try session.setActive(true)

            let input = engine.inputNode
            let micFormat = input.outputFormat(forBus: 0)   // usually 48 kHz
            guard
                let modelFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                                sampleRate: Self.sampleRate,
                                                channels: 1, interleaved: false),
                let converter = AVAudioConverter(from: micFormat, to: modelFormat)
            else {
                setStatus("could not create the audio converter")
                return
            }

            // The tap hands us small chunks of mic audio on an audio thread.
            input.installTap(onBus: 0, bufferSize: 4800, format: micFormat) { buffer, _ in
                // Resample this chunk to 16 kHz mono float.
                let ratio = Self.sampleRate / micFormat.sampleRate
                let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 16
                guard let out = AVAudioPCMBuffer(pcmFormat: modelFormat, frameCapacity: capacity) else { return }

                var alreadyFed = false
                var error: NSError?
                converter.convert(to: out, error: &error) { _, inputStatus in
                    if alreadyFed {
                        inputStatus.pointee = .noDataNow
                        return nil
                    }
                    alreadyFed = true
                    inputStatus.pointee = .haveData
                    return buffer
                }
                guard error == nil, out.frameLength > 0, let channel = out.floatChannelData else { return }
                let chunk = Array(UnsafeBufferPointer(start: channel[0], count: Int(out.frameLength)))

                // Hand the samples to the inference queue; never block the audio thread.
                self.queue.async { self.append(chunk) }
            }

            engine.prepare()
            try engine.start()
        } catch {
            setStatus("audio failed: \(error.localizedDescription)")
        }
    }

    /// Keep the latest 1 s of audio; run the model every 0.5 s of new audio.
    private func append(_ chunk: [Float]) {
        samples.append(contentsOf: chunk)
        newSamples += chunk.count
        if samples.count > Self.windowSamples {
            samples.removeFirst(samples.count - Self.windowSamples)
        }
        if samples.count == Self.windowSamples && newSamples >= Self.hopSamples {
            newSamples = 0
            classify()
        }
    }

    // MARK: - Inference

    private func classify() {
        guard let frontend, let classifier else { return }
        do {
            // 1) Copy the 16000 samples into the Frontend's input: "audio", shape (1, 16000).
            let audio = try MLMultiArray(shape: [1, NSNumber(value: Self.windowSamples)], dataType: .float32)
            audio.withUnsafeMutableBufferPointer(ofType: Float.self) { pointer, _ in
                for i in 0..<Self.windowSamples { pointer[i] = samples[i] }
            }

            // 2) audio -> log-mel
            let t0 = CFAbsoluteTimeGetCurrent()
            let frontendOut = try frontend.prediction(
                from: MLDictionaryFeatureProvider(dictionary: ["audio": MLFeatureValue(multiArray: audio)]))
            guard let logmel = frontendOut.featureValue(for: "logmel") else { return }

            // 3) log-mel -> class probabilities
            let t1 = CFAbsoluteTimeGetCurrent()
            let out = try classifier.prediction(
                from: MLDictionaryFeatureProvider(dictionary: ["logmel": logmel]))
            let t2 = CFAbsoluteTimeGetCurrent()
            guard let p = out.featureValue(for: "probs")?.multiArrayValue else { return }

            let probs = (0..<p.count).map { p[$0].doubleValue }
            let best = probs.indices.max(by: { probs[$0] < probs[$1] }) ?? 0

            // Latency: average of the last 20 runs so the number is steady on screen.
            let classifierMs = Self.rollingMean(&recentClassifierMs, (t2 - t1) * 1000)
            let totalMs = Self.rollingMean(&recentTotalMs, (t2 - t0) * 1000)

            DispatchQueue.main.async {
                self.probs = probs
                self.label = Self.classes[best]
                self.confidence = probs[best]
                self.classifierMs = classifierMs
                self.totalMs = totalMs
            }
        } catch {
            setStatus("inference failed: \(error.localizedDescription)")
        }
    }

    private static func rollingMean(_ history: inout [Double], _ value: Double) -> Double {
        history.append(value)
        if history.count > 20 { history.removeFirst() }
        return history.reduce(0, +) / Double(history.count)
    }

    private func setStatus(_ text: String) {
        DispatchQueue.main.async { self.status = text }
    }
}
