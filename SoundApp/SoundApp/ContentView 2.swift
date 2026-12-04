//  ContentView.swift
//  The whole screen: live label, confidence, one bar per class,
//  pickers for the model variant and compute unit, and latency.

import SwiftUI

struct ContentView: View {
    @StateObject private var model = SoundClassifier()
    @State private var variant = "fp32"
    @State private var useNeuralEngine = true

    var body: some View {
        VStack(spacing: 24) {
            // Prediction
            Text(model.label)
                .font(.system(size: 52, weight: .bold))
            Text(String(format: "%.0f%% confidence", model.confidence * 100))
                .font(.title3)
                .foregroundStyle(.secondary)

            // One bar per class
            VStack(spacing: 10) {
                ForEach(SoundClassifier.classes.indices, id: \.self) { i in
                    HStack {
                        Text(SoundClassifier.classes[i])
                            .frame(width: 90, alignment: .leading)
                        ProgressView(value: model.probs[i])
                        Text(String(format: "%3.0f%%", model.probs[i] * 100))
                            .monospacedDigit()
                            .frame(width: 50, alignment: .trailing)
                    }
                }
            }

            // Edge-AI controls
            Picker("Model", selection: $variant) {
                ForEach(["fp32", "fp16", "int8"], id: \.self) { Text($0) }
            }
            .pickerStyle(.segmented)

            Picker("Compute", selection: $useNeuralEngine) {
                Text("CPU only").tag(false)
                Text("Neural Engine").tag(true)
            }
            .pickerStyle(.segmented)

            // Latency (average of the last 20 inferences)
            VStack(spacing: 4) {
                Text(String(format: "classifier  %.2f ms", model.classifierMs))
                Text(String(format: "frontend + classifier  %.2f ms", model.totalMs))
            }
            .font(.system(.body, design: .monospaced))

            Text(model.status)
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .padding()
        .onAppear {
            model.loadModels(variant: variant, useNeuralEngine: useNeuralEngine)
            model.start()
        }
        .onChange(of: variant) {
            model.loadModels(variant: variant, useNeuralEngine: useNeuralEngine)
        }
        .onChange(of: useNeuralEngine) {
            model.loadModels(variant: variant, useNeuralEngine: useNeuralEngine)
        }
    }
}

#Preview {
    ContentView()
}
