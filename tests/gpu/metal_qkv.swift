import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else {
    print("Metal device unavailable; skipped QKV dispatch")
    exit(77)
}
let source = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
let library = try device.makeLibrary(source: source, options: nil)
guard let kernel = library.makeFunction(name: "project_qkv_stage0_fused_norm_qkv"),
      let queue = device.makeCommandQueue() else { fatalError("Missing fused QKV kernel or queue") }
let pipeline = try device.makeComputePipelineState(function: kernel)
let rows = 3, features = 67, outputs = 4
let x = (0..<(rows * features)).map { i -> Float in
    let value = Float((i * 7 + 3) % 17 - 8)
    switch i / features {
    case 0: return value * 0.001
    case 1: return value * 3
    default: return 0
    }
}
let nw = (0..<features).map { Float(($0 * 3) % 9 - 4) * 0.25 }
// The exported kernel takes Q, K and V packed with contiguous features per output column.
let w = (0..<(outputs * features)).map { Float(($0 * 5) % 13 - 6) * 0.125 }
var expected = [Float]()
for row in 0..<rows {
    let values = x[(row * features)..<((row + 1) * features)].map(Double.init)
    let meanSquare = values.reduce(0) { $0 + $1 * $1 } / Double(features)
    let inverse = 1 / sqrt(meanSquare + 1e-5)
    for col in 0..<outputs {
        var sum = 0.0
        for k in 0..<features {
            sum += values[k] * inverse * Double(nw[k]) * Double(w[col * features + k])
        }
        expected.append(Float(sum))
    }
}

func buffer(_ values: [Float]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
let inputs = [buffer(x), buffer(nw), buffer(w)]
let width = pipeline.threadExecutionWidth
for threads in [width, width + 5, 4 * width] {
    let groups = (threads + width - 1) / width
    // Dispatch an extra column group and row, with guard values after the valid output.
    let guardCount = (rows + 1) * (outputs + 2 * groups)
    let out = buffer(Array(repeating: Float.nan, count: guardCount))
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    for (i, b) in (inputs + [out]).enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    enc.dispatchThreadgroups(MTLSize(width: (outputs + groups - 1) / groups + 1, height: rows + 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    if let error = cmd.error { throw error }
    let actual = out.contents().assumingMemoryBound(to: Float.self)
    for (i, value) in expected.enumerated() {
        let tolerance = 0.00001 * max(1, abs(value))
        guard abs(actual[i] - value) <= tolerance else {
            fatalError("QKV[\(i / outputs),\(i % outputs)] @ \(threads) threads: \(actual[i]) expected \(value)")
        }
    }
    guard (expected.count..<guardCount).allSatisfy({ actual[$0].isNaN }) else {
        fatalError("QKV dispatch wrote past the output")
    }
}
print("Fused QKV on \(device.name) matched all \(expected.count) projections at three threadgroup sizes")
