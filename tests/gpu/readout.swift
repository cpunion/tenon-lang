import Foundation
import Metal

struct Case: Decodable { let key: String; let expected: [Float] }
guard let device = MTLCreateSystemDefaultDevice() else {
    print("Metal device unavailable")
    exit(CommandLine.arguments[2] == "1" ? 1 : 0)
}
let directory = URL(fileURLWithPath: CommandLine.arguments[1])
let cases = try JSONDecoder().decode([Case].self, from: Data(contentsOf: directory.appendingPathComponent("cases.json")))
let queue = device.makeCommandQueue()!
for item in cases {
    let url = directory.appendingPathComponent(item.key + ".metal")
    let lib = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: nil)
    let pipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: "probe")!)
    let buffer = device.makeBuffer(length: item.expected.count * MemoryLayout<Float>.stride, options: .storageModeShared)!
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    enc.setBuffer(buffer, offset: 0, index: 0)
    let size = MTLSize(width: item.expected.count, height: 1, depth: 1)
    enc.dispatchThreads(size, threadsPerThreadgroup: size)
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    if let error = cmd.error { throw error }
    let actual = Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: item.expected.count))
    guard actual == item.expected else { fatalError("\(item.key): \(actual) expected \(item.expected)") }
}
print("\(cases.count) MSL cases executed on \(device.name)")
