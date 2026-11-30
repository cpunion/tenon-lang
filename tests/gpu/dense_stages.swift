import Foundation
import Metal

struct Fixture: Decodable {
    let name, kind, entry: String
    let inputs: [[Float]], expected: [Float]
    let rows, cols, groups, shared: Int
    let grid: [Int]?, threads: Int?
}

guard let device = MTLCreateSystemDefaultDevice() else { print("Metal device unavailable"); exit(77) }
let dir = URL(fileURLWithPath: CommandLine.arguments[1])
let cases = try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: dir.appendingPathComponent("dense.json")))
let queue = device.makeCommandQueue()!
func buffer(_ values: [Float]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
for test in cases {
    let source = try String(contentsOf: dir.appendingPathComponent(test.name + ".metal"), encoding: .utf8)
    let lib = try device.makeLibrary(source: source, options: nil)
    let pipeline = try device.makeComputePipelineState(function: lib.makeFunction(name: test.entry)!)
    let inputs = test.inputs.map(buffer)
    let groupSizes = test.threads.map { [$0] } ?? [pipeline.threadExecutionWidth, pipeline.threadExecutionWidth + 5, 4 * pipeline.threadExecutionWidth]
    for threads in groupSizes {
        for pos in (test.kind == "attention" && test.grid == nil ? [0, 1, test.rows] : [0]) {
            let count = test.expected.count
            let output = buffer(Array(repeating: Float.nan, count: count + 512))
            let cmd = queue.makeCommandBuffer()!, enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pipeline)
            for (i, b) in (inputs + [output]).enumerated() { enc.setBuffer(b, offset: 0, index: i) }
            if test.shared > 0 { enc.setThreadgroupMemoryLength((test.shared + 15) / 16 * 16, index: 0) }
            if test.kind == "attention" && test.grid == nil {
                var p = UInt32(pos)
                enc.setBytes(&p, length: 4, index: 4)
            }
            let nx = test.kind == "rope" ? (count + threads - 1) / threads : test.groups
            let ny = test.kind == "rope" ? 1 : (pos == 0 ? test.rows + 1 : 1)
            let grid = test.grid ?? [nx + 1, ny, 1]
            enc.dispatchThreadgroups(MTLSize(width: grid[0], height: grid[1], depth: grid[2]), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            if let err = cmd.error { throw err }
            let data = output.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<(count + 512) {
                if i >= count || (pos > 0 && i / test.cols != pos) {
                    guard data[i].isNaN else { fatalError("\(test.name) overwrote guard \(i) at row \(pos)") }
                } else {
                    let wanted = test.expected[i]
                    guard abs(data[i] - wanted) <= 2e-5 * max(1,abs(wanted)) else {
                        fatalError("\(test.name)[\(i)] at \(threads) threads: \(data[i]) expected \(wanted)")
                    }
                }
            }
        }
    }
    print("\(device.name): \(test.name), \(test.expected.count) elements at \(groupSizes) threads")
}


// Read adjacent 2-byte BF16 payloads from the exact storage a host application supplies.
if device.supportsFamily(.apple9) {
    let source = try String(contentsOf: dir.appendingPathComponent("bf16.metal"), encoding: .utf8)
    let library = try device.makeLibrary(source: source, options: nil)
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "widen")!)
    let bits: [UInt16] = [0x3f80, 0xc020, 0x3f81, 0x8000]
    let packed = bits.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    let output = buffer(Array(repeating: Float.nan, count: 6))
    let cmd = queue.makeCommandBuffer()!, enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    enc.setBuffer(packed, offset: 0, index: 0)
    enc.setBuffer(output, offset: 0, index: 1)
    enc.dispatchThreads(MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 4, height: 1, depth: 1))
    enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    if let err = cmd.error { throw err }
    let vals = output.contents().assumingMemoryBound(to: Float.self)
    for (i, word) in bits.enumerated() {
        guard vals[i].bitPattern == UInt32(word) << 16 else { fatalError("BF16 word \(i): \(vals[i])") }
    }
    guard vals[4].isNaN && vals[5].isNaN else { fatalError("BF16 output guard") }
    print("\(device.name): native packed BF16 layout passed")
}
