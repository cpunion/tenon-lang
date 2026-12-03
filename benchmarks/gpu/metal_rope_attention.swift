// swift benchmarks/gpu/metal_rope_attention.swift /path/to/taut
import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fatalError("A Metal device is required")
}
let compiler = URL(fileURLWithPath: CommandLine.arguments[1])
let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
defer { try? FileManager.default.removeItem(at: dir) }

func pipeline(name: String, arguments: String, rows: Int, cols: Int, body: String,
              stage: String) throws -> MTLComputePipelineState {
    let src = dir.appendingPathComponent("\(name).taut")
    let shader = dir.appendingPathComponent("\(name).metal")
    let program = """
    import "std/gpu/tensor.taut"
    @gpu_graph
    pub fn \(name)(\(arguments)) Matrix[\(rows),\(cols)] { \(body) }
    pub fn main() Int { 0 }
    """
    try program.write(to: src, atomically: true, encoding: .utf8)
    let build = Process()
    build.executableURL = compiler
    build.arguments = ["build", src.path, "-o", dir.appendingPathComponent("host").path, "--emit-msl", shader.path]
    build.standardOutput = FileHandle.nullDevice
    try build.run()
    build.waitUntilExit()
    guard build.terminationStatus == 0 else { fatalError("Failed to compile \(name)") }
    let lib = try device.makeLibrary(source: String(contentsOf: shader, encoding: .utf8), options: nil)
    return try device.makeComputePipelineState(function: lib.makeFunction(name: name + "_stage0_" + stage)!)
}

func buffer(_ values: [Float]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
func input(_ count: Int, _ multiplier: Int) -> MTLBuffer {
    buffer((0..<count).map { Float(($0 * multiplier + 9) % 37 - 18) / 16 })
}

for rows in [16, 64, 128] {
    let qs = 512, ks = 128
    let args = "q Matrix[\(rows),\(qs)], k Matrix[\(rows),\(ks)], v Matrix[\(rows),\(ks)]"
    let plain = try pipeline(name: "plain", arguments: args, rows: rows, cols: qs,
                             body: "tg_gqa_attention(q,k,v)", stage: "gqa_flash_decode")
    let fused = try pipeline(name: "rotated", arguments: args, rows: rows, cols: qs,
                             body: "let a=tg_rope(q); let b=tg_rope(k); tg_gqa_attention(a,b,v)", stage: "gqa_flash_decode")
    func rotation(_ name: String, _ cols: Int) throws -> MTLComputePipelineState {
        try pipeline(name: name, arguments: "x Matrix[\(rows),\(cols)]", rows: rows, cols: cols, body: "tg_rope(x)", stage: "rope")
    }
    let rotateQ = try rotation("rotateq", qs), rotateK = try rotation("rotatek", ks)
    let q = input(rows*qs, 7), k = input(rows*ks, 11), v = input(rows*ks, 13)
    func empty(_ n: Int) -> MTLBuffer { buffer(Array(repeating: Float.nan, count: n)) }
    let tmpQ = empty(rows*qs), tmpK = empty(rows*ks)
    let fusedOut = empty(rows*qs), separateOut = empty(rows*qs)

    func run(fuse: Bool) throws -> Double {
        let command = queue.makeCommandBuffer()!
        func encode(_ op: MTLComputePipelineState, _ buffers: [MTLBuffer], _ nx: Int, _ ny: Int,
                    threads: Int, attention: Bool = false) {
            let enc = command.makeComputeCommandEncoder()!
            enc.setComputePipelineState(op)
            for (idx, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: idx) }
            if attention {
                var firstRow: UInt32 = 0
                enc.setBytes(&firstRow, length: 4, index: 4)
            }
            enc.dispatchThreadgroups(MTLSize(width: nx, height: ny, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            enc.endEncoding()
        }
        if !fuse {
            encode(rotateQ, [q, tmpQ], (rows*qs+255)/256, 1, threads: 256)
            encode(rotateK, [k, tmpK], (rows*ks+255)/256, 1, threads: 256)
        }
        let op = fuse ? fused : plain
        let subgroups = (128 + op.threadExecutionWidth - 1) / op.threadExecutionWidth
        encode(op, fuse ? [q,k,v,fusedOut] : [tmpQ,tmpK,v,separateOut],
               (qs/64 + subgroups - 1)/subgroups, rows, threads: 128, attention: true)
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        return (command.gpuEndTime - command.gpuStartTime) * 1e6
    }

    for _ in 0..<5 { _ = try run(fuse: true); _ = try run(fuse: false) }
    var fusedTimes = [Double](), separateTimes = [Double]()
    for i in 0..<21 {
        for fuse in (i.isMultiple(of: 2) ? [true, false] : [false, true]) {
            let us = try run(fuse: fuse)
            if fuse { fusedTimes.append(us) } else { separateTimes.append(us) }
        }
    }
    let a = fusedOut.contents().assumingMemoryBound(to: Float.self)
    let b = separateOut.contents().assumingMemoryBound(to: Float.self)
    var error: Float = 0
    for j in 0..<(rows*qs) {
        guard a[j].isFinite && abs(a[j]-b[j]) <= 2e-5 * max(1,abs(b[j])) else { fatalError("Mismatch at \(j)") }
        error = max(error, abs(a[j]-b[j]))
    }
    print("\(device.name) S=\(rows) fused_us=\(fusedTimes.sorted()[10]) separate_us=\(separateTimes.sorted()[10]) max_delta=\(error)")
}
