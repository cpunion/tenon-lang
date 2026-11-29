// Run the emitted WGSL through the system adapter (Lavapipe on Linux CI).
const directory = Deno.args[0];
const rows = JSON.parse(await Deno.readTextFile(directory + "/cases.json"));
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw Error("WebGPU adapter unavailable");
const device = await adapter.requestDevice();
for (const {key, expected} of rows) {
    device.pushErrorScope("validation");
    const code = await Deno.readTextFile(directory + "/" + key + ".wgsl");
    const module = device.createShaderModule({code});
    const pipeline = await device.createComputePipelineAsync({layout: "auto", compute: {module, entryPoint: "probe"}});
    const size = expected.length * 4;
    const storage = device.createBuffer({size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC});
    const readback = device.createBuffer({size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0), entries: [{binding: 0, resource: {buffer: storage}}]
    });
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    cmd.copyBufferToBuffer(storage, 0, readback, 0, size);
    device.queue.submit([cmd.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const result = Array.from(new Float32Array(readback.getMappedRange()));
    readback.unmap();
    storage.destroy();
    readback.destroy();
    const error = await device.popErrorScope();
    if (error || result.some((v, i) => v !== expected[i]))
        throw Error(key + ": " + (error?.message ?? JSON.stringify({result, expected})));
}
console.log(rows.length + " WGSL cases executed on " + adapter.info.description);
