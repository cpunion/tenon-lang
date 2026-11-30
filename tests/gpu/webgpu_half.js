// Exercise both feature negotiation paths and an odd-length, packed FP16 buffer.
const {createTenonWebGpu} = await import(Deno.args[0]);
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw Error("Missing WebGPU adapter");
const supportsHalf = adapter.features.has("shader-f16");
const minimal = await adapter.requestDevice();
async function requiresHalf(request) {
    try { await request(); } catch (e) {
        if (String(e).includes("shader-f16")) return;
        throw e;
    }
    throw Error("Expected shader-f16 capability error");
}
await requiresHalf(() => createTenonWebGpu(minimal));
minimal.destroy();
if (!supportsHalf) {
    await requiresHalf(() => createTenonWebGpu());
    console.log("WebGPU rejected unsupported Float16");
} else {
    const host = await createTenonWebGpu();
    const words = new Uint16Array([0x3c00, 0xc100, 0x3c01, 0x8000, 0, 0x3800, 0x4000, 0xbc00, 0x4400]);
    const expected = [1, -2.5, 1+1/1024, -0, 0, 0.5, 2, -1, 4];
    const input = host.makeBuffer(words, GPUBufferUsage.STORAGE);
    const output = host.makeBuffer(new Float32Array(10).fill(NaN), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    // One invocation per workgroup is enough even when the compiler selects a larger group.
    await host.dispatch("widen", [input, output], 9);
    const actual = await host.readFloat32(output, 40);
    if (!expected.every((v, i) => Object.is(actual[i], v)) || !Number.isNaN(actual[9])) throw Error("FP16 layout: " + actual);
    console.log("WebGPU widened 9 packed FP16 words including negative zero");
    input.destroy(); output.destroy(); host.device.destroy();
}
