// Exercise the generated host, including validation before any queue submission.
const { createTenonWebGpu } = await import(Deno.args[0]);
const host = await createTenonWebGpu();
const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
const a = host.makeBuffer(
  Float32Array.from({ length: 16 }, (_, i) => i),
  usage,
);
const b = host.makeBuffer(new Float32Array(8), usage);
async function rejects(buffers, groups, expected) {
  try {
    await host.dispatch("bounded", buffers, groups);
  } catch (err) {
    if (String(err).includes(expected)) return;
    throw err;
  }
  throw Error("Expected rejection: " + expected);
}
await rejects([a, b], 1, "grid");
await rejects([b, a], 2, "extent");
await rejects([a, { buffer: a, size: 32 }], 2, "overlapping");
const copyOnly = host.makeBuffer(new Float32Array(16), GPUBufferUsage.COPY_SRC);
await rejects([copyOnly, b], 2, "usage");
const padded = host.makeBuffer(new Float32Array(32), usage);
await rejects([{ buffer: padded, offset: 4, size: 64 }, b], 2, "alignment");
const destroyed = host.makeBuffer(new Float32Array(16), usage);
destroyed.destroy();
await rejects([destroyed, b], 2, "validation");
await host.dispatch("bounded", [a, b], 2);
const result = await host.readFloat32(b, 32);
if (!result.every((v, i) => v === 2 * i + 1)) {
  throw Error("incorrect bounded copy: " + result);
}
console.log(
  "bounded dispatch: grid, capacities, exclusivity and readback passed",
);
