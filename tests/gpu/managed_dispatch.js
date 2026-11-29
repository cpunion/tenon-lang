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
await host.dispatch("bounded", [a, b], 2);
const result = await host.readFloat32(b, 32);
if (!result.every((v, i) => v === 2 * i + 1)) {
  throw Error("incorrect bounded copy: " + result);
}
console.log(
  "bounded dispatch: grid, capacities, exclusivity and readback passed",
);
