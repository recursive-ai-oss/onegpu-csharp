# Determinism and tolerances

- **Fast is the default.** A fast kernel may sum in any order and use fused multiply-add.
- **`GpuKernelMode.Deterministic`** exists for GEMM, reductions, softmax and attention: a fixed reduction and accumulation order, no float
  atomics, nothing that depends on occupancy or on how the driver schedules subgroups. Two runs on the same GPU and driver give identical
  bits. Results are not bit-identical across vendors or drivers. Other families give the same bits in both modes.
- **Accuracy.** The tests compare every family with a plain C# reference in double precision. Integer, bool, copy and cast operations,
  float32 add, sub, mul, min and max, and int8 GEMM are bit-exact. Float32 GEMM, reductions, softmax, norms and transcendentals are within
  1e-5 of the reference, scaled by the largest output value (measured values are far inside that); float16 inputs with float32 accumulation within
  2e-3; bfloat16 within 8e-3. The limit per operation and dtype is in [`docs/kernels.md`](kernels.md).
- **Capabilities are queried, never assumed.** Each capability-gated variant has a portable fallback that the tests also run.
