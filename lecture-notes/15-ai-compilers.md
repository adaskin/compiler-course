---
marp: true
theme: default
paginate: true
size: 16:10
style: |
  section {
    font-family: 'Segoe UI', 'Helvetica Neue', sans-serif;
    font-size: 25px;
  }
  section.lead {
    display: flex;
    flex-direction: column;
    justify-content: center;
    text-align: center;
  }
  h1 { color: #173f5f; }
  h2 { color: #20639b; }
  h3 { color: #3caea3; }
  code { font-size: 0.88em; }
  pre code { font-size: 0.68em; line-height: 1.3; }
  table { font-size: 0.82em; }
  .small { font-size: 0.78em; }
  .columns {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
  }
  .callout {
    background: #eaf4fb;
    border-left: 5px solid #20639b;
    padding: 10px 16px;
  }
---

<!-- _class: lead -->

# Introduction to AI Compilers
## From tensor programs to optimized hardware code

**BIL 463 Compiler Design**  
From Foundations to AI Systems

---

## One small computation

```python
out = torch.relu(x @ W + b)
```

- `x`: a batch of input vectors
- `W`: a weight matrix
- `b`: a bias vector

**Question for today:**

> Why can running these three operations efficiently require a compiler?

By the end, we will trace this expression from Python to optimized hardware code.

---

## Learning outcomes and roadmap

By the end of the core lecture, you should be able to:

1. Explain the stages of an AI compilation pipeline.
2. Trace a small tensor program through graph capture, validation, fusion, lowering, and code generation.
3. Explain how CPU, GPU, and accelerator differences affect compiler decisions.
4. Explain how a compiler splits a CUDA program into host and device code and turns a kernel launch into runtime calls.
5. Recognize where PyTorch, JAX, TVM, XLA, MLIR, and TensorRT fit.

**Roadmap:** tensor programs → hardware constraints → compilation pipeline → compiling CUDA → tools

---

## From source code to hardware

<div class="columns">
<div>

**Traditional compiler**

```text
Source code
   ↓
Lexing / parsing
   ↓
AST and semantic checks
   ↓
IR and optimizations
   ↓
Target code
```

</div>
<div>

**AI compiler**

```text
Model or tensor function
   ↓
Graph capture / import
   ↓
Shape and dtype inference
   ↓
Graph and loop optimizations
   ↓
CPU / GPU / accelerator code
```

</div>
</div>

After capture or import, much of the optimization operates on **graph and loop-level IRs**, not the original source text.

---

## AI compilers extend traditional compilation

A conventional C compiler alone does not address every graph-level tensor optimization or accelerator-mapping decision.

AI compilers add:

- Tensor shape and dtype reasoning
- Computational-graph transformations
- Layout and memory planning
- Parallel loop scheduling and tiling
- Target-specific kernel selection and generation

They also **reuse** traditional compiler technology: IRs, dataflow analysis, instruction selection, register allocation, and backends such as LLVM.

---

## Our running example

```python
def dense_relu(x, W, b):
    z = x @ W
    z = z + b
    return torch.relu(z)
```

Example metadata:

```text
x:  (32, 784), float32
W:  (784, 128), float32
b:  (128,),     float32
out: (32, 128), float32
```

```text
x ──→ MatMul ──→ Add bias ──→ ReLU ──→ out
       W ────────↑   b ────────↑
```

Keep this graph in mind: we will return to it at every stage.

---

<!-- _class: lead -->

# Part 1
## Tensor programs

What information does the compiler receive?

---

## What is a tensor?

In machine learning, a **tensor** is an n-dimensional array whose elements have one dtype.

| Rank | Common name | Example | Shape |
|---|---|---|---|
| 0 | scalar | `25.0` | `()` |
| 1 | vector | `[x, y, z]` | `(3,)` |
| 2 | matrix | grayscale image | `(28, 28)` |
| 3 | 3D tensor | one RGB image | `(3, 224, 224)` |
| 4 | 4D tensor | batch of RGB images | `(32, 3, 224, 224)` |

The number of dimensions is its **rank**, usually exposed as `ndim`.

---

## A tensor is more than its numbers

| Attribute | Meaning | Example |
|---|---|---|
| **shape** | size of each dimension | `(32, 784)` |
| **dtype** | element representation | `float32`, `float16`, `int8` |
| **device** | where the data lives | `cpu`, `cuda:0`, `mps` |
| **strides** | address arithmetic for indexing | `(784, 1)` |

An AI compiler uses this metadata to:

- check whether operations are valid;
- estimate memory requirements;
- select instructions and kernels;
- decide when copies or layout changes are worthwhile.

---

## Shape inference is semantic analysis

For matrix multiplication, the inner dimensions must agree:

```text
(32, 784) @ (784, 128) → (32, 128)    valid
(32, 784) @ (10, 128)  → error         784 ≠ 10
```

This is analogous to type checking in a conventional compiler:

- the operation is known;
- operand metadata is checked;
- result metadata is derived;
- invalid programs can be rejected before execution.

**Dynamic shapes** may require symbolic expressions, guards, specialization, or recompilation.

---

## Broadcasting: adding the bias

`b` has shape `(128,)`, while `x @ W` has shape `(32, 128)`.

```text
(32, 128) + (128,) → (32, 128)
```

Compare shapes from the right. Dimensions are compatible when:

- they are equal;
- one of them is `1`;
- a dimension is missing, which is treated as `1`.

Conceptually, the same bias vector is added to every row.

```text
(3, 1) + (1, 4) → (3, 4)
(3, 4, 5) + (5, 6) → error: trailing dimensions 5 and 6 differ
```

---

## dtype and precision affect code generation

| dtype | Bytes per element | Common role |
|---|---:|---|
| `float32` | 4 | training and general-purpose computation |
| `float16` / `bfloat16` | 2 | mixed-precision training and inference |
| `int8` | 1 | quantized inference |

Lower precision can reduce memory traffic and enable specialized instructions.

The compiler must also preserve required numerical behavior:

- accumulation may use a higher-precision dtype;
- conversion points can affect accuracy;
- an optimization must respect the program's numerical contract.

---

## Memory layout: tensors are flat in memory

```text
x = [[1, 2, 3],
     [4, 5, 6]]

row-major memory: 1  2  3  4  5  6
strides:          (3, 1)
```

For element `[i, j]`:

```text
offset = i × stride[0] + j × stride[1]
       = i × 3 + j × 1
```

This is the same kind of address arithmetic generated for a C array.

---

## Views and copies

```python
x = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])
y = x.T

print(y.shape)          # torch.Size([3, 2])
print(y.stride())       # (1, 3)
print(y.is_contiguous())  # False
```

- `y` changes shape and strides without copying the elements.
- Walking a non-contiguous view may have less favorable memory access.
- `contiguous()` creates a packed copy when required.

**Compiler decision:** keep a view, change the loop order, or insert a layout conversion?

---

## Quick check

For our running example:

1. Why is `(32, 784) @ (784, 128)` valid?
2. Why can `b` with shape `(128,)` be added to the result?
3. What could change if `W` were stored in a different layout?
4. Which decisions could a compiler make before seeing the actual values?

---

<!-- _class: lead -->

# Part 2
## Hardware constraints

What makes target code different?

---

## Same graph, different implementation decisions

```text
MatMul → Add bias → ReLU
```

A compiler may need to choose:

- loop order and tile sizes;
- SIMD width or GPU parallel decomposition;
- memory layouts and buffer locations;
- arithmetic precision;
- target-specific instructions or library kernels.

The graph describes the computation. The target constrains which implementations are efficient and available.

---

## CPUs: general-purpose execution and SIMD

CPU cores provide complex control, caches, pipelining, multicore execution, and vector instructions.

**SIMD:** one instruction applies the same operation to several values.

```text
Scalar:  c[i]   = a[i]   + b[i]       # one element
SIMD:    c[i:i+8] = a[i:i+8] + b[i:i+8]  # conceptually, eight floats
```

For our example, a CPU backend considers:

- cache-friendly tiles;
- vectorized inner loops;
- parallel batches or output blocks;
- avoiding unnecessary temporary arrays.

---

## GPUs: throughput-oriented parallelism

Each output element of a matrix multiplication can be computed independently:

```text
C[i, j] = Σₖ A[i, k] × B[k, j]
```

A GPU can schedule many threads across its available cores.

```text
thread for (0, 0) → C[0, 0]
thread for (0, 1) → C[0, 1]
thread for (1, 0) → C[1, 0]
...
```

They are **not all guaranteed to execute simultaneously**. The hardware schedules them in groups and waves.

The compiler still has to organize memory reuse and synchronization.

---

## GPU memory and data movement

```text
Registers          fastest, per-thread
   ↓
Shared memory      fast, shared by a thread block
   ↓
Global memory      larger and slower, shared across the GPU
```

Additional considerations:

- CPU and GPU memories are often separate.
- Copies between them can cost more than a small kernel.
- Threads repeatedly reading global memory can waste bandwidth.
- Tiling and shared memory increase reuse.

A compiler must optimize **computation and data movement together**.

---

## Tensor accelerators

Tensor Cores, TPUs, and other accelerators specialize in matrix-like operations.

Typical compiler choices include:

- mapping matrix dimensions to hardware-supported tile shapes;
- selecting supported precisions;
- packing or transforming layouts;
- scheduling data reuse through local memories;
- falling back when an operation is unsupported.

Specialization can improve throughput and energy efficiency, but the compiler must respect the target's constraints.

---

## What changes across targets?

| Decision | CPU | GPU | Tensor accelerator |
|---|---|---|---|
| Parallel unit | SIMD lane / core | thread / block | matrix tile |
| Important memory | cache hierarchy | global / shared / registers | local buffers / dataflow |
| Layout | cache-friendly | coalescing and reuse | hardware-specific packing |
| Precision | FP32 / vector types | FP32 / FP16 / BF16 | target-dependent |
| Fallback | scalar or vector loop | general GPU kernel | CPU/GPU or another kernel |

There is no single implementation that is best for every target and input shape.

---

## Quick check

For `MatMul → Add → ReLU`, give one possible reason to choose different implementations for:

1. a small matrix on a CPU;
2. a large batch on a GPU;
3. a quantized model on an edge accelerator.

What overheads might dominate a small workload?

---

<!-- _class: lead -->

# Part 3
## The AI compilation pipeline


We now have the input metadata and the hardware constraints.

---

```text
ONNX / PyTorch / JAX / TF
        ↓  (frontend import)
   Relax IR          ← graph-level, successor to Relay
        ↓  (fusion, layout, algebraic passes)
   TIR / TIRx        ← loop-level, like "affine loops"
        ↓  (scheduling: tiling, vectorization, thread binding)
   Code Generation
        ↓
   LLVM IR → machine code   (CPU, NVPTX, AMDGPU)
   OR source string → vendor compiler  (CUDA C → nvcc → PTX → SASS,
                                        OpenCL C, Metal, WGSL, SPIR-V)   
```
---

| IR Level | Class | Analogy |
|---|---|---|
| **Relax** (graph) | `relax.Function` | ≈ StableHLO / Relay |
| **TIR / TIRx** (loop) | `tir.PrimFunc` | ≈ LLO (loop nests, tile schedules) |
| **Codegen output** | LLVM IR or source string | ≈ PTX (for GPU) or VLIW (for TPU) |

---

### Codegen Backend

| Target | Path | Output |
|---|---|---|
| CPU (x86/ARM) | TIR → LLVM IR → MCJIT | Native machine code |
| NVIDIA GPU | TIR → CUDA C → `nvcc` | PTX / cubin |
| NVIDIA (direct) | TIR → LLVM NVPTX | PTX |
| AMD GPU | TIR → LLVM AMDGPU | AMDGPU ISA |
| Apple GPU | TIR → Metal Shading Language | MSB |
| Vulkan / WebGPU | TIR → SPIR-V / WGSL | Binary / source |
| OpenCL | TIR → OpenCL C | Source |

---

### BYOC (Bring Your Own Codegen)

TVM can partition the graph and offload subgraphs to vendor libraries instead of generating its own kernels:

- cuBLAS / cuDNN — GEMM and conv offloaded to NVIDIA's optimized libraries ⁠
- TensorRT — serialized subgraphs exported as .plan files
- Intel DNNL / oneDNN — CPU inference
- Custom NPUs — via the external codegen interface

---


## Step 1: capture or import the computation

```python
def dense_relu(x, W, b):
    return torch.relu(x @ W + b)
```

After graph capture:

```text
       x          W
       └──── MatMul ────┐
                        ↓
              Add ←──── b
                        ↓
                       ReLU
                        ↓
                       out
```

Nodes are operations. Edges represent tensor values and data dependencies.

Capture may use source instrumentation, Python bytecode, tracing, or an imported model format.

---

## Front ends produce different—but related—IRs

| Input or framework | Example representation |
|---|---|
| PyTorch | FX graph |
| ONNX model | serialized graph IR |
| JAX | jaxpr, then StableHLO |
| TVM | Relax for high-level computation |
| Loop-level compilation | TensorIR, Linalg, or another loop IR |

These representations are not interchangeable in every detail, but they make operations, types, dependencies, and optimization opportunities explicit.

---

## Step 2: validate and infer metadata

```text
MatMul:  (32, 784) × (784, 128) → (32, 128)
Add:     (32, 128) + (128,)     → (32, 128)
ReLU:    (32, 128)              → (32, 128)
```

The compiler propagates:

- shapes or symbolic shape expressions;
- dtypes and precision requirements;
- devices and layout information;
- aliasing or mutation information where relevant.

Errors can be reported before expensive execution or code generation.

---

## Step 3: optimize the graph

Common graph-level passes include:

- **Operator fusion:** combine compatible operations.
- **Constant folding:** evaluate constant expressions ahead of time.
- **Dead-code elimination:** remove unused operations.
- **Layout transformation:** choose a target-friendly tensor layout.
- **Memory planning:** reuse buffers when lifetimes do not overlap.

For our example:

```text
Before: MatMul → Add → ReLU
After:  MatMul with fused bias-and-ReLU epilogue
```

---

## What fusion changes

Without fusion, an implementation may:

1. run matrix multiplication and write a temporary;
2. read the temporary, add bias, and write another temporary;
3. read that result, apply ReLU, and write the output.

With fusion, bias and ReLU can be applied while each result is still local to the matrix-multiplication computation.

```text
Fewer intermediate tensors in memory
Fewer kernel launches
Less memory traffic
```

Exact behavior depends on the backend, operation support, shapes, and target.

---

## Why fewer memory accesses matter

A simpler element-wise example makes the traffic visible:

```python
out = (a + b) * c
```

```text
Unfused:
  t   = a + b     reads 2n values, writes n
  out = t * c     reads 2n values, writes n
                  total: 6n memory accesses

Fused:
  out = (a + b) * c
                  total: 4n memory accesses
```

The temporary `t` need not be written to and reread from memory.

For memory-bound operations, this can matter as much as arithmetic efficiency.

---

## Fusion still has constraints

A compiler cannot fuse every adjacent operation blindly.

It must consider:

- data dependencies and required evaluation semantics;
- numerical accuracy and accumulation precision;
- register or shared-memory pressure;
- whether the target supports the fused operation;
- whether fusion actually improves performance.

**Optimization is a correctness-preserving transformation guided by a cost model—not a guarantee of speedup.**

---

## Step 4: lower graph operations to loops

Conceptually, the fused operation becomes:

```text
for each batch row i:
    for each output column j:
        acc = 0
        for k in 0 .. 783:
            acc += x[i, k] * W[k, j]
        out[i, j] = max(acc + b[j], 0)
```

Lowering exposes decisions hidden by the graph:

- loop order;
- tile sizes;
- vectorization and parallelization;
- buffer placement and reuse;
- instruction or library-kernel selection.

---

## Tiling improves locality

Instead of reading complete matrices repeatedly, process blocks:

```text
C tile                 A tiles          B tiles
┌────────┐           ┌───┬───┬───┐    ┌───┐
│ compute│  ←─────── │ 0 │ 1 │...│    │ 0 │
└────────┘           └───┴───┴───┘    ├───┤
                                       │ 1 │
                                       └───┘
```

For each tile, the compiler chooses:

- where the tile resides;
- how many values each thread or lane computes;
- when synchronization is required;
- how many times loaded values can be reused.

This connects local optimization and register allocation to modern tensor compilation.

---

## Step 5: generate target code

| Target | Possible output or lowering path |
|---|---|
| CPU | C++/LLVM IR, vector instructions, library calls |
| NVIDIA GPU | CUDA, PTX, or generated Triton kernels |
| Apple GPU | Metal shaders |
| TPU | XLA lowering to TPU executables |
| Other accelerator | target-specific backend and runtime calls |

A complete implementation also handles memory allocation, data copies, kernel launches, and error handling.

> PTX (Parallel Thread Execution) and SASS (Streaming Assembly) are the two primary instruction sets used in the NVIDIA GPU compilation pipeline
- CUDA C++ is compiled by nvcc into PTX (machine independent-virtual registers). ⁠
- PTX is assembled by ptxas into SASS (architecture-specific machine code-real registers etc)

---

## Conceptual CPU implementation

```cpp
for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k)
            acc += x[i*K + k] * W[k*N + j];
        out[i*N + j] = std::max(acc + b[j], 0.0f);
    }
}
```

A real compiler may:

- tile the loops for caches;
- vectorize an appropriate loop;
- parallelize independent output blocks;
- call an optimized matrix-multiplication library with a fused epilogue.

---

## Conceptual GPU implementation

```cuda
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;

if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
        acc += x[row*K + k] * W[k*N + col];
    out[row*N + col] = fmaxf(acc + b[col], 0.0f);
}
```

This sketch assigns one thread per output element.

A production implementation would also consider tiling, shared memory, vector loads, and specialized matrix instructions.

---

## What is reusable, and what is target-specific?

| Target-independent or partly reusable | Usually target-specific |
|---|---|
| Graph dependencies | SIMD width or thread mapping |
| Shape and dtype inference | tile sizes and memory placement |
| Algebraic simplification | instruction selection |
| Some fusion opportunities | kernel-launch configuration |
| Buffer-lifetime analysis | final allocation and copies |

AI-compiler infrastructure combines reusable passes with replaceable target backends.

---

## The complete example, end to end

```text
Python: relu(x @ W + b)
          ↓ capture
Graph:  MatMul → Add → ReLU
          ↓ validation
Types:  (32,784), (784,128), (128,) → (32,128)
          ↓ fusion
Graph:  MatMul + fused bias/ReLU epilogue
          ↓ lowering
Loops:  tiled and parallelized index computations
          ↓ code generation
Code:   CPU kernel, GPU kernel, or accelerator executable
```

Each stage preserves the intended computation while making different implementation decisions explicit.

---

<!-- _class: lead -->

# Demonstration
## From a loop to a compiled kernel

A second small example isolates the programming-model differences.

---

## One operation, several abstraction levels

We use vector addition:

```text
c[i] = a[i] + b[i]
```

| Level | You specify | The tool decides |
|---|---|---|
| C loop | every loop iteration | optional compiler vectorization |
| CUDA C | one thread's work and launch grid | hardware scheduling |
| Triton | one block's vector operations | threads and low-level mapping |
| PyTorch | a whole-array expression | kernel selection |
| `torch.compile` | the original Python function | capture, fusion, and generated kernels |

Numba and CuPy `RawKernel` versions are included in the appendix.

---

## From a CPU loop to a GPU thread

<div class="columns">
<div>

**C loop**

```c
for (int i = 0; i < n; ++i)
    c[i] = a[i] + b[i];
```

One loop induction variable identifies the work.

</div>
<div>

**CUDA kernel**

```cuda
int i = blockIdx.x * blockDim.x
      + threadIdx.x;
if (i < n)
    c[i] = a[i] + b[i];
```

Each thread handles one index; the host launches a grid of blocks.

</div>
</div>

The CUDA version also requires allocation, copies, launch configuration, synchronization where needed, and cleanup.

---

## Triton: block-level operations

```python
@triton.jit
def vadd(a, b, c, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    av = tl.load(a + offs, mask=mask)
    bv = tl.load(b + offs, mask=mask)
    tl.store(c + offs, av + bv, mask=mask)
```

- `pid` identifies a program instance.
- `offs` contains a block of indices.
- The Triton compiler handles lower-level thread mapping and code generation.

TorchInductor generates Triton kernels for many supported GPU computations.

---

## PyTorch and `torch.compile`

```python
def f(a, b, c):
    return (a + b) * c

compiled_f = torch.compile(f)
out = compiled_f(a, b, c)
```

Possible compilation path:

```text
Python function
   ↓ TorchDynamo graph capture
FX graph
   ↓ TorchInductor
Triton kernels for supported GPU targets
or C++/OpenMP-style code for CPUs
```

Graph capture can fall back to ordinary Python execution when unsupported Python behavior is encountered.

---

## Measure carefully

```python
compiled_f(a, b, c)       # warm-up: first call includes compilation
# Additional warm-ups may be needed for caches and autotuning.
```

When comparing implementations:

- use identical inputs, dtypes, and devices;
- separate compilation time from steady-state execution;
- warm up before timing;
- synchronize asynchronous GPU work before stopping the clock;
- report whether host-to-device copies are included;
- repeat measurements and report variability.

**A small kernel may be dominated by launch or compilation overhead.**

---

## What changed between the levels?

| Abstraction | Main benefit | Main responsibility left to you |
|---|---|---|
| C loop | direct control and portability | algorithm and loop structure |
| CUDA C | detailed GPU control | grid, memory, copies, synchronization |
| Triton | productive custom GPU kernels | block structure and algorithm |
| Array library | simplest whole-array code | choosing arrays, dtypes, and devices |
| AI compiler | automatic fusion and target code | providing capturable code and valid metadata |

Higher abstraction reduces some work; it does not eliminate performance reasoning.

---

<!-- _class: lead -->

# Part 4
## Compiling a CUDA program: one source file, two processors

What does the compiler do with a kernel function and its launch?

---

## A CUDA program is two programs

```cuda
__global__ void vadd(const float *a, const float *b, float *c, int n) {   // runs on the GPU
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}

void launch(const float *d_a, const float *d_b, float *d_c, int n) {      // runs on the CPU
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;
    vadd<<<blocks, threads>>>(d_a, d_b, d_c, n);                           // CPU starts GPU work
}
```

| Qualifier | Runs on | Called from |
|---|---|---|
| `__global__` (a **kernel**) | GPU | CPU (a launch), returns `void` |
| `__device__` | GPU | GPU code |
| `__host__` (the default) | CPU | CPU code |

---

## Why this complicates compilation

A C compiler translates one program for one processor. A CUDA compiler must handle:

1. **Two instruction sets in one file:** x86/Arm for the host, PTX/SASS for the GPU.
2. **Two memories:** a `float *` may point to CPU or GPU memory, and the C type does not say which. Dereferencing `d_a` on the CPU compiles, then crashes.
3. **A launch is not a call:** it creates thousands of threads, takes a grid configuration, copies its arguments to the GPU, and returns **before** the kernel finishes.
4. **Restricted device code:** no exceptions, a small standard library, and recursion is expensive.
5. **Many GPU generations:** the instruction encoding changes between architectures.
6. **Linking:** the executable must carry the GPU code and find the right kernel at run time.

---

## Semantic analysis: where may a function run?

The execution space is checked like a type. Real errors from clang:

```cuda
__device__ float square(float x) { return x * x; }
__global__ void k(float *c) { c[threadIdx.x] = square(c[threadIdx.x]); }

void host_code(float *d_c) {
    float y = square(2.0f);   // error: no matching function for call to 'square'
                              //   note: call to __device__ function from __host__ function
    k(d_c);                   // error: call to global function 'k' not configured
}
```

- A kernel can only be **launched** with `<<<grid, block>>>`, never called directly.
- Host code cannot call device functions, and device code cannot call host functions.
- Pointers are **not** checked this way: memory spaces are not part of the C type.

---

## Split compilation: two passes over one file

```text
                           vadd.cu
              ┌───────────────┴───────────────┐
         device pass                      host pass
   __global__, __device__          host code; each kernel
              │                       becomes a "stub"
   LLVM IR (NVPTX target)                     │
              │                      LLVM IR (x86, Arm)
    PTX (virtual GPU ISA)                     │
              │ ptxas                         │
   SASS (.cubin, per GPU)                     │
              │ fatbinary                     │
         fat binary ── embedded in ──▶ host object file
                                              │ link with the CUDA runtime
                                         executable
```

- `nvcc` runs NVIDIA's LLVM-based device compiler plus your host compiler (gcc, cl).
- `clang` can compile CUDA too and does both passes itself. `nvcc --keep` or `nvcc -v` show every step.

---

## Device side: thread indices become special registers

LLVM IR produced by `clang --cuda-device-only -O2` for `vadd` (value names simplified):

```llvm
define void @_Z4vaddPKfS0_Pfi(ptr %a, ptr %b, ptr %c, i32 %n) {
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()   ; blockIdx.x
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()   ; blockDim.x
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()     ; threadIdx.x
  %t = mul i32 %bid, %bdim
  %i = add i32 %t, %tid
  %inb = icmp slt i32 %i, %n
  br i1 %inb, label %body, label %exit
  ...                                                   ; loads, fadd, store
}
!nvvm.annotations = !{!0}
!0 = !{ptr @_Z4vaddPKfS0_Pfi, !"kernel", i32 1}         ; marks it as a kernel
```

- `threadIdx` is not a variable in memory: each read becomes a special-register intrinsic.
- The usual LLVM optimizations (lectures 11 and 12) run on this IR before PTX is emitted.

---

## Device side: the generated PTX

LLVM's NVPTX back end, real output (parameter list shortened, comments added):

```text
.visible .entry _Z4vaddPKfS0_Pfi(            // .entry = kernel, callable from the host
    .param .u64 _Z4vaddPKfS0_Pfi_param_0, ... .param .u32 _Z4vaddPKfS0_Pfi_param_3)
{
    .reg .pred %p<2>;  .reg .b32 %r<6>;  .reg .f32 %f<4>;  .reg .b64 %rd<11>;
    ld.param.u32    %r1, [_Z4vaddPKfS0_Pfi_param_3];   // n
    mov.u32         %r2, %ctaid.x;                      // blockIdx.x
    mov.u32         %r3, %ntid.x;                       // blockDim.x
    mov.u32         %r4, %tid.x;                        // threadIdx.x
    mad.lo.s32      %r5, %r2, %r3, %r4;                 // i = bid*bdim + tid
    setp.ge.s32     %p1, %r5, %r1;                      // p1 = (i >= n)
@%p1 bra            $L__BB0_2;                          // skip the body
    ...                                                 // address computation
    ld.global.f32   %f1, [%rd3];                        // a[i] from GPU global memory
    ld.global.f32   %f2, [%rd2];                        // b[i]
    add.f32         %f3, %f1, %f2;
    st.global.f32   [%rd1], %f3;                        // c[i]
$L__BB0_2:
    ret;
}
```

---

## PTX is a virtual instruction set

<div class="columns">
<div>

**PTX** (like LLVM IR or Java bytecode)

- Stable across GPU generations
- **Unlimited virtual registers**: `%r<6>` declares `%r0`…`%r5`
- Memory spaces are explicit: `.param`, `.global`, `.shared`, `.local`

</div>
<div>

**SASS** (the real machine code)

- One encoding per GPU architecture (`sm_80`, `sm_90`, …)
- `ptxas` does **register allocation** and instruction scheduling
- `cuobjdump -sass` shows it

</div>
</div>

A **fat binary** holds SASS for the GPUs you compiled for, plus PTX. On a newer GPU, the driver **JIT-compiles** the PTX and caches the result, just as a JVM compiles bytecode.

```bash
nvcc -gencode arch=compute_80,code=sm_80 -gencode arch=compute_80,code=compute_80 vadd.cu
#        SASS for A100-class GPUs ──────┘     PTX for future GPUs ─────────────┘
```

---

## Host side: a launch is rewritten into runtime calls

What clang generates for `vadd<<<blocks, threads>>>(d_a, d_b, d_c, n)` (real IR, written as C):

```c
if (__cudaPushCallConfiguration(dim3(blocks), dim3(threads), 0, 0) == 0)
    __device_stub__vadd(d_a, d_b, d_c, n);           // looks like an ordinary call

void __device_stub__vadd(const float *a, const float *b, float *c, int n) {
    void *args[4] = { &a, &b, &c, &n };               // marshal the arguments
    dim3 grid, block;  size_t shmem;  cudaStream_t stream;
    __cudaPopCallConfiguration(&grid, &block, &shmem, &stream);
    cudaLaunchKernel((void *)__device_stub__vadd,      // which kernel
                     grid, block, args, shmem, stream);
}
```

- The `<<< >>>` syntax is a language extension; the compiler lowers it to library calls.
- The stub's address serves as the kernel's identity on the host.
- `cudaLaunchKernel` only **queues** the work and returns.

---

## Registration: how the runtime finds the kernel

The host object also gets a constructor that runs **before `main`** (real IR, as C):

```c
static void __cuda_module_ctor(void) {
    void **h = __cudaRegisterFatBinary(&__cuda_fatbin_wrapper);   // embedded GPU code
    __cudaRegisterFunction(h, (void *)__device_stub__vadd,        // host stub address
                           "_Z4vaddPKfS0_Pfi", ...);              //   ↔ device kernel name
    __cudaRegisterFatBinaryEnd(h);
    atexit(__cuda_module_dtor);
}
```

At a launch the runtime:

1. maps the stub address to the kernel name, then to its code in the fat binary;
2. loads the module onto the GPU, JIT-compiling the PTX if no matching SASS exists;
3. copies `args` into the kernel's `.param` space and queues the grid on the stream.

---

## What CUDA's compiler does for you

| The compiler and runtime handle | You still handle |
|---|---|
| one source file and one language for both sides | allocating GPU memory (`cudaMalloc`) |
| checking where each function may run | copying data (`cudaMemcpy`) |
| `<<< >>>` → stub, argument packing, launch | choosing grid and block sizes |
| embedding GPU code, registering kernels | synchronizing (`cudaDeviceSynchronize`) |
| JIT for GPUs that did not exist at build time | checking errors (`cudaGetLastError`) |

<div class="callout">

A kernel launch **looks like** a function call, but it is asynchronous, runs many copies of the function, and can fail later. The compiler hides the plumbing, not the execution model.

</div>

---

## Compare: no compiler support (OpenCL style)

Without single-source compilation, the host program does the compiler's work at run time:

```c
const char *src = "__kernel void vadd(__global const float *a, ...) { ... }";
cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
clBuildProgram(p, 0, NULL, NULL, NULL, NULL);       // compile while the program runs
cl_kernel k = clCreateKernel(p, "vadd", &err);      // find the kernel by a string
clSetKernelArg(k, 0, sizeof(cl_mem), &d_a);         // arguments one by one,
clSetKernelArg(k, 1, sizeof(cl_mem), &d_b);         // with no type checking
clSetKernelArg(k, 2, sizeof(cl_mem), &d_c);
clSetKernelArg(k, 3, sizeof(int), &n);
clEnqueueNDRangeKernel(queue, k, 1, NULL, &global_size, &local_size, 0, NULL, NULL);
```

- A typo in the kernel is found at run time, not at build time.
- CuPy `RawKernel` (appendix A9) works the same way: CUDA source in a string, compiled at run time.
- CUDA moved this work into the compiler; OpenCL keeps it in a library.

---

## Inside the kernel: compiling for SIMT

The GPU runs threads in **warps** of 32 that execute one instruction together.
If threads of a warp take different branches, both paths run one after the other (**divergence**).

```cuda
if (x[i] > 0.0f) x[i] = 2.0f * x[i];
else             x[i] = 0.0f;
```

The compiler removes this short branch (if-conversion). Real PTX:

```text
ld.global.f32   %f1, [%rd4];               // x[i]
setp.gt.f32     %p2, %f1, 0f00000000;      // p2 = x[i] > 0
add.f32         %f2, %f1, %f1;             // 2 * x[i], computed by every thread
selp.f32        %f3, %f2, 0f00000000, %p2; // select: p2 ? 2*x[i] : 0
st.global.f32   [%rd4], %f3;
```

Every thread runs the same instructions, so the warp does not diverge here. Long branches stay as branches.

---

## Device functions and calls

```cuda
__device__ float square(float x) { return x * x; }
__global__ void k(float *c) { c[threadIdx.x] = square(c[threadIdx.x]); }
```

Real PTX for `k`: the call is gone.

```text
ld.global.f32   %f1, [%rd4];
mul.f32         %f2, %f1, %f1;      // square() inlined
st.global.f32   [%rd4], %f2;
```

- GPU compilers inline aggressively: a real call follows a calling convention and may need a stack in slow per-thread local memory.
- This is why recursion and function pointers are expensive in device code.

---

## Register allocation decides occupancy

On an A100 each SM (GPU core) has **65,536 registers**, shared by all its threads.

| Registers per thread | Threads per SM | Effect |
|---|---|---|
| 32 | 2048 (the hardware maximum) | many warps to hide memory latency |
| 64 | 1024 | half as many warps |
| 128 | 512 | latency is harder to hide |
| more than the limit (255) | — | spills to slow local memory |

- `ptxas` makes the register-allocation trade-off from lecture 13, with a new cost: **parallelism**.
- `nvcc -Xptxas -v` reports registers per kernel; `__launch_bounds__` or `-maxrregcount` limit them.

---

## Quick check

1. Why does `threadIdx.x` become `mov.u32 %r4, %tid.x` instead of a load from memory?
2. The host dereferences a device pointer `d_a[0]`. Does it compile? What happens at run time?
3. What does the compiler generate for `<<<blocks, threads>>>`, and why does the call return before the kernel finishes?
4. Your program was built only for `sm_80`. What happens on an `sm_90` GPU if the fat binary also contains PTX? And without the PTX?
5. Why can adding a few local variables to a kernel make it slower even when the arithmetic does not change?

---

## Back to AI compilers

An AI compiler generates **both halves** that we just studied:

| CUDA C by hand | Triton / TorchInductor |
|---|---|
| kernel written in CUDA C | kernel generated or written in Python |
| `nvcc` device pass → PTX → SASS | Triton IR (MLIR) → LLVM IR → PTX → cubin |
| host stub + `cudaLaunchKernel` | generated Python/C++ launcher |
| fat binary in the executable | on-disk kernel cache |
| grid chosen by you | grid and block sizes chosen (and autotuned) by the compiler |

The same problems remain: two processors, two memories, asynchronous launches, and register pressure.

---

<!-- _class: lead -->

# Part 5
## Frameworks and compiler ecosystem

Where do the tools implement these ideas?

---

## Framework compilation paths

| Framework | Simplified compilation path |
|---|---|
| PyTorch | TorchDynamo → FX graph → TorchInductor → Triton or CPU code |
| JAX | Python function → jaxpr → StableHLO → XLA → CPU/GPU/TPU |
| TensorFlow | `tf.function` graph → optional XLA; LiteRT conversion for supported edge deployment |

All three separate the user-facing program from lower-level implementation decisions.

The exact pipeline depends on the operation, capture mechanism, target, and deployment path.

---

## Major tools, compared by role

| Tool | Primary role | Useful distinction |
|---|---|---|
| **PyTorch `torch.compile`** | framework-integrated compilation | small source change; graph capture and generated kernels |
| **XLA** | compiler used by JAX and other front ends | StableHLO input; CPU/GPU/TPU backends |
| **TVM** | end-to-end model and tensor compilation | Relax, TensorIR, tuning, multiple targets |
| **MLIR** | infrastructure for building compilers | reusable dialects at several abstraction levels |
| **TensorRT** | NVIDIA inference optimization | target-specific fusion, precision, and kernel selection |

**MLIR is infrastructure, not a single end-to-end AI compiler.**

---

## TVM as an example pipeline

```text
Framework model or tensor function
             ↓
       Relax high-level IR
             ↓
  Graph and tensor optimizations
             ↓
       TensorIR loop-level IR
             ↓
 Scheduling and optional MetaSchedule tuning
             ↓
  LLVM / CUDA / Metal / Vulkan / other targets
             ↓
       Deployable module and runtime
```

The important lesson is not the product names: it is the succession of **representations and lowering decisions**.

---

## Choosing a tool

| If your goal is… | A reasonable starting point |
|---|---|
| compile an existing PyTorch model | `torch.compile` |
| compile a pure JAX function | `jax.jit` and XLA |
| study graph-to-loop lowering | TVM Relax and TensorIR |
| build a new compiler IR or pipeline | MLIR |
| optimize supported NVIDIA inference workloads | TensorRT |
| deploy to mobile or edge | the relevant LiteRT, Core ML, TVM, or vendor flow |

Portability and performance depend on supported operators, shapes, precision, and target backends.

---

## Concepts you already know

| Earlier course concept | AI-compiler connection |
|---|---|
| Compiler front end | model capture or graph import |
| Semantic analysis | shape, dtype, and device validation |
| Intermediate representations | FX, StableHLO, Relax, TensorIR, Linalg |
| Optimization passes | fusion, folding, layout and loop transformations |
| Dataflow and liveness | tensor-buffer reuse and memory planning |
| Instruction selection | kernel and hardware-instruction selection |
| Register allocation | low-level register and local-memory assignment |
| Code generation | CPU, GPU, and accelerator executables |
| Runtime systems | allocation, copies, launches, and execution |

The analogy is strongest at the level of **compiler architecture**, not as a claim that every phase is identical.

---

## Exit ticket

Use `out = relu(x @ W + b)`:

1. If `x` is `(64, 256)` and `W` is `(256, 512)`, what is the output shape?
2. Name one graph-level optimization and explain its benefit.
3. Name one lowering decision that depends on the target.
4. Why might a compiled small workload show little or no speedup?
5. What does the compiler generate for `kernel<<<blocks, threads>>>(args)`?

---

## Summary

An AI compiler connects a tensor program to a hardware target through successive representations:

```text
capture → validate → optimize → lower → generate → execute
```

To reason about an AI compiler, ask:

- What is the current IR?
- What metadata is known?
- Which transformation is being performed?
- What proves it correct?
- Which target constraint drives the decision?
- How is performance measured?

**Further learning:** `torch.compile`, JAX/XLA, Apache TVM, MLIR, Triton, and TensorRT documentation.

---

<!-- _class: lead -->

# Optional hands-on lab
## Inspect, compile, and measure

The core lecture ends here. The following activities can be done in class or as homework.

---

## Lab goals and setup

You will:

1. Predict tensor shapes and dtypes.
2. Distinguish views from copies.
3. Compare eager and compiled execution.
4. Inspect generated code when the installed version supports it.
5. Measure performance without including compilation by accident.
6. Read the PTX and host code that a CUDA compiler generates.

```bash
python -m pip install torch
```

Use a CPU if no GPU is available. Record your PyTorch version, device, and relevant compiler logs.

---

## Lab 1 — Shape and dtype inference

Predict each result **before** running the code:

```python
import torch

x = torch.randn(32, 784)
W = torch.randn(784, 128)
b = torch.randn(128)

z = x @ W
out = torch.relu(z + b)

print(z.shape, out.shape, out.dtype)
```

Then try `b = torch.randn(32, 1)` and `b = torch.randn(127)`.

**Explain:** Which cases broadcast successfully? Which one fails, and where should a compiler report the error?

---

## Lab 1 — Extension: dtype propagation

```python
x16 = x.half()
W16 = W.half()
b16 = b.half()
out16 = torch.relu(x16 @ W16 + b16)
print(out16.dtype)
```

Questions:

- What output dtype do you observe on your device?
- Does every backend support the same operation and dtype combination?
- Why might a compiler use higher-precision accumulation internally?

Do not generalize from one result: dtype support and accumulation behavior are implementation- and target-dependent.

---

## Lab 2 — View or copy?

```python
a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
b = a.t()
c = b.reshape(12)

print(a.shape, a.stride(), a.is_contiguous())
print(b.shape, b.stride(), b.is_contiguous())
print(c.shape, c.stride())
print(c._base is not None)  # diagnostic aid, not a general copy test
```

Inspect the values and metadata. Explain why reshaping `b` may require different handling from reshaping `a`.

**Compiler connection:** a backend may need a copy, a different loop nest, or a layout transformation to preserve semantics.

---

## Lab 3 — Compile the running example

```python
import torch

def dense_relu(x, W, b):
    return torch.relu(x @ W + b)

compiled = torch.compile(dense_relu)

x = torch.randn(32, 784)
W = torch.randn(784, 128)
b = torch.randn(128)

expected = dense_relu(x, W, b)
actual = compiled(x, W, b)  # includes compilation on this call
torch.testing.assert_close(actual, expected)
```

Record what happens on the first call and on later calls with the same input metadata.

---

## Lab 3 — Inspect capture and generated code

Run the script in a fresh process:

```bash
TORCH_LOGS=output_code python lab_dense.py
```

If your version exposes different log options, use its local `torch._logging` documentation.

Look for:

- the captured operations;
- fused operations or generated kernels;
- assumptions about shapes, dtypes, devices, and layouts;
- CPU or GPU code emitted for your target.

Generated output varies by PyTorch version, backend, and hardware. Do not expect one canonical listing.

---

## Lab 4 — Change one assumption

Run the compiled function again with each variation separately:

```python
# Different batch size
x2 = torch.randn(64, 784)
y2 = compiled(x2, W, b)

# Different dtype
y3 = compiled(x.half(), W.half(), b.half())
```

Questions:

1. Does the output remain correct?
2. Do the logs indicate recompilation or another specialization?
3. Which metadata changed?
4. Why is dynamic-shape support useful even when specialization can improve optimization?

Exact recompilation behavior depends on the framework version and configuration.

---

## Lab 5 — Measure steady-state execution

```python
import time
import torch

def timed_call(fn, *args):
    if args[0].is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn(*args)
    if args[0].is_cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - t0

compiled(x, W, b)  # compile and warm up before measured trials
for _ in range(10):
    dense_relu(x, W, b)
    compiled(x, W, b)

eager = [timed_call(dense_relu, x, W, b) for _ in range(30)]
fast  = [timed_call(compiled, x, W, b) for _ in range(30)]
```

Report medians and variability; do not select only the fastest trial.

---

## Lab 5 — Interpret the result

Your compiled version may be faster, slower, or nearly unchanged.

Consider:

- Was compilation included anywhere in the comparison?
- Did both paths perform the same computation?
- Were the inputs, dtypes, devices, and outputs equivalent?
- Were GPU operations synchronized?
- Is the workload too small to amortize call and launch overheads?
- Did either measurement include memory allocation or host/device copies?

**A benchmark tests a complete execution path, not just an isolated arithmetic kernel.**

---

## Lab 6 — Look inside a compiled CUDA kernel

Use Compiler Explorer (godbolt.org, language "CUDA C++", compiler NVCC) or a local CUDA toolkit:

```bash
nvcc -ptx vadd.cu -o vadd.ptx                       # device code as PTX
nvcc -cubin -arch=sm_80 vadd.cu -o vadd.cubin       # real GPU code (SASS) ...
cuobjdump -sass vadd.cubin                          # ... and its disassembly
nvcc -c -arch=sm_80 -Xptxas -v vadd.cu              # registers used per kernel
nvcc --keep -arch=sm_80 vadd.cu                     # keep every intermediate file
```

Questions:

1. Find `blockIdx.x * blockDim.x + threadIdx.x` in the PTX and in the SASS.
2. How many registers does the PTX declare, and how many does `ptxas` report?
3. Add the `if (x[i] > 0)` kernel from Part 4. Does the PTX contain a branch or a `selp`?
4. In the `--keep` files, find the generated `__device_stub__` function.

---

## Optional extension — JAX compilation path

```python
import jax
import jax.numpy as jnp

def dense_relu(x, W, b):
    return jnp.maximum(x @ W + b, 0)

compiled = jax.jit(dense_relu)

x = jnp.ones((32, 784), dtype=jnp.float32)
W = jnp.ones((784, 128), dtype=jnp.float32)
b = jnp.ones((128,), dtype=jnp.float32)

expected = dense_relu(x, W, b)
actual = compiled(x, W, b).block_until_ready()
```

Inspect `jax.make_jaxpr(dense_relu)(x, W, b)` and compare its role with graph capture in PyTorch.

---

## Lab report prompts

Write a short report with:

1. Your software versions and hardware target.
2. Shape/broadcasting predictions and explanations.
3. Evidence for the view/copy exercise.
4. Correctness checks for eager and compiled execution.
5. A small excerpt or description of captured or generated code.
6. A timing table with methodology and variability.
7. One optimization you can identify and one you cannot establish from the evidence.

The goal is to connect observations to compiler stages, not to promise a particular speedup.

---

<!-- _class: lead -->

# Appendix
## Extra examples and implementation detail

Use these slides for questions, review, or a second lecture.

---

## A1. Common tensor-operation families

| Family | Examples | Typical compiler concern |
|---|---|---|
| Element-wise | add, multiply, ReLU | fusion, vectorization, launch overhead |
| Reduction | sum, max, norm | accumulation order, partial results, synchronization |
| Data movement | reshape, transpose, concat | metadata-only view versus physical copy |
| Contraction | matmul, convolution | tiling, reuse, precision, specialized instructions |
| Control/data dependent | sort, indexing, data-dependent shapes | capture limits, dynamic behavior, runtime support |

This classification is descriptive: one operation can combine several concerns.

---

## A2. Element-wise fusion

```python
t = a + b
out = t * c
```

An unfused implementation may materialize `t`. A fused loop can compute each output directly:

```c
for (int i = 0; i < n; ++i)
    out[i] = (a[i] + b[i]) * c[i];
```

For large one-dimensional arrays, ignoring allocation and cache effects:

| Version | Array reads | Array writes | Total element accesses |
|---|---:|---:|---:|
| Unfused | `4n` | `2n` | `6n` |
| Fused | `3n` | `n` | `4n` |

This is a memory-traffic model, not a guaranteed runtime ratio.

---

## A3. Why reductions need a different strategy

```python
y = x.sum(axis=1)  # x: (M, N), y: (M,)
```

Each output depends on many inputs. A compiler must choose:

- which loop or threads perform partial reductions;
- where partial values are stored;
- how partial results are combined;
- how accumulation precision and ordering are handled.

For floating-point inputs, changing association can change rounding. A transformed result may be numerically close without being bitwise identical.

---

## A4. Convolution as nested loops

For a simplified 2-D cross-correlation layer:

```text
out[n, co, y, x] = bias[co] + Σci Σky Σkx
    input[n, ci, y*sy + ky*dy - py,
                 x*sx + kx*dx - px] * weight[co, ci, ky, kx]
```

Valid iterations must also satisfy the input bounds.

Compiler choices include loop order, tiling, layout, reuse, padding strategy, and whether to select a specialized library or generated kernel.

**Framework “convolution” APIs often implement cross-correlation without flipping the kernel; check the operation’s definition.**

---

## A5. Reshape is not always free

```python
a = torch.arange(12).reshape(3, 4)  # contiguous
b = a.t()                          # shape (4, 3); non-contiguous
c = b.reshape(12)                  # may require a copy
```

A reshape may be implemented by:

- changing metadata only, when compatible strides exist;
- inserting a physical copy;
- folding movement into surrounding address calculations;
- using a less direct access pattern in later loops.

The compiler must preserve the **logical indexing semantics**, regardless of the physical layout.

---

## A6. Static and dynamic shapes

| Shape information | Possible benefit | Possible cost |
|---|---|---|
| Fully static | constant folding, fixed trip counts, static allocation | less flexibility across inputs |
| Partly dynamic | some specialization with symbolic dimensions | runtime checks and more general code |
| Highly dynamic | broad input support | fewer assumptions and potentially more guards |

A compiled callable may specialize for observed metadata and recompile or dispatch when a guard fails.

Dynamic-shape support is a pipeline property, not simply a single `dynamic=True` switch shared by every tool.

---

## A7. Layout affects both loops and interfaces

For a 2-D logical tensor, physical order may favor different traversals:

```text
Row-major:   adjacent columns are usually contiguous
Column-major: adjacent rows are usually contiguous
Blocked:     small tiles are stored in a target-friendly arrangement
```

A layout change can improve one kernel but require conversions at its boundaries.

The compiler should optimize the **whole graph**, including conversions, rather than maximize one operation in isolation.

---

## A8. Numba CUDA: explicit thread-level vector add

```python
from numba import cuda

@cuda.jit
def vadd(a, b, c):
    i = cuda.grid(1)
    if i < c.size:
        c[i] = a[i] + b[i]

threads = 256
blocks = (n + threads - 1) // threads
vadd[blocks, threads](a, b, c)
```

You choose the grid and thread mapping; Numba lowers the decorated kernel for CUDA.

This example assumes CUDA-compatible one-dimensional arrays and an installed Numba CUDA environment.

---

## A9. CuPy RawKernel: CUDA source from Python

```python
vadd = cp.RawKernel(r'''
extern "C" __global__
void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
''', 'vadd')

threads = 256
blocks = (n + threads - 1) // threads
vadd((blocks,), (threads,), (a, b, c, n))
```

CuPy manages the array/runtime interface; the kernel body and launch configuration remain explicit.

---

## A10. Systolic-array intuition

A systolic array is a regular network of processing elements that pass data to neighbors on successive cycles.

For matrix multiplication, a mapping may arrange for:

- input values to move through the array;
- partial sums or weights to move or remain resident, depending on the dataflow;
- many multiply-accumulate operations to proceed in a pipelined fashion.

Compiler concerns include tiling the computation to the array, packing data into the required layout, and coordinating input/output movement.

The array does not remove memory costs; it changes how reuse and data movement are organized.

---

## A11. Autotuning is a search over legal choices

```text
Candidate loop orders, tile sizes, layouts, unroll factors, ...
                         ↓
              Generate and validate variants
                         ↓
             Measure on a representative target
                         ↓
               Select a candidate for deployment
```

Costs include search time, compilation, benchmarking, and storing the selected configuration.

A tuned result is conditioned on the workload sample, shapes, dtype, backend, and target; it may not transfer unchanged to another setting.

---

## A12. Correctness after optimization

Useful checks include:

- compare against an unoptimized reference on representative inputs;
- include boundary shapes, empty dimensions where supported, and broadcasting cases;
- test exceptional values such as NaN and infinity when relevant;
- state numerical tolerances and accumulation requirements;
- check output aliasing, layout, dtype, and device as well as values;
- use sanitizers or backend diagnostics for low-level kernels.

For floating-point code, define whether bitwise equality, exact algebraic ordering, or approximate equality is required.

---

## A13. Where each IR fits

| Level | Example questions |
|---|---|
| Captured framework graph | Which operations and Python values were captured? |
| Portable graph IR | What are the ops, shapes, dtypes, and attributes? |
| Loop/tensor IR | Which loop nest, tiles, buffers, and schedules implement each op? |
| Target IR | Which instructions, address spaces, and launch mechanisms are used? |
| Runtime/module interface | How are inputs bound, memory allocated, and kernels launched? |

Names and boundaries vary across systems; the useful skill is identifying the abstraction level.

---

## A14. Reference map

- **PyTorch:** `torch.compile` and TorchDynamo documentation
- **JAX:** `jax.jit`, jaxpr, and XLA documentation
- **TensorFlow:** `tf.function`, XLA, and LiteRT documentation
- **Apache TVM:** Relax, TensorIR, and MetaSchedule documentation
- **MLIR:** dialect and lowering documentation
- **Triton:** language and compiler documentation
- **NVIDIA TensorRT:** supported-operator, precision, and deployment documentation

APIs and compilation paths evolve. For implementation work, use the documentation matching the installed version.

---

<!-- _class: lead -->

# Final question

Given a new AI-compiler tool, can you identify:

**its input representation → transformations → lowering decisions → target → runtime → measurement method?**

That framework matters more than memorizing a list of products.
