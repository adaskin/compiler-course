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
4. Recognize where PyTorch, JAX, TVM, XLA, MLIR, and TensorRT fit.

**Roadmap:** tensor programs → hardware constraints → compilation pipeline → tools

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
