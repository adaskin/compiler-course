- [The AI Compilation Pipeline](#the-ai-compilation-pipeline)
- [Why Traditional Compilers Aren't Enough](#why-traditional-compilers-arent-enough)
- [Why We Need AI Compilers](#why-we-need-ai-compilers)
- [The Mathematical Foundation of AI Models](#the-mathematical-foundation-of-ai-models)
- [Tensors: The Basic Data Structure of AI](#tensors-the-basic-data-structure-of-ai)
- [The Hardware Evolution: From Scalar to Tensor Processing](#the-hardware-evolution-from-scalar-to-tensor-processing)
- [The AI Compiler: Bridging Models and Hardware](#the-ai-compiler-bridging-models-and-hardware)
- [Why This Matters for You](#why-this-matters-for-you)
- [Further Learning Path](#further-learning-path)

# Introduction to AI Compilers: From Tensors to Specialized Hardware

---

## The AI Compilation Pipeline
- In traditional programming, we write code that describes how to compute something. 
- In AI, we define what to compute as:

```
      [Input Image]
          ↓
    [Convolution]
          ↓
   [Batch Normalization]
          ↓
      [ReLU]
          ↓
    [Max Pooling]
          ↓
     [Output]
```

---

**as a computational graph**
```
AI Framework (PyTorch/TensorFlow)
         ↓
   Graph Extraction
         ↓
Computational Graph (FX graph / ONNX / StableHLO)
         ↓
  Graph Optimizations
         ↓
Hardware-Specific Lowering  
         ↓
   Kernel Generation
         ↓
   Accelerator Code
```
 *This graph structure—not text code—is what AI compilers work with.*

---

## Why Traditional Compilers Aren't Enough

**Traditional Compiler Flow:**
```
C/Java/Python Code → Lexing/Parsing → AST → Optimizations → Machine Code
```

**Problems for AI Models:**
1. **Different input**: AI models are computational graphs, not text
2. **Different operations**: Tensor operations vs scalar operations
3. **Different optimization goals**: Numerical stability, memory hierarchy, parallel execution
4. **Diverse targets**: Need to run on GPUs, TPUs, phones, edge devices—all with different capabilities
   
---

**Example Challenge:** A single AI model might need to run on:
- An NVIDIA GPU in a data center
- An iPhone (CPU, GPU, or Neural Engine, reached through Core ML)
- A Raspberry Pi with limited memory
- A Google TPU in the cloud

Traditional compilers are built around CPU-style scalar code and cannot adapt a tensor program to this diversity automatically.

---

## Why We Need AI Compilers
**Before AI Compilers**
**Traditional AI Deployment Workflow:**
```python
# Researcher's code (Python/PyTorch)
model = MyNeuralNetwork()
```
**Engineer's nightmare (months of work):**
1. Convert PyTorch to TensorFlow
2. Hand-write CUDA kernels for NVIDIA GPUs
3. Write Metal shaders for Apple devices
4. Optimize ARM NEON code for Android
5. Create separate branches for each hardware
6. Performance tuning for each platform
   
---


**Typical results (illustrative numbers; they vary by model and hardware):**
- **Inference latency**: 100ms
- **Power consumption**: 10W
- **Model size**: 500MB (FP32)
- **Deployment time**: 6+ months
- **Hardware support**: Limited to 1-2 platforms

---

**With Modern AI Compilers: Write Once, Run Anywhere**

**Today's Workflow with AI Compilers (pseudo-code):**
```python
# One implementation (Python/PyTorch/JAX)
model = MyNeuralNetwork()

# Single compilation step (compile_for_target is a made-up name)
compiled_model = compile_for_target(
    model=model,
    target="auto",  # Auto-detects hardware
    optimization_level=3
)
# Runs everywhere with optimal performance
results = compiled_model(input_data)
```

---

**Achievable results (illustrative numbers):**
- **Inference latency**: 10ms (10× faster)
- **Power consumption**: 2W (5× more efficient)
- **Model size**: 125MB (4× smaller with quantization)
- **Deployment time**: Hours instead of months
- **Hardware support**: Cloud GPUs, mobile phones, edge devices

---

## The Mathematical Foundation of AI Models

**Matrix multiplication (what you know):**
```
C = A × B          C[i][j] = Σ_k A[i][k] × B[k][j]
```

**In a neural network**, every layer is a function on arrays of numbers:
```
Output = Activation(Input × Weights + Bias)
```
- One image classification runs thousands of such operations
- Real data has more than two dimensions: color channels, batches of images, sequences of words
- So AI frameworks generalize vectors and matrices to **tensors**

---

## Tensors: The Basic Data Structure of AI

### What Is a Tensor?

A **tensor** is an n-dimensional array whose elements all have one type.
The number of dimensions is its **rank** (`ndim`).

| Rank | Name | Example | Shape |
|------|------|---------|-------|
| 0 | scalar | temperature `25.0` | `()` |
| 1 | vector | position `[x, y, z]` | `(3,)` |
| 2 | matrix | grayscale image, 28×28 pixels | `(28, 28)` |
| 3 | 3D tensor | one RGB image | `(3, 224, 224)` |
| 4 | 4D tensor | a batch of 32 RGB images | `(32, 3, 224, 224)` |

*In machine learning, "tensor" simply means n-dimensional array (not the physics notion with transformation rules).*

---

### Reading a Shape

```
images.shape == (32, 3, 224, 224)       # PyTorch convention: NCHW
                 │   │   │    └─ W: width  (224 pixels)
                 │   │   └────── H: height (224 pixels)
                 │   └────────── C: channels (Red, Green, Blue)
                 └────────────── N: batch (32 images)
```
- Total: 32 × 3 × 224 × 224 ≈ 4.8 million numbers
- `images[5]` → the 6th image, shape `(3, 224, 224)`
- `images[5, 0]` → its red channel, shape `(224, 224)`

Other common shapes:
- Text in a language model: `(batch, sequence_length, embedding_dim)`, e.g. `(8, 512, 768)`
- TensorFlow stores images as NHWC `(32, 224, 224, 3)`: same data, different **layout**

---

### A Tensor Is More Than Its Numbers

| Attribute | Meaning | Example |
|-----------|---------|---------|
| **shape** | size of each dimension | `(2, 3)` |
| **dtype** | type of every element | `float32`, `float16`, `int8` |
| **device** | where the data lives | `cpu`, `cuda:0`, `mps` |
| **strides** | how to find an element in memory | `(3, 1)` |

```python
import torch
x = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])
print(x.shape, x.dtype, x.device, x.stride())
# torch.Size([2, 3]) torch.float32 cpu (3, 1)
```
*This is the "type" of a tensor: an AI compiler uses it the way a C compiler uses `int a[2][3]`.*

---

### dtype: Fewer Bits, More Speed

| dtype | Bytes per element | Typical use |
|-------|-------------------|-------------|
| float32 | 4 | default for training |
| float16 / bfloat16 | 2 | mixed-precision training, inference |
| float8 | 1 | LLM training and inference on recent GPUs |
| int8 / int4 | 1 / 0.5 | quantized inference |

- The 4.8M-element image batch: 19 MB in float32, 9.6 MB in float16
- Half the bytes → half the memory traffic; tensor cores also run low precision much faster
- The compiler inserts the conversions and keeps sums (accumulators) in higher precision

---

### Memory Layout: Tensors Are Flat in Memory

Memory is one-dimensional. A 2×3 tensor is stored row by row (row-major, like a C array):
```
x = [[1, 2, 3],           memory:  1  2  3  4  5  6
     [4, 5, 6]]           offset:  0  1  2  3  4  5
```
**Strides** say how many elements to skip for one step in each dimension:
```
x.stride() == (3, 1)      x[i][j] is at offset  i*3 + j*1
x[1][2]  →  1*3 + 2*1 = 5  →  value 6
```
- General rule: `offset = Σ index[d] × stride[d]`
- The same address arithmetic a C compiler generates for `a[i][j]` (code generation lecture)

---

### Views: Same Memory, Different Strides

Many operations do not copy data; they only change the shape and strides.
```
x.T  (transpose, shape 3×2)  has strides (1, 3)
x.T[2][1]  →  2*1 + 1*3 = 5  →  value 6        (same memory, no copy)
```
```python
y = x.T
print(y.stride(), y.is_contiguous())    # (1, 3) False
print(y.data_ptr() == x.data_ptr())     # True: y shares x's memory
z = y.contiguous()                      # copy into row-major order
print(z.stride())                       # (2, 1)
```
- A view costs nothing, but walking a non-contiguous tensor jumps around in memory (cache-unfriendly)
- When to copy into a better layout is a compiler decision

---

### Broadcasting: Shapes That Stretch

If shapes differ, dimensions of size 1 are stretched to match (without copying):
```
A: (3, 1)  [[0],      B: (1, 4)  [[10, 20, 30, 40]]
            [1],
            [2]]
A + B: (3, 4)   [[10, 20, 30, 40],
                 [11, 21, 31, 41],
                 [12, 22, 32, 42]]
```
**Rule:** compare shapes from the right; two sizes match if they are equal or one is 1 (missing dimensions count as 1).
- `(32, 10) + (10,)` → `(32, 10)`: add one bias vector to every row of a batch
- `(3, 4, 5) + (5, 6)` → error: 5 vs 6
- Implemented as a view with stride 0 in the stretched dimension

---

### Why Tensors Matter for Compilers

- **Shapes** are usually known before running → plan memory, tile loops, pick kernels
- **dtype** is known → pick instructions (FP16 tensor cores, INT8 dot products)
- **Strides/layout** are known → decide whether to copy, transpose or fuse
- **Shape inference** is the AI compiler's type checker:
```
(32, 784) @ (784, 128)  →  (32, 128)
(32, 784) @ (10, 128)   →  error: 784 ≠ 10   (caught before running)
```

---

### Common Tensor Operations in AI

1. **Element-wise operations**: apply a function to each element
2. **Matrix multiplication**: dot products over a shared dimension
3. **Convolution**: slide a filter across spatial dimensions
4. **Reduction**: sum/max/mean across a dimension
5. **Reshaping**: change the shape without changing the data

Every neural network layer is a combination of these five.

---

**1. Element-wise Operations**

```python
import torch
A = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
B = torch.tensor([[2.0, 2.0, 2.0],
                  [2.0, 2.0, 2.0]])

print(A + B)          # [[3., 4., 5.], [6., 7., 8.]]
print(A * B)          # [[2., 4., 6.], [8., 10., 12.]]   (not matrix multiplication!)
print(torch.exp(A))   # [[2.7183, 7.3891, 20.0855], [54.5981, 148.4132, 403.4288]]
```

**Real AI example:** the ReLU activation, `max(0, x)` for every element
```python
x = torch.tensor([[-1.0, 2.0, -3.0],
                  [4.0, -5.0, 6.0]])
print(torch.relu(x))  # [[0., 2., 0.], [4., 0., 6.]]
```

---

**2. Matrix Multiplication**

```python
X = torch.tensor([[1.0, 2.0],      # 2×2
                  [3.0, 4.0]])
W = torch.tensor([[2.0, 0.0],      # 2×2
                  [1.0, 2.0]])
Y = X @ W                          # same as torch.matmul(X, W)
print(Y)                           # [[4., 4.], [10., 8.]]
```
```
Y[0,0] = 1*2 + 2*1 = 4        Y[0,1] = 1*0 + 2*2 = 4
Y[1,0] = 3*2 + 4*1 = 10       Y[1,1] = 3*0 + 4*2 = 8
```
**Different shapes:** `(2, 3) @ (3, 2)` → `(2, 2)`; the inner dimensions must match
```python
A = torch.tensor([[1., 2., 3.], [4., 5., 6.]])        # 2×3
B = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])      # 3×2
print(A @ B)                                          # [[22., 28.], [49., 64.]]
```

---

**Real AI Example: A Fully Connected (Dense) Layer**

```python
x = torch.tensor([[1.0, 2.0, 3.0, 4.0],     # 3 samples, 4 features each
                  [2.0, 3.0, 4.0, 5.0],
                  [3.0, 4.0, 5.0, 6.0]])    # shape (3, 4)
W = torch.tensor([[0.1, 0.2, 0.3],          # 4 features → 3 outputs
                  [0.4, 0.5, 0.6],
                  [0.7, 0.8, 0.9],
                  [1.0, 1.1, 1.2]])         # shape (4, 3)
b = torch.tensor([0.1, 0.2, 0.3])           # shape (3,)

y = x @ W + b          # (3,4) @ (4,3) → (3,3), then broadcast + b
print(y.shape)         # torch.Size([3, 3])
```

---

**3. Convolution: Slide a Filter Over the Image**

```python
import torch.nn.functional as F
image = torch.arange(1., 26.).reshape(1, 1, 5, 5)   # [batch, channels, H, W]
# [[ 1,  2,  3,  4,  5],
#  [ 6,  7,  8,  9, 10],
#  ...
#  [21, 22, 23, 24, 25]]

kernel = torch.tensor([[1., 0., -1.],               # vertical-edge detector
                       [1., 0., -1.],
                       [1., 0., -1.]]).reshape(1, 1, 3, 3)  # [out_ch, in_ch, kH, kW]

out = F.conv2d(image, kernel)                       # no padding → 3×3 output
print(out)       # every value is -6: left column minus right column, 3 rows
```
- Each output is a dot product of the 3×3 filter with one 3×3 window of the image
- Deep-learning "convolution" does not flip the filter (it is really cross-correlation)

---

**Convolution in 1D (audio, time series)**

```python
signal = torch.tensor([1., 2., 3., 4., 5., 6., 7., 8.]).reshape(1, 1, 8)
kernel = torch.tensor([1., -1.]).reshape(1, 1, 2)
print(F.conv1d(signal, kernel))
# [[[-1., -1., -1., -1., -1., -1., -1.]]]
# each output = signal[i] - signal[i+1]
```
```
signal:   1   2   3   4   5   6   7   8
kernel:  [1  -1]
          └→ 1*1 + 2*(-1) = -1
             [1  -1]
              └→ 2*1 + 3*(-1) = -1     ... 7 outputs from 8 inputs
```

---

**4. Reductions: Collapse a Dimension**

```python
t = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.],
                  [7., 8., 9.]])

print(t.sum())          # 45.
print(t.sum(dim=0))     # [12., 15., 18.]   down the rows  → one value per column
print(t.sum(dim=1))     # [ 6., 15., 24.]   across columns → one value per row
```
```
dim=0 removes the row dimension:      dim=1 removes the column dimension:
  1  2  3                               1  2  3  → 6
  4  5  6                               4  5  6  → 15
  7  8  9                               7  8  9  → 24
  ↓  ↓  ↓
 12 15 18
```

---

**More Reductions**

```python
print(t.mean(dim=0))           # [4., 5., 6.]
print(t.max(dim=0).values)     # [7., 8., 9.]
print(t.max())                 # 9.
```

**Softmax** (classification): turn scores into probabilities that sum to 1
```python
scores = torch.tensor([2.0, 1.0, 0.1])
print(torch.softmax(scores, dim=0))   # [0.6590, 0.2424, 0.0986]
# softmax(x)_i = exp(x_i) / Σ_j exp(x_j)  →  an element-wise op + a reduction
```

---

**5. Reshaping: Same Data, New Shape**

```python
original = torch.arange(12)            # [0, 1, ..., 11], shape (12,)

print(original.reshape(3, 4))
# [[ 0,  1,  2,  3],
#  [ 4,  5,  6,  7],
#  [ 8,  9, 10, 11]]

print(original.reshape(2, 3, 2).shape) # torch.Size([2, 3, 2])
print(original.view(4, 3).shape)       # torch.Size([4, 3])  view: never copies
```
- The number of elements must stay the same: 12 = 3×4 = 2×3×2 = 4×3
- On a contiguous tensor these only change shape and strides (no copy)

---

**More Shape Operations**

```python
m = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])
print(m.T.shape)         # torch.Size([3, 2])   transpose (a view)
print(m.flatten())       # [1., 2., 3., 4., 5., 6.]

t = torch.randn(1, 3, 1, 5)
print(t.squeeze().shape)          # torch.Size([3, 5])   remove size-1 dims

img = torch.randn(3, 224, 224)    # one image [C, H, W]
print(img.unsqueeze(0).shape)     # torch.Size([1, 3, 224, 224])  add a batch dim
```

---

**Putting It Together: One Neural Network Layer**

```python
def dense_relu(x, W, b):
    """x: [batch, in_features], W: [in_features, out_features], b: [out_features]"""
    z = x @ W            # 2. matrix multiplication
    z = z + b            # 1. element-wise add (b is broadcast to every row)
    return torch.relu(z) # 1. element-wise ReLU

x = torch.randn(4, 10)   # batch of 4, 10 features
W = torch.randn(10, 5)
b = torch.randn(5)
print(dense_relu(x, W, b).shape)   # torch.Size([4, 5])
```
- Three operations → in plain PyTorch, three kernels and two temporary tensors
- An AI compiler can **fuse** them into one kernel (more on this later)

---

### Common Pitfalls

```python
# 1. Inner dimensions must match for @
A = torch.randn(3, 4)
B = torch.randn(2, 4)
# A @ B          # ERROR: (3,4) @ (2,4), 4 ≠ 2.   A @ B.T works: (3,4) @ (4,2)

# 2. Shapes must be broadcastable
C = torch.randn(3, 4, 5)
D = torch.randn(5, 6)
# C + D          # ERROR: trailing dims 5 vs 6

# 3. reshape must keep the number of elements
t = torch.randn(12)
# t.reshape(3, 5)  # ERROR: 12 elements cannot fill 3×5 = 15
```

---

**Pitfall 4: `view` Needs a Compatible Memory Layout**

```python
M = torch.randn(2, 3)
T = M.T                    # transpose: same memory, strides (1, 3)
# T.view(6)                # ERROR: cannot flatten these strides without copying
flat = T.reshape(6)        # OK: reshape copies when it must
flat = T.contiguous().view(6)   # also OK: explicit copy, then view
```
- `view` = "reinterpret the same memory"; `reshape` = "view if possible, otherwise copy"
- Remember the strides slide: a transposed tensor's elements are not in row order in memory

---

## The Hardware Evolution: From Scalar to Tensor Processing

---

### 1. Scalar Processors: The General-Purpose Workhorse

**How CPUs Work (Sequential Processing)**
- Imagine you're a single worker in a factory. 
  - You receive one item, 
  - process it completely, 
  - then move to the next item.


---


**CPU Architecture:**
```
CPU Core 1: [ALU] [Control Unit] [Cache] [Registers]
CPU Core 2: [ALU] [Control Unit] [Cache] [Registers]
CPU Core 3: [ALU] [Control Unit] [Cache] [Registers]
CPU Core 4: [ALU] [Control Unit] [Cache] [Registers]
```

**Key Features:**
- **ALU (Arithmetic Logic Unit)**: Processes one or two numbers at a time
- **Complex Control**: Can handle branches, loops, and different instructions
- **Sophisticated Cache**: Multiple cache levels (L1, L2, L3) to hide memory latency
- **Clock Speed**: Modern CPUs run at 3-5 GHz (3-5 billion cycles per second)


---

**Example: Matrix Addition on CPU**
```python
# Python/NumPy example - how a CPU might process this
import numpy as np

# Create two 1024×1024 matrices
A = np.random.randn(1024, 1024)  # 1 million elements
B = np.random.randn(1024, 1024)

# Traditional CPU approach (conceptually):
C = np.zeros((1024, 1024))
for i in range(1024):          # Outer loop
    for j in range(1024):      # Inner loop
        # Process ONE element at a time
        C[i][j] = A[i][j] + B[i][j]
        
# Total operations: 1,048,576 additions
# At 3 GHz: Could theoretically do 3 billion operations per second
# But reality: Memory access, cache misses, branch prediction slow it down
```

---

**CPU Limitation for AI: The Memory Wall**
**Matrix Multiplication: C = A × B**
- 1024×1024 matrices have 1,048,576 elements each
- Naive algorithm requires ~1 billion multiply-add operations
- One 3 GHz core doing one multiply-add per cycle: ~0.33 seconds at best
- A naive triple loop is typically several times slower (seconds) due to:
  * Memory bandwidth limits (can't feed data fast enough)
  * Cache misses (B is read column by column, with large strides)
  * Instruction overhead (loop counters, branches)

---


**Exercise: Actual Performance:**
```python
import time
import numpy as np

# Test with NumPy (which uses optimized C code)
A = np.random.randn(1024, 1024).astype(np.float32)
B = np.random.randn(1024, 1024).astype(np.float32)

start = time.time()
C = np.matmul(A, B)  # NumPy uses optimized BLAS libraries
cpu_time = time.time() - start

print(f"1024×1024 matrix multiplication on CPU: {cpu_time:.3f} seconds")
# Typical result: roughly 5-50 ms (optimized, multithreaded BLAS; ~6 ms on a 4-core test machine)
# A naive triple loop in C takes seconds; in pure Python, minutes
```

---



### 2. Vector Processors: Doing Many Things at Once

**SIMD (Single Instruction, Multiple Data)**
Imagine you're now a worker with 8 hands. You can process 8 items simultaneously!


---

**CPU SIMD Extensions:**
- **SSE** (Streaming SIMD Extensions): 128-bit registers, 4 floats at once
- **AVX/AVX2** (Advanced Vector Extensions): 256-bit, 8 floats at once
- **AVX-512**: 512-bit, 16 floats at once (Arm equivalents: NEON, SVE)

```python
# SIMD concept (pseudocode)
# Instead of:
for i in range(8):
    c[i] = a[i] + b[i]

# SIMD does:
c[0:8] = a[0:8] + b[0:8]  # All 8 additions in ONE instruction
```

---

CPUs are general-purpose but limited by sequential processing and memory bottlenecks. For AI workloads, we need parallelism.

---

**GPU Architecture: Massive Parallelism**
Imagine you have 10,000 workers, each doing the same simple task on different data.

**GPU vs CPU Architecture:**
```
CPU: 4-64 complex cores
      [Core1] [Core2] [Core3] [Core4]
        ↓       ↓       ↓       ↓
    [Shared L3 Cache] → [Main Memory]

GPU: 1000s of simple cores organized in groups
      [SM1: 64 cores] [SM2: 64 cores] ... [SMN: 64 cores]
           ↓                ↓                     ↓
      [Shared Memory]  [Shared Memory]    [Shared Memory]
           ↓                ↓                     ↓
                  [Global GPU Memory]
```

---

**GPU Memory Hierarchy:**
```
Registers (fastest, per-thread)      <-- Each thread has its own
     ↓
Shared Memory (fast, per-block)      <-- Threads in block share
     ↓
Global Memory (slow, all threads)    <-- All threads can access
```

---

### Example: Vector Addition, From Kernels to One-Liners

One task, `c[i] = a[i] + b[i]` for n = 10 million floats, written at five levels:

| Level | Code | Who decides the parallelism? |
|-------|------|------------------------------|
| 1 | C loop on the CPU | no parallelism (maybe SIMD by the C compiler) |
| 2 | CUDA C kernel | you, by hand |
| 3 | Python kernels: Numba, CuPy `RawKernel` | you, by hand, from Python |
| 4 | Triton kernel | you choose blocks; the Triton compiler handles threads |
| 5 | Array libraries: NumPy, CuPy, PyTorch | the library |

Then we see what an AI compiler adds on top: **fusion**.

---

**Level 1: C on the CPU**

```c
void vadd(const float *a, const float *b, float *c, int n) {
    for (int i = 0; i < n; i++)      // one element per iteration
        c[i] = a[i] + b[i];
}
```
- One core handles the elements one after another
- At `-O3` the C compiler vectorizes this loop: 4 floats per SSE instruction, 8 with `-mavx2` (SIMD slide)
- GCC even adds a run-time check that `c` does not overlap `a` or `b` (aliasing), so the vector version stays correct
- The loop counter `i` decides which element is processed

---

**Level 2: CUDA C, the Kernel**

The loop disappears: every GPU thread handles **one** value of `i`.
```cuda
__global__ void vadd(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's global index
    if (i < n)                                       // the last block may be partial
        c[i] = a[i] + b[i];
}
```
```
blockDim.x = 256      block 0              block 1              block 2
threads:          [t0  t1 ... t255]   [t0  t1 ... t255]   [t0  t1 ... t255]  ...
i:                  0   1 ...  255     256 257 ... 511     512 513 ... 767
```
- `__global__`: a function that runs on the GPU and is launched from the CPU
- `blockIdx`, `blockDim`, `threadIdx`: built-in variables, different in each thread

---

**Level 2: CUDA C, the Host Code**

Step 1: allocate GPU memory and copy the inputs over.
```cuda
int main(void) {
    int n = 10000000;  size_t bytes = n * sizeof(float);
    float *a = (float *)malloc(bytes), *b = (float *)malloc(bytes), *c = (float *)malloc(bytes);
    /* ... fill a and b ... */
    float *d_a, *d_b, *d_c;                                // device (GPU) pointers
    cudaMalloc(&d_a, bytes); cudaMalloc(&d_b, bytes); cudaMalloc(&d_c, bytes);
    cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);     // CPU → GPU
    cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice);
```

---

**Level 2: CUDA C, the Host Code (continued)**

Step 2: launch the kernel, copy the result back, free memory.
```cuda
    int threads = 256;
    int blocks  = (n + threads - 1) / threads;             // round up: 39063 blocks
    vadd<<<blocks, threads>>>(d_a, d_b, d_c, n);           // launch the kernel

    cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost);     // GPU → CPU
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(a); free(b); free(c);
    return 0;
}
```
Build and run: `nvcc vadd.cu -o vadd && ./vadd`. Most of the code moves data: CPU and GPU have separate memories.

---

**Level 3a: A Python Kernel with Numba**

The same kernel written in Python; Numba compiles it for the GPU on the first call.
```python
import numpy as np
from numba import cuda

@cuda.jit
def vadd(a, b, c):
    i = cuda.grid(1)          # = blockIdx.x * blockDim.x + threadIdx.x
    if i < c.size:
        c[i] = a[i] + b[i]
```
- `@cuda.jit` marks a GPU kernel; the body is the work of **one thread**
- `cuda.grid(1)` gives the same global index as in CUDA C

---

**Level 3a: Launching the Numba Kernel**
```python
n = 10_000_000
a = np.random.rand(n).astype(np.float32)
b = np.random.rand(n).astype(np.float32)
d_a, d_b = cuda.to_device(a), cuda.to_device(b)    # CPU → GPU
d_c = cuda.device_array_like(a)

threads = 256
blocks = (n + threads - 1) // threads
vadd[blocks, threads](d_a, d_b, d_c)                # launch: [grid, block]
c = d_c.copy_to_host()                              # GPU → CPU
assert np.allclose(c, a + b)
```

---

**How Numba Compiles the Kernel**

```
Python bytecode → Numba IR (typed, SSA) → LLVM IR → NVVM → PTX (NVIDIA GPU assembly)
```
- Types are inferred from the arguments at the first call (`float32` arrays here): a JIT compiler
- Same pipeline as our course: front end, typed IR, LLVM back end
- NVIDIA now maintains the CUDA target as the `numba-cuda` package
- No GPU? `NUMBA_ENABLE_CUDASIM=1` runs kernels in a slow simulator (use a small `n`)

---

**Level 3b: CUDA C Inside Python with CuPy**

CuPy compiles a CUDA C string at run time (with NVRTC) and launches it from Python:
```python
import cupy as cp

vadd = cp.RawKernel(r'''
extern "C" __global__
void vadd(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
''', 'vadd')
```
- The string is exactly the CUDA C kernel from Level 2 (`extern "C"` keeps its name unmangled)

---

**Level 3b: Launching the CuPy Kernel**
```python
n = 10_000_000
a = cp.random.rand(n, dtype=cp.float32)      # created directly in GPU memory
b = cp.random.rand(n, dtype=cp.float32)
c = cp.empty_like(a)
threads = 256
blocks = (n + threads - 1) // threads
vadd((blocks,), (threads,), (a, b, c, cp.int32(n)))   # (grid, block, arguments)
```
- The kernel source is compiled once and cached; CuPy arrays are passed as device pointers

---

**Level 4: A Triton Kernel (Block-Level)**

```python
import torch, triton
import triton.language as tl

@triton.jit
def vadd_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                       # which block am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)     # a whole vector of indices
    mask = offs < n                              # same role as `if (i < n)`
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)
```
- You write the work of **one block** with vector operations (`offs` holds 1024 indices)
- The Triton compiler decides threads, vector loads and register use

---

**Level 4: Launching the Triton Kernel**
```python
n = 10_000_000
a = torch.rand(n, device="cuda")
b = torch.rand(n, device="cuda")
c = torch.empty_like(a)
grid = (triton.cdiv(n, 1024),)                   # number of blocks
vadd_kernel[grid](a, b, c, n, BLOCK=1024)
```
- Triton is what `torch.compile` generates for GPUs
- No GPU? `TRITON_INTERPRET=1` runs the kernel on CPU tensors

---

**Level 5: Array Libraries, No Kernel at All**

```python
import numpy as np                           # CPU
a = np.random.rand(10_000_000).astype(np.float32)
b = np.random.rand(10_000_000).astype(np.float32)
c = a + b                                    # the loop runs in compiled C, with SIMD
```
```python
import cupy as cp                            # NVIDIA GPU, NumPy-compatible API
a_gpu, b_gpu = cp.asarray(a), cp.asarray(b)  # copy CPU → GPU
c_gpu = a_gpu + b_gpu                        # launches a ready-made element-wise kernel
c = cp.asnumpy(c_gpu)                        # copy GPU → CPU
```

---

**Level 5: Array Libraries (continued)**
```python
import torch                                 # CPU, NVIDIA/AMD GPU, Apple GPU, ...
device = "cuda" if torch.cuda.is_available() else "cpu"
a_t = torch.from_numpy(a).to(device)
b_t = torch.from_numpy(b).to(device)
c_t = a_t + b_t                              # the same line on every device
```
- NumPy, CuPy and PyTorch share the same array model: shape, dtype, strides (tensor slides)
- The library picks a precompiled kernel for each operation, one operation at a time

---

**Measuring It: CPU vs GPU in PyTorch**

```python
import torch, time
a, b = torch.randn(10_000_000), torch.randn(10_000_000)

start = time.perf_counter()
c = a + b
cpu_time = time.perf_counter() - start

a_gpu, b_gpu = a.cuda(), b.cuda()
_ = a_gpu + b_gpu                 # warm-up: the first CUDA call pays one-time setup costs
torch.cuda.synchronize()
start = time.perf_counter()
c_gpu = a_gpu + b_gpu
torch.cuda.synchronize()          # kernels run asynchronously: wait before stopping the clock
gpu_time = time.perf_counter() - start
print(f"CPU {cpu_time*1e3:.2f} ms, GPU {gpu_time*1e3:.2f} ms")
```

---

**What the Measurement Shows**

- Vector add is **memory-bound**: 3 memory accesses per addition, so the speedup follows memory bandwidth
- Compute-heavy work (matmul, convolution) gains much more on a GPU (often 10-100×)
- Copying to the GPU (`.cuda()`) can cost more than the addition itself

---

**What Changed Between the Levels?**

| Level | You write | Parallelism decided by | Data movement |
|-------|-----------|------------------------|---------------|
| C loop | the loop | nobody (or the C compiler's SIMD) | none |
| CUDA C, Numba, CuPy `RawKernel` | one thread's work | you (grid, block) | you (`cudaMemcpy`, `to_device`) |
| Triton | one block's work | the Triton compiler | framework tensors |
| NumPy, CuPy, PyTorch | a whole-array expression | the library | you pick the device |

**Higher level = more productive, less control.** An AI compiler tries to give the top level the speed of hand-written kernels.

---

**Where the AI Compiler Comes In: Fusion**

```python
def f(a, b, c):
    return (a + b) * c        # plain PyTorch: 2 kernels and 1 temporary tensor
f_fast = torch.compile(f)     # one fused kernel
```
```
Eager:     kernel 1:  t[i]   = a[i] + b[i]        reads 2n, writes n
           kernel 2:  out[i] = t[i] * c[i]        reads 2n, writes n   → 6n memory accesses
Compiled:  kernel:    out[i] = (a[i] + b[i]) * c[i]                    → 4n memory accesses
```
- Element-wise operations are memory-bound, so fewer memory accesses means faster
- The temporary `t` never exists in memory: like removing temporaries in local optimization

---

**What `torch.compile` Actually Generated (CPU, 1000-element inputs, simplified)**

Run with `TORCH_LOGS=output_code` to see it:
```cpp
extern "C" void kernel(const float* in_ptr0, const float* in_ptr1,
                       const float* in_ptr2, float* out_ptr0) {
    for (int64_t x0 = 0; x0 < 992; x0 += 16) {
        auto tmp0 = Vectorized<float>::loadu(in_ptr0 + x0, 16);   // a
        auto tmp1 = Vectorized<float>::loadu(in_ptr1 + x0, 16);   // b
        auto tmp3 = Vectorized<float>::loadu(in_ptr2 + x0, 16);   // c
        auto tmp2 = tmp0 + tmp1;
        auto tmp4 = tmp2 * tmp3;
        tmp4.store(out_ptr0 + x0);
    }
    // the last 8 elements: the same body with 8-wide vectors
}
```
- One loop, SIMD vectors of 16 floats, `tmp2` stays in a register
- On a GPU, TorchInductor emits the same fused computation as a Triton kernel (Level 4)

---

**Why GPUs Excel at Matrix Multiplication:**

Matrix multiplication pattern
```python
For each output element C[i][j]:
  C[i][j] = sum(A[i][k] * B[k][j] for k in range(N))
```
GPU can compute MANY output elements in parallel:
```
Thread 1: Compute C[0][0]
Thread 2: Compute C[0][1]
Thread 3: Compute C[0][2]
...
Thread 1,048,576: Compute C[1023][1023]
```
ALL compute simultaneously!


---

GPUs provide massive parallelism but are still general-purpose. The next step is specialization for tensor operations.

---

### 3. Tensor Processors: Specialized for AI

**The Matrix Multiplication Unit (Systolic Array)**
- Imagine a factory assembly line specifically designed for matrix multiplication. 
- Data flows through in a rhythmic pattern.


---

**Google TPU Architecture:**
```
Input:     A matrix      B matrix
              ↓             ↓
        [Systolic Array: 256×256 MAC units]
              ↓
        [Accumulators]
              ↓
        [Activation Unit]
              ↓
        Output: C matrix
```

---

**How a Systolic Array Works (2×2 example, weights stay in the cells):**
```
Each cell holds one weight b[k][j]. Per clock a cell:
  (1) multiplies the activation arriving from the left by its weight,
  (2) adds the partial sum arriving from above,
  (3) passes the activation right and the new sum down.

              col 0          col 1
row 0 (k=0):  [ b00 ] ----→  [ b01 ] ----→
                ↓              ↓
row 1 (k=1):  [ b10 ] ----→  [ b11 ] ----→
                ↓              ↓
              c_i0           c_i1
```

---

**Systolic Array: Step by Step**
```
Row i of A streams in from the left, skewed by one clock per row:
  t=0: a_i0 meets b00  →  sum = a_i0*b00
  t=1: a_i0 meets b01  →  sum = a_i0*b01      (column 1, row 0)
       a_i1 meets b10  →  sum = a_i0*b00 + a_i1*b10 = C[i][0]  ✓ leaves column 0
  t=2: a_i1 meets b11  →  sum = a_i0*b01 + a_i1*b11 = C[i][1]  ✓ leaves column 1
```
- Each value is read from memory once and reused by many cells, which saves memory bandwidth
- A TPU applies the same idea to a 256×256 grid (65,536 multiply-accumulate units)

---

**NVIDIA Tensor Cores: Mixed-Precision Power**

- Tensor Cores compute: D = A × B + C
  - Where A, B, C, D are small matrices (like 4×4 or 16×16)

- Regular GPU core (CUDA core): 1 FP32 multiply-add per cycle
- Tensor Core: a whole small matrix multiply-accumulate per cycle (FP16/BF16 inputs, FP32 accumulate)

Example: A100 GPU has 432 Tensor Cores
 - Each can do 256 FP16 multiply-adds per cycle (a V100 Tensor Core: 64)
 - Total: 432 × 256 = 110,592 multiply-adds per cycle
 - At ~1.4 GHz and 2 FLOPs per multiply-add: ≈ 312 TFLOPS (dense FP16)


---

**Performance Comparison Example**

**Matrix Multiplication Performance (1024×1024)**

A 1024×1024 matmul needs 2 × 1024³ ≈ 2.15 GFLOP (one multiply and one add per term).

| Hardware | Peak throughput | Ideal time for one matmul (2.15 GFLOP ÷ peak) | Power |
|----------|-----------------|-----------------------------------------------|-------|
| **CPU (Intel i9)** | ~1 TFLOPS (FP32, all cores, AVX) | ~2 ms | 65-125W |
| **GPU (NVIDIA RTX 4090)** | ~83 TFLOPS (FP32) | ~0.03 ms | 450W |
| **GPU with Tensor Cores (A100)** | 312 TFLOPS (dense FP16) | ~0.007 ms | 400W |
| **TPU v4** | 275 TFLOPS (BF16) | ~0.008 ms | ~200W |

*Ideal times assume peak throughput. A matrix this small will not reach peak on a GPU (kernel launch and memory overheads dominate), and the FP16/BF16 numbers are not directly comparable with FP32.*


---

**Key Observations:**

1. **Performance Gap**: Peak matmul throughput of tensor hardware (A100, TPU) is two to three orders of magnitude (100-1000x) above a CPU
2. **Power Efficiency**: Specialized accelerators deliver more operations per watt than general-purpose CPUs and GPUs
3. **Specialization**: The more specialized the hardware, the better the performance for AI workloads
4. **Precision Trade-offs**: Tensor Cores/TPUs use lower precision (FP16/BF16) for speed, which is acceptable for most AI applications


---

### Real Hardware Examples

**Exercise 1. Apple Silicon: CPU vs GPU (MPS backend)**
```python
# On-device AI example. PyTorch's "mps" backend runs on the Apple GPU.
# The Neural Engine is a separate accelerator, reached through Core ML
# (e.g. after converting the model with coremltools), not through PyTorch.
import torch, torchvision, time

model = torchvision.models.mobilenet_v2(weights="DEFAULT")  # pretrained weights
model.eval()
input_tensor = torch.randn(1, 3, 224, 224)   # one RGB image

# Run on CPU
start = time.time()
output_cpu = model(input_tensor)
cpu_time = time.time() - start
```

---

**Exercise 1 (continued): Run on the Apple GPU**
```python
# Run on the Apple GPU (if available)
if torch.backends.mps.is_available():
    model = model.to('mps')
    input_tensor = input_tensor.to('mps')
    model(input_tensor)            # warm-up run
    torch.mps.synchronize()
    start = time.time()
    output_gpu = model(input_tensor)
    torch.mps.synchronize()
    gpu_time = time.time() - start
    print(f"GPU speedup: {cpu_time/gpu_time:.1f}x")
```

---


**Exercise 2. Mixed Precision in Practice**
```python
# Using Tensor Cores with mixed precision
import torch

# Automatic mixed precision (AMP)
scaler = torch.amp.GradScaler("cuda")   # scales the loss so FP16 gradients don't underflow

# Inside training loop:
with torch.autocast(device_type="cuda", dtype=torch.float16):  # FP16 matmuls/convs can use Tensor Cores
    outputs = model(inputs)  # Runs in mixed precision
    loss = criterion(outputs, targets)

# Backward pass
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

### Hardware Specialization Spectrum

```
General Purpose  →  Specialized
      ↓                ↓
   CPU           →   GPU    →   TPU/NPU →   ASIC
   (All tasks)      (Parallel)  (Matrix)    (One task)
   
Examples:
CPU: Intel Core, AMD Ryzen
GPU: NVIDIA GeForce, AMD Radeon
Tensor accelerators: Google TPU, NVIDIA Tensor Cores, Apple Neural Engine
ASIC: Groq LPU, Cerebras WSE
```

---

### Why This Matters for AI Compilers

**The Compiler's Challenge:**
```python
# Same PyTorch code needs to run on different hardware (pseudo-code):
model = MyNeuralNetwork()
# The compiler must generate different code for:
if target == "CPU":
    # Use AVX-512 instructions, optimize for cache
    generate_cpu_code(model)
elif target == "GPU":
    # Use CUDA threads, shared memory, Tensor Cores
    generate_gpu_code(model)  
elif target == "TPU":
    # Map to systolic array, optimize data flow
    generate_tpu_code(model)
elif target == "iPhone":
    # Use the Neural Engine (via Core ML), optimize for power
    generate_npu_code(model)
```

---

**Key Takeaway:**
- **CPUs**: Flexible but slower for tensor operations
- **GPUs**: Excellent for parallel operations, good balance
- **TPUs/Tensor Cores**: Specialized for matrix math, fastest for AI
- **AI Compilers**: Must understand ALL these architectures to generate optimal code

The hardware dictates what optimizations are possible, and the compiler's job is to map the computational graph to the hardware's strengths.

---


## The AI Compiler: Bridging Models and Hardware


### The AI Compilation Pipeline

**Step 1: Model to Computational Graph**
- AI frameworks (PyTorch, TensorFlow) define models as operations
- Compiler extracts a directed graph of computations
- Nodes: Operations (matmul, conv, relu)
- Edges: Data dependencies (tensors)


---

**Example Computational Graph:**
```
      [Input Image]
          ↓
    [Convolution]
          ↓
   [Batch Normalization]
          ↓
      [ReLU]
          ↓
    [Max Pooling]
          ↓
     [Output]
```

---

**Step 2: Graph-Level Optimizations**
- **Operator fusion**: Combine multiple operations into one
  Example: Conv → BatchNorm → ReLU → FusedConvBNReLU
- **Constant folding**: Pre-compute constant expressions
- **Dead code elimination**: Remove unused operations
- **Layout transformations**: NHWC ↔ NCHW data format transformation  for hardware efficiency


---


**Step 3: Hardware-Specific Lowering**
- Transform graph to hardware-specific operations
- Choose optimal kernels from database
- Generate efficient memory access patterns


---


**Step 4: Code Generation**
- Generate actual executable code
- CUDA / PTX for NVIDIA GPUs
- Metal for Apple devices
- Vulkan (SPIR-V) for cross-platform GPU
- LLVM IR for CPUs (this is where the LLVM material from earlier lectures comes back)


---

### AI Compiler Ecosystem

#### Major Frameworks and Trends

**1. TVM (Apache TVM) - The End-to-End AI Compiler**
- **Purpose**: Compile models from multiple frameworks (PyTorch, TensorFlow, ONNX) to diverse hardware
- **Key Innovation**: Automatic tuning (MetaSchedule) - searches, guided by a learned cost model, for fast loop schedules
- **Target Support**: CPU, GPU (CUDA, ROCm, Metal, Vulkan, OpenCL), FPGA, and custom accelerators
- **Educational Value**: Implements the full compilation pipeline you're learning about

---

```
Frontend Models
(PyTorch, TF, ONNX, etc.)
    ↓
Relax IR (High-level graph)
    ↓
Graph Optimizations
(Fusion, Constant folding, etc.)
    ↓
TensorIR (TIR) - Loop-level
    ↓
MetaSchedule
(Searches for optimal schedules)
    ↓
Hardware-Specific Codegen
(LLVM, CUDA, Metal, Vulkan, etc.)
    ↓
Deployable Module
(Runs on CPU/GPU/FPGA/etc.)
```

---

**Key Components:**
1. **Relax**: High-level IR for graph optimizations (replaces the older Relay)
2. **TensorIR**: Low-level IR for loop transformations
3. **MetaSchedule**: Auto-tuning that uses ML to find fast operator implementations (replaces AutoTVM)
4. **Runtime**: Lightweight deployment across platforms
   
---



**2. XLA (Accelerated Linear Algebra) - Google's Compiler**
- **Primary Use**: Compiler behind JAX (every `jax.jit`), and opt-in for TensorFlow (`jit_compile=True`) and PyTorch/XLA
- **Specialization**: Excellent for TPU optimization; also targets GPU and CPU
- **Ecosystem**: Part of OpenXLA; programs are exchanged as StableHLO (an MLIR dialect)

---

**3. MLIR (Multi-Level Intermediate Representation)**
- **Purpose**: Not a compiler itself, but infrastructure for building compilers
- **Innovation**: "Dialect" system allows different abstraction levels (tensor ops, low-level loops, hardware ops)
- **Used By**: Many newer compilers build on MLIR (XLA/StableHLO, IREE for mobile and edge, CIRCT for hardware design)

---

**4. TensorRT - NVIDIA's Inference Optimizer**
- **Focus**: Maximum performance on NVIDIA GPUs
- **Features**: Layer fusion, precision calibration, kernel auto-tuning
- **Limitation**: NVIDIA-only, inference-only

---

**5. PyTorch 2 (`torch.compile`) - The Compiler Built into the Framework**
- **TorchDynamo** captures a graph from ordinary Python code (falling back to Python when it cannot)
- **TorchInductor** generates **Triton** kernels for GPUs and C++/OpenMP code for CPUs
- Often a one-line change: `model = torch.compile(model)`

---

**Current Trends and Developments:**

**1. Unified Multi-Backend Support**
- Single model compilation to CPU, GPU, TPU, NPU, FPGA
- Automatic backend selection based on available hardware
- Dynamic switching between backends at runtime


---

**2. Advanced Auto-Tuning and AI-for-Compilers**
- Machine learning to predict optimal optimizations
- Reinforcement learning for schedule discovery
- Neural networks that learn to optimize neural networks


---

**3. Dynamic Shape and Sparsity Support**
- Better handling of variable-sized inputs
- Automatic exploitation of sparse tensors
- Compile-time/runtime hybrid approaches


---

**4. Energy-Aware Compilation**
- Optimizing for battery life on mobile devices
- Thermal-aware scheduling
- Carbon footprint reduction through compiler optimizations


---


**5. Specialized Hardware Proliferation**
- Domain-specific accelerators for vision, language models, recommendation
- New hardware (e.g. compute-in-memory) still at the research stage, each needing its own compiler support

---

### Real-World Impact: Case Study

**Before AI Compilers:**
- Researchers hand-tuned CUDA kernels for each new model
- Months of optimization for production deployment
- Hardware-specific code that couldn't run elsewhere
- Inference latency: 100ms, Power consumption: 10W (illustrative numbers)

---

**With Modern AI Compilers:**
- Write model once in PyTorch/TensorFlow
- Compiler automatically optimizes for target hardware
- Hours instead of months for deployment
- Inference latency: 10ms, Power consumption: 2W (illustrative numbers)
- Same model runs on cloud GPU, mobile phone, or edge device

---

### Hands-On: From Tensor Operations to Compiled Code

**Simple Example: Matrix Multiplication**
**1. Define in PyTorch (high-level)**

```python
import torch
A = torch.randn(1024, 1024)
B = torch.randn(1024, 1024)
C = torch.matmul(A, B)  # This is a tensor operation
```

---

**2. What the compiler sees (computational graph)**
 
> MatMul(A, B) -> C

---

**3. Possible optimizations**
   - Tiling: Break 1024×1024 into 32×32 blocks
   - Vectorization: Use SIMD instructions within blocks
   - Parallelization: Process blocks on multiple GPU cores
   - Memory layout: Convert to column-major for better cache usage

---

**4. Generated code (conceptual CUDA, tiled matmul, N = 1024):**
```cuda
// Launch: dim3 block(32, 32); dim3 grid(1024/32, 1024/32);
__global__ void matmul_kernel(const float* A, const float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float tileA[32][32], tileB[32][32];     // fast on-chip memory
    float sum = 0;
    for (int tile = 0; tile < 1024/32; tile++) {
        // each thread loads one element of each tile from global memory
        tileA[threadIdx.y][threadIdx.x] = A[row*1024 + tile*32 + threadIdx.x];
        tileB[threadIdx.y][threadIdx.x] = B[(tile*32+threadIdx.y)*1024 + col];
        __syncthreads();                               // wait until the tiles are loaded
        for (int k = 0; k < 32; k++)                   // partial dot product from the tiles
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        __syncthreads();                               // wait before overwriting the tiles
    }
    C[row*1024 + col] = sum;
}
```
*Each block loads 32×32 tiles into fast shared memory once and reuses them 32 times: the memory-hierarchy idea from the GPU slides, produced automatically by the compiler.*

---

### AI Framework Comparison: PyTorch vs JAX vs TensorFlow

#### PyTorch Example: Dynamic and User-Friendly
```python
import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = SimpleNet()
x = torch.randn(32, 784)  # Batch of 32 images
output = model(x)          # runs eagerly: one kernel per operation
```

---

**PyTorch: Compiling and Exporting**
```python
# Compile (PyTorch 2): one line, same model code
compiled_model = torch.compile(model)
output = compiled_model(x)   # first call compiles; later calls reuse the compiled kernels

# For deployment, export the graph (torch.export / ONNX)
exported = torch.export.export(model, (x,))
```

**PyTorch Compilation Flow:**
```
PyTorch Model → TorchDynamo (graph capture) → FX graph → TorchInductor → Triton (GPU) / C++ (CPU)
(TorchScript, `torch.jit`, is the older approach and is now legacy)
```

---

### JAX Example: Functional and Composable
```python
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap

# Pure functions for neural network
def predict(params, inputs):
    # Unpack parameters
    W1, b1, W2, b2 = params
    
    # Forward pass
    hidden = jnp.dot(inputs, W1) + b1
    hidden = jnp.maximum(0, hidden)  # ReLU
    outputs = jnp.dot(hidden, W2) + b2
    return outputs
```
- A *pure* function: no hidden state, the parameters are passed in. This makes tracing and compiling easy (a functional programming idea)

---

**JAX: Compile and Differentiate**
```python
# JAX random numbers are explicit: split the key, never reuse it
key = jax.random.PRNGKey(0)
k1, k2, k3, k4, k5 = jax.random.split(key, 5)
W1 = jax.random.normal(k1, (784, 128))
b1 = jax.random.normal(k2, (128,))
W2 = jax.random.normal(k3, (128, 10))
b2 = jax.random.normal(k4, (10,))
params = (W1, b1, W2, b2)

compiled_predict = jit(predict)     # trace once, compile with XLA
x = jax.random.normal(k5, (32, 784))
output = compiled_predict(params, x)

# Gradients are a program transformation, and can be compiled too
grad_fn = jit(grad(lambda p, x: predict(p, x).mean()))
gradients = grad_fn(params, x)
```

---

**JAX Compilation Flow:**
```
JAX function → jaxpr (JAX's IR) → StableHLO → XLA optimizations → CPU/GPU/TPU code
```

---

#### TensorFlow Example: Production-Ready
```python
import tensorflow as tf

# Define model
model = tf.keras.Sequential([
    tf.keras.Input(shape=(784,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10)
])

# Convert to TensorFlow Lite (now called LiteRT) for mobile
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save for deployment
with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
```

---

**TensorFlow Compilation Flow:**
```
Keras Model → TensorFlow Graph (tf.function) → optional XLA → TPU/GPU code
                                           └→ TFLite/LiteRT converter → mobile/edge
```

---

### From Framework Code to Optimized Hardware

#### Multi-Framework Compilation Example

**Same Model, Different Frameworks:**
```python
# PyTorch version
import torch
def torch_model(x, W1, b1, W2, b2):
    h = torch.relu(x @ W1 + b1)
    return h @ W2 + b2

# JAX version  
import jax.numpy as jnp
def jax_model(x, W1, b1, W2, b2):
    h = jnp.maximum(0, x @ W1 + b1)
    return h @ W2 + b2
```

---

**Same Model, Different Frameworks (continued)**
```python
# TensorFlow version
import tensorflow as tf
def tf_model(x, W1, b1, W2, b2):
    h = tf.nn.relu(tf.matmul(x, W1) + b1)
    return tf.matmul(h, W2) + b2
```
- Three syntaxes, one computation: the compiler's input is the graph, not the source text

---

**What the AI Compiler Sees (Unified Computational Graph):**
```
      [Input x]
         ↓
     MatMul(x, W1)
         ↓
      Add(+ b1)
         ↓
      ReLU()
         ↓
     MatMul(h, W2)
         ↓
      Add(+ b2)
         ↓
     [Output]
```

---

**Compiler Optimizations Applied:**
```python
# 1. Operator Fusion: Combine operations
# Before: MatMul → Add → ReLU → MatMul → Add
# After:  FusedMatMulAddReLU → FusedMatMulAdd

# 2. Memory Optimization: Reuse buffers
# Before: Allocate memory for each intermediate tensor
# After:  Reuse memory across operations
#         (liveness analysis on tensors, like register allocation)
```

---

**Hardware-Specific Optimizations (pseudo-code)**
```python
if target == "NVIDIA_GPU":
    # Use Tensor Cores for FP16 matmul
    # Configure CUDA thread blocks
    # Optimize shared memory usage
elif target == "Apple_Silicon":
    # Hand the model to Core ML, which chooses CPU, GPU or Neural Engine
    # Use FP16 or 8-bit quantized weights
    # Optimize for power efficiency
elif target == "Google_TPU":
    # Map to systolic array
    # Optimize for batch processing
    # Use bfloat16 precision
```

---

**Generated Code for Different Targets (simplified sketches):**

The fused operation: `out = relu(x @ W + b)`, one thread per output element.

```cuda
// NVIDIA GPU (CUDA): fused matmul + bias + ReLU, no intermediate tensors in memory
__global__ void fused_dense_relu(const float* x, const float* W, const float* b,
                                 float* out, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++)
            acc += x[row*K + k] * W[k*N + col];
        out[row*N + col] = fmaxf(acc + b[col], 0.0f);   // fused bias + ReLU
    }
}
// A real compiler would also tile through shared memory and use Tensor Core (WMMA/MMA) instructions.
```

---

```metal
// Apple GPU (Metal): the same fused computation
kernel void fused_dense_relu(device const half* x [[buffer(0)]],
                             device const half* W [[buffer(1)]],
                             device const half* b [[buffer(2)]],
                             device half* out     [[buffer(3)]],
                             constant uint& K     [[buffer(4)]],
                             constant uint& N     [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]]) {   // gid = (col, row)
    half acc = 0.0h;
    for (uint k = 0; k < K; k++)
        acc += x[gid.y*K + k] * W[k*N + gid.x];
    out[gid.y*N + gid.x] = max(acc + b[gid.x], 0.0h);
}
```
*Same graph, same fusion, different target syntax (a real compiler also picks tile sizes, vector widths and precision per device).*

---


## Why This Matters for You
**Transferable Concepts You Already Know:**
| Traditional compiler concept | In an AI compiler |
|------------------------------|-------------------|
| Lexing and parsing | Capture the model as a computational graph (tracing, graph capture) |
| Type checking | Verify tensor shapes and dtypes (shape inference) |
| Control-flow analysis | Handle branching and loops in dynamic models |
| Dataflow / liveness analysis | Decide when a tensor buffer can be freed or reused |
| Intermediate representations | Graph IR (Relax, StableHLO, FX) and loop-level IR (TensorIR, Linalg) |
| Optimization passes | Operator fusion, constant folding, layout transformation |
| Instruction selection | Choose the kernel or Tensor Core instruction for each operation |
| Register allocation | Allocation of tensors to registers, shared memory and global memory |
| Code generation | Emit CUDA/PTX, Metal, LLVM IR, ... |

---


**Past, Present, and Future**

**Historical Perspective:**
```
1970s: C compiler enabled software revolution
       → Portable code across different CPUs
       
2000s: JIT compilers enabled web revolution  
       → JavaScript runs everywhere
       
2020s: AI compilers enabling AI revolution
       → Neural networks run everywhere
```

---

**Current Trends:**
1. **Unified Compilation**: Single model → CPU/GPU/TPU/NPU
2. **Automatic Optimization**: Learned cost models and auto-tuning
3. **Framework-Integrated Compilers**: `torch.compile`, `jax.jit`
4. **Sustainable AI**: Energy-aware compilation techniques


---



## Further Learning Path

**If you want to explore more:**

1. **Start Simple**: 
   - Play with tensor operations in NumPy
   - Understand how GPUs accelerate these operations

2. **Hands-On Compilers**:
   - Try the Apache TVM tutorials: compile a small neural network
   - Try `torch.compile` and inspect the generated code (`TORCH_LOGS=output_code`)
   - Compare latency before and after, and with different optimization settings

3. **Dive Deeper**:
   - Read about MLIR and its dialect system
   - Explore how TensorRT optimizes models
   - Read about Triton, a Python-embedded language for GPU kernels
   - Study polyhedral compilation for loop optimizations

---

### From Here to AI Compiler Expert

**Level 1: Foundation** 
1. Master tensor operations (NumPy, PyTorch, `jax.numpy`)

2. Understand GPU basics
   - CUDA programming model
   - Memory hierarchy (global/shared/registers)
   - Thread blocks and warps

3. Learn one framework deeply
   Choose: PyTorch, JAX, or TensorFlow

---

**Level 2: Basics**

1. Study traditional compilers (you're doing this!)
   - Lexing, parsing, IR, optimizations, codegen

2. Explore AI compiler tools
   - Apache TVM: https://tvm.apache.org/ (see its install guide)
   - MLIR: https://mlir.llvm.org/
   - ONNX Runtime: `pip install onnxruntime`

3. Try it: compile a small model and measure what the compiler changed

---

**Level 3: Advanced Topics** 

1. Kernel optimization
   - Polyhedral compilation
   - Auto-tuning
   - Memory access patterns

2. Hardware-specific optimization
   - GPU (CUDA, ROCm, Metal)
   - TPU (XLA optimizations)
   - Edge devices (LiteRT, Core ML)

3. Write a toy AI compiler
   - Graph IR implementation
   - Optimization passes
   - Code generation for a simple target

---


**Level 4: Specialization**

| Direction | Focus |
|-----------|-------|
| Performance | Extreme optimization for specific hardware |
| Correctness | Verification and testing of AI compilers |
| Productivity | Better developer tools and debuggers |
| Accessibility | Compilers for novel hardware |
| Sustainability | Energy-efficient compilation techniques |


---

**Key takeaway**: The concepts you learned in this course—parsing, IRs, optimizations, code generation—are exactly what power AI compilers. 