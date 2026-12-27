.. solver_guide:

Solver Guide
============

QKAN supports multiple solver backends for computing quantum variational activation functions.
Choose the right solver based on your hardware, model size, and deployment target.

Solver Overview
---------------

.. list-table::
   :header-rows: 1
   :widths: 12 12 40 36

   * - Solver
     - Device
     - Use Case
     - Install
   * - ``exact``
     - CPU / GPU
     - Default. Pure PyTorch reference implementation. Best for debugging and small models.
     - Included with ``qkan``
   * - ``flash``
     - GPU
     - Triton fused kernels. Best speed/memory tradeoff for most GPU training.
     - Included with ``qkan[gpu]``
   * - ``cutile``
     - GPU
     - cuTile (NVIDIA Tile Language) fused kernels. BF16/FP8 mixed-precision with coalesced state layout.
     - ``pip install cuda-tile``
   * - ``flydsl``
     - AMD GPU
     - FlyDSL (AMD ROCm) fused kernels for ``pz``, ``rpz`` and ``real``. Unrolls ``reps`` at compile time and recovers backward states by un-applying gates, so no state checkpoints are stored. f32 or BF16 output.
     - ROCm 7.x and a ROCm PyTorch, then ``pip install qkan[flydsl]``
   * - ``mlx``
     - Apple GPU
     - MLX fused Metal kernels for ``pz``, ``rpz``, ``real`` and ``mix`` on Apple silicon. Same state-free backward as ``flydsl``; shares Metal buffers with PyTorch's ``mps`` device without copies. f32 only.
     - ``pip install qkan[mlx]``
   * - ``te``
     - GPU / CPU
     - The whole layer as one GEMM over Fourier features, exact when ``fast_measure=False`` and the preact weights stay fixed (``pz``, ``rpz``, ``real``, ``mix``). Much faster and smaller than ``flash`` from mid-size layers up. Inside Transformer Engine's ``te.autocast`` the GEMM runs in FP8 or NVFP4, or the layer raises when it cannot honour the recipe. Only that GEMM is quantized: per-edge postacts (``forward_no_sum``, ``save_act`` statistics) and layers of other solvers are not. NVFP4 beats bf16 from about 512 outputs per layer, by up to 2x; narrower layers are faster left outside ``te.autocast``.
     - Included with ``qkan``; FP8/NVFP4 need ``transformer_engine[pytorch]>=2.19``
   * - ``cutn``
     - GPU / CPU
     - cuQuantum tensor network contraction. Best for extremely large layers near OOM.
     - GPU: ``pip install cuquantum``, CPU: ``pip install opt-einsum``
   * - ``qml``
     - CPU
     - PennyLane quantum circuits. For demonstration, not optimized.
     - ``pip install pennylane``
   * - ``qiskit``
     - IBM QPU
     - IBM Quantum backends via Qiskit Runtime. For real quantum device inference.
     - ``pip install qiskit qiskit-ibm-runtime``
   * - ``cudaq``
     - QPU / GPU
     - NVIDIA CUDA-Q. Supports AWS Braket QPUs, GPU simulators, and CPU simulators.
     - See `CUDA-Q installation <https://nvidia.github.io/cuda-quantum/>`_
   * - ``cuqml``
     - GPU
     - CuQML batched state vectors on CUDA-Q with adjoint gradients, in single or double precision.
       Runs ``pz``, ``rpz``, ``real`` and five multi-qubit ansatzes (``n_qubits``).
       Needs ``fast_measure=False``.
       See `Multi-qubit activations (CuQML)`_.
     - ``pip install qkan[cuqml]`` on top of CUDA-Q, see below


Switching Solvers
-----------------

``set_solver`` switches a built model, or a single layer, to another solver and keeps its parameters:

.. code-block:: python

   model = QKAN([2, 8, 1], solver="flash", device="cuda")
   # ... train ...
   model.set_solver("exact")   # the flash kernels need CUDA
   model.to("cpu")

The result is the model you would get by building it with the new solver and loading the same state dict:

- ``c_dtype`` stays as it was requested unless you pass a new one: ``model.set_solver("flash", c_dtype=torch.bfloat16)``.
- If the new solver has no path for the kept ``c_dtype``, the error says so: pass one it has, for example ``model.set_solver("exact", c_dtype=torch.complex64)`` for a ``bfloat16`` model with a ``pz`` ansatz.
- ``solver_kwargs`` are not carried over: pass the new solver's options with the call.
- A base activation given by name (the default ``"silu"``) is rebuilt for the new solver; a module or function you passed in is kept.
- A choice made with ``set_fused_epilogue()`` is kept; otherwise the fused epilogue follows the new solver's default.

A refusal leaves the model as it was: ``ValueError`` for an ansatz, depth or ``c_dtype`` the new solver cannot take, ``ImportError`` for an activation kernel that is not installed.
``te`` also refuses a model with ``fast_measure=True``, ``preact_trainable=True``, ``preact_init=True`` or preact weights other than 1, as it does when such a model is built or loaded.
``qml``, ``qiskit``, ``cudaq`` and ``cuqml`` refuse a model with ``fast_measure=True``, as they do when such a model is built.
Assigning ``model.solver`` or ``layer.solver`` directly raises ``AttributeError``.
A named solver and a custom callable cannot be exchanged for one another unless the ansatz is a callable too, because a callable solver reads ``theta`` in the layout of ``theta_size``.
Switch the layers of a ``QKAN`` through the model: ``refine()`` and pruning rebuild from the model's own solver, and refuse once a layer was switched on its own.
CUDA graphs captured before the switch are stale: ``compile_inference`` captures again, and the callables of ``make_graphed_inference`` and ``make_graphed_train_step`` raise until you capture again.


Ansatz Choice
-------------

- **``pz`` (default)**: Most reliable quality across tasks. Uses RZ-RY-RZ rotation layers with data re-uploading.
- **``rpz``**: Reduced pz encoding with trainable preactivation. Fewer parameters per layer.
- **``real``**: Real-valued ansatz (no complex arithmetic). Can be faster but may hurt accuracy on some tasks.

**Recommendation**: Start with ``pz``. Only switch to ``real`` if you validate it on your task.

``flash``, ``cute``, ``cutile``, ``flydsl``, ``cutn``, ``qiskit`` and ``cudaq`` implement ``pz``, ``rpz`` and ``real``.
``mlx`` and ``te`` implement those and ``mix``, and ``qml`` implements ``pz`` with fixed pre-activations.
``cuqml`` implements ``pz``, ``rpz``, ``real`` and five multi-qubit ansatzes, see `Multi-qubit activations (CuQML)`_.
Building a model with an ansatz the solver has no kernel for raises ``ValueError``: no other solver is run in its place.
Use ``exact`` for ``px`` (which needs ``preact_trainable=True``), ``mix`` and custom ansatzes.


Mixed Precision
---------------

The ``flash`` and ``cutile`` solvers support BF16 and FP8 compute via the ``c_dtype`` parameter:

.. code-block:: python

   qkan = QKAN([10, 10], solver="flash", c_dtype=torch.bfloat16, device="cuda")

- ``c_dtype``: Compute dtype for quantum simulation kernels (state vectors, trig ops).
- ``p_dtype``: Parameter storage dtype (theta, preacts). Keep at ``float32``.

Performance (from `#12 <https://github.com/Jim137/qkan/issues/12>`_):

- **BF16**: 2.3--2.5x faster training, 45% less peak memory, identical convergence.
- **FP8** (``torch.float8_e4m3fn``): Additional memory savings for state checkpoints via prescaled storage.
- All ansatzes (``pz``, ``rpz``, ``real``) are supported.
- ``flash``, ``cute``, ``cutile``, ``flydsl`` and ``mlx`` compute in float32: a double-precision ``c_dtype`` (``torch.complex128`` / ``torch.float64``) raises ``ValueError`` when the model is built.
  For double precision use ``solver="exact"`` with ``c_dtype=torch.complex128`` and ``p_dtype=torch.float64``.
- ``te`` computes in ``p_dtype`` and does not use ``c_dtype``: a ``c_dtype`` of another precision raises ``ValueError`` when the model is built.
  Leave ``c_dtype`` unset and choose the precision with ``p_dtype``.
- With ``exact`` and ``cutn`` on ``pz``, ``rpz``, ``px`` and ``mix``, whose amplitudes are complex, ``c_dtype=torch.float32`` / ``torch.float64`` mean ``torch.complex64`` / ``torch.complex128``.

.. note::
   ``p_dtype=torch.float8_e4m3fn`` is **not supported** — PyTorch has no FP8 arithmetic kernels.
   Use FP8 only for ``c_dtype``.


Apple Silicon (MLX)
-------------------

The ``mlx`` solver runs the circuit in Metal kernels launched through
`MLX <https://github.com/ml-explore/mlx>`_ on the Mac's GPU. The model, the
optimizer and the training loop stay in PyTorch:

.. code-block:: python

   qkan = QKAN([784, 64, 10], solver="mlx", device="mps")   # or device="cpu"

- One kernel evaluates the whole circuit for ``pz``, ``rpz``, ``real`` and ``mix``; ``px`` and custom ansatzes raise ``ValueError`` when the model is built (use ``solver="exact"`` for them).
- The kernel also performs the layer's sum over inputs,
  ``sum_i postacts[b, o, i] * postact_weights[o, i]``, and returns
  ``(batch, out_dim)`` directly, so the ``(batch, out_dim, in_dim)`` tensor is
  never materialised in the forward or the backward pass. This is on by
  default for ``mlx``; ``layer.set_fused_epilogue(False)`` or
  ``QKAN_FUSED_EPILOGUE=0`` restores the solver followed by the PyTorch
  epilogue. A layer whose thetas are shared across outputs (``group`` equal to
  ``in_dim``) always takes that unfused route, as does ``forward_no_sum``.
- The backward pass recomputes the circuit and walks the adjoint back through
  the gates like ``flydsl``, so no per-repetition state is stored in memory,
  and it has no second derivatives.
- With ``device="mps"`` PyTorch and MLX address the same Metal buffers through
  DLPack: inputs, outputs and gradients cross without a copy. The two
  frameworks use separate Metal command queues, so the solver waits for
  pending PyTorch work before each launch.
- With ``device="cpu"`` the kernels still run on the GPU and the output is a
  zero-copy view of MLX's buffer. No queue has to be flushed, which makes this
  the faster choice for small models.
- Compute is float32 (Metal has no float64): ``c_dtype=torch.complex128`` raises ``ValueError`` (use ``solver="exact"`` for double precision).
  bf16 parameters are widened to float32 for the launch.

Training step (forward, loss, backward, Adam) and inference forward for the
default ``pz`` ansatz with ``reps=3`` on an M3 (10-core GPU, 16 GB), PyTorch
2.15, MLX 0.32.4, in milliseconds, from ``scripts/bench_mlx_solver.py``:

.. list-table:: Train step / inference forward (ms)
   :header-rows: 1
   :widths: 22 14 14 14 14 22

   * - Widths, batch
     - ``exact`` on ``mps``
     - ``exact`` on ``cpu``
     - ``mlx`` on ``mps``
     - ``mlx`` on ``cpu``
     - Train speed-up over ``exact`` on ``mps`` (``mlx`` on ``mps`` / ``cpu``)
   * - [4, 8, 2], 64
     - 7.43 / 3.02
     - 2.72 / 0.78
     - 2.89 / 0.98
     - 1.51 / 0.53
     - 2.6x / 4.9x
   * - [16, 32, 16], 256
     - 65.5 / 33.2
     - 122 / 50.7
     - 2.62 / 1.05
     - 1.51 / 0.61
     - 25x / 43x
   * - [64, 64, 64], 512
     - 1032 / 493
     - 1884 / 807
     - 4.00 / 1.51
     - 3.29 / 1.07
     - 258x / 314x
   * - [784, 64, 10], 64
     - 785 / 389
     - 390 / 172
     - 3.71 / 1.36
     - 3.19 / 0.91
     - 212x / 246x
   * - [784, 64, 10], 256
     - not run
     - not run
     - 6.52 / 2.18
     - 6.07 / 1.84
     -
   * - [100, 100, 100], 1000
     - not run
     - not run
     - 10.6 / 3.06
     - 9.65 / 2.62
     -

The ``exact`` solver keeps several complex ``(batch, out_dim, in_dim, 2)``
states per repetition for autograd; at the two largest shapes that is more
memory than the machine has, so it was not timed there.

Summing over the inputs inside the kernel is worth 1.5--2.1x of that training
speed and 1.6--3.1x of the inference speed at the four largest shapes
(compare with ``QKAN_FUSED_EPILOGUE=0``). On the two small models a step is
mostly fixed launch latency and it makes no measurable difference.


Multi-qubit activations (CuQML)
-------------------------------

The ``cuqml`` solver evaluates every edge activation of a layer as one row of one batched call of `CuQML <https://openaqc.github.io/CuQML/>`_, a GPU state-vector engine for CUDA-Q, and takes its gradients from CuQML's adjoint sweep.
Besides ``pz``, ``rpz`` and ``real`` it runs five ansatzes on ``n_qubits`` qubits, which no other solver simulates:

.. code-block:: python

   from qkan import QKAN

   import cudaq  # isort: skip (after qkan, see below)

   cudaq.set_target("cuqml")
   model = QKAN([2, 5, 1], reps=2, solver="cuqml", ansatz="hea", n_qubits=4, fast_measure=False, device="cuda")

Install and target:

- ``pip install qkan[cuqml]`` pulls CuQML only: install CUDA-Q, the CUDA 13 build of PyTorch and the compiler toolchain first, as `CuQML's install page <https://openaqc.github.io/CuQML/>`_ describes.
  Then run ``python -c "import cuqml"`` once, which builds CuQML's CUDA-Q targets.
  The solver was run with CuQML 0.1.0, CUDA-Q 0.16.0 (``cuda-quantum-cu13``, which needs Python 3.11 or newer) and PyTorch 2.12.0+cu130.
- The CUDA-Q target is process-wide and the solver never changes it: select it once with ``cudaq.set_target("cuqml")``, or with ``cudaq.set_target("cuqml", option="fp64")`` for double precision, which the model asks for with ``c_dtype=torch.complex128``.
  Under any other target, or at the other precision, a forward raises ``RuntimeError`` naming that line and leaves the target as it is.
- ``cudaq.set_target("cuqml")`` needs no ``import cuqml``: the solver imports CuQML at its first call.
- Import ``qkan`` before ``cudaq``: with the versions above, ``import cudaq`` followed by ``import qkan`` aborts the process, because Triton is then loaded after CUDA-Q.

Every multi-qubit circuit starts with a Hadamard on each of the ``n = n_qubits`` qubits, applies ``V_0, E_0, V_1, E_1, ..., V_reps`` and measures ``(1/n) * sum_q Z_q``.
``theta`` has shape ``(*group, reps + 1, p)``, and ``t = theta[..., l, :]`` holds the angles of ``V_l``.
``a_l = w_l * x + b_l`` is the encoding angle of repetition ``l``: ``preacts_weight`` and ``preacts_bias`` keep their shape ``(*group, reps)``, are shared by the qubits, and are applied whether ``preact_trainable`` is set or not.

.. list-table::
   :header-rows: 1
   :widths: 18 46 24 12

   * - Ansatz
     - ``V_l``
     - ``E_l``
     - ``p``
   * - ``hea``
     - ``REVLIN`` if ``l >= 1``, then ``RZ(t[2q]) RY(t[2q+1])`` on each qubit ``q``
     - ``RZ(a_l)`` on every qubit
     - ``2n``
   * - ``hea_exp``
     - as ``hea``
     - ``RZ(3**q * a_l)`` on qubit ``q``
     - ``2n``
   * - ``strongly_entangling``
     - ``CNOT(q -> (q + r) mod n)`` for ``q = 0, ..., n-1`` if ``l >= 1`` and ``n >= 2``, with ``r = ((reps - l) mod (n - 1)) + 1``, then ``RZ(t[3q]) RY(t[3q+1]) RZ(t[3q+2])`` on each qubit ``q``
     - ``RZ(a_l)`` on every qubit
     - ``3n``
   * - ``real_amplitudes``
     - ``REVLIN`` if ``l >= 1``, then ``RY(t[q])`` on each qubit ``q``
     - ``RY(a_l)`` on every qubit
     - ``n``
   * - ``ising``
     - ``RZZ(t[e])`` on bond ``e`` of the ring, then ``RY(t[n_e + q])`` on each qubit ``q``
     - ``RX(a_l)`` on every qubit
     - ``n_e + n``

``REVLIN`` is ``CNOT(q -> q + 1)`` for ``q = n-2, ..., 0``, in this order.
The ring of ``ising`` has the ``n_e`` bonds ``(q, q + 1 mod n)``: none for one qubit, one for two, ``n`` from three qubits on.
The ranges ``r`` of ``strongly_entangling`` are counted from the last block, so that ``refine()`` leaves the existing blocks as they are.
With the default ``n_qubits=1`` the five ansatzes are single-qubit circuits without entangling gates, and ``hea`` and ``hea_exp`` are then ``pz``.
At unit preact weights ``hea`` and ``real_amplitudes`` reach the frequency ``n * reps`` and ``hea_exp`` reaches ``reps * (3**n - 1) / 2`` (measured for ``n`` up to 4 and ``reps`` up to 2).

Precision:

- ``c_dtype=torch.complex64`` (or ``torch.float32``) runs on the fp32 target and ``torch.complex128`` (or ``torch.float64``) on the fp64 target; any other ``c_dtype`` raises ``ValueError`` when the model is built.
  For double precision end to end also build with ``p_dtype=torch.float64`` and pass float64 inputs: with the default ``p_dtype`` the circuit runs at fp64 on float32 parameters and the model returns float32.
- ``c_dtype=None`` means ``torch.complex64`` for every ansatz, ``real`` included.
  The other solvers run ``real`` in ``torch.bfloat16`` by default, so ``set_solver`` refuses to move a ``real`` model built without ``c_dtype`` onto or off ``cuqml``: pass ``c_dtype`` to say which precision to run.
- Against a float64 reference, for ``n_qubits`` from 1 to 4 and ``reps`` 1 and 2, the values and gradients of the five ansatzes agree to about 1e-6 at fp32 (the gradients of ``hea_exp`` to 1e-6 of their size) and to 1e-13 at fp64.
- ``hea_exp`` multiplies its angles by ``3**q``, more than float32 holds: at fp32 the solver forms them in float64 and reduces them modulo ``4 * pi``, so the values agree with float64 to about 1e-6 and the gradients to 3e-6 of their size up to 22 qubits.
- The gradients of ``hea_exp`` in ``x`` and the pre-activations grow with ``3**n_qubits``, and from about 15 qubits the activation varies faster in ``x`` than float32 inputs resolve.
- Inside ``torch.autocast`` the circuit keeps the precision of ``c_dtype``: only the output of the layer is in the autocast dtype, as with the other solvers.

What is refused, with nothing run in its place:

- ``fast_measure=True``, which is the default: the solver measures <Z> on the circuit, so build the model with ``fast_measure=False`` (``ValueError`` at build and in ``set_solver``).
- A model or an input that is not on CUDA: ``ValueError`` at the first call, and nothing is moved.
- A multi-qubit ansatz with any other named solver, at build and in ``set_solver``: such a model has no CPU inference.
- ``n_qubits`` other than 1 with a single-qubit ansatz or a callable, ``px``, ``mix`` and custom ansatzes (``ValueError``), and any ``solver_kwargs`` (``TypeError`` at the first call).
  ``n_qubits`` is an argument of ``QKAN`` and ``QKANLayer``, not a solver option.
- ``real`` with ``reps=0``, a circuit without an angle: ``ValueError`` at build and in ``set_solver``.
- Second derivatives: CuQML raises ``RuntimeError`` when its gradient is differentiated again, and the remedies its message names are not options of this solver; use ``solver="exact"`` for ``pz``, ``rpz`` and ``real``.
- ``refine()`` of ``hea``, ``hea_exp``, ``strongly_entangling`` and ``real_amplitudes`` with frozen pre-activations: build the model with ``preact_trainable=True``, and ``refine()`` keeps the function; ``ising`` keeps it either way.

CUDA graph capture is not refused by name: what CuQML cannot capture fails with torch's own error.
``make_graphed_inference`` and ``compile_inference`` capture a ``cuqml`` model and replay its eager forward, except for ``real`` and for ``ising`` with three or more qubits.
Those two raise torch's ``RuntimeError`` about copying from CPU memory during the capture, and so does ``make_graphed_train_step`` with every ansatz; the model runs eagerly afterwards.

``pz``, ``rpz`` and ``real`` models with ``fast_measure=False`` switch between ``cuqml`` and ``exact`` or ``flash`` with ``set_solver``, but single-qubit layers are faster on ``flash``.
A training step keeps up to one state per gate, so memory per circuit grows with the number of gates times ``2**n_qubits``, and a layer call runs ``batch * out_dim * in_dim`` circuits: a training step of ``hea`` with ``reps=3`` at fp32 took about 9 kB per circuit at ``n_qubits=4`` and 250 kB at ``n_qubits=8``.
The first backward at a new number of circuits is several times slower than the following ones, because CuQML then chooses its backward strategy.
The first forward of a circuit is not thread-safe, because CuQML records a new kernel through one process-wide recorder: make it from one thread.


Performance Tuning
------------------

Three opt-in features trade compute or accuracy for memory. All default to off,
so behavior matches earlier releases unless you enable them.

.. list-table::
   :header-rows: 1
   :widths: 28 20 26 26

   * - Feature
     - Scope
     - Saves
     - Costs
   * - ``checkpoint_reps``
     - exact solver
     - ~1/reps rep-state memory
     - +1 forward pass
   * - ``fused_epilogue``
     - flash / cute / cutile epilogue (``mlx`` fuses by default)
     - 2 intermediate buffers, ~3 launches
     - CUDA-only fast path
   * - bf16 optimizer state
     - ``QKANBeliefMini`` / ``TritonAdaBelief``
     - 50% of optimizer state
     - bf16 storage for ``m``, ``s``

Activation Checkpointing the Rep Loop
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``checkpoint_reps`` flag on ``QKANLayer`` / ``QKAN`` wraps each iteration of
the inner rep loop with ``torch.utils.checkpoint.checkpoint(use_reentrant=False)``.
Intermediate state tensors are recomputed in the backward pass instead of being
stashed for autograd, removing ~1/reps of the saved-for-backward memory.

.. code-block:: python

   qkan = QKAN(
       [10, 10],
       reps=8,
       solver="exact",
       checkpoint_reps=True,   # rep states recomputed on backward
       device="cuda",
   )

When to use:

- Training the ``exact`` solver near OOM (large ``batch × reps × group``).
- ``reps`` is high enough that the extra forward is cheaper than swapping.

Tradeoff: ~33% saved-tensor memory reduction at the cost of one extra forward
pass per step. Numerics are bit-identical to the unflagged path. Non-``exact``
solvers ignore this kwarg; they manage rep memory in fused kernels.

Fused Triton Epilogue
~~~~~~~~~~~~~~~~~~~~~

``QKANLayer`` ends every forward with
``(postacts + postact_bias) * postact_weights`` summed across the rep dim, plus
``base_weight @ base_input``. By default this is about five eager ops. Enabling
the fused epilogue collapses it into a single Triton kernel
(``qkan_epilogue_forward`` / ``qkan_epilogue_backward``), skipping two
intermediate buffers and ~3 kernel launches per layer.

Enable per layer:

.. code-block:: python

   qkan = QKAN([10, 10], solver="flash", device="cuda")
   for layer in qkan.qkan_layers:
       layer.set_fused_epilogue(True)

Or enable it process-wide before model construction:

.. code-block:: bash

   QKAN_FUSED_EPILOGUE=1 python train.py

When to use:

- CUDA training/inference where the post-activation epilogue is a measurable
  fraction of step time (deep stacks, small ``out_dim``, or after the quantum
  kernel itself has been fused).

The ``mlx`` solver has its own version of this, on by default, which folds
the sum into the circuit kernel instead of running a second one (see
`Apple Silicon (MLX)`_).

Tradeoff: CUDA-only fast path; CPU tensors fall back to the eager chain
transparently. Numerics match eager within bf16/f32 rounding; gradients are
fused into one backward kernel and the matmul-shaped grads stay on cuBLAS.

BF16 Optimizer Mini-State
~~~~~~~~~~~~~~~~~~~~~~~~~

The QKAN-aware optimizers ``QKANBeliefMini`` (pure-PyTorch) and
``TritonAdaBelief`` (fused Triton) accept a ``state_dtype`` kwarg. Setting it
to ``torch.bfloat16`` stores the first/second moment buffers (``m`` and the
block-reduced ``s``) in bf16, halving optimizer-state memory. Compute remains
fp32 — the Triton kernel upcasts on load; the eager path uses torch's
bf16-aware add/mul.

.. code-block:: python

   from qkan.optim import TritonAdaBelief

   opt = TritonAdaBelief(
       qkan.parameters(),
       lr=1e-3,
       state_dtype=torch.bfloat16,   # halves optimizer memory
   )

When to use:

- Optimizer state dominates GPU memory (millions of params, small batch).
- You are already comfortable with bf16 training.

Tradeoff: ~2x reduction in optimizer-state memory. Bit-exact convergence is
not guaranteed against fp32 state, but tracks closely in practice. If your
params are themselves bf16 and you pass ``state_dtype=None``, ``s`` accumulates
squared residuals in bf16 and may underflow on long runs — pass
``state_dtype=torch.float32`` explicitly to be safe. See :doc:`optim_guide` for
the full optimizer API.

Flash PZ Backward Launch Policies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``flash`` solver's PZ backward kernel picks its batch tile with a built-in
heuristic and leaves the other launch options to Triton. A *launch policy*
replaces that launch with one measured to be faster on one GPU architecture
for one layer shape. Name it in ``solver_kwargs``:

.. code-block:: python

   qkan = QKAN(
       [16, 16],
       solver="flash",
       device="cuda",
       solver_kwargs={
           "pz_launch_policy": "pz-gfx942-n256-batch512-r3-fixed-preacts-fast-v1"
       },
   )

A policy changes how the kernel is launched, not the gradients. It applies to
backward calls that match its architecture, ``n_oi = out_dim * in_dim``, batch
size, ``reps``, ``preacts_trainable=False`` and ``fast_measure=True``, in fp32,
bf16 or fp8. Every other call, such as another layer or the short last batch
of an epoch, keeps the default launch, and the first one emits a warning. A
policy for a different architecture raises ``LaunchPolicyMismatchError``.

.. list-table::
   :header-rows: 1
   :widths: 58 22 20

   * - Policy
     - Architecture
     - ``n_oi``, batch
   * - ``pz-gfx942-n256-batch512-r3-fixed-preacts-fast-v1``
     - gfx942 (MI300X)
     - 256, 512
   * - ``pz-gfx942-n256-batch4096-r3-fixed-preacts-fast-v1``
     - gfx942 (MI300X)
     - 256, 4096
   * - ``pz-gfx942-n10000-batch1000-r3-fixed-preacts-fast-v1``
     - gfx942 (MI300X)
     - 10000, 1000
   * - ``pz-sm120-n256-batch4096-r3-fixed-preacts-fast-v1``
     - sm120 (RTX 5090)
     - 256, 4096
   * - ``pz-sm120-n10000-batch1000-r3-fixed-preacts-fast-v1``
     - sm120 (RTX 5090)
     - 10000, 1000

On an RTX 5090 the sm120 policies speed up the bf16 backward by 20% and 8%,
and the fp8 backward by 27% and 30%, for the two shapes; fp32 keeps the
built-in launch, which no tuned launch beat by 5%. The gfx942 policies set
``waves_per_eu``, whose meaning Triton changed in 3.6, so they need Triton 3.6
or newer. Under ``torch.compile`` a named policy is
resolved outside the graph, which adds a graph break per layer; without a
policy the backward compiles into one graph. To tune another shape or GPU, run
``scripts/tune_pz_launch_policy.py`` on an otherwise idle GPU and add the JSON
document it prints to ``src/qkan/solver/flash/policies/``.


Real Quantum Device Deployment
------------------------------

QKAN can run inference on real quantum hardware. The workflow:

1. **Train locally** with ``exact`` or ``flash`` solver on CPU/GPU.
2. **Transfer weights** to a device-backed model using ``initialize_from_another_model``.
3. **Run inference** on the QPU.

IBM Quantum (Qiskit)
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from qiskit_ibm_runtime import QiskitRuntimeService

   service = QiskitRuntimeService(channel="ibm_quantum_platform")
   backend = service.least_busy(operational=True, simulator=False)

   ibm_model = QKAN(
       [1, 2, 1], solver="qiskit", fast_measure=False,
       solver_kwargs={
           "backend": backend,
           "shots": 1000,
           "optimization_level": 3,
           "parallel_qubits": backend.num_qubits,
       },
   )
   ibm_model.initialize_from_another_model(trained_model)

AWS Braket via CUDA-Q
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   qpu_model = QKAN(
       [1, 2, 1], solver="cudaq", fast_measure=False,
       solver_kwargs={
           "target": "braket",
           "machine": "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
           "shots": 1000,
           "parallel_qubits": 20,
           "initial_layout": "auto",
       },
   )
   qpu_model.initialize_from_another_model(trained_model)

The CUDA-Q solver supports the same ``initial_layout`` option (``None``, ``"auto"``, or ``list[int]``) on its packed ``parallel_qubits`` path.
Because CUDA-Q has no transpiler-level layout control, the layout is applied by construction: circuit slot ``j`` runs on register index ``layout[j]``, and every idle register qubit receives zero-angle padding gates so that compiler dead-code elimination cannot renumber the indices.
With ``"auto"``, calibration comes from a ``DeviceProfile`` (see below) — pass one via ``device_profile=...``, or let a ``braket`` target fetch it from the machine ARN (requires ``amazon-braket-sdk`` and AWS credentials; the snapshot is cached per ARN for the process lifetime); ``max_readout_error`` / ``qubit_error_threshold`` filter the ranking.
Whether the requested physical indices are honored end-to-end depends on the target: CUDA-Q's native ``iqm`` / ``oqc`` / ``anyon`` targets preserve them (identity placement, no SWAPs for 1-qubit-gate circuits), while Braket's vendor compiler may rewire them — CUDA-Q currently offers no way to disable Braket's qubit rewiring, so a warning is emitted on ``braket`` targets (verified on Rigetti: the compiler chose its own placement).
Simulator and emulated targets ignore ``initial_layout`` with a warning (there is no calibration to exploit).

Quantum Machines (QUA / OPX)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CUDA-Q ships a built-in ``quantum_machines`` hardware target (contributed upstream by Quantum Machines) that lowers kernels to OpenQASM 2.0 and submits them to a QM *Qoperator* REST server — the gate-level entry point to OPX-controlled hardware, including DGX Quantum systems.
qkan supports it directly:

.. code-block:: python

   qpu_model = QKAN(
       [1, 2, 1], solver="cudaq", fast_measure=False,
       solver_kwargs={
           "target": "quantum_machines",
           "url": "http://qoperator-host:8080",
           "executor": "opx-1000",
           "api_key": "...",          # or QUANTUM_MACHINES_API_KEY env var
           "shots": 1024,
           "parallel_qubits": 8,
       },
   )

- ``shots`` is required: results come from physical sampling.
- Expectation values are computed from sampled bitstring marginals (``expectation_via_sample``, on by default for this target) because the 0.15.0 REST helper mis-handles multi-term ``observe``.
- ``initial_layout`` indices are baked into the submitted OpenQASM; final qubit mapping is decided by the Qoperator server, so verify against your operator configuration (a warning is emitted).
- Access requires a QM-provisioned Qoperator endpoint (on-prem Docker deployment or a hosted service such as IQCC); there is no public endpoint.

Key parameters:

- ``fast_measure=False``: Required for real devices. Uses ``|alpha|^2 - |beta|^2`` (Born rule) instead of the quantum-inspired ``|alpha| - |beta|`` shortcut.
  ``qiskit``, ``cudaq`` and ``qml`` raise ``ValueError`` for the default ``fast_measure=True``.
- ``parallel_qubits``: Packs N independent single-qubit circuits onto N qubits of one multi-qubit job, reducing QPU submissions by ~Nx.
- ``shots``: Number of measurement samples per circuit. More shots = less statistical noise.
- ``initial_layout``: Controls which physical qubits receive the packed circuit (see below).
  Defaults to ``None`` (let the transpiler choose).
  Applies only when executing through a ``backend``; a user-supplied ``estimator`` receives circuits without qkan-side transpilation.
- ``qubit_error_threshold``: Optional single-qubit ``sx`` gate-error threshold for ``initial_layout="auto"``.
  For example, ``0.001`` means ``sx`` error <= 0.1%, equivalent to single-qubit fidelity >= 99.9%.
- ``max_readout_error``: Optional readout-error threshold for ``initial_layout="auto"``.


Qubit-calibration layout
~~~~~~~~~~~~~~~~~~~~~~~~

Modern IBM devices have substantial per-qubit calibration variance — on a snapshot of ``FakeSherbrooke``, readout error across the physical qubits ``0..19`` that a level-1 transpile assigns by default spans 1.1% to 25.7% (a 23x spread), and the chip-wide spread is larger still.
When the transpiler maps a packed N-qubit circuit onto physical qubits ``0..N-1``, several poorly-calibrated qubits end up in the mix, and their readout and gate errors directly bias every expectation value in the packed job.

Fix: pin the packed circuit to the best-calibrated qubits via ``initial_layout`` in ``solver_kwargs``.

.. code-block:: python

   from qkan.solver import best_qubits

   layout = best_qubits(backend, 20)

   model = QKAN(
       [1, 2, 1], solver="qiskit", fast_measure=False,
       solver_kwargs={
           "backend": backend,
           "shots": 1024,
           "parallel_qubits": 20,
           "initial_layout": layout,
       },
   )

Alternatively, pass ``"auto"`` to let ``qiskit_solver`` compute the layout internally from the current backend calibration:

.. code-block:: python

   solver_kwargs={
       "backend": backend,
       "shots": 1024,
       "parallel_qubits": 20,
       "initial_layout": "auto",
   }

To exclude qubits above a single-qubit gate-error threshold, add ``qubit_error_threshold``.
For example, ``0.001`` keeps qubits whose IBM-native ``sx`` gate error is at or below 0.1%:

.. code-block:: python

   solver_kwargs={
       "backend": backend,
       "shots": 1024,
       "parallel_qubits": 20,
       "initial_layout": "auto",
       "qubit_error_threshold": 0.001,
   }

``best_qubits(backend, n)`` scores each physical qubit by

.. math::

   \mathrm{score}(q) = \mathrm{readout\_error}(q) +
                        \mathrm{sx\_err}(q) +
                        10^{-4} / \max(T_2(q)\,[\mu s],\, 1)

and returns the ``n`` lowest-scoring qubit indices.
Readout error dominates the sum; sx error breaks ties; short :math:`T_2` is penalised only slightly because QKAN's shallow single-qubit circuits aren't T2-sensitive.
Qubits whose calibration reports NaN (faulty qubits) are treated as missing data.

Use ``max_readout_error`` when readout filtering is also desired.
If a threshold is supplied and fewer than ``n`` qubits satisfy it, ``best_qubits`` raises ``ValueError`` instead of silently using noisier qubits.
With ``parallel_qubits="auto"`` and ``initial_layout="auto"``, QKAN instead packs onto all qubits that satisfy the threshold, so the packing width follows the current calibration quality.

**Empirical impact.** Smoke test on ``FakeSherbrooke`` with a trained single-sample forecast, ``parallel_qubits=20``, ``shots=1024``:

+-----------------------------+--------------------------+
| Layout                      | rel MSE vs noiseless ref |
+=============================+==========================+
| ``parallel_qubits=1``       | 0.134%                   |
| (serial baseline, qubit 0)  |                          |
+-----------------------------+--------------------------+
| naive ``0..19``             | 5.218%                   |
+-----------------------------+--------------------------+
| ``best_qubits(backend, 20)``| 0.127%                   |
+-----------------------------+--------------------------+

The smart layout at ``parallel_qubits=20`` fully recovers the ``parallel_qubits=1`` fidelity (a ~40x improvement over the naive layout) at identical QPU cost.

**Caveats and scope.**

- Real-backend calibration drifts over time.
  ``initial_layout="auto"`` re-resolves the layout on every forward call, but ``qiskit_ibm_runtime`` caches ``backend.properties()`` after the first fetch — call ``backend.properties(refresh=True)`` (or re-create the backend) before long runs to pick up fresh calibration.
  An explicit layout computed once via ``best_qubits`` is frozen for the lifetime of the model.
- The helper assumes independent single-qubit circuits (the QKAN ``parallel_qubits`` packing pattern).
  If you add 2-qubit gates, you also need connectivity-aware routing.
- ``best_qubits`` returns ``[]`` when ``backend.properties()`` is unavailable (e.g. ``AerSimulator`` or ``GenericBackendV2``, which lack the legacy calibration API); the solver treats an empty layout as ``None`` and warns before falling back to the transpiler default.
- A layout longer than a packed chunk is truncated to the chunk's width (keeping the best-ranked qubits), so ragged final chunks are handled; a layout *shorter* than the packed width raises ``ValueError``.
- ``initial_layout`` applies only when executing through a ``backend``; a user-supplied ``estimator`` receives circuits without qkan-side transpilation (a warning is emitted).

Error Mitigation
----------------

Real quantum hardware introduces gate errors, readout noise, and shot noise. QKAN provides
framework-level error mitigation via the ``mitigation`` key in ``solver_kwargs``:

.. code-block:: python

   solver_kwargs={
       "backend": backend,
       "shots": 1000,
       "parallel_qubits": 127,
       "mitigation": {
           "zne": {"scale_factors": [1, 3, 5]},  # Zero-Noise Extrapolation
           "n_repeats": 3,                        # Multi-shot averaging
           "clip_expvals": True,                  # Clamp <Z> to [-1, 1]
       },
   }

**Zero-Noise Extrapolation (ZNE)**: Runs circuits at amplified noise levels (via gate folding)
and Richardson-extrapolates to the zero-noise limit. For Qiskit, you can alternatively use
``resilience_level=2`` for Qiskit-native ZNE.

**Multi-shot averaging** (``n_repeats``): Runs the entire batch N times and averages results.
Reduces variance from shot-to-shot fluctuations.

**Expectation clipping** (``clip_expvals``): Clamps values to [-1, 1] after mitigation.
Prevents catastrophic outliers from ZNE extrapolation.

.. list-table:: Mitigation Cost
   :header-rows: 1

   * - Technique
     - Circuit multiplier
     - When to use
   * - ``clip_expvals`` only
     - 1x
     - Always (zero cost)
   * - ``n_repeats=3``
     - 3x
     - When shot noise dominates
   * - ZNE ``[1, 3, 5]``
     - 3x
     - When gate noise dominates
   * - ZNE + ``n_repeats=3``
     - 9x
     - Maximum accuracy, inference only

IBM-specific options (passed directly, not under ``mitigation``):

.. code-block:: python

   solver_kwargs={
       "resilience_level": 2,  # Qiskit-native ZNE
       "twirling": {"enable_gates": True, "enable_measure": True},
   }
