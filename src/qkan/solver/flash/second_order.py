# Copyright (c) 2026, Jiun-Cheng Jiang. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Triton kernel for the second derivatives of the fused QKAN circuits.

The backward kernels of ``fused_ops`` map (x, theta, preacts, grad_output) to
the gradients (grad_x, grad_theta, grad_pw, grad_pb). The kernel here is the
backward of that map: given cotangents (v_x, v_theta, v_pw, v_pb) of the
gradients it returns the cotangents of x, theta, the pre-activations and
grad_output, for the pz_encoding, rpz_encoding and real ansatzes.

Per element (b, o, i) the circuit is a product of rotations exp(-i a_k P_k / 2).
With adot_k the tangent of angle a_k that the cotangents define, one forward
sweep carries the state psi and its tangent dpsi, and one reverse sweep
carries psi, dpsi, the adjoint A = grad_output * dphi/dpsi and its tangent dA,
un-applying each gate, so no state is checkpointed. At the output of gate k

    grad_output * dphi/da_k                    = <A, gen_k(psi)>
    grad_output * sum_j d2phi/da_k da_j adot_j = <dA, gen_k(psi)> + <A, gen_k(dpsi)>

where gen_k(v) = (-i P_k / 2) v. All arithmetic is float32.
"""

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from qkan._kernel_utils import _select_block_b


@triton.jit
def _rot(r0, i0, r1, i1, c, s, RY: tl.constexpr):
    """Ry (RY) or Rz on (r0, i0, r1, i1), with c and s the cosine and sine of
    half the angle. Passing -s un-applies the gate."""
    if RY:
        return c * r0 - s * r1, c * i0 - s * i1, s * r0 + c * r1, s * i0 + c * i1
    else:
        return r0 * c + i0 * s, i0 * c - r0 * s, r1 * c - i1 * s, i1 * c + r1 * s


@triton.jit
def _gen(r0, i0, r1, i1, RY: tl.constexpr):
    """(-i P / 2) v for P = Y (RY) or Z: d/da of R(a) v is _gen(R(a) v)."""
    if RY:
        return -0.5 * r1, -0.5 * i1, 0.5 * r0, 0.5 * i0
    else:
        return 0.5 * i0, -0.5 * r0, -0.5 * i1, 0.5 * r1


@triton.jit
def _dot_gen(a0, a1, a2, a3, r0, i0, r1, i1, RY: tl.constexpr):
    """<a, gen(v)>: for the adjoint a and the state v at the output of a gate,
    the derivative in the angle of that gate."""
    g0, g1, g2, g3 = _gen(r0, i0, r1, i1, RY)
    return a0 * g0 + a1 * g1 + a2 * g2 + a3 * g3


@triton.jit
def _apply(r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, adot, RY: tl.constexpr):
    """A gate on a vector S and its tangent dS, where adot is the tangent of
    the angle: S <- U S ; dS <- U dS + adot * gen(S)."""
    r0, i0, r1, i1 = _rot(r0, i0, r1, i1, c, s, RY)
    dr0, di0, dr1, di1 = _rot(dr0, di0, dr1, di1, c, s, RY)
    g0, g1, g2, g3 = _gen(r0, i0, r1, i1, RY)
    dr0 += adot * g0
    di0 += adot * g1
    dr1 += adot * g2
    di1 += adot * g3
    return r0, i0, r1, i1, dr0, di0, dr1, di1


@triton.jit
def _unapply(r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, adot, RY: tl.constexpr):
    """The inverse of ``_apply``, which is also how the adjoint and its tangent
    go back through the gate: dS <- U^dagger (dS - adot * gen(S)) ;
    S <- U^dagger S."""
    g0, g1, g2, g3 = _gen(r0, i0, r1, i1, RY)
    dr0, di0, dr1, di1 = _rot(
        dr0 - adot * g0, di0 - adot * g1, dr1 - adot * g2, di1 - adot * g3, c, -s, RY
    )
    r0, i0, r1, i1 = _rot(r0, i0, r1, i1, c, -s, RY)
    return r0, i0, r1, i1, dr0, di0, dr1, di1


@triton.jit
def _second_order_kernel(
    # Inputs of the first-order backward
    x_ptr,  # [Batch, In_Dim]
    theta_ptr,  # [Out_Dim, In_Dim, Reps+1, 2] pz, [.., Reps+1, 1] rpz, [.., Reps, 1] real
    pw_ptr,  # [Out_Dim, In_Dim, Reps]
    pb_ptr,  # [Out_Dim, In_Dim, Reps]
    grad_out_ptr,  # [Batch, Out_Dim, In_Dim]
    # Cotangents of its gradients, in the shapes of x, theta, pw and pb
    vx_ptr,
    vt_ptr,
    vpw_ptr,
    vpb_ptr,
    # Outputs: cotangents of x, theta, pw, pb (zero-filled) and grad_output
    cx_ptr,
    ct_ptr,
    cpw_ptr,
    cpb_ptr,
    cg_ptr,
    # Shapes
    batch_size,
    in_dim,
    out_dim,
    reps,
    # Strides of theta, pw and pb as contiguous tensors, which their
    # cotangents share
    stride_t_i,
    stride_t_r,
    stride_pw_i,
    stride_pb_i,
    # Compile-time constants
    PZ: tl.constexpr,
    REAL: tl.constexpr,
    PREACTS: tl.constexpr,
    FAST_MEASURE: tl.constexpr,
    BLOCK_B: tl.constexpr = 1,
):
    """
    Second-order kernel of the pz_encoding (PZ), real (REAL) and rpz_encoding
    (neither) ansatzes with batch tiling.

    Grid: (out_dim * in_dim, cdiv(batch, BLOCK_B)).
    Circuit: H|0> -> [X?, Rz(t0)?, Ry(t), Z?, R(enc)]×reps -> Rz(t0)?, Ry(t)
    with X, Z and no final rotations for real, Rz(t0) for pz, and R = Ry for
    real, Rz otherwise. enc = w*x + b if PREACTS, else x; the pre-activation
    tensors are not touched otherwise. Every tensor is contiguous. As in the
    kernels of fused_ops, theta and the pre-activations are addressed by
    stride: the last dimension of theta may hold more angles than the circuit
    reads, and the pre-activations more layers.
    """
    pid_oi = tl.program_id(0)
    pid_b = tl.program_id(1)
    idx_i = pid_oi % in_dim

    # b_offs stays int32 and its products with a stride are widened where they
    # are used, as in the kernels of fused_ops (#31).
    b_offs = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = b_offs < batch_size
    n_oi = out_dim * in_dim

    x = tl.load(
        x_ptr + b_offs.to(tl.int64) * in_dim + idx_i, mask=b_mask, other=0.0
    ).to(tl.float32)
    vx = tl.load(
        vx_ptr + b_offs.to(tl.int64) * in_dim + idx_i, mask=b_mask, other=0.0
    ).to(tl.float32)
    go = tl.load(
        grad_out_ptr + b_offs.to(tl.int64) * n_oi + pid_oi, mask=b_mask, other=0.0
    ).to(tl.float32)

    # Offsets of this (o, i) in theta and in the pre-activations. A layer of
    # theta holds the Rz angle of pz first, then the Ry angle.
    t_offs = pid_oi * stride_t_i
    pw_offs = pid_oi * stride_pw_i
    pb_offs = pid_oi * stride_pb_i
    if PZ:
        ry = 1
    else:
        ry = 0

    # ── Phase 1: forward sweep of psi and its tangent dpsi ──
    INV_SQRT2: tl.constexpr = 0.7071067811865476
    r0 = tl.full([BLOCK_B], INV_SQRT2, dtype=tl.float32)
    i0 = tl.zeros([BLOCK_B], dtype=tl.float32)
    r1 = tl.full([BLOCK_B], INV_SQRT2, dtype=tl.float32)
    i1 = tl.zeros([BLOCK_B], dtype=tl.float32)
    dr0 = tl.zeros([BLOCK_B], dtype=tl.float32)
    di0 = tl.zeros([BLOCK_B], dtype=tl.float32)
    dr1 = tl.zeros([BLOCK_B], dtype=tl.float32)
    di1 = tl.zeros([BLOCK_B], dtype=tl.float32)

    for layer in range(reps):
        if REAL:  # X gate
            r0, i0, r1, i1 = r1, i1, r0, i0
            dr0, di0, dr1, di1 = dr1, di1, dr0, di0

        if PZ:  # Rz(t0)
            t = tl.load(theta_ptr + t_offs + layer * stride_t_r).to(tl.float32)
            vt = tl.load(vt_ptr + t_offs + layer * stride_t_r).to(tl.float32)
            c = tl.cos(t * 0.5)
            s = tl.sin(t * 0.5)
            r0, i0, r1, i1, dr0, di0, dr1, di1 = _apply(
                r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, vt, False
            )

        # Ry(t)
        t = tl.load(theta_ptr + t_offs + layer * stride_t_r + ry).to(tl.float32)
        vt = tl.load(vt_ptr + t_offs + layer * stride_t_r + ry).to(tl.float32)
        c = tl.cos(t * 0.5)
        s = tl.sin(t * 0.5)
        r0, i0, r1, i1, dr0, di0, dr1, di1 = _apply(
            r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, vt, True
        )

        if REAL:  # Z gate
            r1 = -r1
            i1 = -i1
            dr1 = -dr1
            di1 = -di1

        # R(enc)
        enc = x
        adot = vx
        if PREACTS:
            w = tl.load(pw_ptr + pw_offs + layer).to(tl.float32)
            b = tl.load(pb_ptr + pb_offs + layer).to(tl.float32)
            vw = tl.load(vpw_ptr + pw_offs + layer).to(tl.float32)
            vb = tl.load(vpb_ptr + pb_offs + layer).to(tl.float32)
            enc = w * x + b
            adot = w * vx + x * vw + vb
        c = tl.cos(enc * 0.5)
        s = tl.sin(enc * 0.5)
        r0, i0, r1, i1, dr0, di0, dr1, di1 = _apply(
            r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, adot, REAL
        )

    if not REAL:
        if PZ:  # Final Rz(t0)
            t = tl.load(theta_ptr + t_offs + reps * stride_t_r).to(tl.float32)
            vt = tl.load(vt_ptr + t_offs + reps * stride_t_r).to(tl.float32)
            c = tl.cos(t * 0.5)
            s = tl.sin(t * 0.5)
            r0, i0, r1, i1, dr0, di0, dr1, di1 = _apply(
                r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, vt, False
            )

        # Final Ry(t)
        t = tl.load(theta_ptr + t_offs + reps * stride_t_r + ry).to(tl.float32)
        vt = tl.load(vt_ptr + t_offs + reps * stride_t_r + ry).to(tl.float32)
        c = tl.cos(t * 0.5)
        s = tl.sin(t * 0.5)
        r0, i0, r1, i1, dr0, di0, dr1, di1 = _apply(
            r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, vt, True
        )

    # ── Phase 2: measurement, A = dphi/dpsi and its tangent dA along dpsi ──
    if FAST_MEASURE:
        # Guarded as in the first-order kernels: no gradient through a zero
        # amplitude.
        alpha_norm = tl.sqrt(r0 * r0 + i0 * i0)
        beta_norm = tl.sqrt(r1 * r1 + i1 * i1)
        inv_alpha = tl.where(alpha_norm > 1e-30, 1.0 / alpha_norm, 0.0)
        inv_beta = tl.where(beta_norm > 1e-30, 1.0 / beta_norm, 0.0)
        # A = (u0, -u1), with u = (ur, ui) the unit phase of an amplitude
        ar0 = r0 * inv_alpha
        ai0 = i0 * inv_alpha
        ur1 = r1 * inv_beta
        ui1 = i1 * inv_beta
        ar1 = -ur1
        ai1 = -ui1
        # The tangent of u is the part of dpsi orthogonal to u, over the
        # modulus: q * (ui, -ur). In this form it is exactly zero for a real
        # amplitude, where the projection dpsi - u (u . dpsi) would leave
        # rounding noise times 1/|amplitude|.
        qa = (ai0 * dr0 - ar0 * di0) * inv_alpha
        qb = (ui1 * dr1 - ur1 * di1) * inv_beta
        dar0 = ai0 * qa
        dai0 = -ar0 * qa
        dar1 = -ui1 * qb
        dai1 = ur1 * qb
    else:
        ar0 = 2.0 * r0
        ai0 = 2.0 * i0
        ar1 = -2.0 * r1
        ai1 = -2.0 * i1
        dar0 = 2.0 * dr0
        dai0 = 2.0 * di0
        dar1 = -2.0 * dr1
        dai1 = -2.0 * di1

    # Cotangent of grad_output: the tangent of phi, before grad_output enters
    tl.store(
        cg_ptr + b_offs.to(tl.int64) * n_oi + pid_oi,
        ar0 * dr0 + ai0 * di0 + ar1 * dr1 + ai1 * di1,
        mask=b_mask,
    )

    # A becomes the adjoint of the first-order kernels
    ar0 *= go
    ai0 *= go
    ar1 *= go
    ai1 *= go
    dar0 *= go
    dai0 *= go
    dar1 *= go
    dai1 *= go

    # ── Phase 3: reverse sweep ──
    # At the output of a gate, with gen the generator of its rotation:
    #   g = <A, gen(psi)>                      grad_output * dphi/da
    #   h = <dA, gen(psi)> + <A, gen(dpsi)>    grad_output * sum_j d2phi/da da_j adot_j
    # then the gate is un-applied from (psi, dpsi) and from (A, dA).
    cx_local = tl.zeros([BLOCK_B], dtype=tl.float32)

    if not REAL:
        # Final Ry(t)
        t = tl.load(theta_ptr + t_offs + reps * stride_t_r + ry).to(tl.float32)
        vt = tl.load(vt_ptr + t_offs + reps * stride_t_r + ry).to(tl.float32)
        c = tl.cos(t * 0.5)
        s = tl.sin(t * 0.5)
        h = _dot_gen(dar0, dai0, dar1, dai1, r0, i0, r1, i1, True)
        h += _dot_gen(ar0, ai0, ar1, ai1, dr0, di0, dr1, di1, True)
        tl.atomic_add(
            ct_ptr + t_offs + reps * stride_t_r + ry, tl.sum(tl.where(b_mask, h, 0.0))
        )
        r0, i0, r1, i1, dr0, di0, dr1, di1 = _unapply(
            r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, vt, True
        )
        ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1 = _unapply(
            ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1, c, s, vt, True
        )

        if PZ:  # Final Rz(t0)
            t = tl.load(theta_ptr + t_offs + reps * stride_t_r).to(tl.float32)
            vt = tl.load(vt_ptr + t_offs + reps * stride_t_r).to(tl.float32)
            c = tl.cos(t * 0.5)
            s = tl.sin(t * 0.5)
            h = _dot_gen(dar0, dai0, dar1, dai1, r0, i0, r1, i1, False)
            h += _dot_gen(ar0, ai0, ar1, ai1, dr0, di0, dr1, di1, False)
            tl.atomic_add(
                ct_ptr + t_offs + reps * stride_t_r, tl.sum(tl.where(b_mask, h, 0.0))
            )
            r0, i0, r1, i1, dr0, di0, dr1, di1 = _unapply(
                r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, vt, False
            )
            ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1 = _unapply(
                ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1, c, s, vt, False
            )

    for layer in range(reps - 1, -1, -1):
        # R(enc)
        enc = x
        adot = vx
        if PREACTS:
            w = tl.load(pw_ptr + pw_offs + layer).to(tl.float32)
            b = tl.load(pb_ptr + pb_offs + layer).to(tl.float32)
            vw = tl.load(vpw_ptr + pw_offs + layer).to(tl.float32)
            vb = tl.load(vpb_ptr + pb_offs + layer).to(tl.float32)
            enc = w * x + b
            adot = w * vx + x * vw + vb
        c = tl.cos(enc * 0.5)
        s = tl.sin(enc * 0.5)
        h = _dot_gen(dar0, dai0, dar1, dai1, r0, i0, r1, i1, REAL)
        h += _dot_gen(ar0, ai0, ar1, ai1, dr0, di0, dr1, di1, REAL)
        if PREACTS:
            g = _dot_gen(ar0, ai0, ar1, ai1, r0, i0, r1, i1, REAL)
            tl.atomic_add(
                cpw_ptr + pw_offs + layer,
                tl.sum(tl.where(b_mask, x * h + g * vx, 0.0)),
            )
            tl.atomic_add(cpb_ptr + pb_offs + layer, tl.sum(tl.where(b_mask, h, 0.0)))
            cx_local += w * h + g * vw
        else:
            cx_local += h
        r0, i0, r1, i1, dr0, di0, dr1, di1 = _unapply(
            r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, adot, REAL
        )
        ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1 = _unapply(
            ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1, c, s, adot, REAL
        )

        if REAL:  # Z gate
            r1 = -r1
            i1 = -i1
            dr1 = -dr1
            di1 = -di1
            ar1 = -ar1
            ai1 = -ai1
            dar1 = -dar1
            dai1 = -dai1

        # Ry(t)
        t = tl.load(theta_ptr + t_offs + layer * stride_t_r + ry).to(tl.float32)
        vt = tl.load(vt_ptr + t_offs + layer * stride_t_r + ry).to(tl.float32)
        c = tl.cos(t * 0.5)
        s = tl.sin(t * 0.5)
        h = _dot_gen(dar0, dai0, dar1, dai1, r0, i0, r1, i1, True)
        h += _dot_gen(ar0, ai0, ar1, ai1, dr0, di0, dr1, di1, True)
        tl.atomic_add(
            ct_ptr + t_offs + layer * stride_t_r + ry, tl.sum(tl.where(b_mask, h, 0.0))
        )
        r0, i0, r1, i1, dr0, di0, dr1, di1 = _unapply(
            r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, vt, True
        )
        ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1 = _unapply(
            ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1, c, s, vt, True
        )

        if PZ:  # Rz(t0)
            t = tl.load(theta_ptr + t_offs + layer * stride_t_r).to(tl.float32)
            vt = tl.load(vt_ptr + t_offs + layer * stride_t_r).to(tl.float32)
            c = tl.cos(t * 0.5)
            s = tl.sin(t * 0.5)
            h = _dot_gen(dar0, dai0, dar1, dai1, r0, i0, r1, i1, False)
            h += _dot_gen(ar0, ai0, ar1, ai1, dr0, di0, dr1, di1, False)
            tl.atomic_add(
                ct_ptr + t_offs + layer * stride_t_r, tl.sum(tl.where(b_mask, h, 0.0))
            )
            r0, i0, r1, i1, dr0, di0, dr1, di1 = _unapply(
                r0, i0, r1, i1, dr0, di0, dr1, di1, c, s, vt, False
            )
            ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1 = _unapply(
                ar0, ai0, ar1, ai1, dar0, dai0, dar1, dai1, c, s, vt, False
            )

        if REAL:  # X gate
            r0, i0, r1, i1 = r1, i1, r0, i0
            dr0, di0, dr1, di1 = dr1, di1, dr0, di0
            ar0, ai0, ar1, ai1 = ar1, ai1, ar0, ai0
            dar0, dai0, dar1, dai1 = dar1, dai1, dar0, dai0

    tl.atomic_add(cx_ptr + b_offs.to(tl.int64) * in_dim + idx_i, cx_local, mask=b_mask)


def triton_second_order(
    ansatz,
    x,
    theta,
    pw,
    pb,
    grad_output,
    v_x,
    v_theta,
    v_pw,
    v_pb,
    preacts_trainable,
    fast_measure,
    c_dtype=torch.float32,
):
    """Launch the second-order kernel. Returns (c_x, c_theta, c_pw, c_pb, c_G).

    The inputs are those of the backward launchers of ``fused_ops`` and the
    cotangents of the gradients they return, where ``None`` is zero. The
    outputs are float32 cotangents of x, theta, pw, pb and grad_output; c_pw
    and c_pb are ``None`` where the backward launcher returns no gradient.
    As there, theta may hold more angles in its last dimension than the ansatz
    reads and the pre-activations more layers than the circuit has: v_theta,
    v_pw, v_pb and c_theta, c_pw, c_pb have the shapes of theta, pw and pb.
    ``c_dtype`` only rounds x, theta and the pre-activations as the forward
    launchers do: the kernel computes in float32 and stores no states.
    """
    batch, in_dim = x.shape
    out_dim = theta.shape[0]
    pz = ansatz in ("pz_encoding", "pz")
    real = ansatz == "real"
    reps = theta.shape[2] if real else theta.shape[2] - 1
    preacts = preacts_trainable or not (pz or real)  # rpz always encodes w*x + b

    io_dtype = torch.bfloat16 if c_dtype == torch.float8_e4m3fn else c_dtype
    x = x.to(io_dtype).contiguous()
    theta = theta.to(io_dtype).contiguous()
    grad_output = grad_output.contiguous()

    def zeros(shape):
        return torch.zeros(shape, device=x.device, dtype=torch.float32)

    v_x = zeros(x.shape) if v_x is None else v_x.contiguous()
    v_theta = zeros(theta.shape) if v_theta is None else v_theta.contiguous()
    c_x = zeros(x.shape)
    c_theta = zeros(theta.shape)
    c_G = torch.empty(grad_output.shape, device=x.device, dtype=torch.float32)
    if preacts:
        pw = pw.to(io_dtype).contiguous()
        pb = pb.to(io_dtype).contiguous()
        v_pw = zeros(pw.shape) if v_pw is None else v_pw.contiguous()
        v_pb = zeros(pb.shape) if v_pb is None else v_pb.contiguous()
        c_pw = zeros(pw.shape)
        c_pb = zeros(pb.shape)
    else:
        # Not touched by the kernel: any tensor stands in.
        pw = pb = v_pw = v_pb = c_pw = c_pb = theta

    n_oi = out_dim * in_dim
    BLOCK_B = _select_block_b(n_oi, batch)
    grid = (n_oi, triton.cdiv(batch, BLOCK_B))
    _second_order_kernel[grid](
        x,
        theta,
        pw,
        pb,
        grad_output,
        v_x,
        v_theta,
        v_pw,
        v_pb,
        c_x,
        c_theta,
        c_pw,
        c_pb,
        c_G,
        batch,
        in_dim,
        out_dim,
        reps,
        # From the shapes: torch may report any stride for a dimension of
        # size 1 of a contiguous tensor.
        theta.shape[2] * theta.shape[3],
        theta.shape[3],
        pw.shape[2],
        pb.shape[2],
        PZ=pz,
        REAL=real,
        PREACTS=preacts,
        FAST_MEASURE=fast_measure,
        BLOCK_B=BLOCK_B,
    )

    return (
        c_x,
        c_theta,
        c_pw if preacts else None,
        c_pb if preacts else None,
        c_G,
    )
