"""Clipping, Jacobian helpers, and streaming KFAC Kronecker statistics/solver."""

import jax
import jax.numpy as jnp

from .ansatz import ref_log_psi_complex
from .config import _const, _eps_for_dtype, _infer_n_layers, _kfac_orbital_specs


def ref_clip_and_center_el(el_all):
    """Radial 5*MAD complex clipping preserving residual phase direction + exact zero-mean."""
    dt = jnp.real(el_all).dtype
    eps = _eps_for_dtype(1e-12, dt)
    med = jnp.median(jnp.real(el_all)) + 1j * jnp.median(jnp.imag(el_all))
    dev = el_all - med
    rad = jnp.abs(dev)
    mad = jnp.median(rad) + eps
    scale = jnp.minimum(_const(1.0, dt), (_const(5.0, dt) * mad) / (rad + eps))
    el_clipped = med + dev * scale
    return el_clipped - jnp.mean(el_clipped)


def _flatten_batch_tree(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.concatenate([leaf.reshape(leaf.shape[0], -1) for leaf in leaves], axis=-1)


def _log_psi_re_im_grads_single(pp, rr, kv_u, L, n_up, atoms, trunk_dtype, phys_dtype,
                                charges=None, kv_d=None):
    """Single-forward exact real-tuple VJP returning (+grad Re log_psi, +grad Im log_psi)."""
    kv_dn = kv_u if kv_d is None else kv_d

    def f_re_im(q):
        lp = ref_log_psi_complex(
            q, rr, kv_u, kv_dn, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=trunk_dtype, phys_dtype=phys_dtype
        )
        return jnp.real(lp), jnp.imag(lp)

    _, vjp_fn = jax.vjp(f_re_im, pp)
    one = jnp.ones((), dtype=phys_dtype)
    zero = jnp.zeros((), dtype=phys_dtype)
    (g_re,) = vjp_fn((one, zero))
    (g_im,) = vjp_fn((zero, one))
    return g_re, g_im


def _kfac_dense_pairs(params):
    """Return ordered list of (weight_key, bias_key) dense trunk layers for KFAC."""
    n_layers = _infer_n_layers(params)
    pairs = [("w1_in", "b1_in"), ("w2_in", "b2_in")]
    for idx in range(n_layers):
        lnum = idx + 1
        pairs.append((f"w1_l{lnum}", f"b1_l{lnum}"))
        if idx < n_layers - 1:
            pairs.append((f"w2_l{lnum}", f"b2_l{lnum}"))
    return pairs


def _make_kfac_zero_hooks(params, n_e, n_up, trunk_dtype, phys_dtype):
    n_dn = n_e - n_up
    d1 = params["w1_in"].shape[-1]
    d2 = params["w2_in"].shape[-1]
    n_det = params["orb_up_re"].shape[0]
    n_layers = _infer_n_layers(params)
    hooks = {
        "w1_in": jnp.zeros((n_e, d1), dtype=trunk_dtype),
        "w2_in": jnp.zeros((n_e, n_e, d2), dtype=trunk_dtype),
    }
    for ok, n_sig in _kfac_orbital_specs(n_up, n_dn):
        hooks[ok] = jnp.zeros((n_det, n_sig, n_sig), dtype=phys_dtype)
    for idx in range(n_layers):
        lnum = idx + 1
        hooks[f"w1_l{lnum}"] = jnp.zeros((n_e, d1), dtype=trunk_dtype)
        if idx < n_layers - 1:
            hooks[f"w2_l{lnum}"] = jnp.zeros((n_e, n_e, d2), dtype=trunk_dtype)
    return hooks


def _kfac_init_state(params, n_e, n_up, phys_dtype):
    """Initialize streaming KFAC EMA Kronecker factors, diagonal Fisher, and velocity.

    Resident memory is O(sum_l (d_in^2 + d_out^2) + P) — strictly O(1) in n_walkers!
    """
    n_dn = n_e - n_up
    d1 = params["w1_in"].shape[-1]
    n_det = params["orb_up_re"].shape[0]
    A_ema = {}
    G_ema = {}
    for wk, _ in _kfac_dense_pairs(params):
        din, dout = params[wk].shape
        A_ema[wk] = jnp.eye(din + 1, dtype=phys_dtype)
        G_ema[wk] = jnp.eye(dout, dtype=phys_dtype)
    # Complex Bloch orbital head Kronecker factors: A is (d1, d1), G is (n_det, n_sigma, n_sigma)
    for ok, n_sig in _kfac_orbital_specs(n_up, n_dn):
        A_ema[ok] = jnp.eye(d1, dtype=phys_dtype)
        G_ema[ok] = jnp.broadcast_to(jnp.eye(n_sig, dtype=phys_dtype)[None, :, :], (n_det, n_sig, n_sig)).copy()

    F_diag = jax.tree_util.tree_map(lambda x: jnp.ones_like(x, dtype=phys_dtype), params)
    vel = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {
        "vel": vel,
        "A": A_ema,
        "G": G_ema,
        "F_diag": F_diag,
        "step": jnp.zeros((), dtype=jnp.int32),
    }


def _kfac_single_walker_stats(pp, rr, kv_u, de, L, n_e, n_up, atoms, charges,
                              trunk_dtype, phys_dtype, kv_d=None):
    """Single-forward real-tuple VJP extracting exact variational grad + Kronecker stats."""
    kv_dn = kv_u if kv_d is None else kv_d
    n_dn = n_e - n_up
    z_zeros = _make_kfac_zero_hooks(pp, n_e, n_up, trunk_dtype, phys_dtype)

    def f_re_im_acts(q, zh):
        lp, acts = ref_log_psi_complex(
            q, rr, kv_u, kv_dn, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=trunk_dtype, phys_dtype=phys_dtype,
            z_hooks=zh, return_acts=True,
        )
        return (jnp.real(lp), jnp.imag(lp)), acts

    _, vjp_fn, acts = jax.vjp(f_re_im_acts, pp, z_zeros, has_aux=True)
    one = jnp.ones((), dtype=phys_dtype)
    zero = jnp.zeros((), dtype=phys_dtype)
    g_p_re, g_z_re = vjp_fn((one, zero))
    g_p_im, g_z_im = vjp_fn((zero, one))

    # Exact unbiased variational gradient contribution for this walker
    w_re = _const(2.0, phys_dtype) * jnp.real(de).astype(phys_dtype)
    w_im = _const(2.0, phys_dtype) * jnp.imag(de).astype(phys_dtype)
    g_var = jax.tree_util.tree_map(
        lambda gr, gi: w_re * gr.astype(phys_dtype) + w_im * gi.astype(phys_dtype),
        g_p_re, g_p_im,
    )
    # Exact uncentered squared score for diagonal Fisher on non-KFAC leaves
    f_sq = jax.tree_util.tree_map(
        lambda gr, gi: gr.astype(phys_dtype) ** 2 + gi.astype(phys_dtype) ** 2,
        g_p_re, g_p_im,
    )
    g_re_p = jax.tree_util.tree_map(lambda x: x.astype(phys_dtype), g_p_re)
    g_im_p = jax.tree_util.tree_map(lambda x: x.astype(phys_dtype), g_p_im)

    A_w = {}
    G_w = {}
    gz_re_w = {}
    gz_im_w = {}
    for wk, _ in _kfac_dense_pairs(pp):
        x = acts[wk].astype(phys_dtype)
        x_flat = x.reshape(-1, x.shape[-1])
        n_loc = x_flat.shape[0]
        ones_col = jnp.ones((n_loc, 1), dtype=phys_dtype)
        x_aug = jnp.concatenate([x_flat, ones_col], axis=-1)            # (n_loc, d_in + 1)
        A_w[wk] = (x_aug.T @ x_aug) / _const(float(n_loc), phys_dtype)

        gr = g_z_re[wk].astype(phys_dtype).reshape(n_loc, -1)
        gi = g_z_im[wk].astype(phys_dtype).reshape(n_loc, -1)
        # Scale G by n_loc (sum over locations) so Tr(A (x) G) matches exact Fisher scale
        G_w[wk] = (gr.T @ gr) + (gi.T @ gi)
        gz_re_w[wk] = jnp.mean(gr, axis=0)                              # (d_out,)
        gz_im_w[wk] = jnp.mean(gi, axis=0)                              # (d_out,)

    for ok, n_sig in _kfac_orbital_specs(n_up, n_dn):
        h_s = acts[ok].astype(phys_dtype)                               # (n_sig, d1)
        A_w[ok] = (h_s.T @ h_s) / _const(float(n_sig), phys_dtype)
        # g_z has shape (n_det, n_sig_elec, n_sig_orb)
        gr = g_z_re[ok].astype(phys_dtype)
        gi = g_z_im[ok].astype(phys_dtype)
        G_w[ok] = jnp.einsum("kij,kil->kjl", gr, gr) + jnp.einsum("kij,kil->kjl", gi, gi)
        gz_re_w[ok] = jnp.mean(gr, axis=1)                              # (n_det, n_sig_orb)
        gz_im_w[ok] = jnp.mean(gi, axis=1)                              # (n_det, n_sig_orb)

    return g_var, g_re_p, g_im_p, f_sq, A_w, G_w, gz_re_w, gz_im_w


def _kfac_solve_update(params, grad_mean, A_cur, G_cur, F_diag_cur, kfac_state,
                       damping=1e-3, cov_ema_decay=0.95, norm_constraint=1e-3,
                       lr=1.0, phys_dtype=None):
    """Apply EMA smoothing, factored Tikhonov damping, Cholesky KFAC solve, and KL trust region."""
    if phys_dtype is None:
        phys_dtype = params["w1_in"].dtype
    step = kfac_state["step"]
    # On step 0, initialize EMA directly from the first empirical estimate (no bias toward I)
    decay = jnp.where(step == 0, _const(0.0, phys_dtype), _const(cov_ema_decay, phys_dtype))
    one_m = _const(1.0, phys_dtype) - decay

    A_new = jax.tree_util.tree_map(lambda a0, a1: decay * a0 + one_m * a1, kfac_state["A"], A_cur)
    G_new = jax.tree_util.tree_map(lambda g0, g1: decay * g0 + one_m * g1, kfac_state["G"], G_cur)
    F_new = jax.tree_util.tree_map(lambda f0, f1: decay * f0 + one_m * f1, kfac_state["F_diag"], F_diag_cur)

    lam = _const(damping, phys_dtype)
    eps = _const(1e-12, phys_dtype)
    dp = {}
    handled = set()

    for wk, bk in _kfac_dense_pairs(params):
        A = A_new[wk]
        G = G_new[wk]
        dA, dG = A.shape[0], G.shape[0]
        trA = jnp.trace(A) / _const(float(dA), phys_dtype)
        trG = jnp.trace(G) / _const(float(dG), phys_dtype)
        pi = jnp.sqrt(jnp.maximum(trA, eps) / jnp.maximum(trG, eps))
        pi = jnp.clip(pi, _const(1e-2, phys_dtype), _const(1e2, phys_dtype))
        sqrt_lam = jnp.sqrt(lam)
        A_reg = A + (sqrt_lam * pi) * jnp.eye(dA, dtype=phys_dtype)
        G_reg = G + (sqrt_lam / pi) * jnp.eye(dG, dtype=phys_dtype)

        gw = grad_mean[wk].astype(phys_dtype)
        gb = grad_mean[bk].astype(phys_dtype)[None, :]
        g_aug = jnp.concatenate([gw, gb], axis=0)                       # (d_in + 1, d_out)
        tmp = jax.scipy.linalg.solve(A_reg, g_aug, assume_a="pos")
        upd_aug = jax.scipy.linalg.solve(G_reg, tmp.T, assume_a="pos").T
        dp[wk] = upd_aug[:-1, :]
        dp[bk] = upd_aug[-1, :]
        handled.add(wk)
        handled.add(bk)

    n_up_k = int(params["orb_up_re"].shape[1])
    n_dn_k = int(params["orb_dn_re"].shape[1])
    for ok, _ in _kfac_orbital_specs(n_up_k, n_dn_k):
        if ok not in A_new:
            continue
        A = A_new[ok]                                                   # (d1, d1)
        G_all = G_new[ok]                                               # (n_det, n_sig, n_sig)
        dA = A.shape[0]
        dG = G_all.shape[1]
        trA = jnp.trace(A) / _const(float(dA), phys_dtype)
        eyeA = jnp.eye(dA, dtype=phys_dtype)
        eyeG = jnp.eye(dG, dtype=phys_dtype)
        sqrt_lam = jnp.sqrt(lam)

        def solve_det(G_k, grad_k):
            # grad_k: (n_sig, d1) => upd_k = G_reg^{-1} @ grad_k @ A_reg^{-1}
            trG = jnp.trace(G_k) / _const(float(dG), phys_dtype)
            pi = jnp.clip(jnp.sqrt(jnp.maximum(trA, eps) / jnp.maximum(trG, eps)),
                          _const(1e-2, phys_dtype), _const(1e2, phys_dtype))
            A_reg = A + (sqrt_lam * pi) * eyeA
            G_reg = G_k + (sqrt_lam / pi) * eyeG
            tmp = jax.scipy.linalg.solve(G_reg, grad_k, assume_a="pos")
            return jax.scipy.linalg.solve(A_reg, tmp.T, assume_a="pos").T

        dp[ok] = jax.vmap(solve_det)(G_all, grad_mean[ok].astype(phys_dtype))
        handled.add(ok)

    # Exact centered diagonal Fisher for remaining small scalars / vectors / envelopes
    for k in params.keys():
        if k not in handled:
            dp[k] = grad_mean[k].astype(phys_dtype) / (jnp.maximum(F_new[k], _const(0.0, phys_dtype)) + lam)

    # KL trust-region norm constraint (Martens & Grosse / FermiNet / DeepSolid):
    # lr^2 * g^T dp <= norm_constraint
    sq_norm = sum(
        jnp.sum(grad_mean[k].astype(phys_dtype) * dp[k])
        for k in params.keys()
    )
    sq_norm = jnp.maximum(sq_norm, _const(0.0, phys_dtype))
    lr_sq = jnp.asarray(lr, dtype=phys_dtype) ** 2
    tr_scale = jnp.minimum(
        _const(1.0, phys_dtype),
        jnp.sqrt(_const(norm_constraint, phys_dtype) / (lr_sq * sq_norm + eps)),
    )
    dp = jax.tree_util.tree_map(lambda d: (d * tr_scale).astype(phys_dtype), dp)
    new_state = {
        "vel": kfac_state["vel"],
        "A": A_new,
        "G": G_new,
        "F_diag": F_new,
        "step": step + jnp.int32(1),
    }
    return dp, new_state, tr_scale, sq_norm
