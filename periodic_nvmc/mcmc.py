"""Periodic Metropolis-Hastings MCMC kernels, walker initialization, and coupling guards."""

import warnings

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .config import MCMC_PROPOSALS, REAL, _const
from .ewald import _lattice_tensors, wrap_positions


def init_walkers(key, n_twists, n_walkers, n_e, L, atoms, charges=None, dtype=REAL):
    """Initialize periodic walkers; supports arbitrary 3x3 L and heteronuclear Z_I allocation."""
    L_mat, _, L_inv_T, _, _ = _lattice_tensors(L, dtype)
    w_list = []
    if atoms is not None:
        atoms_d = jnp.asarray(atoms, dtype=dtype)
        n_a = atoms_d.shape[0]
        if charges is None and n_a == n_e:
            # Exact legacy H-chain initialization
            centers = atoms_d
            sigmas = jnp.full((n_e, 1), 0.35, dtype=dtype)
        else:
            z_np = np.ones((n_a,), dtype=np.float64) if charges is None else np.asarray(charges, dtype=np.float64)
            counts = np.maximum(0, np.round(z_np).astype(int))
            diff = int(n_e - np.sum(counts))
            if diff != 0:
                order = np.argsort(-z_np)
                for idx in range(abs(diff)):
                    a_idx = int(order[idx % n_a])
                    counts[a_idx] = max(0, counts[a_idx] + (1 if diff > 0 else -1))
            # Distribute spin-up and spin-down electrons evenly across every atom
            up_idx, dn_idx = [], []
            for a_idx, cnt in enumerate(counts):
                for c in range(int(cnt)):
                    if len(up_idx) <= len(dn_idx):
                        up_idx.append(a_idx)
                    else:
                        dn_idx.append(a_idx)
            assign = np.array((up_idx + dn_idx)[:n_e], dtype=np.int32)
            centers = atoms_d[assign]
            z_assign = jnp.asarray(z_np[assign], dtype=dtype)
            sigmas = (_const(0.35, dtype) / jnp.sqrt(jnp.maximum(z_assign, _const(1.0, dtype))))[:, None]
    else:
        centers = None
        sigmas = None

    for _ in range(n_twists):
        key, kw = jax.random.split(key)
        if atoms is None:
            s_rand = jax.random.uniform(kw, (n_walkers, n_e, 3), dtype=dtype)
            rw = s_rand @ L_mat.T
        else:
            raw = (jnp.broadcast_to(centers[None, :, :], (n_walkers, n_e, 3))
                   + sigmas[None, :, :] * jax.random.normal(kw, (n_walkers, n_e, 3), dtype=dtype))
            rw = wrap_positions(raw, L_mat)
        w_list.append(rw)
    return jnp.stack(w_list, axis=0), key


def _resolve_mcmc_proposal(proposal, atoms, charges=None, aniso_z_thresh=1.5, aniso_rc=None):
    """Resolve MCMC proposal mode and heavy-atom geometry parameters.

    Returns ``(resolved_mode, heavy_atoms_np_or_None, rc_float_or_None, z_max_float)``.
    ``proposal="auto"`` activates ``core_valence_aniso`` on multi-shell all-electron
    systems (``Z_max >= 2.5``, e.g. Li, Be, C, Si) and stays ``isotropic`` on HEG / H.
    """
    if proposal not in MCMC_PROPOSALS:
        raise ValueError(f"mcmc_proposal must be one of {MCMC_PROPOSALS}, got {proposal!r}")
    if atoms is None:
        return "isotropic", None, None, 0.0

    atoms_np = np.asarray(atoms, dtype=np.float64)
    z_np = (np.ones((atoms_np.shape[0],), dtype=np.float64)
            if charges is None else np.asarray(charges, dtype=np.float64).reshape(-1))
    z_max = float(np.max(z_np)) if z_np.size > 0 else 0.0

    if proposal == "auto":
        resolved = "core_valence_aniso" if z_max >= 2.5 else "isotropic"
    else:
        resolved = proposal

    if resolved == "isotropic":
        return "isotropic", None, None, z_max

    heavy_mask = z_np >= float(aniso_z_thresh)
    if np.any(heavy_mask):
        heavy_atoms = atoms_np[heavy_mask]
        z_heavy_mean = float(np.mean(z_np[heavy_mask]))
    else:
        heavy_atoms = atoms_np
        z_heavy_mean = max(float(np.mean(z_np)), 1.0)
    rc_val = (2.25 / z_heavy_mean) if aniso_rc is None else float(aniso_rc)
    if rc_val <= 0.0:
        raise ValueError(f"aniso_rc must be positive, got {rc_val!r}")
    return "core_valence_aniso", heavy_atoms, rc_val, z_max


def _check_coupling_guard(atoms, charges, optimizer, resolved_proposal,
                          spring_epochs=1, n_chunks=1, coupling_guard=True):
    """Warn on known destructive sampler-optimizer coupling mismatches on heavy-atom solids."""
    if not coupling_guard or atoms is None:
        return
    atoms_np = np.asarray(atoms, dtype=np.float64)
    z_np = (np.ones((atoms_np.shape[0],), dtype=np.float64)
            if charges is None else np.asarray(charges, dtype=np.float64).reshape(-1))
    z_max = float(np.max(z_np)) if z_np.size > 0 else 0.0
    if z_max < 2.5:
        return

    if optimizer in ("minsr", "streaming_cgsr") and resolved_proposal == "isotropic":
        warnings.warn(
            f"Uncoupled heavy-atom VMC configuration detected (Z_max={z_max:.1f}): "
            f"exact natural gradient ({optimizer!r}) paired with 'isotropic' MCMC amplifies "
            f"core-valence walker-lag bias because core electrons lock step size while "
            f"high-fidelity SR updates outpace valence relaxation. Use "
            f"mcmc_proposal='core_valence_aniso' or 'auto' (or make_coupled_vmc_step), "
            f"or pass coupling_guard=False to silence intentionally.",
            RuntimeWarning,
            stacklevel=3,
        )
    elif optimizer == "streaming_spring" and int(spring_epochs) == 1 and int(n_chunks) > 1:
        warnings.warn(
            f"Single-epoch streaming_spring across {int(n_chunks)} micro-batches on a "
            f"heavy-atom system (Z_max={z_max:.1f}) introduces Block-Kaczmarz non-commutativity "
            f"spectral distortion and negative top-mode transfer. Set spring_epochs>=3 with "
            f"spring_shuffle=True, or switch to minsr/streaming_cgsr coupled with "
            f"mcmc_proposal='core_valence_aniso' (or make_coupled_vmc_step).",
            RuntimeWarning,
            stacklevel=3,
        )


def make_mcmc_fn(log_psi_single_twist, L, n_walkers, mcmc_steps, dtype=REAL, micro_batch=None,
                 proposal="isotropic", atoms=None, charges=None,
                 aniso_ratio=3.2, aniso_rc=None, aniso_z_thresh=1.5,
                 adapt_step_size=True, adapt_factor=1.02):
    """Micro-batched Metropolis-Hastings MCMC kernel supporting arbitrary 3x3 lattice L.

    Supports ``proposal="isotropic"`` (standard uniform Gaussian all-electron moves),
    ``proposal="core_valence_aniso"`` (distance-conditioned state-dependent Gaussian width
    ``sigma_i(r_i) = ss * [1 + (aniso_ratio - 1) * tanh((d_heavy(r_i) / r_c)^2)]`` with
    exact Metropolis-Hastings reverse-proposal log-ratio preserving detailed balance),
    and ``proposal="auto"`` (activates ``core_valence_aniso`` automatically when
    ``atoms`` contains heavy nuclei with ``Z >= 2.5``).
    """
    dt = jnp.dtype(dtype)
    L_mat, L_inv, L_inv_T, _, _ = _lattice_tensors(L, dt)
    resolved_prop, heavy_atoms_np, rc_val, _ = _resolve_mcmc_proposal(
        proposal, atoms, charges=charges, aniso_z_thresh=aniso_z_thresh, aniso_rc=aniso_rc
    )
    use_aniso = (resolved_prop == "core_valence_aniso") and (float(aniso_ratio) != 1.0)
    if float(aniso_ratio) < 1.0:
        raise ValueError(f"aniso_ratio must be >= 1.0, got {aniso_ratio!r}")
    if float(adapt_factor) <= 1.0:
        raise ValueError(f"adapt_factor must be > 1.0, got {adapt_factor!r}")
    af = float(adapt_factor)
    af_up = _const(af, dt)
    af_dn = _const(0.98 if abs(af - 1.02) < 1e-12 else (1.0 / af), dt)
    if use_aniso:
        heavy_atoms_d = jnp.asarray(heavy_atoms_np, dtype=dt)
        ratio_m1 = _const(float(aniso_ratio) - 1.0, dt)
        inv_rc_sq = _const(1.0 / (rc_val * rc_val), dt)
        # Shortest perpendicular distance between parallel Bravais lattice planes
        h_min = float(1.0 / np.max(np.linalg.norm(np.asarray(L_inv, dtype=np.float64), axis=-1)))
        ss_max_aniso = _const(max(1e-3, 0.25 * h_min / float(aniso_ratio)), dt)
        ss_min_aniso = _const(1e-4, dt)

        def _sigma_per_electron(r_batch, ss_val):
            dr = r_batch[:, :, None, :] - heavy_atoms_d[None, None, :, :]
            s = dr @ L_inv_T
            s = s - jnp.round(s)
            d_cart = s @ L_mat.T
            d_sq_min = jnp.min(jnp.sum(d_cart ** 2, axis=-1), axis=-1)
            return ss_val * (_const(1.0, dt) + ratio_m1 * jnp.tanh(d_sq_min * inv_rc_sq))

    m = n_walkers if (micro_batch is None or int(micro_batch) >= n_walkers) else int(micro_batch)
    if n_walkers % m != 0:
        for cand in range(m, 0, -1):
            if n_walkers % cand == 0:
                m = cand
                break
    n_mc_chunks = n_walkers // m

    def mcmc_twist(p, r_w, kv, ss, k_tw):
        def log_prob(rr):
            return _const(2.0, dt) * jnp.real(log_psi_single_twist(p, rr, kv)).astype(dt)

        def eval_lp_batch(r_batch):
            if n_mc_chunks == 1:
                return jax.vmap(log_prob)(r_batch)
            rc = r_batch.reshape(n_mc_chunks, m, r_batch.shape[1], 3)
            _, lpc = lax.scan(lambda _, rb: (None, jax.vmap(log_prob)(rb)), None, rc)
            return lpc.reshape(n_walkers)

        def one_mcmc(c, _):
            r_c, lp_c, k_c = c
            k_c, k1, k2 = jax.random.split(k_c, 3)
            z = jax.random.normal(k1, r_c.shape, dtype=dt)
            if use_aniso:
                sig_c = _sigma_per_electron(r_c, ss)
                delta = sig_c[:, :, None] * z
                prop = wrap_positions(r_c + delta, L_mat)
                sig_p = _sigma_per_electron(prop, ss)
                delta_sq = jnp.sum(delta ** 2, axis=-1)
                z_sq = jnp.sum(z ** 2, axis=-1)
                # Exact MH Hastings log-ratio: log q(r_c | prop) - log q(prop | r_c)
                log_q_ratio = jnp.sum(
                    _const(-3.0, dt) * jnp.log(sig_p / sig_c)
                    - _const(0.5, dt) * delta_sq / (sig_p ** 2)
                    + _const(0.5, dt) * z_sq,
                    axis=-1,
                )
                lp_p = eval_lp_batch(prop)
                log_alpha = (lp_p - lp_c) + log_q_ratio
            else:
                prop = wrap_positions(r_c + ss * z, L_mat)
                lp_p = eval_lp_batch(prop)
                log_alpha = lp_p - lp_c
            acc = jnp.log(jax.random.uniform(k2, (n_walkers,), dtype=dt)) < log_alpha
            return (jnp.where(acc[:, None, None], prop, r_c), jnp.where(acc, lp_p, lp_c), k_c), jnp.mean(acc)

        lp0 = eval_lp_batch(r_w)
        (r_out, _, _), accs = lax.scan(one_mcmc, (r_w, lp0, k_tw), None, length=mcmc_steps)
        mean_acc = jnp.mean(accs)
        if adapt_step_size:
            ss_next = jnp.where(mean_acc > 0.55, ss * af_up, jnp.where(mean_acc < 0.45, ss * af_dn, ss))
            if use_aniso:
                ss_next = jnp.clip(ss_next, ss_min_aniso, ss_max_aniso)
        else:
            ss_next = ss
        return r_out, ss_next, mean_acc

    return mcmc_twist
