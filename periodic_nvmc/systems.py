"""System builders for 3D HEG, 1D H-chain, general crystals, and Rock-Salt LiH."""

import math

import numpy as np

import jax
import jax.numpy as jnp

from .ansatz import init_ref_params
from .config import ENVELOPE_TYPES, resolve_dtypes
from .ewald import as_lattice_matrix_np, build_ewald_params, get_closed_shell_kvecs
from .mcmc import init_walkers


def _resolve_n_up(n_e, n_up, label):
    n_e = int(n_e)
    if n_up is None:
        if n_e % 2 != 0:
            raise ValueError(f"Odd total electron count {n_e} for {label}; please specify n_up explicitly")
        return n_e // 2
    n_up = int(n_up)
    if not (0 <= n_up <= n_e):
        raise ValueError(f"n_up={n_up} must satisfy 0 <= n_up <= n_e={n_e} for {label}")
    return n_up


def make_heg_spec(n_e, n_walkers, n_twists=1, seed=101, dtype="float64",
                  d1=24, d2=12, n_det=4, mcmc_steps=6, twists=None, r_s=2.0,
                  n_real=None, n_rec=None, n_layers=2, spin_split=False,
                  n_up=None, heg_trans_inv=True):
    n_e = int(n_e)
    n_up = _resolve_n_up(n_e, n_up, "HEG")
    n_dn = n_e - n_up
    mode_name, trunk_dt, phys_dt = resolve_dtypes(dtype)
    L_val = ((4.0 * math.pi * n_e / 3.0) ** (1.0 / 3.0)) * r_s
    L_d = np.array([L_val, L_val, L_val], dtype=np.float64)
    if twists is None:
        n_tw = int(n_twists)
        if n_tw < 1:
            raise ValueError(f"n_twists must be >= 1, got {n_twists!r}")
        if n_tw == 1:
            twists = np.array([[0.13, 0.21, 0.07]], dtype=np.float64)
        else:
            rng_tw = np.random.default_rng(int(seed) + 777)
            twists = rng_tw.uniform(-0.5, 0.5, size=(n_tw, 3))
            twists[0] = [0.13, 0.21, 0.07]
    twists = np.asarray(twists, dtype=np.float64)
    ew = build_ewald_params(L_d, n_real=n_real, n_rec=n_rec, dtype=phys_dt, atoms=None)
    kvecs_up_list = [get_closed_shell_kvecs(n_up, L_d, twist_frac=tw, dtype=phys_dt) for tw in twists]
    kvecs_dn_list = [get_closed_shell_kvecs(n_dn, L_d, twist_frac=tw, dtype=phys_dt) for tw in twists]
    kvecs_up_arr = jnp.stack(kvecs_up_list, axis=0)
    kvecs_dn_arr = jnp.stack(kvecs_dn_list, axis=0)
    params = init_ref_params(
        jax.random.PRNGKey(seed), n_e, n_up, d1=d1, d2=d2, n_det=n_det,
        has_atoms=False, dtype=phys_dt, n_layers=n_layers, spin_split=spin_split,
        heg_trans_inv=heg_trans_inv,
    )
    walkers, _ = init_walkers(
        jax.random.PRNGKey(seed + 9000), len(twists), n_walkers, n_e,
        ew["L"], None, dtype=phys_dt,
    )
    return {
        "name": f"HEG-{n_e}e", "n_e": n_e, "n_up": n_up, "n_dn": n_dn,
        "spin_polarized": bool(n_up != n_dn), "n_det": n_det,
        "n_layers": n_layers, "d1": d1, "d2": d2, "spin_split": bool(spin_split),
        "heg_trans_inv": bool(heg_trans_inv),
        "n_walkers": n_walkers, "n_twists": len(twists), "mcmc_steps": mcmc_steps,
        "L_diag": L_d, "L_mat": np.diag(L_d), "r_s": r_s,
        "atoms": None, "charges": None, "ewald": ew,
        "kvecs_list": kvecs_up_list, "kvecs_arr": kvecs_up_arr,
        "kvecs_up_list": kvecs_up_list, "kvecs_dn_list": kvecs_dn_list,
        "kvecs_up_arr": kvecs_up_arr, "kvecs_dn_arr": kvecs_dn_arr,
        "params": params, "walkers": walkers, "seed": seed,
        "mode": mode_name,
        "dtype": str(jnp.dtype(phys_dt).name),
        "trunk_dtype": str(jnp.dtype(trunk_dt).name),
        "phys_dtype": str(jnp.dtype(phys_dt).name),
    }


def make_hchain_spec(n_e, n_walkers, n_twists=1, seed=112, dtype="float64",
                     d1=24, d2=12, n_det=4, mcmc_steps=6, twists=None, spacing=1.8,
                     L_perp=12.0, n_real=None, n_rec=None, n_layers=2, spin_split=False,
                     n_up=None, envelope_type="per_orbital"):
    if envelope_type not in ENVELOPE_TYPES:
        raise ValueError(f"envelope_type must be one of {ENVELOPE_TYPES}, got {envelope_type!r}")
    n_e = int(n_e)
    n_up = _resolve_n_up(n_e, n_up, "H-chain")
    n_dn = n_e - n_up
    mode_name, trunk_dt, phys_dt = resolve_dtypes(dtype)
    L_d = np.array([n_e * spacing, L_perp, L_perp], dtype=np.float64)
    atoms = jnp.array([[i * spacing, 0.0, 0.0] for i in range(n_e)], dtype=phys_dt)
    if twists is None:
        n_tw = int(n_twists)
        if n_tw < 1:
            raise ValueError(f"n_twists must be >= 1, got {n_twists!r}")
        if n_tw == 1:
            twists = np.array([[0.17, 0.0, 0.0]], dtype=np.float64)
        else:
            kx = (np.arange(n_tw, dtype=np.float64) + 0.5) / n_tw - 0.5
            twists = np.stack([kx, np.zeros(n_tw, dtype=np.float64), np.zeros(n_tw, dtype=np.float64)], axis=-1)
    twists = np.asarray(twists, dtype=np.float64)
    ew = build_ewald_params(L_d, n_real=n_real, n_rec=n_rec, dtype=phys_dt, atoms=atoms, charges=None)
    kvecs_up_list = [get_closed_shell_kvecs(n_up, L_d, twist_frac=tw, dtype=phys_dt) for tw in twists]
    kvecs_dn_list = [get_closed_shell_kvecs(n_dn, L_d, twist_frac=tw, dtype=phys_dt) for tw in twists]
    kvecs_up_arr = jnp.stack(kvecs_up_list, axis=0)
    kvecs_dn_arr = jnp.stack(kvecs_dn_list, axis=0)
    params = init_ref_params(
        jax.random.PRNGKey(seed), n_e, n_up, d1=d1, d2=d2, n_det=n_det,
        has_atoms=True, dtype=phys_dt, n_layers=n_layers, spin_split=spin_split,
        has_z_feature=False, envelope_type=envelope_type, n_atoms=n_e, atom_charges=None,
    )
    walkers, _ = init_walkers(
        jax.random.PRNGKey(seed + 9000), len(twists), n_walkers, n_e,
        ew["L"], atoms, charges=None, dtype=phys_dt,
    )
    return {
        "name": f"H-chain-{n_e}e", "n_e": n_e, "n_up": n_up, "n_dn": n_dn,
        "spin_polarized": bool(n_up != n_dn), "n_det": n_det,
        "n_layers": n_layers, "d1": d1, "d2": d2, "spin_split": bool(spin_split),
        "envelope_type": envelope_type,
        "n_walkers": n_walkers, "n_twists": len(twists), "mcmc_steps": mcmc_steps,
        "L_diag": L_d, "L_mat": np.diag(L_d), "spacing": spacing,
        "atoms": atoms, "charges": None, "ewald": ew,
        "kvecs_list": kvecs_up_list, "kvecs_arr": kvecs_up_arr,
        "kvecs_up_list": kvecs_up_list, "kvecs_dn_list": kvecs_dn_list,
        "kvecs_up_arr": kvecs_up_arr, "kvecs_dn_arr": kvecs_dn_arr,
        "params": params, "walkers": walkers, "seed": seed,
        "mode": mode_name,
        "dtype": str(jnp.dtype(phys_dt).name),
        "trunk_dtype": str(jnp.dtype(trunk_dt).name),
        "phys_dtype": str(jnp.dtype(phys_dt).name),
    }


def make_crystal_spec(name, lattice, atoms, charges, n_walkers, n_up=None,
                      seed=201, dtype="mixed_fp32", d1=256, d2=32, n_det=16,
                      n_layers=4, spin_split=True, has_z_feature=True,
                      mcmc_steps=10, twists=None, n_real=None, n_rec=None,
                      envelope_type="per_orbital"):
    """Build a general periodic crystal spec with arbitrary 3x3 lattice, Z_I, and spin polarization."""
    if envelope_type not in ENVELOPE_TYPES:
        raise ValueError(f"envelope_type must be one of {ENVELOPE_TYPES}, got {envelope_type!r}")
    mode_name, trunk_dt, phys_dt = resolve_dtypes(dtype)
    L_mat = as_lattice_matrix_np(lattice)
    atoms_np = np.asarray(atoms, dtype=np.float64)
    charges_np = np.asarray(charges, dtype=np.float64)
    if atoms_np.ndim != 2 or atoms_np.shape[1] != 3:
        raise ValueError(f"atoms must have shape (N_ion, 3), got {atoms_np.shape}")
    if charges_np.shape != (atoms_np.shape[0],):
        raise ValueError(f"charges shape {charges_np.shape} != ({atoms_np.shape[0]},)")

    n_e = int(round(float(np.sum(charges_np))))
    n_up = _resolve_n_up(n_e, n_up, name)
    n_dn = n_e - n_up

    if twists is None:
        twists = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    twists = np.asarray(twists, dtype=np.float64)

    atoms_j = jnp.array(atoms_np, dtype=phys_dt)
    charges_j = jnp.array(charges_np, dtype=phys_dt)
    ew = build_ewald_params(
        L_mat, n_real=n_real, n_rec=n_rec, dtype=phys_dt,
        atoms=atoms_np, charges=charges_np,
    )
    kvecs_up_list = [get_closed_shell_kvecs(n_up, L_mat, twist_frac=tw, dtype=phys_dt) for tw in twists]
    kvecs_dn_list = [get_closed_shell_kvecs(n_dn, L_mat, twist_frac=tw, dtype=phys_dt) for tw in twists]
    kvecs_up_arr = jnp.stack(kvecs_up_list, axis=0)
    kvecs_dn_arr = jnp.stack(kvecs_dn_list, axis=0)

    params = init_ref_params(
        jax.random.PRNGKey(seed), n_e, n_up, d1=d1, d2=d2, n_det=n_det,
        has_atoms=True, dtype=phys_dt, n_layers=n_layers,
        spin_split=spin_split, has_z_feature=has_z_feature,
        envelope_type=envelope_type, n_atoms=atoms_np.shape[0], atom_charges=charges_np,
    )
    walkers, _ = init_walkers(
        jax.random.PRNGKey(seed + 9000), len(twists), n_walkers, n_e,
        ew["L_mat"], atoms_j, charges=charges_j, dtype=phys_dt,
    )
    return {
        "name": name, "n_e": n_e, "n_up": n_up, "n_dn": n_dn,
        "spin_polarized": bool(n_up != n_dn), "n_det": n_det,
        "n_layers": n_layers, "d1": d1, "d2": d2, "spin_split": bool(spin_split),
        "envelope_type": envelope_type,
        "n_walkers": n_walkers, "n_twists": len(twists), "mcmc_steps": mcmc_steps,
        "L_mat": L_mat, "L_diag": np.diag(L_mat) if np.allclose(L_mat, np.diag(np.diag(L_mat))) else None,
        "atoms": atoms_j, "charges": charges_j, "ewald": ew,
        "kvecs_list": kvecs_up_list, "kvecs_arr": kvecs_up_arr,
        "kvecs_up_list": kvecs_up_list, "kvecs_dn_list": kvecs_dn_list,
        "kvecs_up_arr": kvecs_up_arr, "kvecs_dn_arr": kvecs_dn_arr,
        "params": params, "walkers": walkers, "seed": seed,
        "mode": mode_name,
        "dtype": str(jnp.dtype(phys_dt).name),
        "trunk_dtype": str(jnp.dtype(trunk_dt).name),
        "phys_dtype": str(jnp.dtype(phys_dt).name),
    }


def make_lih_spec(supercell=(2, 2, 2), a_bohr=7.674, cell_type="primitive",
                  n_walkers=64, seed=301, dtype="mixed_fp32",
                  d1=256, d2=32, n_det=16, n_layers=4, spin_split=True,
                  mcmc_steps=10, twists=None, n_real=None, n_rec=None,
                  n_up=None, envelope_type="per_orbital"):
    """Build Rock-Salt (B1) LiH crystal supercell (Z_Li=3, Z_H=1; 4 electrons/formula unit)."""
    sx, sy, sz = (int(supercell[0]), int(supercell[1]), int(supercell[2]))
    a = float(a_bohr)
    if cell_type == "primitive":
        L_prim = 0.5 * a * np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ], dtype=np.float64)
        basis_frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64)
        basis_z = np.array([3.0, 1.0], dtype=np.float64)
    elif cell_type == "conventional":
        L_prim = a * np.eye(3, dtype=np.float64)
        basis_frac = np.array([
            [0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5],
        ], dtype=np.float64)
        basis_z = np.array([3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    else:
        raise ValueError(f"cell_type must be 'primitive' or 'conventional', got {cell_type!r}")

    L_super = L_prim @ np.diag([sx, sy, sz])
    atoms_list = []
    z_list = []
    for ix in range(sx):
        for iy in range(sy):
            for iz in range(sz):
                shift = np.array([ix, iy, iz], dtype=np.float64)
                for bf, zv in zip(basis_frac, basis_z):
                    r_cart = (bf + shift) @ L_prim.T
                    atoms_list.append(r_cart)
                    z_list.append(zv)
    atoms_np = np.asarray(atoms_list, dtype=np.float64)
    charges_np = np.asarray(z_list, dtype=np.float64)
    n_e = int(round(float(np.sum(charges_np))))
    tag = "prim" if cell_type == "primitive" else "conv"
    name = f"LiH-{tag}-{sx}x{sy}x{sz}-{n_e}e"
    spec = make_crystal_spec(
        name=name, lattice=L_super, atoms=atoms_np, charges=charges_np,
        n_walkers=n_walkers, n_up=n_up, seed=seed, dtype=dtype,
        d1=d1, d2=d2, n_det=n_det, n_layers=n_layers, spin_split=spin_split,
        has_z_feature=True, mcmc_steps=mcmc_steps, twists=twists,
        n_real=n_real, n_rec=n_rec, envelope_type=envelope_type,
    )
    spec["a_bohr"] = a
    spec["cell_type"] = cell_type
    spec["supercell"] = (sx, sy, sz)
    spec["n_formula_units"] = n_e // 4
    return spec
