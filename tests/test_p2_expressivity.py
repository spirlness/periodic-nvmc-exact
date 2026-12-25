"""Unit tests for P2 expressivity upgrades and modular package decomposition."""

from __future__ import annotations

import importlib
import pathlib
import unittest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from periodic_nvmc import (
    ENVELOPE_TYPES,
    analytical_ke,
    fast_crystal_potential_energy,
    init_carry,
    init_sharded_carry,
    make_burnin_fn,
    make_crystal_spec,
    make_energy_fn,
    make_hchain_spec,
    make_heg_spec,
    make_lih_spec,
    make_operator_step,
    make_sharded_vmc_step,
    make_vmc_step,
    ref_log_psi_complex,
)

try:
    import pytest as _pytest
    _slow = _pytest.mark.slow
except ImportError:
    def _slow(fn):
        return fn


def _autodiff_ke(params, r, kv_u, kv_d, L_mat, n_up, atoms, charges):
    def lp_re(x):
        return jnp.real(
            ref_log_psi_complex(
                params, x.reshape(-1, 3), kv_u, kv_d, L_mat, n_up,
                atoms=atoms, charges=charges,
                trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            )
        )

    def lp_im(x):
        return jnp.imag(
            ref_log_psi_complex(
                params, x.reshape(-1, 3), kv_u, kv_d, L_mat, n_up,
                atoms=atoms, charges=charges,
                trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            )
        )

    xf = r.reshape(-1)
    g_re = jax.grad(lp_re)(xf)
    g_im = jax.grad(lp_im)(xf)
    h_re = jnp.trace(jax.hessian(lp_re)(xf))
    h_im = jnp.trace(jax.hessian(lp_im)(xf))
    return -0.5 * ((h_re + 1j * h_im) + jnp.sum((g_re + 1j * g_im) ** 2))


def _triclinic_polarized_spec(n_walkers=8, twists=None, dtype="float64", envelope_type="per_orbital"):
    L_tri = np.array([[6.4, 1.1, 0.5], [0.0, 5.8, -0.8], [0.0, 0.0, 6.7]], dtype=np.float64)
    ions = np.array([[0.10, 0.15, 0.20], [0.60, 0.55, 0.65]], dtype=np.float64) @ L_tri.T
    charges = np.array([3.0, 2.0], dtype=np.float64)  # n_e = 5
    return make_crystal_spec(
        name="TriPol-5e", lattice=L_tri, atoms=ions, charges=charges,
        n_walkers=n_walkers, n_up=3, seed=405, dtype=dtype,
        d1=12, d2=6, n_det=2, n_layers=2, spin_split=True, has_z_feature=True,
        mcmc_steps=0, twists=twists, envelope_type=envelope_type,
    )


class TestP2Expressivity(unittest.TestCase):
    def test_heg_continuous_translation_equivariance_and_ke_parity(self):
        heg = make_heg_spec(6, n_walkers=4, seed=101, dtype="float64", d1=16, d2=8, n_det=2, n_layers=2)
        self.assertTrue(heg["heg_trans_inv"])
        self.assertEqual(heg["params"]["w1_in"].shape[0], 2)

        r0 = heg["walkers"][0, 0]
        kv_u = heg["kvecs_up_arr"][0]
        kv_d = heg["kvecs_dn_arr"][0]
        L_mat = jnp.array(heg["L_mat"], dtype=jnp.float64)
        shift = jnp.array([0.37, -1.19, 2.41], dtype=jnp.float64)
        r_sh = r0 + shift[None, :]

        lp0 = ref_log_psi_complex(heg["params"], r0, kv_u, kv_d, L_mat, heg["n_up"], atoms=None)
        lp1 = ref_log_psi_complex(heg["params"], r_sh, kv_u, kv_d, L_mat, heg["n_up"], atoms=None)
        K_tot = jnp.sum(kv_u, axis=0) + jnp.sum(kv_d, axis=0)
        expected_phase = jnp.exp(1j * jnp.dot(K_tot, shift))
        self.assertLess(float(jnp.abs(jnp.exp(lp1 - lp0) - expected_phase)), 1e-12)

        el_fn, _, _ = make_energy_fn(heg)
        e0 = el_fn(heg["params"], r0[None, ...], kv_u[None, ...], kv_d[None, ...])[0]
        e1 = el_fn(heg["params"], r_sh[None, ...], kv_u[None, ...], kv_d[None, ...])[0]
        self.assertLess(float(jnp.abs(e1 - e0) / jnp.maximum(jnp.abs(e0), 1.0)), 1e-12)

        ke_ref = _autodiff_ke(heg["params"], r0, kv_u, kv_d, L_mat, heg["n_up"], None, None)
        for strat in ("left_tiled", "unblocked"):
            ke_val = analytical_ke(
                heg["params"], r0, kv_u, kv_d, L_mat, heg["n_up"],
                atoms=None, trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
                bloch_strategy=strat,
            )
            rel = float(jnp.abs(ke_val - ke_ref) / jnp.maximum(jnp.abs(ke_ref), 1.0))
            self.assertLess(rel, 1e-12, msg=f"HEG trans-inv KE parity failed for {strat}: {rel}")

        # Legacy cell-anchored 6-channel HEG still works and matches autodiff
        heg_leg = make_heg_spec(
            6, n_walkers=4, seed=101, dtype="float64", d1=16, d2=8, n_det=2, n_layers=2,
            heg_trans_inv=False,
        )
        self.assertEqual(heg_leg["params"]["w1_in"].shape[0], 6)
        ke_leg_ref = _autodiff_ke(
            heg_leg["params"], r0, heg_leg["kvecs_up_arr"][0], heg_leg["kvecs_dn_arr"][0],
            L_mat, heg_leg["n_up"], None, None,
        )
        ke_leg = analytical_ke(
            heg_leg["params"], r0, heg_leg["kvecs_up_arr"][0], heg_leg["kvecs_dn_arr"][0],
            L_mat, heg_leg["n_up"], atoms=None, trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
        )
        self.assertLess(float(jnp.abs(ke_leg - ke_leg_ref) / jnp.maximum(jnp.abs(ke_leg_ref), 1.0)), 1e-12)

    def test_per_orbital_envelope_symmetries_autodiff_and_nodal_expressivity(self):
        from periodic_nvmc.core import ref_build_bloch_matrices, ref_compute_h1

        self.assertEqual(ENVELOPE_TYPES, ("per_orbital", "shared"))
        s64 = make_lih_spec(
            supercell=(2, 1, 1), cell_type="primitive", n_walkers=4,
            seed=101, dtype="float64", d1=16, d2=8, n_det=2, n_layers=2,
            twists=[(0.25, 0.125, -0.125)],
        )
        smix = make_lih_spec(
            supercell=(2, 1, 1), cell_type="primitive", n_walkers=4,
            seed=101, dtype="mixed_fp32", d1=16, d2=8, n_det=2, n_layers=2,
            twists=[(0.25, 0.125, -0.125)],
        )
        p = s64["params"]
        self.assertEqual(s64["envelope_type"], "per_orbital")
        self.assertNotIn("env_scale", p)
        for k in ("env_pi_up", "env_sigma_up", "env_pi_dn", "env_sigma_dn"):
            self.assertIn(k, p)

        r0 = s64["walkers"][0, 0]
        kv = s64["kvecs_up_arr"][0]
        L_mat = jnp.array(s64["L_mat"], dtype=jnp.float64)
        kw = dict(atoms=s64["atoms"], charges=s64["charges"], trunk_dtype=jnp.float64, phys_dtype=jnp.float64)
        lp0 = ref_log_psi_complex(p, r0, kv, kv, L_mat, s64["n_up"], **kw)

        # Antisymmetry
        r_sw = r0.at[0].set(r0[1]).at[1].set(r0[0])
        lp_sw = ref_log_psi_complex(p, r_sw, kv, kv, L_mat, s64["n_up"], **kw)
        self.assertLess(float(jnp.abs(jnp.exp(lp_sw - lp0) + 1.0)), 1e-12)

        # Bloch periodicity
        k_tw = kv[0]
        for ax in range(3):
            r_sh = r0.at[0].add(L_mat[:, ax])
            lp_sh = ref_log_psi_complex(p, r_sh, kv, kv, L_mat, s64["n_up"], **kw)
            self.assertLess(float(jnp.abs(jnp.exp(lp_sh - lp0) - jnp.exp(1j * jnp.dot(k_tw, L_mat[:, ax])))), 1e-12)

        # Bounded Li Z=3 Kato cusp
        li_pos = s64["atoms"][0]
        r_near = r0.at[0].set(li_pos + jnp.array([1e-3, 0.0, 0.0], dtype=jnp.float64))
        ke_near = analytical_ke(p, r_near, kv, kv, L_mat, s64["n_up"], **kw)
        pe_near = fast_crystal_potential_energy(r_near, s64["atoms"], s64["ewald"], charges=s64["charges"])
        self.assertLess(abs(float(jnp.real(ke_near + pe_near))), 200.0)

        # Forward Laplacian parity for left_tiled (scan/noscan) and unblocked
        ke_ref = _autodiff_ke(p, r0, kv, kv, L_mat, s64["n_up"], s64["atoms"], s64["charges"])
        for strat, sd in (("left_tiled", False), ("left_tiled", True), ("unblocked", False)):
            ke_val = analytical_ke(
                p, r0, kv, kv, L_mat, s64["n_up"],
                coord_block_size=7, scan_dets=sd, bloch_strategy=strat, **kw,
            )
            rel = float(jnp.abs(ke_val - ke_ref) / jnp.maximum(jnp.abs(ke_ref), 1.0))
            self.assertLess(rel, 1e-12, msg=f"per_orbital KE failed for {strat}/scan={sd}: {rel}")

        # mixed_fp32 precision gate
        el64, _, _ = make_energy_fn(s64)
        elmix, _, _ = make_energy_fn(smix)
        kv_b = jnp.broadcast_to(kv[None, ...], (s64["n_walkers"], kv.shape[0], 3))
        e64 = el64(p, s64["walkers"][0], kv_b)
        emix = elmix(smix["params"], s64["walkers"][0], kv_b)
        max_de_mha = float(jnp.max(jnp.abs(jnp.real(emix) - jnp.real(e64))) * 1000.0 / s64["n_e"])
        self.assertLess(max_de_mha, 0.05)

        # Nodal expressivity: perturbing per-orbital env changes determinant ratio det_1 / det_0
        h1 = ref_compute_h1(p, r0, L_mat, s64["n_up"], atoms=s64["atoms"], charges=s64["charges"])
        Au0, Ad0 = ref_build_bloch_matrices(
            p, r0, h1, kv, kv, L_mat, s64["n_up"], atoms=s64["atoms"], charges=s64["charges"]
        )
        d0 = jnp.linalg.det(Au0) * jnp.linalg.det(Ad0)
        ratio0 = d0[1] / d0[0]

        p_mod = dict(p)
        p_mod["env_pi_up"] = p["env_pi_up"].at[1, 0, :].add(0.75)
        p_mod["env_sigma_up"] = p["env_sigma_up"].at[1, 0, :].add(0.50)
        Au1, Ad1 = ref_build_bloch_matrices(
            p_mod, r0, h1, kv, kv, L_mat, s64["n_up"], atoms=s64["atoms"], charges=s64["charges"]
        )
        d1 = jnp.linalg.det(Au1) * jnp.linalg.det(Ad1)
        ratio1 = d1[1] / d1[0]
        self.assertGreater(float(jnp.abs(ratio1 - ratio0)), 1e-2)

        # Legacy shared envelope still works and matches autodiff
        s_sh = make_lih_spec(
            supercell=(1, 1, 1), cell_type="primitive", n_walkers=2,
            seed=101, dtype="float64", d1=12, d2=6, n_det=2, n_layers=1,
            envelope_type="shared",
        )
        self.assertIn("env_scale", s_sh["params"])
        r_s = s_sh["walkers"][0, 0]
        kv_s = s_sh["kvecs_up_arr"][0]
        L_s = jnp.array(s_sh["L_mat"], dtype=jnp.float64)
        ke_s_ref = _autodiff_ke(s_sh["params"], r_s, kv_s, kv_s, L_s, s_sh["n_up"], s_sh["atoms"], s_sh["charges"])
        ke_s = analytical_ke(
            s_sh["params"], r_s, kv_s, kv_s, L_s, s_sh["n_up"],
            atoms=s_sh["atoms"], charges=s_sh["charges"],
            trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
        )
        self.assertLess(float(jnp.abs(ke_s - ke_s_ref) / jnp.maximum(jnp.abs(ke_s_ref), 1.0)), 1e-12)

    def test_spin_polarized_and_fully_polarized_ke_and_energy_parity(self):
        specs = [
            _triclinic_polarized_spec(n_walkers=4),
            make_heg_spec(7, n_walkers=4, n_up=4, seed=501, dtype="float64", d1=12, d2=6, n_det=2, n_layers=2, spin_split=True),
            make_hchain_spec(3, n_walkers=4, n_up=2, seed=502, dtype="float64", d1=12, d2=6, n_det=2, n_layers=2, spin_split=True),
            make_heg_spec(4, n_walkers=4, n_up=4, seed=503, dtype="float64", d1=12, d2=6, n_det=2, n_layers=2, spin_split=True),
            make_hchain_spec(3, n_walkers=4, n_up=3, seed=504, dtype="float64", d1=12, d2=6, n_det=2, n_layers=2, spin_split=True),
        ]
        for sp in specs:
            r0 = sp["walkers"][0, 0]
            ku = sp["kvecs_up_arr"][0]
            kd = sp["kvecs_dn_arr"][0]
            L_mat = jnp.array(sp["L_mat"], dtype=jnp.float64)
            self.assertTrue(sp["spin_polarized"])
            self.assertEqual(ku.shape[0], sp["n_up"])
            self.assertEqual(kd.shape[0], sp["n_dn"])

            ke_ref = _autodiff_ke(sp["params"], r0, ku, kd, L_mat, sp["n_up"], sp["atoms"], sp["charges"])
            for strat, sd in (("left_tiled", False), ("left_tiled", True), ("unblocked", False)):
                ke_val = analytical_ke(
                    sp["params"], r0, ku, kd, L_mat, sp["n_up"],
                    atoms=sp["atoms"], charges=sp["charges"],
                    trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
                    coord_block_size=5, scan_dets=sd, bloch_strategy=strat,
                )
                rel = float(jnp.abs(ke_val - ke_ref) / jnp.maximum(jnp.abs(ke_ref), 1.0))
                self.assertLess(
                    rel, 1e-12,
                    msg=f"Polarized KE failed for {sp['name']} (n_up={sp['n_up']}) {strat}/scan={sd}: {rel}",
                )

            el_fn, lp_fn, gr_fn = make_energy_fn(sp)
            ku_b = jnp.broadcast_to(ku[None, ...], (sp["n_walkers"], ku.shape[0], 3))
            kd_b = jnp.broadcast_to(kd[None, ...], (sp["n_walkers"], kd.shape[0], 3))
            el_val = el_fn(sp["params"], sp["walkers"][0], ku_b, kd_b)
            lp_val = lp_fn(sp["params"], sp["walkers"][0], (ku_b, kd_b))
            gr_re, gr_im = gr_fn(sp["params"], sp["walkers"][0], ku_b, kd_b)
            self.assertTrue(bool(jnp.all(jnp.isfinite(el_val))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(lp_val))))
            self.assertTrue(all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves((gr_re, gr_im))))

            op_step = make_operator_step(sp, micro_batch=2)
            el_op, g_op = op_step(sp["params"], sp["walkers"][0], ku_b, kd_b)
            self.assertLess(float(jnp.max(jnp.abs(el_op - el_val))), 1e-12)
            self.assertTrue(all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(g_op)))

    @_slow
    def test_spin_polarized_vmc_optimizers_and_sharded_parity(self):
        sp_tri = _triclinic_polarized_spec(n_walkers=4)
        sp_fp = make_heg_spec(
            4, n_walkers=4, n_up=4, seed=601, dtype="float64",
            d1=12, d2=6, n_det=2, n_layers=1, spin_split=True, mcmc_steps=0,
        )
        lr_val = jnp.asarray(0.01, dtype=jnp.float64)

        for sp in (sp_tri, sp_fp):
            burn_fn = make_burnin_fn(sp, micro_batch=2, burnin_steps=2, step_size=0.10, proposal="auto")
            w_b, _ = burn_fn(sp["params"], sp["walkers"], jax.random.PRNGKey(9))
            self.assertTrue(bool(jnp.all(jnp.isfinite(w_b))))

            for opt in ("minsr", "streaming_kfac", "streaming_cgsr", "streaming_spring"):
                kw = {"mcmc_proposal": "auto", "coupling_guard": False}
                if opt == "streaming_kfac":
                    kw["kfac_centered"] = True
                elif opt == "streaming_cgsr":
                    kw.update({"cg_iters": 10, "cg_mu": 0.5})
                elif opt == "streaming_spring":
                    kw.update({"spring_epochs": 2, "spring_shuffle": True})
                step_fn = make_vmc_step(sp, micro_batch=2, optimizer=opt, **kw)
                c0 = init_carry(sp, step_size=0.08, optimizer=opt)
                c1, (em, vm) = step_fn(c0, lr_val)
                self.assertTrue(np.isfinite(float(em)), msg=f"Non-finite energy for {sp['name']}/{opt}")
                self.assertTrue(np.isfinite(float(vm)), msg=f"Non-finite var for {sp['name']}/{opt}")
                self.assertTrue(
                    all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(c1[0])),
                    msg=f"Non-finite params for {sp['name']}/{opt}",
                )

        # 2-twist spin-polarized sharded parity (runs on 2 virtual devices under XLA_FLAGS)
        n_dev = min(2, jax.local_device_count())
        sp_mt = _triclinic_polarized_spec(
            n_walkers=4, twists=[(0.0, 0.0, 0.0), (0.25, -0.125, 0.125)],
        )
        cases = [
            ("minsr", dict(
                minsr_damping_mode="isotropic", minsr_iso_damping=1e-2,
                minsr_spring_mu=0.85, momentum_beta=0.0,
                clip_mode="fubini_study", fs_norm_constraint=0.1,
            ), 1e-11),
            ("streaming_cgsr", dict(
                cg_damping=1e-2, cg_iters=50, cg_tol=1e-10, cg_mu=0.85,
                momentum_beta=0.0, clip_mode="fubini_study", fs_norm_constraint=0.1,
            ), 1e-9),
            ("streaming_kfac", dict(
                kfac_centered=True, kfac_damping=1e-3, kfac_norm_constraint=1e-3,
                momentum_beta=0.0,
            ), 1e-11),
        ]
        for opt_name, kw, tol in cases:
            s_1d = make_vmc_step(
                sp_mt, micro_batch=2, optimizer=opt_name,
                mcmc_proposal="core_valence_aniso", return_metrics=True, **kw,
            )
            s_sh = make_sharded_vmc_step(
                sp_mt, micro_batch=2, n_devices=n_dev, optimizer=opt_name,
                mcmc_proposal="core_valence_aniso", return_metrics=True, **kw,
            )
            c1 = init_carry(sp_mt, step_size=0.08, optimizer=opt_name)
            csh = init_sharded_carry(sp_mt, n_devices=n_dev, step_size=0.08, optimizer=opt_name)
            for _ in range(2):
                c1, (_, _, m1) = s_1d(c1, lr_val)
                csh, (_, _, msh) = s_sh(csh, lr_val)
            p_sh = jax.tree_util.tree_map(lambda x: x[0], csh[0])
            p_diff = float(jnp.max(jnp.abs(ravel_pytree(c1[0])[0] - ravel_pytree(p_sh)[0])))
            fs_diff = abs(float(m1["dp_fs_norm"]) - float(msh["dp_fs_norm"][0]))
            self.assertLess(p_diff, tol, msg=f"Polarized sharded parity failed for {opt_name} on {n_dev} dev: {p_diff}")
            self.assertLess(fs_diff, tol, msg=f"Polarized sharded fs_norm failed for {opt_name} on {n_dev} dev: {fs_diff}")

    def test_modular_package_structure_and_facade_compat(self):
        import periodic_nvmc
        import periodic_nvmc.core as core_mod

        submodules = (
            "config", "ewald", "ansatz", "forward_laplacian", "mcmc",
            "systems", "optimizers", "vmc", "sharded", "coupled", "analysis", "core",
        )
        for name in submodules:
            mod = importlib.import_module(f"periodic_nvmc.{name}")
            self.assertIsNotNone(mod)

        for sym in periodic_nvmc.__all__:
            self.assertTrue(hasattr(core_mod, sym), msg=f"Missing facade symbol {sym} on periodic_nvmc.core")

        core_lines = pathlib.Path(core_mod.__file__).read_text(encoding="utf-8").splitlines()
        self.assertLess(len(core_lines), 250)


if __name__ == "__main__":
    unittest.main()
