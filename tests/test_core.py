"""Unit tests for periodic-nvmc-exact core mathematical and algorithmic invariants."""

from __future__ import annotations

import unittest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from periodic_nvmc import (
    analytical_ke,
    fast_crystal_potential_energy,
    flyvbjerg_petersen_reblock,
    init_carry,
    make_energy_fn,
    make_lih_spec,
    make_operator_step,
    make_vmc_step,
    ref_log_psi_complex,
    ref_periodic_sin_cos_dist,
)


def _autodiff_ke_single(params, r, kvecs, L_mat, n_up, atoms, charges):
    """Exact reference kinetic energy via reverse-mode Hessian on log psi."""
    def lp_re(x):
        return jnp.real(
            ref_log_psi_complex(
                params, x.reshape(-1, 3), kvecs, kvecs, L_mat, n_up,
                atoms=atoms, charges=charges,
                trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            )
        )

    def lp_im(x):
        return jnp.imag(
            ref_log_psi_complex(
                params, x.reshape(-1, 3), kvecs, kvecs, L_mat, n_up,
                atoms=atoms, charges=charges,
                trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            )
        )

    x_flat = r.reshape(-1)
    g_re = jax.grad(lp_re)(x_flat)
    g_im = jax.grad(lp_im)(x_flat)
    h_re = jnp.trace(jax.hessian(lp_re)(x_flat))
    h_im = jnp.trace(jax.hessian(lp_im)(x_flat))
    lap = h_re + 1j * h_im
    grad_sq = jnp.sum((g_re + 1j * g_im) ** 2)
    return -0.5 * (lap + grad_sq)


try:
    import pytest as _pytest
    _slow = _pytest.mark.slow
except ImportError:
    def _slow(fn):
        return fn

class TestPeriodicNVMC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec_fp64 = make_lih_spec(
            supercell=(2, 1, 1),
            a_bohr=7.674,
            cell_type="primitive",
            n_walkers=8,
            seed=101,
            dtype="float64",
            d1=32,
            d2=8,
            n_det=2,
            n_layers=2,
            mcmc_steps=2,
            twists=[(0.25, 0.125, -0.125)],
        )
        cls.spec_mix = make_lih_spec(
            supercell=(2, 1, 1),
            a_bohr=7.674,
            cell_type="primitive",
            n_walkers=8,
            seed=101,
            dtype="mixed_fp32",
            d1=32,
            d2=8,
            n_det=2,
            n_layers=2,
            mcmc_steps=2,
            twists=[(0.25, 0.125, -0.125)],
        )

    def test_non_orthogonal_2pi_metric_periodicity(self):
        L_mat = jnp.array(self.spec_fp64["L_mat"], dtype=jnp.float64)
        dr0 = jnp.array([0.41, -0.73, 0.92], dtype=jnp.float64)
        _, _, d0 = ref_periodic_sin_cos_dist(dr0, L_mat)
        for shift in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -1, 1]):
            delta = L_mat @ jnp.array(shift, dtype=jnp.float64)
            _, _, d1 = ref_periodic_sin_cos_dist(dr0 + delta, L_mat)
            self.assertLess(float(jnp.abs(d1 - d0)), 1e-13)

    def test_antisymmetry_and_bloch_periodicity(self):
        s = self.spec_fp64
        r0 = s["walkers"][0, 0]
        kv = s["kvecs_list"][0]
        L_mat = jnp.array(s["L_mat"], dtype=jnp.float64)
        kw = dict(
            atoms=s["atoms"],
            charges=s["charges"],
            trunk_dtype=jnp.float64,
            phys_dtype=jnp.float64,
        )
        lp0 = ref_log_psi_complex(s["params"], r0, kv, kv, L_mat, s["n_up"], **kw)

        r_swap = r0.at[0].set(r0[1]).at[1].set(r0[0])
        lp_swap = ref_log_psi_complex(s["params"], r_swap, kv, kv, L_mat, s["n_up"], **kw)
        self.assertLess(float(jnp.abs(jnp.exp(lp_swap - lp0) + 1.0)), 1e-12)

        # Twist vector k_twist is the crystal momentum offset shared by all occupied orbitals
        k_twist = kv[0]
        for ax in range(3):
            r_sh = r0.at[0].add(L_mat[:, ax])
            lp_sh = ref_log_psi_complex(s["params"], r_sh, kv, kv, L_mat, s["n_up"], **kw)
            phase = jnp.exp(1j * jnp.dot(k_twist, L_mat[:, ax]))
            self.assertLess(float(jnp.abs(jnp.exp(lp_sh - lp0) - phase)), 1e-12)

    def test_exact_local_energy_parity(self):
        s = self.spec_fp64
        r0 = s["walkers"][0, 0]
        kv = s["kvecs_list"][0]
        L_mat = jnp.array(s["L_mat"], dtype=jnp.float64)
        ke_ref = _autodiff_ke_single(
            s["params"], r0, kv, L_mat, s["n_up"], s["atoms"], s["charges"]
        )
        ke_fast = analytical_ke(
            s["params"], r0, kv, kv, L_mat, s["n_up"],
            atoms=s["atoms"], charges=s["charges"],
            trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            coord_block_size=8, scan_dets=False,
        )
        rel = float(jnp.abs(ke_fast - ke_ref) / jnp.maximum(jnp.abs(ke_ref), 1.0))
        self.assertLess(rel, 1e-12)

    def test_heteronuclear_kato_cusp_bounded(self):
        s = self.spec_fp64
        r_base = s["walkers"][0, 0]
        kv = s["kvecs_list"][0]
        L_mat = jnp.array(s["L_mat"], dtype=jnp.float64)
        li_pos = s["atoms"][0]  # Z=3 Li ion
        r_near = r_base.at[0].set(li_pos + jnp.array([1e-3, 0.0, 0.0], dtype=jnp.float64))
        ke_near = analytical_ke(
            s["params"], r_near, kv, kv, L_mat, s["n_up"],
            atoms=s["atoms"], charges=s["charges"],
            trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
        )
        pe_near = fast_crystal_potential_energy(r_near, s["atoms"], s["ewald"], charges=s["charges"])
        el_near = float(jnp.real(ke_near + pe_near))
        # Without cusp cancellation V_ewald ~ -3000 Ha; with float64 Kato cusp |E_L| stays O(50 Ha)
        self.assertLess(abs(el_near), 200.0)

    @_slow
    def test_streaming_optimizers_execute_cleanly(self):
        for opt in ("minsr", "streaming_spring", "streaming_kfac"):
            carry = init_carry(self.spec_fp64, step_size=0.25, optimizer=opt)
            step_fn = make_vmc_step(
                self.spec_fp64, micro_batch=4, coord_block_size=8, optimizer=opt
            )
            _, (e_mean, v_mean) = step_fn(carry, jnp.float64(1e-2))
            self.assertTrue(np.isfinite(float(e_mean)))
            self.assertTrue(np.isfinite(float(v_mean)))

    def test_flyvbjerg_petersen_reblocking(self):
        rng = np.random.default_rng(7)
        n = 512
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.6 * x[i - 1] + rng.normal()
        res = flyvbjerg_petersen_reblock(x)
        self.assertGreater(res["tau_int"], 2.0)
        self.assertGreater(res["optimal_se"], res["naive_se"])

    @_slow
    def test_mixed_fp32_precision_gate(self):
        s64 = self.spec_fp64
        smix = self.spec_mix
        r_batch = s64["walkers"][0]
        kv_batch = jnp.broadcast_to(s64["kvecs_list"][0][None, ...], (r_batch.shape[0], s64["n_up"], 3))
        op64 = make_operator_step(s64, micro_batch=4, coord_block_size=8)
        op_mix = make_operator_step(smix, micro_batch=4, coord_block_size=8)
        el64, _ = op64(s64["params"], r_batch, kv_batch)
        el_mix, _ = op_mix(smix["params"], r_batch, kv_batch)
        max_de_mha = float(jnp.max(jnp.abs(jnp.real(el_mix) - jnp.real(el64))) * 1000.0 / s64["n_e"])
        self.assertLess(max_de_mha, 0.05)

    @_slow
    def test_streaming_kfac_microbatch_invariance(self):
        outs = {}
        for mb in (2, 8):
            carry = init_carry(self.spec_fp64, step_size=0.20, optimizer="streaming_kfac")
            step_fn = make_vmc_step(
                self.spec_fp64, micro_batch=mb, coord_block_size=8, optimizer="streaming_kfac"
            )
            c2, _ = step_fn(carry, jnp.float64(1e-2))
            outs[mb] = c2

        def max_diff(t1, t2):
            return max(
                jax.tree_util.tree_leaves(
                    jax.tree_util.tree_map(lambda a, b: float(jnp.max(jnp.abs(a - b))), t1, t2)
                )
            )

        self.assertLess(max_diff(outs[2][0], outs[8][0]), 1e-13)
        self.assertLess(max_diff(outs[2][1]["A"], outs[8][1]["A"]), 1e-13)
        self.assertLess(max_diff(outs[2][1]["G"], outs[8][1]["G"]), 1e-13)
        self.assertLess(max_diff(outs[2][1]["F_diag"], outs[8][1]["F_diag"]), 1e-13)

    @_slow
    def test_streaming_spring_pass2a_centering_parity(self):
        from jax.flatten_util import ravel_pytree
        from periodic_nvmc.core import _flatten_batch_tree, _log_psi_re_im_grads_single

        s = self.spec_fp64
        p = s["params"]
        r_w = s["walkers"][0]
        kv = s["kvecs_list"][0]
        L_mat = jnp.array(s["L_mat"], dtype=jnp.float64)
        g_re_all, g_im_all = jax.vmap(
            lambda rr: _log_psi_re_im_grads_single(
                p, rr, kv, L_mat, s["n_up"], s["atoms"], jnp.float64, jnp.float64, charges=s["charges"]
            )
        )(r_w)
        mu_re_ref = jnp.mean(_flatten_batch_tree(g_re_all), axis=0)
        mu_im_ref = jnp.mean(_flatten_batch_tree(g_im_all), axis=0)

        def sum_re_im(q, r_mb):
            lps = jax.vmap(
                lambda rr: ref_log_psi_complex(
                    q, rr, kv, kv, L_mat, s["n_up"], atoms=s["atoms"], charges=s["charges"],
                    trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
                )
            )(r_mb)
            return jnp.sum(jnp.real(lps)), jnp.sum(jnp.imag(lps))

        sre = jax.tree_util.tree_map(jnp.zeros_like, p)
        sim = jax.tree_util.tree_map(jnp.zeros_like, p)
        for c in range(4):
            _, vjp_fn = jax.vjp(lambda q: sum_re_im(q, r_w[2 * c : 2 * c + 2]), p)
            (gr,) = vjp_fn((jnp.float64(1.0), jnp.float64(0.0)))
            (gi,) = vjp_fn((jnp.float64(0.0), jnp.float64(1.0)))
            sre = jax.tree_util.tree_map(lambda a, b: a + b, sre, gr)
            sim = jax.tree_util.tree_map(lambda a, b: a + b, sim, gi)
        mu_re_stream, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x / 8.0, sre))
        mu_im_stream, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x / 8.0, sim))
        self.assertLess(float(jnp.max(jnp.abs(mu_re_stream - mu_re_ref))), 1e-13)
        self.assertLess(float(jnp.max(jnp.abs(mu_im_stream - mu_im_ref))), 1e-13)

    @_slow
    def test_bloch_left_tiled_vs_unblocked_and_autodiff_parity(self):
        from periodic_nvmc import init_ref_params, make_heg_spec
        from periodic_nvmc.core import get_closed_shell_kvecs

        # 1. Non-orthogonal LiH crystal: left_tiled (default & padded tile) vs unblocked vs autodiff
        s = self.spec_fp64
        r0 = s["walkers"][0, 0]
        kv = s["kvecs_list"][0]
        L_mat = jnp.array(s["L_mat"], dtype=jnp.float64)
        ke_ref = _autodiff_ke_single(
            s["params"], r0, kv, L_mat, s["n_up"], s["atoms"], s["charges"]
        )
        for strat, cb in (("unblocked", 16), ("left_tiled", 16), ("left_tiled", 7), ("left_tiled", 24)):
            ke_val = analytical_ke(
                s["params"], r0, kv, kv, L_mat, s["n_up"],
                atoms=s["atoms"], charges=s["charges"],
                trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
                coord_block_size=cb, bloch_strategy=strat,
            )
            rel = float(jnp.abs(ke_val - ke_ref) / jnp.maximum(jnp.abs(ke_ref), 1.0))
            self.assertLess(rel, 1e-12, msg=f"Crystal parity failed for {strat} cb={cb}: {rel}")

        # 2. 3D HEG (atoms=None, spin_split=False)
        heg = make_heg_spec(6, n_walkers=4, seed=202, dtype="float64", d1=24, d2=8, n_det=3, n_layers=2)
        r_h = heg["walkers"][0, 0]
        kv_h = heg["kvecs_list"][0]
        L_h = jnp.array(heg["L_mat"], dtype=jnp.float64)
        ke_h_u = analytical_ke(
            heg["params"], r_h, kv_h, kv_h, L_h, heg["n_up"],
            atoms=None, trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            bloch_strategy="unblocked",
        )
        ke_h_t = analytical_ke(
            heg["params"], r_h, kv_h, kv_h, L_h, heg["n_up"],
            atoms=None, trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            bloch_strategy="left_tiled",
        )
        rel_h = float(jnp.abs(ke_h_t - ke_h_u) / jnp.maximum(jnp.abs(ke_h_u), 1.0))
        self.assertLess(rel_h, 1e-12)

        # 3. Spin-polarized (n_up=4 != n_dn=2) with distinct kvecs_up / kvecs_dn
        n_e_pol, n_up_pol = 6, 4
        n_dn_pol = n_e_pol - n_up_pol
        L_pol = jnp.array([[6.2, 0.7, 0.2], [0.0, 5.9, 0.5], [0.0, 0.0, 6.4]], dtype=jnp.float64)
        kv_u = get_closed_shell_kvecs(n_up_pol, L_pol, twist_frac=[0.11, -0.07, 0.19], dtype=jnp.float64)
        kv_d = get_closed_shell_kvecs(n_dn_pol, L_pol, twist_frac=[-0.13, 0.09, 0.05], dtype=jnp.float64)
        p_pol = init_ref_params(
            jax.random.PRNGKey(303), n_e_pol, n_up_pol, d1=24, d2=8, n_det=3,
            has_atoms=False, dtype=jnp.float64, n_layers=2, spin_split=True,
        )
        r_pol = jax.random.uniform(jax.random.PRNGKey(304), (n_e_pol, 3), dtype=jnp.float64) @ L_pol.T
        ke_p_u = analytical_ke(
            p_pol, r_pol, kv_u, kv_d, L_pol, n_up_pol, atoms=None,
            trunk_dtype=jnp.float64, phys_dtype=jnp.float64, bloch_strategy="unblocked",
        )
        ke_p_t = analytical_ke(
            p_pol, r_pol, kv_u, kv_d, L_pol, n_up_pol, atoms=None,
            trunk_dtype=jnp.float64, phys_dtype=jnp.float64, bloch_strategy="left_tiled",
        )
        rel_p = float(jnp.abs(ke_p_t - ke_p_u) / jnp.maximum(jnp.abs(ke_p_u), 1.0))
        self.assertLess(rel_p, 1e-12)

    def test_bloch_left_tiled_lattice_shift_invariance(self):
        for spec, tol in ((self.spec_fp64, 1e-11), (self.spec_mix, 1e-5)):
            el_fn, _, _ = make_energy_fn(spec, bloch_strategy="left_tiled")
            r_b = spec["walkers"][0]
            kv_b = jnp.broadcast_to(spec["kvecs_list"][0][None, ...], (r_b.shape[0], spec["n_up"], 3))
            L_mat = jnp.array(spec["L_mat"], dtype=jnp.float64)
            rng = np.random.default_rng(17)
            shifts = jnp.array(rng.integers(-2, 3, size=r_b.shape), dtype=jnp.float64)
            r_shifted = r_b + shifts @ L_mat.T
            e0 = el_fn(spec["params"], r_b, kv_b)
            e1 = el_fn(spec["params"], r_shifted, kv_b)
            rel = float(jnp.max(jnp.abs(e1 - e0) / jnp.maximum(jnp.abs(e0), 1.0)))
            self.assertLess(rel, tol)

    def test_bloch_auto_dispatch_policy(self):
        from periodic_nvmc.core import _choose_exact_divisor, _select_bloch_strategy

        self.assertEqual(_choose_exact_divisor(192, target=16, min_b=8, max_b=32), 16)
        self.assertEqual(_choose_exact_divisor(162, target=16, min_b=8, max_b=32), 18)
        self.assertEqual(_select_bloch_strategy(4, 2, 4, 64, jnp.float64), "left_tiled")
        self.assertEqual(_select_bloch_strategy(16, 8, 8, 128, jnp.float64), "unblocked")
        self.assertEqual(_select_bloch_strategy(16, 8, 16, 256, jnp.float64), "left_tiled")
        self.assertEqual(_select_bloch_strategy(32, 16, 8, 128, jnp.float64), "unblocked")
        self.assertEqual(_select_bloch_strategy(32, 16, 16, 256, jnp.float64), "left_tiled")
        self.assertEqual(_select_bloch_strategy(64, 32, 16, 256, jnp.float64), "left_tiled")
        with self.assertRaises(ValueError):
            _select_bloch_strategy(8, 4, 2, 32, jnp.float64, bloch_strategy="invalid")

    @_slow
    def test_pure_fp32_left_tiled_execution(self):
        spec_f32 = make_lih_spec(
            supercell=(2, 1, 1), a_bohr=7.674, cell_type="primitive",
            n_walkers=4, seed=101, dtype="pure_fp32", d1=32, d2=8, n_det=2, n_layers=2,
            mcmc_steps=2, twists=[(0.25, 0.125, -0.125)],
        )
        r_b = spec_f32["walkers"][0]
        kv_b = jnp.broadcast_to(spec_f32["kvecs_list"][0][None, ...], (r_b.shape[0], spec_f32["n_up"], 3))
        el_t, _, _ = make_energy_fn(spec_f32, bloch_strategy="left_tiled")
        el_u, _, _ = make_energy_fn(spec_f32, bloch_strategy="unblocked")
        yt = el_t(spec_f32["params"], r_b, kv_b)
        yu = el_u(spec_f32["params"], r_b, kv_b)
        self.assertEqual(yt.dtype, jnp.complex64)
        self.assertTrue(bool(jnp.all(jnp.isfinite(yt))))
        rel = float(jnp.max(jnp.abs(yt - yu) / jnp.maximum(jnp.abs(yu), 1.0)))
        self.assertLess(rel, 1e-4)

    @_slow
    def test_mixed_fp32_shared_metric_reuse_parity(self):
        from periodic_nvmc import make_heg_spec

        # Crystal mixed_fp32 vs float64 under left_tiled
        s64, smix = self.spec_fp64, self.spec_mix
        r_b = s64["walkers"][0]
        kv_b = jnp.broadcast_to(s64["kvecs_list"][0][None, ...], (r_b.shape[0], s64["n_up"], 3))
        el64, _, _ = make_energy_fn(s64, bloch_strategy="left_tiled")
        elmix, _, _ = make_energy_fn(smix, bloch_strategy="left_tiled")
        y64 = el64(s64["params"], r_b, kv_b)
        ymix = elmix(smix["params"], r_b, kv_b)
        rel_c = float(jnp.max(jnp.abs(ymix - y64) / jnp.maximum(jnp.abs(y64), 1.0)))
        self.assertLess(rel_c, 1e-5)

        # HEG mixed_fp32 vs float64 under left_tiled
        h64 = make_heg_spec(6, n_walkers=4, seed=404, dtype="float64", d1=24, d2=8, n_det=3, n_layers=2)
        hmix = make_heg_spec(6, n_walkers=4, seed=404, dtype="mixed_fp32", d1=24, d2=8, n_det=3, n_layers=2)
        rh = h64["walkers"][0]
        kvh = jnp.broadcast_to(h64["kvecs_list"][0][None, ...], (rh.shape[0], h64["n_up"], 3))
        eh64, _, _ = make_energy_fn(h64, bloch_strategy="left_tiled")
        ehmix, _, _ = make_energy_fn(hmix, bloch_strategy="left_tiled")
        yh64 = eh64(h64["params"], rh, kvh)
        yhmix = ehmix(hmix["params"], rh, kvh)
        rel_h = float(jnp.max(jnp.abs(yhmix - yh64) / jnp.maximum(jnp.abs(yh64), 1.0)))
        self.assertLess(rel_h, 1e-5)

    @_slow
    def test_left_tiled_scan_dets_parity_and_triclinic(self):
        from periodic_nvmc.core import get_closed_shell_kvecs, init_ref_params

        rng = np.random.default_rng(77)
        L_tri = np.array([[6.4, 1.3, 0.7], [0.0, 5.9, -1.1], [0.0, 0.0, 7.1]], dtype=np.float64)
        ions_tri = np.array([[0.05, 0.10, 0.08], [0.55, 0.48, 0.52], [0.22, 0.77, 0.35], [0.81, 0.19, 0.88]]) @ L_tri.T
        z_tri = np.array([3.0, 1.0, 2.0, 1.0], dtype=np.float64)
        r_tri = jnp.asarray(rng.uniform(0.0, 1.0, size=(7, 3)) @ L_tri.T)
        kv_u = get_closed_shell_kvecs(4, L_tri, twist_frac=np.array([0.17, -0.23, 0.31]))
        kv_d = get_closed_shell_kvecs(3, L_tri, twist_frac=np.array([0.17, -0.23, 0.31]))
        p_tri = init_ref_params(
            jax.random.PRNGKey(321), 7, 4, d1=16, d2=8, n_det=3,
            has_atoms=True, n_layers=3, spin_split=True, has_z_feature=True,
        )

        def f_re(x):
            return jnp.real(ref_log_psi_complex(
                p_tri, x, kv_u, kv_d, jnp.asarray(L_tri), 4,
                atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri),
            ))

        def f_im(x):
            return jnp.imag(ref_log_psi_complex(
                p_tri, x, kv_u, kv_d, jnp.asarray(L_tri), 4,
                atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri),
            ))

        g_re, g_im = jax.grad(f_re)(r_tri), jax.grad(f_im)(r_tri)
        h_re = jax.hessian(f_re)(r_tri).reshape(-1, r_tri.size)
        h_im = jax.hessian(f_im)(r_tri).reshape(-1, r_tri.size)
        t_hess = (-0.5 * (jnp.trace(h_re) + jnp.sum(g_re ** 2 - g_im ** 2))
                  - 0.5j * (jnp.trace(h_im) + 2.0 * jnp.sum(g_re * g_im)))

        t_sd = analytical_ke(
            p_tri, r_tri, kv_u, kv_d, jnp.asarray(L_tri), 4,
            atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri),
            coord_block_size=5, scan_dets=True, bloch_strategy="left_tiled",
        )
        t_ns = analytical_ke(
            p_tri, r_tri, kv_u, kv_d, jnp.asarray(L_tri), 4,
            atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri),
            coord_block_size=5, scan_dets=False, bloch_strategy="left_tiled",
        )
        self.assertLess(float(jnp.abs(t_sd - t_hess)), 1e-11)
        self.assertLess(float(jnp.abs(t_sd - t_ns)), 1e-12)

        # mixed_fp32 left_tiled + scan_dets=True vs scan_dets=False & float64
        s64, smix = self.spec_fp64, self.spec_mix
        r_b = s64["walkers"][0]
        kv_b = jnp.broadcast_to(s64["kvecs_list"][0][None, ...], (r_b.shape[0], s64["n_up"], 3))
        el64, _, _ = make_energy_fn(s64, coord_block_size=7, scan_dets=True, bloch_strategy="left_tiled")
        el_msd, _, _ = make_energy_fn(smix, coord_block_size=7, scan_dets=True, bloch_strategy="left_tiled")
        el_mns, _, _ = make_energy_fn(smix, coord_block_size=7, scan_dets=False, bloch_strategy="left_tiled")
        y64 = el64(s64["params"], r_b, kv_b)
        y_msd = el_msd(smix["params"], r_b, kv_b)
        y_mns = el_mns(smix["params"], r_b, kv_b)
        self.assertLess(float(jnp.max(jnp.abs(y_msd - y_mns) / jnp.maximum(jnp.abs(y_mns), 1.0))), 1e-6)
        self.assertLess(float(jnp.max(jnp.abs(y_msd - y64) / jnp.maximum(jnp.abs(y64), 1.0))), 1e-5)

    @_slow
    def test_ref_log_psi_shared_geometry_parity_and_derivatives(self):
        from periodic_nvmc.core import _log_psi_re_im_grads_single, _spec_dtypes, _spec_lattice

        for spec, tol_shift, tol_grad in ((self.spec_fp64, 1e-12, 1e-12), (self.spec_mix, 1e-5, 1e-5)):
            p = spec["params"]
            L = _spec_lattice(spec)
            atoms, charges = spec["atoms"], spec.get("charges")
            n_up = int(spec["n_up"])
            tdt, pdt = _spec_dtypes(spec)
            r0 = spec["walkers"][0, 0]
            kv = spec["kvecs_arr"][0]

            # 1. Plain forward vs return_acts=True (KFAC path)
            lp0 = ref_log_psi_complex(p, r0, kv, kv, L, n_up, atoms=atoms, charges=charges, trunk_dtype=tdt, phys_dtype=pdt)
            lp_act, acts = ref_log_psi_complex(
                p, r0, kv, kv, L, n_up, atoms=atoms, charges=charges,
                trunk_dtype=tdt, phys_dtype=pdt, return_acts=True,
            )
            self.assertLess(float(jnp.abs(lp0 - lp_act)), 1e-12)
            self.assertIn("orb_up_re", acts)
            self.assertIn("orb_dn_im", acts)

            # 2. Single-forward VJP (_log_psi_re_im_grads_single) vs separate jax.grad(Re/Im)
            g_re_vjp, g_im_vjp = _log_psi_re_im_grads_single(p, r0, kv, L, n_up, atoms, tdt, pdt, charges=charges)
            g_re_ref = jax.grad(lambda pp: jnp.real(ref_log_psi_complex(
                pp, r0, kv, kv, L, n_up, atoms=atoms, charges=charges, trunk_dtype=tdt, phys_dtype=pdt
            )))(p)
            g_im_ref = jax.grad(lambda pp: jnp.imag(ref_log_psi_complex(
                pp, r0, kv, kv, L, n_up, atoms=atoms, charges=charges, trunk_dtype=tdt, phys_dtype=pdt
            )))(p)
            max_gre = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(
                jax.tree_util.tree_leaves(g_re_vjp), jax.tree_util.tree_leaves(g_re_ref)
            ))
            max_gim = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(
                jax.tree_util.tree_leaves(g_im_vjp), jax.tree_util.tree_leaves(g_im_ref)
            ))
            self.assertLess(max(max_gre, max_gim), tol_grad)

            # 3. Multi-cell integer lattice shift invariance (Bloch phase = 1 at Gamma)
            shift_vec = jnp.asarray([2.0, -3.0, 1.0], dtype=pdt) @ L.T
            r_shift = r0.at[0].set(r0[0] + shift_vec)
            lp_shift = ref_log_psi_complex(p, r_shift, kv, kv, L, n_up, atoms=atoms, charges=charges, trunk_dtype=tdt, phys_dtype=pdt)
            self.assertLess(float(jnp.abs(jnp.exp(lp_shift - lp0) - 1.0)), tol_shift)

    def test_backend_aware_coord_block_and_strategy_dispatch(self):
        from periodic_nvmc.core import _resolve_coord_block_size, _select_bloch_strategy

        # Backend-aware auto tiling
        self.assertEqual(_resolve_coord_block_size(192, None, backend="gpu"), 32)
        self.assertEqual(_resolve_coord_block_size(192, 0, backend="gpu"), 32)
        self.assertEqual(_resolve_coord_block_size(192, None, backend="cpu"), 16)
        self.assertEqual(_resolve_coord_block_size(96, None, backend="gpu"), 32)
        self.assertEqual(_resolve_coord_block_size(96, None, backend="cpu"), 16)
        self.assertEqual(_resolve_coord_block_size(12, None, backend="gpu"), 12)
        # Explicit positive block size is respected identically across backends
        self.assertEqual(_resolve_coord_block_size(192, 24, backend="gpu"), 24)
        self.assertEqual(_resolve_coord_block_size(192, 24, backend="cpu"), 24)
        self.assertEqual(_resolve_coord_block_size(10, 24, backend="gpu"), 10)

        # scan_dets=True under auto always dispatches to left_tiled
        self.assertEqual(_select_bloch_strategy(16, 8, 2, 32, jnp.float64, "auto", scan_dets=True, backend="cpu"), "left_tiled")
        self.assertEqual(_select_bloch_strategy(16, 8, 2, 32, jnp.float64, "auto", scan_dets=True, backend="gpu"), "left_tiled")
        # GPU 4 MB threshold triggers earlier than CPU 8 MB threshold:
        # n_e=24 (n_coords=72 > 32), n_sigma=12, n_det=16, d1=128 (< 2*72=144), fp64 -> u_bytes = 4.5 MB
        self.assertEqual(_select_bloch_strategy(24, 12, 16, 128, jnp.float64, "auto", scan_dets=False, backend="gpu"), "left_tiled")
        self.assertEqual(_select_bloch_strategy(24, 12, 16, 128, jnp.float64, "auto", scan_dets=False, backend="cpu"), "unblocked")
        # Explicit override
        self.assertEqual(_select_bloch_strategy(64, 32, 16, 256, jnp.float64, "unblocked", scan_dets=True, backend="gpu"), "unblocked")

    @_slow
    def test_donate_carry_vmc_step_block_and_sharded_parity(self):
        from periodic_nvmc import init_sharded_carry, make_sharded_vmc_step, make_vmc_train_block

        spec = self.spec_fp64
        lr = jnp.asarray(1e-2, dtype=jnp.float64)

        for opt in ("minsr", "streaming_kfac", "streaming_spring", "streaming_cgsr"):
            step_nodon = make_vmc_step(spec, micro_batch=4, optimizer=opt, scan_dets=True, donate_carry=False)
            step_don = make_vmc_step(spec, micro_batch=4, optimizer=opt, scan_dets=True, donate_carry=True)
            c0 = init_carry(spec, optimizer=opt)
            c1 = init_carry(spec, optimizer=opt)
            for _ in range(2):
                c0, (e0, v0) = step_nodon(c0, lr)
                c1, (e1, v1) = step_don(c1, lr)
            self.assertLess(float(jnp.abs(e0 - e1)), 1e-13)
            self.assertLess(float(jnp.abs(v0 - v1)), 1e-13)
            max_dp = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(
                jax.tree_util.tree_leaves(c0[0]), jax.tree_util.tree_leaves(c1[0])
            ))
            self.assertLess(max_dp, 1e-13)

        # make_vmc_train_block outer-only donation parity
        blk_nodon = make_vmc_train_block(spec, micro_batch=4, block_steps=2, optimizer="streaming_kfac", scan_dets=True, donate_carry=False)
        blk_don = make_vmc_train_block(spec, micro_batch=4, block_steps=2, optimizer="streaming_kfac", scan_dets=True, donate_carry=True)
        cb0, (eb0, _) = blk_nodon(init_carry(spec, optimizer="streaming_kfac"), lr)
        cb1, (eb1, _) = blk_don(init_carry(spec, optimizer="streaming_kfac"), lr)
        self.assertLess(float(jnp.max(jnp.abs(eb0 - eb1))), 1e-13)
        max_dp_blk = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(
            jax.tree_util.tree_leaves(cb0[0]), jax.tree_util.tree_leaves(cb1[0])
        ))
        self.assertLess(max_dp_blk, 1e-13)

        # make_sharded_vmc_step (1-device) donation parity
        for opt in ("minsr", "streaming_kfac"):
            sh_nodon = make_sharded_vmc_step(spec, micro_batch=4, n_devices=1, optimizer=opt, scan_dets=True, donate_carry=False)
            sh_don = make_sharded_vmc_step(spec, micro_batch=4, n_devices=1, optimizer=opt, scan_dets=True, donate_carry=True)
            cs0, (es0, _) = sh_nodon(init_sharded_carry(spec, n_devices=1, optimizer=opt), lr)
            cs1, (es1, _) = sh_don(init_sharded_carry(spec, n_devices=1, optimizer=opt), lr)
            self.assertLess(float(jnp.max(jnp.abs(es0 - es1))), 1e-13)
            max_dp_sh = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(
                jax.tree_util.tree_leaves(cs0[0]), jax.tree_util.tree_leaves(cs1[0])
            ))
            self.assertLess(max_dp_sh, 1e-13)

        # Caller spec buffers must remain live and intact after donate_carry=True steps
        self.assertTrue(bool(jnp.all(jnp.isfinite(spec["walkers"]))))
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(spec["params"])))

    @_slow
    def test_core_valence_aniso_detailed_balance_and_auto_dispatch(self):
        from periodic_nvmc import make_hchain_spec, make_heg_spec, make_mcmc_fn
        from periodic_nvmc.core import _resolve_mcmc_proposal, _spec_lattice, wrap_positions

        # 1. Auto-dispatch rules: heavy (Z>=2.5) -> core_valence_aniso; HEG/H -> isotropic
        mode_lih, heavy_lih, rc_lih, zmax_lih = _resolve_mcmc_proposal(
            "auto", self.spec_fp64["atoms"], charges=self.spec_fp64["charges"]
        )
        self.assertEqual(mode_lih, "core_valence_aniso")
        self.assertAlmostEqual(zmax_lih, 3.0, places=6)
        self.assertAlmostEqual(rc_lih, 0.75, places=6)
        self.assertEqual(heavy_lih.shape[0], 2)

        heg_spec = make_heg_spec(n_e=4, n_walkers=4, dtype="float64", d1=8, d2=4, n_det=1, n_layers=1)
        hc_spec = make_hchain_spec(n_e=4, n_walkers=4, dtype="float64", d1=8, d2=4, n_det=1, n_layers=1)
        self.assertEqual(_resolve_mcmc_proposal("auto", heg_spec["atoms"])[0], "isotropic")
        self.assertEqual(_resolve_mcmc_proposal("auto", hc_spec["atoms"], charges=hc_spec.get("charges"))[0], "isotropic")

        # 2. Exact reduction: aniso_ratio=1.0 equals isotropic bit-for-bit
        spec = self.spec_fp64
        L = _spec_lattice(spec)
        atoms, charges = spec["atoms"], spec["charges"]
        log_psi = lambda p, rr, kv: ref_log_psi_complex(
            p, rr, kv, kv, L, spec["n_up"], atoms=atoms, charges=charges,
            trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
        )
        mc_iso = make_mcmc_fn(log_psi, L, spec["n_walkers"], 5, dtype=jnp.float64, proposal="isotropic")
        mc_aniso1 = make_mcmc_fn(
            log_psi, L, spec["n_walkers"], 5, dtype=jnp.float64,
            proposal="core_valence_aniso", atoms=atoms, charges=charges, aniso_ratio=1.0,
        )
        r0 = spec["walkers"][0]
        kv0 = spec["kvecs_arr"][0]
        key = jax.random.PRNGKey(77)
        w_iso, ss_iso, acc_iso = mc_iso(spec["params"], r0, kv0, jnp.float64(0.15), key)
        w_a1, ss_a1, acc_a1 = mc_aniso1(spec["params"], r0, kv0, jnp.float64(0.15), key)
        self.assertLess(float(jnp.max(jnp.abs(w_iso - w_a1))), 1e-13)
        self.assertLess(float(jnp.abs(acc_iso - acc_a1)), 1e-13)
        self.assertLess(float(jnp.abs(ss_iso - ss_a1)), 1e-13)

        # 3. Exact 3D non-orthogonal multi-center detailed-balance proof (1-electron target)
        L_mat = jnp.asarray(L, dtype=jnp.float64)
        L_inv_T = jnp.linalg.inv(L_mat).T
        atoms_d = jnp.asarray(atoms, dtype=jnp.float64)
        z_d = jnp.asarray(charges, dtype=jnp.float64)
        li_idx = np.where(np.asarray(charges) >= 1.5)[0]

        def mic_dists_1e(rr):
            dr = rr[:, None, :] - atoms_d[None, :, :]
            s = dr @ L_inv_T
            s = s - jnp.round(s)
            d_cart = s @ L_mat.T
            return jnp.sqrt(jnp.sum(d_cart ** 2, axis=-1) + 1e-12)

        def log_psi_1e(_p, rr, _kv):
            d = mic_dists_1e(rr)
            # Multi-center sum of atomic orbitals (smoothly concentrated around all Li & H nuclei)
            return jnp.log(jnp.sum(jnp.exp(-z_d[None, :] * d), axis=-1))[0]

        # Exact reference via dense uniform importance sampling in fractional cell [0, 1)^3
        rng_is = jax.random.PRNGKey(1234)
        u_frac = jax.random.uniform(rng_is, (120000, 1, 3), dtype=jnp.float64)
        r_is = u_frac @ L_mat.T
        d_is = jax.vmap(mic_dists_1e)(r_is)[:, 0, :]
        logw = 2.0 * jnp.log(jnp.sum(jnp.exp(-z_d[None, :] * d_is), axis=-1))
        w_is = jnp.exp(logw - jnp.max(logw))
        w_is = w_is / jnp.sum(w_is)
        d_li_is = jnp.min(d_is[:, li_idx], axis=-1)
        ref_d_li = float(jnp.sum(w_is * d_li_is))
        ref_p_core = float(jnp.sum(w_is * (d_li_is < 0.75)))

        # Ergodic sampling with core_valence_aniso (gamma=3.2, r_c=0.75 Bohr, adapt_step_size=False)
        n_w_db = 256
        mc_db = jax.jit(make_mcmc_fn(
            log_psi_1e, L_mat, n_w_db, 40, dtype=jnp.float64,
            proposal="core_valence_aniso", atoms=atoms, charges=charges,
            aniso_ratio=3.2, aniso_rc=0.75, adapt_step_size=False,
        ))
        w_cur = wrap_positions(jax.random.uniform(jax.random.PRNGKey(9), (n_w_db, 1, 3), dtype=jnp.float64) @ L_mat.T, L_mat)
        k_cur = jax.random.PRNGKey(10)
        ss_fixed = jnp.float64(0.18)
        # Burn-in 400 sweeps
        for _ in range(10):
            k_cur, kk = jax.random.split(k_cur)
            w_cur, ss_out, _ = mc_db(None, w_cur, None, ss_fixed, kk)
        self.assertEqual(float(ss_out), float(ss_fixed))
        d_li_means = []
        p_core_means = []
        for _ in range(25):
            k_cur, kk = jax.random.split(k_cur)
            w_cur, _, _ = mc_db(None, w_cur, None, ss_fixed, kk)
            d_all = jax.vmap(mic_dists_1e)(w_cur)[:, 0, :]
            d_li = jnp.min(d_all[:, li_idx], axis=-1)
            d_li_means.append(float(jnp.mean(d_li)))
            p_core_means.append(float(jnp.mean(d_li < 0.75)))
        est_d_li = float(np.mean(d_li_means))
        se_d_li = float(np.std(d_li_means, ddof=1) / np.sqrt(len(d_li_means)))
        est_p_core = float(np.mean(p_core_means))
        se_p_core = float(np.std(p_core_means, ddof=1) / np.sqrt(len(p_core_means)))
        self.assertLess(abs(est_d_li - ref_d_li), max(4.0 * se_d_li, 0.025))
        self.assertLess(abs(est_p_core - ref_p_core), max(4.0 * se_p_core, 0.02))

    @_slow
    def test_exact_fubini_study_trust_region_and_metrics(self):
        from jax.flatten_util import ravel_pytree
        from periodic_nvmc import init_sharded_carry, make_sharded_vmc_step
        from periodic_nvmc.core import _flatten_batch_tree, _log_psi_re_im_grads_single, _spec_lattice

        spec = make_lih_spec(
            supercell=(1, 1, 1), cell_type="primitive", n_walkers=8,
            seed=101, dtype="float64", d1=12, d2=6, n_det=2, n_layers=1,
            mcmc_steps=2, twists=[(0.25, 0.125, -0.125)],
        )
        L_mat = _spec_lattice(spec)
        lr = jnp.asarray(0.02, dtype=jnp.float64)

        # 1. Exact zero-overhead FS norm parity against explicit (1/N_w) ||O dp||^2
        step_fs = make_vmc_step(
            spec, micro_batch=4, optimizer="minsr", momentum_beta=0.0,
            mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
            fs_norm_constraint=100.0, max_update_norm=100.0, return_metrics=True,
        )
        c0 = init_carry(spec, step_size=0.10, optimizer="minsr")
        c1, (_, _, met) = step_fs(c0, lr)
        self.assertAlmostEqual(float(met["clip_scale"]), 1.0, places=12)
        self.assertAlmostEqual(float(met["was_clipped"]), 0.0, places=12)

        # Recompute explicit FS norm on the exact post-MCMC walkers c1[2] and pre-step params c0[0]
        p_pre = c0[0]
        p_post = c1[0]
        dp_actual, _ = ravel_pytree(jax.tree_util.tree_map(lambda a, b: (a - b) / lr, p_pre, p_post))
        w_used = c1[2].reshape(-1, spec["n_e"], 3)
        k_used = jnp.repeat(spec["kvecs_arr"], spec["n_walkers"], axis=0)
        g_re, g_im = jax.vmap(
            lambda rr, kv: _log_psi_re_im_grads_single(
                p_pre, rr, kv, L_mat, spec["n_up"], spec["atoms"],
                jnp.float64, jnp.float64, charges=spec["charges"],
            )
        )(w_used, k_used)
        o_re = _flatten_batch_tree(g_re).reshape(spec["n_twists"], spec["n_walkers"], -1)
        o_im = _flatten_batch_tree(g_im).reshape(spec["n_twists"], spec["n_walkers"], -1)
        u_re = (o_re - jnp.mean(o_re, axis=1, keepdims=True)).reshape(-1, dp_actual.shape[0])
        u_im = (o_im - jnp.mean(o_im, axis=1, keepdims=True)).reshape(-1, dp_actual.shape[0])
        O_mat = jnp.concatenate([u_re, u_im], axis=0)
        explicit_fs = float(jnp.sqrt(jnp.sum((O_mat @ dp_actual) ** 2) / (spec["n_twists"] * spec["n_walkers"])))
        self.assertLess(abs(float(met["dp_fs_norm"]) - explicit_fs), 1e-10)

        # 2. Tight FS constraint strictly enforces |lr| * ||dp_clipped||_FS <= fs_norm_constraint
        delta_fs = 1e-3
        step_tight = make_vmc_step(
            spec, micro_batch=4, optimizer="minsr", momentum_beta=0.0,
            mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
            fs_norm_constraint=delta_fs, max_update_norm=100.0, return_metrics=True,
        )
        c1_t, (_, _, met_t) = step_tight(c0, lr)
        self.assertAlmostEqual(float(met_t["was_clipped"]), 1.0, places=12)
        dp_clipped, _ = ravel_pytree(jax.tree_util.tree_map(lambda a, b: a - b, p_pre, c1_t[0]))
        actual_step_fs = float(jnp.sqrt(jnp.sum((O_mat @ dp_clipped) ** 2) / (spec["n_twists"] * spec["n_walkers"])))
        self.assertLessEqual(actual_step_fs, delta_fs + 1e-9)
        self.assertAlmostEqual(actual_step_fs, delta_fs, places=6)

        # 3. streaming_cgsr exact FS norm & parameter parity with isotropic minsr
        step_minsr_iso = make_vmc_step(
            spec, micro_batch=4, optimizer="minsr", minsr_damping_mode="isotropic",
            minsr_iso_damping=1e-2, momentum_beta=0.0, mcmc_proposal="core_valence_aniso",
            clip_mode="fubini_study", fs_norm_constraint=0.05, max_update_norm=10.0,
            return_metrics=True,
        )
        step_cgsr = make_vmc_step(
            spec, micro_batch=4, optimizer="streaming_cgsr", cg_damping=1e-2,
            cg_iters=40, cg_tol=1e-10, momentum_beta=0.0, mcmc_proposal="core_valence_aniso",
            clip_mode="fubini_study", fs_norm_constraint=0.05, max_update_norm=10.0,
            return_metrics=True,
        )
        cm, (_, _, met_m) = step_minsr_iso(init_carry(spec, step_size=0.10, optimizer="minsr"), lr)
        cc, (_, _, met_c) = step_cgsr(init_carry(spec, step_size=0.10, optimizer="streaming_cgsr"), lr)
        self.assertLess(abs(float(met_m["dp_fs_norm"]) - float(met_c["dp_fs_norm"])), 1e-6)
        max_pdiff = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(
            jax.tree_util.tree_leaves(cm[0]), jax.tree_util.tree_leaves(cc[0])
        ))
        self.assertLess(max_pdiff, 1e-6)

        # 4. donate_carry and 1-device sharded parity under aniso + fubini_study
        step_don = make_vmc_step(
            spec, micro_batch=4, optimizer="minsr", momentum_beta=0.0,
            mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
            fs_norm_constraint=0.05, donate_carry=True, return_metrics=True,
        )
        step_nodon = make_vmc_step(
            spec, micro_batch=4, optimizer="minsr", momentum_beta=0.0,
            mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
            fs_norm_constraint=0.05, donate_carry=False, return_metrics=True,
        )
        cd0, (ed0, _, md0) = step_nodon(init_carry(spec, step_size=0.10, optimizer="minsr"), lr)
        cd1, (ed1, _, md1) = step_don(init_carry(spec, step_size=0.10, optimizer="minsr"), lr)
        self.assertLess(float(jnp.abs(ed0 - ed1)), 1e-13)
        self.assertLess(float(jnp.abs(md0["dp_fs_norm"] - md1["dp_fs_norm"])), 1e-13)

        sh_step = make_sharded_vmc_step(
            spec, micro_batch=4, n_devices=1, optimizer="minsr", momentum_beta=0.0,
            mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
            fs_norm_constraint=0.05, donate_carry=True, return_metrics=True,
        )
        cs, (es, _, ms) = sh_step(init_sharded_carry(spec, n_devices=1, step_size=0.10, optimizer="minsr"), lr)
        self.assertTrue(bool(jnp.all(jnp.isfinite(es))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(ms["dp_fs_norm"]))))

    @_slow
    def test_multiepoch_streaming_spring_spectral_recovery(self):
        from jax.flatten_util import ravel_pytree

        spec = make_lih_spec(
            supercell=(1, 1, 1), cell_type="primitive", n_walkers=16,
            seed=202, dtype="float64", d1=12, d2=6, n_det=2, n_layers=1, mcmc_steps=2,
            twists=[(0.0, 0.0, 0.0)],
        )
        lr = jnp.asarray(0.01, dtype=jnp.float64)
        c_ref = init_carry(spec, step_size=0.10, optimizer="minsr")

        step_exact = make_vmc_step(
            spec, micro_batch=2, optimizer="minsr",
            minsr_damping_mode="isotropic", minsr_iso_damping=1e-4, momentum_beta=0.0,
            mcmc_proposal="core_valence_aniso", clip_mode="l2", max_update_norm=100.0,
        )
        step_sp1 = make_vmc_step(
            spec, micro_batch=2, optimizer="streaming_spring",
            spring_mu=0.0, spring_damping=1e-4, spring_shuffle=False, spring_epochs=1,
            mcmc_proposal="core_valence_aniso", clip_mode="l2", max_update_norm=100.0,
            coupling_guard=False,
        )
        step_sp4 = make_vmc_step(
            spec, micro_batch=2, optimizer="streaming_spring",
            spring_mu=0.0, spring_damping=1e-4, spring_shuffle=True, spring_epochs=4,
            mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
            fs_norm_constraint=100.0, max_update_norm=100.0, return_metrics=True,
        )

        p0 = c_ref[0]
        c_ex, _ = step_exact(c_ref, lr)
        c_s1, _ = step_sp1(init_carry(spec, step_size=0.10, optimizer="streaming_spring"), lr)
        c_s4, (_, _, met_s4) = step_sp4(init_carry(spec, step_size=0.10, optimizer="streaming_spring"), lr)

        dp_ex, _ = ravel_pytree(jax.tree_util.tree_map(lambda a, b: a - b, p0, c_ex[0]))
        dp_s1, _ = ravel_pytree(jax.tree_util.tree_map(lambda a, b: a - b, p0, c_s1[0]))
        dp_s4, _ = ravel_pytree(jax.tree_util.tree_map(lambda a, b: a - b, p0, c_s4[0]))

        cos1 = float(jnp.dot(dp_ex, dp_s1) / (jnp.linalg.norm(dp_ex) * jnp.linalg.norm(dp_s1) + 1e-12))
        cos4 = float(jnp.dot(dp_ex, dp_s4) / (jnp.linalg.norm(dp_ex) * jnp.linalg.norm(dp_s4) + 1e-12))
        rel_err1 = float(jnp.linalg.norm(dp_s1 - dp_ex) / jnp.linalg.norm(dp_ex))
        rel_err4 = float(jnp.linalg.norm(dp_s4 - dp_ex) / jnp.linalg.norm(dp_ex))
        self.assertGreater(cos4, cos1)
        self.assertGreater(cos4, 0.6)
        self.assertLess(rel_err4, rel_err1)
        self.assertGreater(float(met_s4["dp_fs_norm"]), 0.0)

    def test_coupling_guard_and_coupled_entrypoints(self):
        import warnings
        from periodic_nvmc import (
            make_coupled_burnin_fn,
            make_coupled_vmc_step,
            make_heg_spec,
            recommend_coupled_config,
        )

        spec = self.spec_fp64

        # 1. Coupling guard warns on uncoupled heavy-atom minsr+isotropic and 1-epoch multi-chunk spring
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            make_vmc_step(spec, micro_batch=4, optimizer="minsr", mcmc_proposal="isotropic")
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in w_rec))

        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            make_vmc_step(
                spec, micro_batch=2, optimizer="streaming_spring",
                spring_epochs=1, mcmc_proposal="core_valence_aniso",
            )
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in w_rec))

        # 2. Zero warnings on coupled heavy-atom config or HEG
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            step_coupled, cfg = make_coupled_vmc_step(spec, return_metrics=True)
        self.assertEqual(len([w for w in w_rec if issubclass(w.category, RuntimeWarning)]), 0)
        self.assertTrue(cfg["is_heavy_core_valence"])
        self.assertEqual(cfg["mcmc_proposal"], "core_valence_aniso")
        self.assertEqual(cfg["optimizer"], "minsr")
        self.assertEqual(cfg["clip_mode"], "fubini_study")
        self.assertEqual(cfg["momentum_beta"], 0.0)

        # 3. Adaptive coupled burn-in returns equilibrated walkers and adapted step size
        burnin_fn, b_cfg = make_coupled_burnin_fn(spec, burnin_steps=15, adapt_every=5, return_step_size=True)
        w_eq, ss_eq, acc_eq = burnin_fn(spec["params"], spec["walkers"], jax.random.PRNGKey(303))
        self.assertEqual(w_eq.shape, spec["walkers"].shape)
        self.assertEqual(ss_eq.shape, (spec["n_twists"],))
        self.assertGreater(float(acc_eq), 0.0)
        self.assertLessEqual(float(acc_eq), 1.0)

        carry = init_carry(spec, step_size=float(jnp.mean(ss_eq)), optimizer=cfg["optimizer"])
        carry = (carry[0], carry[1], w_eq, ss_eq, carry[4])
        carry, (e_m, v_m, met) = step_coupled(carry, jnp.asarray(cfg["recommended_lr"], dtype=jnp.float64))
        self.assertTrue(bool(jnp.isfinite(e_m)) and bool(jnp.isfinite(v_m)))
        self.assertTrue(bool(jnp.isfinite(met["dp_fs_norm"])))

        # 4. Budget tiering and prefer_exact=False fallback
        cfg_tight = recommend_coupled_config(spec, memory_budget_gb=1e-6, prefer_exact=True)
        self.assertEqual(cfg_tight["optimizer"], "streaming_cgsr")
        cfg_sp = recommend_coupled_config(spec, prefer_exact=False)
        self.assertEqual(cfg_sp["optimizer"], "streaming_spring")
        self.assertGreaterEqual(cfg_sp["step_kwargs"]["spring_epochs"], 3)
        self.assertTrue(cfg_sp["step_kwargs"]["spring_shuffle"])

        heg = make_heg_spec(n_e=4, n_walkers=4, dtype="float64", d1=8, d2=4, n_det=1, n_layers=1)
        cfg_heg = recommend_coupled_config(heg)
        self.assertFalse(cfg_heg["is_heavy_core_valence"])
        self.assertEqual(cfg_heg["mcmc_proposal"], "isotropic")

    @_slow
    def test_exact_projected_momentum_minsr_full_batch_spring(self):
        from jax.flatten_util import ravel_pytree
        import periodic_nvmc.core as gc
        from periodic_nvmc import (
            init_sharded_carry,
            make_sharded_vmc_step,
            recommend_coupled_config,
        )

        spec = self.spec_fp64
        # 1. Regime-aware fidelity trust region (production vs cold_start) and projected momentum defaults
        cfg = recommend_coupled_config(spec)
        self.assertEqual(cfg["regime"], "production")
        self.assertEqual(cfg["step_kwargs"]["minsr_spring_mu"], 0.85)
        self.assertAlmostEqual(cfg["fs_norm_constraint"], 0.08, places=6)
        self.assertAlmostEqual(
            cfg["recommended_lr"],
            round(0.056 / float(np.sqrt(spec["n_e"])), 4),
            places=6,
        )
        cfg_cold = recommend_coupled_config(spec, regime="cold_start")
        self.assertAlmostEqual(
            cfg_cold["fs_norm_constraint"],
            round(0.15 * float(np.sqrt(spec["n_e"])), 4),
            places=6,
        )
        self.assertAlmostEqual(cfg_cold["recommended_lr"], 0.10, places=6)
        cfg_tight = recommend_coupled_config(spec, memory_budget_gb=1e-6, prefer_exact=True)
        self.assertEqual(cfg_tight["optimizer"], "streaming_cgsr")
        self.assertEqual(cfg_tight["step_kwargs"]["cg_mu"], 0.85)

        # 2. Exact Fubini-Study norm parity on step 2 (non-zero prior momentum opt_state!)
        step_mu = make_vmc_step(
            spec, micro_batch=4, optimizer="minsr", momentum_beta=0.0,
            minsr_spring_mu=0.85, mcmc_proposal="core_valence_aniso",
            clip_mode="fubini_study", fs_norm_constraint=1e6, max_update_norm=1e6,
            return_metrics=True,
        )
        carry0 = init_carry(spec, step_size=0.08, optimizer="minsr")
        lr_val = jnp.asarray(0.02, dtype=jnp.float64)
        carry1, (_, _, met1) = step_mu(carry0, lr_val)
        # Step 1 has opt_state == 0, Step 2 exercises non-zero dp_prior = 0.85 * dp_1
        p1 = carry1[0]
        carry2, (_, _, met2) = step_mu(carry1, lr_val)
        p2, opt2, w2, _, _ = carry2

        # Compute brute-force ||dp_2||_FS = sqrt((1/N_w) ||O(p1, w2) dp_2||_2^2)
        dp2_flat = (ravel_pytree(p1)[0] - ravel_pytree(p2)[0]) / float(lr_val)
        opt2_flat = ravel_pytree(opt2)[0]
        self.assertLess(float(jnp.max(jnp.abs(dp2_flat - opt2_flat))), 1e-12)

        L = gc._spec_lattice(spec)
        atoms, charges = spec["atoms"], spec["charges"]
        n_up = int(spec["n_up"])
        kvec = spec["kvecs_arr"][0]
        r_w = w2[0]
        g_re, g_im = jax.vmap(
            lambda rr: gc._log_psi_re_im_grads_single(
                p1, rr, kvec, L, n_up, atoms, jnp.float64, jnp.float64, charges=charges
            )
        )(r_w)
        U_re = gc._flatten_batch_tree(g_re)
        U_im = gc._flatten_batch_tree(g_im)
        U_re = U_re - jnp.mean(U_re, axis=0, keepdims=True)
        U_im = U_im - jnp.mean(U_im, axis=0, keepdims=True)
        O_mat = jnp.concatenate([U_re, U_im], axis=0)
        O_dp = O_mat @ dp2_flat
        fs_brute = float(jnp.sqrt(jnp.dot(O_dp, O_dp) / float(spec["n_walkers"])))
        self.assertAlmostEqual(float(met2["dp_fs_norm"]), fs_brute, places=10)

        # 3. Verify 1-device sharded_vmc_step exact parity with make_vmc_step across 2 steps
        spec_nomc = dict(spec)
        spec_nomc["mcmc_steps"] = 0
        s_single = make_vmc_step(
            spec_nomc, micro_batch=4, optimizer="minsr", momentum_beta=0.0,
            minsr_spring_mu=0.85, mcmc_proposal="core_valence_aniso",
            clip_mode="fubini_study", fs_norm_constraint=1e6, max_update_norm=1e6,
            return_metrics=True,
        )
        sh_step = make_sharded_vmc_step(
            spec_nomc, micro_batch=4, n_devices=1, optimizer="minsr", momentum_beta=0.0,
            minsr_spring_mu=0.85, mcmc_proposal="core_valence_aniso",
            clip_mode="fubini_study", fs_norm_constraint=1e6, max_update_norm=1e6,
            return_metrics=True,
        )
        c0 = init_carry(spec_nomc, step_size=0.08, optimizer="minsr")
        c1, (_, _, m1) = s_single(c0, lr_val)
        c2, (_, _, m2) = s_single(c1, lr_val)
        sh_c0 = init_sharded_carry(spec_nomc, n_devices=1, step_size=0.08, optimizer="minsr")
        sh_c1, (_, _, sm1) = sh_step(sh_c0, lr_val)
        sh_c2, (_, _, sm2) = sh_step(sh_c1, lr_val)
        p2_sh = jax.tree_util.tree_map(lambda x: x[0], sh_c2[0])
        p2_diff = float(jnp.max(jnp.abs(ravel_pytree(c2[0])[0] - ravel_pytree(p2_sh)[0])))
        self.assertLess(p2_diff, 1e-11)
        self.assertAlmostEqual(float(m2["dp_fs_norm"]), float(sm2["dp_fs_norm"][0]), places=10)

    @_slow
    def test_p1_single_buffer_minsr_multitwist_and_sharded_parity(self):
        from jax.flatten_util import ravel_pytree
        import periodic_nvmc.core as gc
        from periodic_nvmc import init_sharded_carry, make_sharded_vmc_step

        # 1. Multi-twist exactness of Pass-2A scalar-sum VJP pre-centering + single interleaved O buffer
        spec_mt = make_lih_spec(
            supercell=(1, 1, 1), cell_type="primitive", n_walkers=8,
            seed=303, dtype="float64", d1=10, d2=5, n_det=2, n_layers=1,
            mcmc_steps=0, twists=[(0.0, 0.0, 0.0), (0.25, 0.125, -0.125)],
        )
        lr_val = jnp.asarray(0.015, dtype=jnp.float64)
        step_mt = make_vmc_step(
            spec_mt, micro_batch=4, optimizer="minsr", momentum_beta=0.0,
            minsr_spring_mu=0.85, minsr_damping_mode="isotropic", minsr_iso_damping=1e-2,
            mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
            fs_norm_constraint=1e6, max_update_norm=1e6, return_metrics=True,
        )
        c0 = init_carry(spec_mt, step_size=0.08, optimizer="minsr")
        c1, (_, _, _) = step_mt(c0, lr_val)
        c2, (_, _, met2) = step_mt(c1, lr_val)

        # Brute-force reference on step 2 (non-zero prior opt_state from step 1)
        p1 = c1[0]
        dp_prior_ref = 0.85 * ravel_pytree(c1[1])[0]
        L = gc._spec_lattice(spec_mt)
        atoms, charges = spec_mt["atoms"], spec_mt["charges"]
        n_up = int(spec_mt["n_up"])
        w_all = spec_mt["walkers"].reshape(-1, spec_mt["n_e"], 3)
        k_all = jnp.repeat(spec_mt["kvecs_arr"], spec_mt["n_walkers"], axis=0)
        el_batch_mt, _, _ = make_energy_fn(spec_mt)
        E_loc_ref = el_batch_mt(p1, w_all, k_all).reshape(spec_mt["n_twists"], spec_mt["n_walkers"])
        d_tw_ref = jax.vmap(gc.ref_clip_and_center_el)(E_loc_ref)
        e_re_c = jnp.real(d_tw_ref).reshape(-1)
        e_im_c = jnp.imag(d_tw_ref).reshape(-1)
        # Per-twist centered O
        g_re, g_im = jax.vmap(
            lambda rr, kv: gc._log_psi_re_im_grads_single(
                p1, rr, kv, L, n_up, atoms, jnp.float64, jnp.float64, charges=charges,
            )
        )(w_all, k_all)
        U_re = gc._flatten_batch_tree(g_re).reshape(spec_mt["n_twists"], spec_mt["n_walkers"], -1)
        U_im = gc._flatten_batch_tree(g_im).reshape(spec_mt["n_twists"], spec_mt["n_walkers"], -1)
        U_re = (U_re - jnp.mean(U_re, axis=1, keepdims=True)).reshape(-1, dp_prior_ref.shape[0])
        U_im = (U_im - jnp.mean(U_im, axis=1, keepdims=True)).reshape(-1, dp_prior_ref.shape[0])
        O_ref = jnp.concatenate([U_re, U_im], axis=0)
        eps_ref = 2.0 * jnp.concatenate([e_re_c, e_im_c], axis=0)
        N_tot = float(spec_mt["n_twists"] * spec_mt["n_walkers"])
        T_ref = (O_ref @ O_ref.T) / N_tot
        T_reg = T_ref + 1e-2 * jnp.eye(T_ref.shape[0], dtype=jnp.float64)
        rhs = eps_ref - (O_ref @ dp_prior_ref)
        v_ref = jnp.linalg.solve(T_reg, rhs)
        dp_ref = dp_prior_ref + (O_ref.T @ v_ref) / N_tot
        dp_actual = (ravel_pytree(p1)[0] - ravel_pytree(c2[0])[0]) / float(lr_val)
        self.assertLess(float(jnp.max(jnp.abs(dp_actual - dp_ref))), 1e-11)
        fs_ref = float(jnp.sqrt(jnp.sum((O_ref @ dp_ref) ** 2) / N_tot))
        self.assertAlmostEqual(float(met2["dp_fs_norm"]), fs_ref, places=10)

        # 2. Sharded vs single-device parity for float32 Jacobian, isotropic damping, and gram_precision="tf32"
        for damp_mode, gprec in [("adaptive", "highest"), ("isotropic", "highest"), ("adaptive", "tf32")]:
            s_1d = make_vmc_step(
                spec_mt, micro_batch=4, optimizer="minsr", momentum_beta=0.0,
                minsr_spring_mu=0.85, minsr_jac_dtype="float32",
                minsr_damping_mode=damp_mode, minsr_iso_damping=1e-2,
                minsr_gram_precision=gprec,
                mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
                fs_norm_constraint=0.1, return_metrics=True,
            )
            s_sh = make_sharded_vmc_step(
                spec_mt, micro_batch=4, n_devices=1, optimizer="minsr", momentum_beta=0.0,
                minsr_spring_mu=0.85, minsr_jac_dtype="float32",
                minsr_damping_mode=damp_mode, minsr_iso_damping=1e-2,
                minsr_gram_precision=gprec,
                mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
                fs_norm_constraint=0.1, return_metrics=True,
            )
            ca, _ = s_1d(init_carry(spec_mt, step_size=0.08, optimizer="minsr"), lr_val)
            cb, (_, _, mb) = s_1d(ca, lr_val)
            sca, _ = s_sh(init_sharded_carry(spec_mt, n_devices=1, step_size=0.08, optimizer="minsr"), lr_val)
            scb, (_, _, smb) = s_sh(sca, lr_val)
            p_sh = jax.tree_util.tree_map(lambda x: x[0], scb[0])
            diff = float(jnp.max(jnp.abs(ravel_pytree(cb[0])[0] - ravel_pytree(p_sh)[0])))
            self.assertLess(diff, 1e-6, msg=f"Sharded parity failed for {damp_mode}/{gprec}: {diff}")
            self.assertLess(abs(float(mb["dp_fs_norm"]) - float(smb["dp_fs_norm"][0])), 1e-6)

        # 3. Verify single-buffer 1x O XLA temp scaling slope (eliminates legacy 2x-4x O copy bloat)
        temps, o_sizes = [], []
        for nw_chk in (128, 256):
            spec_mem = make_lih_spec(
                supercell=(1, 1, 1), cell_type="primitive", n_walkers=nw_chk,
                seed=42, dtype="mixed_fp32", d1=32, d2=12, n_det=4, n_layers=2, mcmc_steps=0,
            )
            n_params = int(sum(x.size for x in jax.tree_util.tree_leaves(spec_mem["params"])))
            o_sizes.append(2 * nw_chk * n_params * 4)
            step_mem = make_vmc_step(
                spec_mem, micro_batch=16, optimizer="minsr", minsr_jac_dtype="float32",
                minsr_spring_mu=0.85, mcmc_proposal="core_valence_aniso",
                clip_mode="fubini_study", fs_norm_constraint=0.08,
            )
            c_mem = init_carry(spec_mem, optimizer="minsr")
            compiled = step_mem.lower(c_mem, jnp.asarray(0.02, dtype=jnp.float64)).compile()
            ma = compiled.memory_analysis()
            temps.append(float(getattr(ma, "temp_size_in_bytes", 0)) if ma is not None else 0.0)
        if temps[0] > 0.0 and temps[1] > 0.0:
            # Marginal slope dTemp / dO should be ~1.00x (plus small Gram delta), well below legacy >=2.0x
            dtemp_do = (temps[1] - temps[0]) / float(o_sizes[1] - o_sizes[0])
            self.assertLess(dtemp_do, 1.25)

    def test_p1_gram_only_tf32_hlo_emission(self):
        with jax.default_matmul_precision("highest"):
            spec = make_lih_spec(
                supercell=(1, 1, 1), cell_type="primitive", n_walkers=8,
                seed=7, dtype="mixed_fp32", d1=12, d2=6, n_det=2, n_layers=1, mcmc_steps=0,
            )
            c0 = init_carry(spec, optimizer="minsr")
            lr = jnp.asarray(0.01, dtype=jnp.float64)

            step_ieee = make_vmc_step(
                spec, micro_batch=4, optimizer="minsr",
                minsr_jac_dtype="float32", minsr_gram_precision="highest",
                mcmc_proposal="core_valence_aniso",
            )
            step_tf32 = make_vmc_step(
                spec, micro_batch=4, optimizer="minsr",
                minsr_jac_dtype="float32", minsr_gram_precision="tf32",
                mcmc_proposal="core_valence_aniso",
            )
            hlo_ieee = step_ieee.lower(c0, lr).as_text()
            hlo_tf32 = step_tf32.lower(c0, lr).as_text()
            self.assertEqual(hlo_ieee.count("precision = [DEFAULT, DEFAULT]"), 0)
            self.assertEqual(hlo_tf32.count("precision = [DEFAULT, DEFAULT]"), 1)
            self.assertGreater(hlo_tf32.count("precision = [HIGHEST, HIGHEST]"), 0)

    def test_p0_recommend_coupled_config_device_limit_clamping(self):
        from unittest import mock
        import periodic_nvmc.core as gc
        from periodic_nvmc import recommend_coupled_config

        spec = self.spec_fp64
        with mock.patch.object(gc, "_detect_device_memory_limit_gb", return_value=24.0):
            cfg_clamped = recommend_coupled_config(spec, memory_budget_gb=64.0, clamp_to_device_limit=True)
            self.assertAlmostEqual(cfg_clamped["device_memory_limit_gb"], 24.0, places=4)
            self.assertAlmostEqual(cfg_clamped["effective_memory_budget_gb"], 24.0, places=4)
            self.assertIsNone(cfg_clamped["step_kwargs"]["minsr_gram_precision"])

            cfg_unclamped = recommend_coupled_config(spec, memory_budget_gb=64.0, clamp_to_device_limit=False)
            self.assertAlmostEqual(cfg_unclamped["effective_memory_budget_gb"], 64.0, places=4)

            # Tiny simulated device (1 MB) must force downgrade to streaming_cgsr even if memory_budget_gb=64
            with mock.patch.object(gc, "_detect_device_memory_limit_gb", return_value=1e-3):
                cfg_tiny = recommend_coupled_config(spec, memory_budget_gb=64.0, clamp_to_device_limit=True)
                self.assertEqual(cfg_tiny["optimizer"], "streaming_cgsr")

    def test_ewald_auto_convergence_and_ntwists_specs(self):
        from periodic_nvmc import build_ewald_params, make_hchain_spec, make_heg_spec
        from periodic_nvmc.core import get_closed_shell_kvecs

        # 1. make_heg_spec honors n_twists and preserves legacy single twist
        heg1 = make_heg_spec(6, n_walkers=4, n_twists=1, seed=101, dtype="float64", d1=12, d2=6, n_det=2, n_layers=1)
        heg3 = make_heg_spec(6, n_walkers=4, n_twists=3, seed=101, dtype="float64", d1=12, d2=6, n_det=2, n_layers=1)
        self.assertEqual(heg1["n_twists"], 1)
        self.assertEqual(heg1["kvecs_arr"].shape[0], 1)
        kv_legacy = get_closed_shell_kvecs(3, heg1["L_mat"], twist_frac=[0.13, 0.21, 0.07], dtype=jnp.float64)
        self.assertLess(float(jnp.max(jnp.abs(heg1["kvecs_arr"][0] - kv_legacy))), 1e-13)
        self.assertEqual(heg3["n_twists"], 3)
        self.assertEqual(heg3["kvecs_arr"].shape[0], 3)
        self.assertEqual(heg3["walkers"].shape[0], 3)
        self.assertGreater(float(jnp.max(jnp.abs(heg3["kvecs_arr"][1] - heg3["kvecs_arr"][0]))), 1e-6)

        # 2. make_hchain_spec honors n_twists and defaults to kappa-invariant converged Ewald
        hc = make_hchain_spec(12, n_walkers=4, n_twists=4, seed=112, dtype="float64", d1=12, d2=6, n_det=2, n_layers=1)
        self.assertEqual(hc["n_twists"], 4)
        self.assertEqual(hc["kvecs_arr"].shape[0], 4)
        self.assertEqual(hc["walkers"].shape[0], 4)
        self.assertIsNone(hc["ewald"]["n_real"])
        self.assertIsNone(hc["ewald"]["n_rec"])
        r0 = hc["walkers"][0, 0]
        v_default = float(fast_crystal_potential_energy(r0, hc["atoms"], hc["ewald"]))
        ew_alt = build_ewald_params(
            hc["L_mat"], n_real=None, n_rec=None,
            kappa=1.2 * hc["ewald"]["kappa"], dtype=jnp.float64, atoms=hc["atoms"],
        )
        v_alt = float(fast_crystal_potential_energy(r0, hc["atoms"], ew_alt))
        self.assertLess(abs(v_default - v_alt), 1e-11)

    def test_nodal_singular_determinant_finite_value_and_ke(self):
        from periodic_nvmc.core import ref_build_bloch_matrices, ref_compute_h1

        s = self.spec_fp64
        r0 = s["walkers"][0, 0]
        kv = s["kvecs_list"][0]
        L_mat = jnp.array(s["L_mat"], dtype=jnp.float64)
        h1 = ref_compute_h1(
            s["params"], r0, L_mat, s["n_up"],
            atoms=s["atoms"], charges=s["charges"], trunk_dtype=jnp.float64,
        )
        k_max = int(jnp.argmax(jnp.abs(h1[0])))
        orb_re_mod = jnp.zeros_like(s["params"]["orb_up_re"][0]).at[:, k_max].set(-1.0 / h1[0, k_max])
        p_sing = dict(s["params"])
        p_sing["orb_up_re"] = p_sing["orb_up_re"].at[0].set(orb_re_mod)
        p_sing["orb_up_im"] = p_sing["orb_up_im"].at[0].set(0.0)

        A_up, _ = ref_build_bloch_matrices(
            p_sing, r0, h1, kv, kv, L_mat, s["n_up"],
            atoms=s["atoms"], charges=s["charges"], phys_dtype=jnp.float64,
        )
        self.assertEqual(float(jnp.max(jnp.abs(A_up[0, 0, :]))), 0.0)

        lp = ref_log_psi_complex(
            p_sing, r0, kv, kv, L_mat, s["n_up"],
            atoms=s["atoms"], charges=s["charges"],
            trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
        )
        self.assertTrue(bool(jnp.isfinite(lp)))

        for strat in ("left_tiled", "unblocked"):
            ke = analytical_ke(
                p_sing, r0, kv, kv, L_mat, s["n_up"],
                atoms=s["atoms"], charges=s["charges"],
                trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
                bloch_strategy=strat,
            )
            self.assertTrue(bool(jnp.isfinite(ke)), msg=f"Non-finite KE under {strat}")

    @_slow
    def test_streaming_cgsr_spring_projected_momentum_parity(self):
        from jax.flatten_util import ravel_pytree

        spec = dict(self.spec_fp64, mcmc_steps=0)
        lr_val = jnp.asarray(0.02, dtype=jnp.float64)
        s_minsr = make_vmc_step(
            spec, micro_batch=4, optimizer="minsr",
            minsr_damping_mode="isotropic", minsr_iso_damping=1e-2,
            minsr_spring_mu=0.85, momentum_beta=0.0,
            mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
            fs_norm_constraint=1e6, max_update_norm=1e6, return_metrics=True,
        )
        s_cgsr = make_vmc_step(
            spec, micro_batch=4, optimizer="streaming_cgsr",
            cg_damping=1e-2, cg_iters=60, cg_tol=1e-11, cg_mu=0.85,
            momentum_beta=0.0, mcmc_proposal="core_valence_aniso",
            clip_mode="fubini_study", fs_norm_constraint=1e6, max_update_norm=1e6,
            return_metrics=True,
        )
        cm = init_carry(spec, step_size=0.10, optimizer="minsr")
        cc = init_carry(spec, step_size=0.10, optimizer="streaming_cgsr")
        for _ in range(2):
            cm, (_, _, mm) = s_minsr(cm, lr_val)
            cc, (_, _, mc) = s_cgsr(cc, lr_val)

        p_diff = float(jnp.max(jnp.abs(ravel_pytree(cm[0])[0] - ravel_pytree(cc[0])[0])))
        v_diff = float(jnp.max(jnp.abs(ravel_pytree(cm[1])[0] - ravel_pytree(cc[1]["vel"])[0])))
        fs_diff = abs(float(mm["dp_fs_norm"]) - float(mc["dp_fs_norm"]))
        self.assertLess(p_diff, 1e-7)
        self.assertLess(v_diff, 1e-7)
        self.assertLess(fs_diff, 1e-7)

    @_slow
    def test_minsr_damping_modes_and_dual_spring_convergence(self):
        import warnings
        from jax.flatten_util import ravel_pytree
        import periodic_nvmc.core as gc

        spec = make_lih_spec(
            supercell=(1, 1, 1), cell_type="primitive", n_walkers=16,
            seed=202, dtype="float64", d1=12, d2=6, n_det=2, n_layers=1, mcmc_steps=0,
            twists=[(0.0, 0.0, 0.0)],
        )
        with self.assertRaises(ValueError):
            make_vmc_step(spec, micro_batch=4, optimizer="minsr", minsr_damping_mode="invalid")

        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            make_vmc_step(
                spec, micro_batch=4, optimizer="minsr", minsr_damping_mode="lm",
                mcmc_proposal="core_valence_aniso",
            )
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in w_rec))

        # Exact parameter-space parity for both isotropic and adaptive damping
        lr_val = jnp.asarray(0.01, dtype=jnp.float64)
        p0 = spec["params"]
        L = gc._spec_lattice(spec)
        atoms, charges = spec["atoms"], spec["charges"]
        n_up = int(spec["n_up"])
        w_all = spec["walkers"].reshape(-1, spec["n_e"], 3)
        k_all = jnp.repeat(spec["kvecs_arr"], spec["n_walkers"], axis=0)
        el_b, _, _ = make_energy_fn(spec)
        d_el = gc.ref_clip_and_center_el(el_b(p0, w_all, k_all))
        g_re, g_im = jax.vmap(
            lambda rr, kv: gc._log_psi_re_im_grads_single(
                p0, rr, kv, L, n_up, atoms, jnp.float64, jnp.float64, charges=charges
            )
        )(w_all, k_all)
        U_re = gc._flatten_batch_tree(g_re)
        U_im = gc._flatten_batch_tree(g_im)
        U_re = U_re - jnp.mean(U_re, axis=0, keepdims=True)
        U_im = U_im - jnp.mean(U_im, axis=0, keepdims=True)
        O_mat = jnp.concatenate([U_re, U_im], axis=0)
        rhs = 2.0 * jnp.concatenate([jnp.real(d_el), jnp.imag(d_el)], axis=0)
        n_w = float(spec["n_walkers"])
        T_mat = (O_mat @ O_mat.T) / n_w
        lam_base = 1e-2

        for dmode, lam_eff in [
            ("isotropic", lam_base),
            ("adaptive", 1e-3 * float(jnp.mean(jnp.diag(T_mat))) + lam_base),
        ]:
            step_m = make_vmc_step(
                spec, micro_batch=4, optimizer="minsr",
                minsr_damping_mode=dmode, minsr_iso_damping=lam_base,
                momentum_beta=0.0, mcmc_proposal="core_valence_aniso",
                clip_mode="l2", max_update_norm=100.0,
            )
            cm, _ = step_m(init_carry(spec, step_size=0.10, optimizer="minsr"), lr_val)
            dp_act = (ravel_pytree(p0)[0] - ravel_pytree(cm[0])[0]) / float(lr_val)
            v_ref = jnp.linalg.solve(T_mat + lam_eff * jnp.eye(T_mat.shape[0]), rhs)
            dp_ref = (O_mat.T @ v_ref) / n_w
            self.assertLess(float(jnp.max(jnp.abs(dp_act - dp_ref))), 1e-11)

        # Dual Block-Kaczmarz SPRING monotonically converges to exact isotropic MinSR
        step_ex = make_vmc_step(
            spec, micro_batch=2, optimizer="minsr",
            minsr_damping_mode="isotropic", minsr_iso_damping=1e-2,
            momentum_beta=0.0, mcmc_proposal="core_valence_aniso",
            clip_mode="l2", max_update_norm=100.0,
        )
        c_ex, _ = step_ex(init_carry(spec, step_size=0.10, optimizer="minsr"), lr_val)
        dp_ex = (ravel_pytree(p0)[0] - ravel_pytree(c_ex[0])[0]) / float(lr_val)
        # Single-block exactness proves exact dual Tikhonov formulation
        step_sp_full = make_vmc_step(
            spec, micro_batch=16, optimizer="streaming_spring",
            spring_mu=0.0, spring_damping=1e-2, spring_shuffle=False, spring_epochs=1,
            mcmc_proposal="core_valence_aniso", clip_mode="l2", max_update_norm=100.0,
            coupling_guard=False,
        )
        cs_full, _ = step_sp_full(init_carry(spec, step_size=0.10, optimizer="streaming_spring"), lr_val)
        dp_sp_full = (ravel_pytree(p0)[0] - ravel_pytree(cs_full[0])[0]) / float(lr_val)
        self.assertLess(float(jnp.max(jnp.abs(dp_sp_full - dp_ex))), 1e-11)

        errs = {}
        for ep in (1, 3, 10):
            step_sp = make_vmc_step(
                spec, micro_batch=2, optimizer="streaming_spring",
                spring_mu=0.0, spring_damping=1e-2, spring_shuffle=True, spring_epochs=ep,
                mcmc_proposal="core_valence_aniso", clip_mode="l2", max_update_norm=100.0,
                coupling_guard=False,
            )
            cs, _ = step_sp(init_carry(spec, step_size=0.10, optimizer="streaming_spring"), lr_val)
            dp_sp = (ravel_pytree(p0)[0] - ravel_pytree(cs[0])[0]) / float(lr_val)
            errs[ep] = float(jnp.linalg.norm(dp_sp - dp_ex) / jnp.linalg.norm(dp_ex))
        self.assertLess(errs[3], errs[1])
        self.assertLess(errs[10], errs[3])

        # Well-conditioned convergence check at damping=20.0 (cond(T + 20 I) ~ 12)
        step_ex_wc = make_vmc_step(
            spec, micro_batch=2, optimizer="minsr",
            minsr_damping_mode="isotropic", minsr_iso_damping=20.0,
            momentum_beta=0.0, mcmc_proposal="core_valence_aniso",
            clip_mode="l2", max_update_norm=100.0,
        )
        c_ex_wc, _ = step_ex_wc(init_carry(spec, step_size=0.10, optimizer="minsr"), lr_val)
        dp_ex_wc = (ravel_pytree(p0)[0] - ravel_pytree(c_ex_wc[0])[0]) / float(lr_val)
        step_sp_wc = make_vmc_step(
            spec, micro_batch=2, optimizer="streaming_spring",
            spring_mu=0.0, spring_damping=20.0, spring_shuffle=True, spring_epochs=10,
            mcmc_proposal="core_valence_aniso", clip_mode="l2", max_update_norm=100.0,
            coupling_guard=False,
        )
        cs_wc, _ = step_sp_wc(init_carry(spec, step_size=0.10, optimizer="streaming_spring"), lr_val)
        dp_sp_wc = (ravel_pytree(p0)[0] - ravel_pytree(cs_wc[0])[0]) / float(lr_val)
        rel_err_wc = float(jnp.linalg.norm(dp_sp_wc - dp_ex_wc) / jnp.linalg.norm(dp_ex_wc))
        self.assertLess(rel_err_wc, 5e-2)

    @_slow
    def test_streaming_kfac_lr_trust_region_and_multitwist_centering(self):
        import periodic_nvmc.core as gc

        spec_mt = make_lih_spec(
            supercell=(1, 1, 1), cell_type="primitive", n_walkers=8,
            seed=303, dtype="float64", d1=10, d2=5, n_det=2, n_layers=1,
            mcmc_steps=0, twists=[(0.0, 0.0, 0.0), (0.25, 0.125, -0.125)],
        )
        # 1. lr^2 trust-region scaling
        step_kf = make_vmc_step(
            spec_mt, micro_batch=4, optimizer="streaming_kfac",
            kfac_centered=True, kfac_norm_constraint=1e-3,
            momentum_beta=0.0, mcmc_proposal="core_valence_aniso", return_metrics=True,
        )
        c_small, (_, _, m_small) = step_kf(
            init_carry(spec_mt, step_size=0.08, optimizer="streaming_kfac"),
            jnp.asarray(1e-4, dtype=jnp.float64),
        )
        _, (_, _, m_large) = step_kf(
            init_carry(spec_mt, step_size=0.08, optimizer="streaming_kfac"),
            jnp.asarray(10.0, dtype=jnp.float64),
        )
        self.assertAlmostEqual(float(m_small["clip_scale"]), 1.0, places=12)
        self.assertAlmostEqual(float(m_small["was_clipped"]), 0.0, places=12)
        self.assertLess(float(m_large["clip_scale"]), 1.0)
        self.assertAlmostEqual(float(m_large["was_clipped"]), 1.0, places=12)

        # 2. Exact manual per-twist centered F_diag and G_cur parity
        p0 = spec_mt["params"]
        L = gc._spec_lattice(spec_mt)
        atoms, charges = spec_mt["atoms"], spec_mt["charges"]
        n_e, n_up = int(spec_mt["n_e"]), int(spec_mt["n_up"])
        n_dn = n_e - n_up
        el_b, _, _ = make_energy_fn(spec_mt)
        kfac_n_loc = {
            wk: float(n_e * n_e) if wk.startswith("w2") else float(n_e)
            for wk, _ in gc._kfac_dense_pairs(p0)
        }
        for ok in ("orb_up_re", "orb_up_im"):
            kfac_n_loc[ok] = float(n_up)
        for ok in ("orb_dn_re", "orb_dn_im"):
            kfac_n_loc[ok] = float(n_dn)

        F_tw_list, G_tw_list = [], []
        for t in range(spec_mt["n_twists"]):
            r_tw = spec_mt["walkers"][t]
            kv_tw = spec_mt["kvecs_arr"][t]
            kv_b = jnp.broadcast_to(kv_tw[None, :, :], (r_tw.shape[0], kv_tw.shape[0], 3))
            d_tw = gc.ref_clip_and_center_el(el_b(p0, r_tw, kv_b))
            _, gr, gi, fsq, _, Gw, gzr, gzi = jax.vmap(
                lambda rr, de: gc._kfac_single_walker_stats(
                    p0, rr, kv_tw, de, L, n_e, n_up, atoms, charges, jnp.float64, jnp.float64
                )
            )(r_tw, d_tw)
            mr = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), gr)
            mi = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), gi)
            fm = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), fsq)
            F_t = jax.tree_util.tree_map(lambda fs, a, b: jnp.maximum(fs - a ** 2 - b ** 2, 0.0), fm, mr, mi)
            F_tw_list.append(F_t)
            G_t = {}
            for k in Gw.keys():
                g_mean = jnp.mean(Gw[k], axis=0)
                mr_k = jnp.mean(gzr[k], axis=0)
                mi_k = jnp.mean(gzi[k], axis=0)
                nl = kfac_n_loc[k]
                if mr_k.ndim == 1:
                    corr = nl * (jnp.outer(mr_k, mr_k) + jnp.outer(mi_k, mi_k))
                else:
                    corr = nl * (
                        jnp.einsum("ki,kj->kij", mr_k, mr_k) + jnp.einsum("ki,kj->kij", mi_k, mi_k)
                    )
                G_t[k] = g_mean - corr
            G_tw_list.append(G_t)

        F_ref = jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), F_tw_list[0], F_tw_list[1])
        G_ref = jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), G_tw_list[0], G_tw_list[1])
        max_f_err = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(
            jax.tree_util.tree_leaves(c_small[1]["F_diag"]), jax.tree_util.tree_leaves(F_ref)
        ))
        max_g_err = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(
            jax.tree_util.tree_leaves(c_small[1]["G"]), jax.tree_util.tree_leaves(G_ref)
        ))
        self.assertLess(max_f_err, 1e-12)
        self.assertLess(max_g_err, 1e-12)

    @_slow
    def test_multidevice_sharded_parity_and_coupled_dispatch(self):
        from jax.flatten_util import ravel_pytree
        from periodic_nvmc import (
            init_sharded_carry,
            make_coupled_vmc_step,
            make_sharded_vmc_step,
            recommend_coupled_config,
        )

        n_dev = min(2, jax.local_device_count())
        spec_mt = make_lih_spec(
            supercell=(1, 1, 1), cell_type="primitive", n_walkers=8,
            seed=303, dtype="float64", d1=10, d2=5, n_det=2, n_layers=1,
            mcmc_steps=0, twists=[(0.0, 0.0, 0.0), (0.25, 0.125, -0.125)],
        )
        # Multi-device non-exact fallback must select sharded-compatible streaming_kfac
        cfg_kfac_md = recommend_coupled_config(spec_mt, n_devices=2, prefer_exact=False)
        self.assertEqual(cfg_kfac_md["optimizer"], "streaming_kfac")
        self.assertTrue(cfg_kfac_md["step_kwargs"]["kfac_centered"])
        self.assertTrue(cfg_kfac_md["is_sharded"])

        lr_val = jnp.asarray(0.015, dtype=jnp.float64)
        # 1. make_coupled_vmc_step dispatches to sharded pmap when n_devices == 2
        if n_dev == 2:
            step_coupled_md, cfg_md = make_coupled_vmc_step(spec_mt, n_devices=2, return_metrics=True)
            self.assertTrue(cfg_md["is_sharded"])
            sc0 = init_sharded_carry(spec_mt, n_devices=2, step_size=0.08, optimizer=cfg_md["optimizer"])
            sc1, (e_md, _, m_md) = step_coupled_md(sc0, lr_val)
            self.assertTrue(bool(jnp.all(jnp.isfinite(e_md))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(m_md["dp_fs_norm"]))))

        # 2. Exact 2-step parity between 1-device make_vmc_step and n_dev make_sharded_vmc_step
        cases = [
            ("minsr", dict(
                minsr_damping_mode="isotropic", minsr_iso_damping=1e-2,
                minsr_spring_mu=0.85, minsr_jac_dtype="float64",
                momentum_beta=0.0, clip_mode="fubini_study", fs_norm_constraint=0.1,
            ), 1e-11),
            ("minsr", dict(
                minsr_damping_mode="isotropic", minsr_iso_damping=1e-2,
                minsr_spring_mu=0.85, minsr_jac_dtype="float32",
                momentum_beta=0.0, clip_mode="fubini_study", fs_norm_constraint=0.1,
            ), 1e-4),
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
                spec_mt, micro_batch=4, optimizer=opt_name,
                mcmc_proposal="core_valence_aniso", return_metrics=True, **kw,
            )
            s_sh = make_sharded_vmc_step(
                spec_mt, micro_batch=4, n_devices=n_dev, optimizer=opt_name,
                mcmc_proposal="core_valence_aniso", return_metrics=True, **kw,
            )
            c1 = init_carry(spec_mt, step_size=0.08, optimizer=opt_name)
            csh = init_sharded_carry(spec_mt, n_devices=n_dev, step_size=0.08, optimizer=opt_name)
            for _ in range(2):
                c1, (_, _, m1) = s_1d(c1, lr_val)
                csh, (_, _, msh) = s_sh(csh, lr_val)
            p_sh = jax.tree_util.tree_map(lambda x: x[0], csh[0])
            p_diff = float(jnp.max(jnp.abs(ravel_pytree(c1[0])[0] - ravel_pytree(p_sh)[0])))
            self.assertLess(p_diff, tol, msg=f"Sharded parity failed for {opt_name} ({kw}) on {n_dev} dev: {p_diff}")
            fs_ref_val = float(m1["dp_fs_norm"])
            fs_diff = abs(fs_ref_val - float(msh["dp_fs_norm"][0])) / max(abs(fs_ref_val), 1.0)
            self.assertLess(
                fs_diff, tol,
                msg=f"Sharded dp_fs_norm parity failed for {opt_name} ({kw}) on {n_dev} dev: {fs_diff}",
            )


if __name__ == "__main__":
    unittest.main()


