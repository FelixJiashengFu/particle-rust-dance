//! Parity tests verifying f32 and f64 instantiations of the unified scalar-generic
//! physics kernels agree within f32 rounding tolerance across all radial potentials,
//! quintic switch taper, external forces, and SoftWall boundaries.

use glam::{DVec3, Vec3};

use crate::gpu_types::{
    PairInteractionGpu, SpeciesGpu, INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP,
    INDIV_MAGNETIC, PAIR_BUCKINGHAM, PAIR_COULOMB, PAIR_GAUSSIAN, PAIR_HARMONIC,
    PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE, PAIR_SUTTON_CHEN, PAIR_WCA, PAIR_YUKAWA,
};

use super::{
    buckingham_real, coulomb_real, coulomb_shift_real, embedding_energy_real, embedding_slope_real,
    eval_individual_forces_real, eval_lj_entry_real, eval_radial_entry_real,
    eval_soft_wall_forces_real, gaussian_real, harmonic_real, lennard_jones_real,
    metal_density_real, mie_validated_norm_real, mie_with_norm_real, morse_real,
    shifted_force_lj_with_cut_real, switch_real, wca_real, yukawa_v_shift_real,
    yukawa_with_shift_real, PairInvariantsReal,
};

fn assert_close_pair(label: &str, v32: f32, f32_val: f32, v64: f64, f64_val: f64, rel_tol: f64) {
    let v_scale = v64.abs().max(1.0);
    let f_scale = f64_val.abs().max(1.0);
    let v_err = (f64::from(v32) - v64).abs() / v_scale;
    let f_err = (f64::from(f32_val) - f64_val).abs() / f_scale;
    assert!(
        v_err <= rel_tol,
        "{label}: V mismatch f32={v32} f64={v64} rel_err={v_err:.3e} tol={rel_tol:.3e}"
    );
    assert!(
        f_err <= rel_tol,
        "{label}: F mismatch f32={f32_val} f64={f64_val} rel_err={f_err:.3e} tol={rel_tol:.3e}"
    );
}

fn assert_close_vec3(label: &str, a: Vec3, b: DVec3, rel_tol: f64) {
    let scale = b.length().max(1.0);
    let diff = DVec3::new(f64::from(a.x), f64::from(a.y), f64::from(a.z)) - b;
    let err = diff.length() / scale;
    assert!(
        err <= rel_tol,
        "{label}: vec3 mismatch f32={a:?} f64={b:?} rel_err={err:.3e} tol={rel_tol:.3e}"
    );
}

#[test]
fn all_ten_radial_potentials_match_between_f32_and_f64() {
    let distances = [0.85_f32, 1.05, 1.25, 1.75, 2.25];

    for &r32 in &distances {
        let r64 = f64::from(r32);

        // 1. Lennard-Jones
        let (v32, f32_v) = lennard_jones_real(r32, 1.0_f32, 1.5_f32);
        let (v64, f64_v) = lennard_jones_real(r64, 1.0_f64, 1.5_f64);
        assert_close_pair("lennard_jones", v32, f32_v, v64, f64_v, 1e-5);

        // 2. Shifted-force Lennard-Jones
        let rc32 = 2.5_f32;
        let rc64 = f64::from(rc32);
        let (vc32, fc32) = lennard_jones_real(rc32, 1.0_f32, 1.5_f32);
        let (vc64, fc64) = lennard_jones_real(rc64, 1.0_f64, 1.5_f64);
        let (v32, f32_v) = shifted_force_lj_with_cut_real(r32, 1.0_f32, 1.5_f32, rc32, vc32, fc32);
        let (v64, f64_v) = shifted_force_lj_with_cut_real(r64, 1.0_f64, 1.5_f64, rc64, vc64, fc64);
        assert_close_pair("shifted_force_lj", v32, f32_v, v64, f64_v, 1e-5);

        // 3. WCA
        let (v32, f32_v) = wca_real(r32, 1.1_f32, 1.2_f32);
        let (v64, f64_v) = wca_real(r64, f64::from(1.1_f32), f64::from(1.2_f32));
        assert_close_pair("wca", v32, f32_v, v64, f64_v, 1e-5);

        // 4. Morse
        let (v32, f32_v) = morse_real(r32, 2.0_f32, 1.4_f32, 1.2_f32);
        let (v64, f64_v) = morse_real(r64, 2.0_f64, f64::from(1.4_f32), f64::from(1.2_f32));
        assert_close_pair("morse", v32, f32_v, v64, f64_v, 1e-5);

        // 5. Harmonic
        let (v32, f32_v) = harmonic_real(r32, 12.0_f32, 1.3_f32, 2.4_f32);
        let (v64, f64_v) = harmonic_real(r64, 12.0_f64, f64::from(1.3_f32), f64::from(2.4_f32));
        assert_close_pair("harmonic", v32, f32_v, v64, f64_v, 1e-5);

        // 6. Yukawa
        let y_cut32 = 3.0_f32;
        let y_cut64 = f64::from(y_cut32);
        let ys32 = yukawa_v_shift_real(3.5_f32, 0.4_f32, y_cut32);
        let ys64 = yukawa_v_shift_real(3.5_f64, f64::from(0.4_f32), y_cut64);
        let (v32, f32_v) = yukawa_with_shift_real(r32, 3.5_f32, 0.4_f32, y_cut32, ys32);
        let (v64, f64_v) = yukawa_with_shift_real(r64, 3.5_f64, f64::from(0.4_f32), y_cut64, ys64);
        assert_close_pair("yukawa", v32, f32_v, v64, f64_v, 1e-5);

        // 7. Gaussian
        let (v32, f32_v) = gaussian_real(r32, 2.5_f32, 0.9_f32, 1.1_f32);
        let (v64, f64_v) = gaussian_real(r64, 2.5_f64, f64::from(0.9_f32), f64::from(1.1_f32));
        assert_close_pair("gaussian", v32, f32_v, v64, f64_v, 1e-5);

        // 8. Buckingham
        let (v32, f32_v) = buckingham_real(r32, 800.0_f32, 3.2_f32, 18.0_f32, 0.5_f32);
        let (v64, f64_v) = buckingham_real(r64, 800.0_f64, f64::from(3.2_f32), 18.0_f64, 0.5_f64);
        assert_close_pair("buckingham", v32, f32_v, v64, f64_v, 2e-5);

        // 9. Mie
        let (n32, m32, norm32) = mie_validated_norm_real(10.0_f32, 6.0_f32);
        let (n64, m64, norm64) = mie_validated_norm_real(10.0_f64, 6.0_f64);
        let (v32, f32_v) = mie_with_norm_real(r32, 1.0_f32, 1.2_f32, n32, m32, norm32);
        let (v64, f64_v) = mie_with_norm_real(r64, 1.0_f64, f64::from(1.2_f32), n64, m64, norm64);
        assert_close_pair("mie", v32, f32_v, v64, f64_v, 1e-5);

        // 10. Coulomb (Wolf shifted-force; f32 uses Abramowitz-Stegun erfc, f64 uses libm::erfc)
        let c32 = [4.0_f32, 0.25, 3.2, 0.05];
        let c64 = c32.map(f64::from);
        let cv32 = coulomb_shift_real(c32);
        let cv64 = coulomb_shift_real(c64);
        let (v32, f32_v) = coulomb_real(r32, c32, cv32);
        let (v64, f64_v) = coulomb_real(r64, c64, cv64);
        assert_close_pair("coulomb", v32, f32_v, v64, f64_v, 2e-5);

        // Sutton-Chen metal density and embedding helpers
        let metal_entry = PairInteractionGpu {
            meta: [PAIR_SUTTON_CHEN, 0, 0, 0],
            tersoff_a: [0.6, 1.0, 9.0, 6.0],
            tersoff_b: [5.0, 0.0, 0.0, 0.0],
            ..PairInteractionGpu::default()
        };
        let d32 = metal_density_real(&metal_entry, r32);
        let d64 = metal_density_real(&metal_entry, r64);
        let d_err = (f64::from(d32) - d64).abs() / d64.abs().max(1.0);
        assert!(d_err < 1e-5, "metal_density mismatch: f32={d32} f64={d64}");
        let s32 = embedding_slope_real(5.0_f32, f64::from(d32.max(1e-6)));
        let s64 = embedding_slope_real(5.0_f64, d64.max(1e-6));
        let e32 = embedding_energy_real(5.0_f32, s32);
        let e64 = embedding_energy_real(5.0_f64, s64);
        assert_close_pair("sutton_chen_embedding", e32, s32, e64, s64, 1e-5);
    }
}

#[test]
fn quintic_switch_taper_matches_between_f32_and_f64() {
    let r_on = 1.6_f32;
    let r_cut = 2.6_f32;
    for &r32 in &[1.2_f32, 1.6, 1.85, 2.1, 2.35, 2.6, 2.9] {
        let (s32, ds32) = switch_real(r32, r_on, r_cut);
        let (s64, ds64) = switch_real(f64::from(r32), f64::from(r_on), f64::from(r_cut));
        assert_close_pair("quintic_switch", s32, ds32, s64, ds64, 1e-5);
    }
}

#[test]
fn radial_entry_dispatcher_matches_between_f32_and_f64() {
    let all_flags = PAIR_LENNARD_JONES
        | PAIR_WCA
        | PAIR_MORSE
        | PAIR_HARMONIC
        | PAIR_YUKAWA
        | PAIR_GAUSSIAN
        | PAIR_BUCKINGHAM
        | PAIR_MIE
        | PAIR_COULOMB
        | PAIR_SUTTON_CHEN;
    let mut entry = PairInteractionGpu {
        meta: [all_flags, 0, 0, all_flags],
        lj_wca: [1.0, 1.2, 1.05, 0.8],
        morse: [1.5, 1.3, 1.15, 0.0],
        tersoff_a: [0.6, 1.0, 9.0, 6.0],
        tersoff_b: [5.0, 0.0, 0.0, 0.0],
        yukawa_harm: [2.0, 0.35, 3.0, 8.0],
        harm_gauss: [1.2, 2.5, 0.0, 0.0],
        mie_gauss: [1.0, 0.9, 10.0, 6.0],
        buckingham: [450.0, 3.1, 14.0, 0.5],
        gaussian: [1.2, 0.85, 1.1, 0.0],
        sw_two: [0.0; 4],
        sw_three: [0.0; 4],
        sw_angle: [0.0, 0.0, 1.7, 2.7],
        bond_params: [0.0; 4],
        bond_color: [0.0; 4],
        coulomb: [2.0, 0.25, 3.2, 0.05],
    };

    let inv32 = PairInvariantsReal::<f32>::from_entry_with_coulomb(&entry, entry.coulomb);
    let inv64 =
        PairInvariantsReal::<f64>::from_entry_with_coulomb(&entry, entry.coulomb.map(f64::from));
    for &r32 in &[0.95_f32, 1.35, 1.95, 2.45] {
        let r64 = f64::from(r32);
        let (v32, f32_v) = eval_radial_entry_real(&entry, &inv32, r32, 0.9_f32, 5000.0_f32);
        let (v64, f64_v) =
            eval_radial_entry_real(&entry, &inv64, r64, f64::from(0.9_f32), 5000.0_f64);
        assert_close_pair("radial_entry", v32, f32_v, v64, f64_v, 2e-5);
    }

    // Also test eval_lj_entry_real with shifted-force LJ
    entry.meta = [PAIR_LENNARD_JONES, 0, 0, 0];
    entry.harm_gauss[2] = 2.5;
    let inv32 = PairInvariantsReal::<f32>::from_entry_with_coulomb(&entry, entry.coulomb);
    let inv64 =
        PairInvariantsReal::<f64>::from_entry_with_coulomb(&entry, entry.coulomb.map(f64::from));
    for &r32 in &[0.95_f32, 1.25, 2.2] {
        let (v32, f32_v) = eval_lj_entry_real(&entry, inv32.lj_vc, inv32.lj_fc, r32);
        let (v64, f64_v) = eval_lj_entry_real(&entry, inv64.lj_vc, inv64.lj_fc, f64::from(r32));
        assert_close_pair("lj_entry_shifted", v32, f32_v, v64, f64_v, 1e-5);
    }
}

#[test]
fn external_and_soft_wall_forces_match_between_f32_and_f64() {
    let sp = SpeciesGpu {
        color: [1.0; 4],
        phys: [0.5, 2.5, 0.4, 1.5], // radius, mass, inv_mass, charge
        convert_meta: [
            -1,
            (INDIV_GRAVITY | INDIV_ELECTRIC | INDIV_MAGNETIC | INDIV_HARMONIC_TRAP) as i32,
            0,
            0,
        ],
        convert_params: [0.0; 4],
        gravity_vec: [0.2, -9.8, 0.1, 0.0],
        electric_vec: [1.5, -0.5, 0.75, 0.0],
        magnetic_vec: [0.3, -0.4, 0.8, 0.0],
        vortex_params: [0.0; 4],
        trap_params: [4.0, 5.0, 6.0, 2.0],
    };

    let pos32 = Vec3::new(3.2, 5.7, 4.4);
    let vel32 = Vec3::new(1.1, -2.3, 0.7);
    let pos64 = DVec3::new(f64::from(pos32.x), f64::from(pos32.y), f64::from(pos32.z));
    let vel64 = DVec3::new(f64::from(vel32.x), f64::from(vel32.y), f64::from(vel32.z));

    for is_3d in [false, true] {
        let (pe32, f32_v) = eval_individual_forces_real::<f32>(&sp, pos32, vel32, is_3d);
        let (pe64, f64_v) = eval_individual_forces_real::<f64>(&sp, pos64, vel64, is_3d);
        let pe_err = (f64::from(pe32) - pe64).abs() / pe64.abs().max(1.0);
        assert!(
            pe_err < 1e-5,
            "external PE mismatch (3d={is_3d}): {pe32} vs {pe64}"
        );
        assert_close_vec3("external_force", f32_v, f64_v, 1e-5);
    }

    let box32 = [10.0_f32, 12.0, 8.0];
    let box64 = box32.map(f64::from);
    let wall_positions = [
        Vec3::new(0.45, 6.0, 4.0),
        Vec3::new(9.55, 11.4, 0.4),
        Vec3::new(5.0, 6.0, 4.0),
    ];
    for pos32 in wall_positions {
        let pos64 = DVec3::new(f64::from(pos32.x), f64::from(pos32.y), f64::from(pos32.z));
        for is_3d in [false, true] {
            let (pe32, f32_v) =
                eval_soft_wall_forces_real(pos32, box32, is_3d, 1.0_f32, 2.0_f32, 5000.0_f32);
            let (pe64, f64_v) =
                eval_soft_wall_forces_real(pos64, box64, is_3d, 1.0_f64, 2.0_f64, 5000.0_f64);
            let pe_err = (f64::from(pe32) - pe64).abs() / pe64.abs().max(1.0);
            assert!(pe_err < 1e-5, "soft_wall PE mismatch: {pe32} vs {pe64}");
            assert_close_vec3("soft_wall_force", f32_v, f64_v, 1e-5);
        }
    }
}
