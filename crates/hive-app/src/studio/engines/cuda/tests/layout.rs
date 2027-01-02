//! ABI layout and GPU bitflag parity tests between `hive-core` and CUDA headers.
use super::super::setup::{SystemBindings, Wave};
use hive_core::gpu_flags::{INDIV_FLAG_TABLE, PAIR_FLAG_TABLE};
use hive_core::{
    AuxParticleGpu, PairInteractionGpu, ParticleGpu, SimUniformsGpu, SpeciesGpu, SwTripletGpu,
};
use std::collections::BTreeMap;
use std::mem::{offset_of, size_of};

#[test]
fn cuda_abi_particle_and_aux_layout_matches_layout_cuh() {
    assert_eq!(size_of::<ParticleGpu>(), 64);
    assert_eq!(offset_of!(ParticleGpu, pos_radius), 0);
    assert_eq!(offset_of!(ParticleGpu, vel_inv_mass), 16);
    assert_eq!(offset_of!(ParticleGpu, force_pot), 32);
    assert_eq!(offset_of!(ParticleGpu, meta), 48);

    assert_eq!(size_of::<AuxParticleGpu>(), 16);
    assert_eq!(offset_of!(AuxParticleGpu, unwrapped_local), 0);

    assert_eq!(size_of::<SwTripletGpu>(), 16);
    assert_eq!(offset_of!(SwTripletGpu, params), 0);
}

#[test]
fn cuda_abi_species_layout_matches_layout_cuh() {
    assert_eq!(size_of::<SpeciesGpu>(), 144);
    assert_eq!(offset_of!(SpeciesGpu, color), 0);
    assert_eq!(offset_of!(SpeciesGpu, phys), 16);
    assert_eq!(offset_of!(SpeciesGpu, convert_meta), 32);
    assert_eq!(offset_of!(SpeciesGpu, convert_params), 48);
    assert_eq!(offset_of!(SpeciesGpu, gravity_vec), 64);
    assert_eq!(offset_of!(SpeciesGpu, electric_vec), 80);
    assert_eq!(offset_of!(SpeciesGpu, magnetic_vec), 96);
    assert_eq!(offset_of!(SpeciesGpu, vortex_params), 112);
    assert_eq!(offset_of!(SpeciesGpu, trap_params), 128);
}

#[test]
fn cuda_abi_pair_layout_matches_layout_cuh() {
    assert_eq!(size_of::<PairInteractionGpu>(), 256);
    assert_eq!(offset_of!(PairInteractionGpu, meta), 0);
    assert_eq!(offset_of!(PairInteractionGpu, lj_wca), 16);
    assert_eq!(offset_of!(PairInteractionGpu, morse), 32);
    assert_eq!(offset_of!(PairInteractionGpu, tersoff_a), 48);
    assert_eq!(offset_of!(PairInteractionGpu, tersoff_b), 64);
    assert_eq!(offset_of!(PairInteractionGpu, yukawa_harm), 80);
    assert_eq!(offset_of!(PairInteractionGpu, harm_gauss), 96);
    assert_eq!(offset_of!(PairInteractionGpu, mie_gauss), 112);
    assert_eq!(offset_of!(PairInteractionGpu, buckingham), 128);
    assert_eq!(offset_of!(PairInteractionGpu, gaussian), 144);
    assert_eq!(offset_of!(PairInteractionGpu, sw_two), 160);
    assert_eq!(offset_of!(PairInteractionGpu, sw_three), 176);
    assert_eq!(offset_of!(PairInteractionGpu, sw_angle), 192);
    assert_eq!(offset_of!(PairInteractionGpu, bond_params), 208);
    assert_eq!(offset_of!(PairInteractionGpu, bond_color), 224);
    assert_eq!(offset_of!(PairInteractionGpu, coulomb), 240);
}

#[test]
fn cuda_abi_uniform_wave_and_system_layout_matches_layout_cuh() {
    assert_eq!(size_of::<SimUniformsGpu>(), 176);
    assert_eq!(offset_of!(SimUniformsGpu, grid_cells), 0);
    assert_eq!(offset_of!(SimUniformsGpu, counts), 16);
    assert_eq!(offset_of!(SimUniformsGpu, modes), 32);
    assert_eq!(offset_of!(SimUniformsGpu, flags), 48);
    assert_eq!(offset_of!(SimUniformsGpu, box_size), 64);
    assert_eq!(offset_of!(SimUniformsGpu, step_params), 80);
    assert_eq!(offset_of!(SimUniformsGpu, thermo_params), 96);
    assert_eq!(offset_of!(SimUniformsGpu, wall_cutoff), 112);
    assert_eq!(offset_of!(SimUniformsGpu, brush_pos), 128);
    assert_eq!(offset_of!(SimUniformsGpu, brush_dir), 144);
    assert_eq!(offset_of!(SimUniformsGpu, dynamics), 160);

    assert_eq!(size_of::<Wave>(), 64);
    assert_eq!(offset_of!(Wave, x), 0);
    assert_eq!(offset_of!(Wave, y), 8);
    assert_eq!(offset_of!(Wave, z), 16);
    assert_eq!(offset_of!(Wave, energy), 24);
    assert_eq!(offset_of!(Wave, virial), 32);
    assert_eq!(offset_of!(Wave, self_e), 40);
    assert_eq!(offset_of!(Wave, self_v), 48);
    assert_eq!(offset_of!(Wave, pad), 56);

    assert_eq!(size_of::<SystemBindings>(), 16 * 8);
    assert_eq!(offset_of!(SystemBindings, p), 0);
    assert_eq!(offset_of!(SystemBindings, aux), 8);
    assert_eq!(offset_of!(SystemBindings, pairs), 16);
    assert_eq!(offset_of!(SystemBindings, species), 24);
    assert_eq!(offset_of!(SystemBindings, triplets), 32);
    assert_eq!(offset_of!(SystemBindings, heads), 40);
    assert_eq!(offset_of!(SystemBindings, next), 48);
    assert_eq!(offset_of!(SystemBindings, order), 56);
    assert_eq!(offset_of!(SystemBindings, ranges), 64);
    assert_eq!(offset_of!(SystemBindings, total), 72);
    assert_eq!(offset_of!(SystemBindings, virial), 80);
    assert_eq!(offset_of!(SystemBindings, stats), 88);
    assert_eq!(offset_of!(SystemBindings, steps), 96);
    assert_eq!(offset_of!(SystemBindings, extra), 104);
    assert_eq!(offset_of!(SystemBindings, waves), 112);
    assert_eq!(offset_of!(SystemBindings, density), 120);
}

fn parse_cuda_enum(source: &str, enum_name: &str) -> BTreeMap<String, u32> {
    let header = format!("enum {enum_name} : U32 {{");
    let start = source
        .find(&header)
        .unwrap_or_else(|| panic!("missing `{header}`"));
    let body = &source[start + header.len()..];
    let end = body.find('}').expect("unterminated enum");
    let mut map = BTreeMap::new();
    for entry in body[..end].split(',') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (name, raw) = trimmed
            .split_once('=')
            .unwrap_or_else(|| panic!("malformed enum entry: {trimmed}"));
        let value: u32 = raw.trim().parse().expect("numeric enum value");
        map.insert(name.trim().to_string(), value);
    }
    map
}

#[test]
fn cuda_headers_match_hive_core_gpu_flags() {
    let potentials = include_str!("../potentials.cuh");
    let forces = include_str!("../forces.cuh");

    let cuda_pair = parse_cuda_enum(potentials, "Flag");
    let pair_mapping = [
        ("PAIR_LENNARD_JONES", "LJ"),
        ("PAIR_MORSE", "MORSE"),
        ("PAIR_TERSOFF_SIMPLE", "TERSOFF"),
        ("PAIR_YUKAWA", "YUKAWA"),
        ("PAIR_WCA", "WCA"),
        ("PAIR_BUCKINGHAM", "BUCK"),
        ("PAIR_HARMONIC", "HARM"),
        ("PAIR_MIE", "MIE"),
        ("PAIR_GAUSSIAN", "GAUSS"),
        ("PAIR_STILLINGER_WEBER", "SW"),
        ("PAIR_COORDINATION", "COORD"),
        ("PAIR_COULOMB", "COUL"),
        ("PAIR_SUTTON_CHEN", "METAL"),
    ];
    assert_eq!(PAIR_FLAG_TABLE.len(), pair_mapping.len());
    assert_eq!(cuda_pair.len(), pair_mapping.len());
    for &(rust_name, rust_val) in PAIR_FLAG_TABLE {
        let (_, cuda_name) = pair_mapping
            .iter()
            .find(|&&(rn, _)| rn == rust_name)
            .unwrap_or_else(|| panic!("unmapped pair flag {rust_name}"));
        assert_eq!(
            cuda_pair.get(*cuda_name).copied(),
            Some(rust_val),
            "pair flag mismatch for {rust_name} / {cuda_name}"
        );
    }

    let cuda_indiv = parse_cuda_enum(forces, "IndivFlag");
    assert_eq!(cuda_indiv.len(), INDIV_FLAG_TABLE.len());
    for &(rust_name, rust_val) in INDIV_FLAG_TABLE {
        assert_eq!(
            cuda_indiv.get(rust_name).copied(),
            Some(rust_val),
            "individual flag mismatch for {rust_name}"
        );
    }
}
