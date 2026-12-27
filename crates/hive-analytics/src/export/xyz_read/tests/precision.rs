use std::io::Cursor;

use crate::export::{
    read_extended_xyz_frames, read_extended_xyz_frames_from_reader, write_extended_xyz_trajectory,
};
use crate::trajectory::{Fields, Trajectory};
use hive_core::{BoundaryMode, SimulationConfig};

use super::sample_snapshot;

#[test]
fn tiny_signals_and_separated_times_survive_both_xyz_encodings() {
    let dir = tempfile::tempdir().unwrap();
    let mut first = sample_snapshot(0, 1.0, true, BoundaryMode::Periodic);
    first.orig_ids = vec![0, 1];
    first.box_size = [1.4567891, 7.0156217, 12.4567];
    first.species_masses = vec![0.0065861, 1e-8].into();
    first.species_radii = vec![0.22345678, 3.4e-8].into();
    first.velocities[0] = [1.2e-12, -1.2345678, f32::MIN_POSITIVE];
    first.forces[1] = [-1.2e-12, 0.023_456_79, -0.0];
    first.positions[0] = [1.0e-10, 1.2345678, 1.1e-7];
    first.unwrapped_positions[0] = [1.0e-10, 3.2345678, 1.1e-7];
    first.potential_energies[1] = 1.1e-7;
    let mut last = first.clone();
    last.step = 1;
    last.sim_time += 1e-10;
    let frames = [first, last];
    for name in ["precision.xyz", "precision.xyz.gz"] {
        let path = dir.path().join(name);
        write_extended_xyz_trajectory(&path, &frames, &SimulationConfig::default()).unwrap();
        let got = read_extended_xyz_frames(&path).unwrap();
        for (frame, source) in got.iter().zip(&frames) {
            let sample = &frame.snapshot;
            assert_eq!(sample.sim_time, source.sim_time);
            assert_eq!(sample.positions, source.positions);
            assert_eq!(sample.velocities, source.velocities);
            assert_eq!(sample.unwrapped_positions, source.unwrapped_positions);
            assert_eq!(sample.forces, source.forces);
            assert_eq!(sample.potential_energies, source.potential_energies);
            assert_eq!(sample.species_masses, source.species_masses);
            assert_eq!(sample.species_radii, source.species_radii);
            assert_eq!(sample.box_size, source.box_size);
        }
        let strict = Trajectory::read(&path, Fields::UnwrappedAndVelocity, 0, None).unwrap();
        assert_eq!(strict.frames[1].time, frames[1].sim_time);
    }
}

#[test]
fn later_mass_and_radius_edits_do_not_change_earlier_measurements() {
    let trajectory = "1\nProperties=species:S:1:pos:R:3:velo:R:3 SpeciesMasses=\"A:2\" SpeciesRadii=\"A:0.5\"\nA 1 1 0 1 0 0\n\
                      1\nProperties=species:S:1:pos:R:3:velo:R:3 SpeciesMasses=\"A:6\" SpeciesRadii=\"A:0.8\"\nA 1 1 0 1 0 0\n";
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(trajectory)).unwrap();
    for (frame, (mass, radius)) in frames.iter().zip([(2., 0.5), (6., 0.8)]) {
        assert_eq!(frame.snapshot.species_masses[0], mass);
        assert_eq!(frame.snapshot.species_radii[0], radius);
        assert_eq!(
            crate::compute_thermo(&frame.snapshot, &SimulationConfig::default(), 0.).kinetic_energy,
            0.5 * mass
        );
    }
}

#[test]
fn filtering_keeps_the_first_known_properties_even_when_their_declaration_is_skipped() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let text = "1\nStep=0\nA 1 2 0\n\
                1\nStep=1 Properties=species:S:1:pos:R:3:mass:R:1:radius:R:1\nA 1 2 0 2 0.1\n\
                1\nStep=2 Properties=species:S:1:pos:R:3:mass:R:1:radius:R:1\nA 1 2 0 6 0.5\n";
    std::fs::write(file.path(), text).unwrap();
    let full = read_extended_xyz_frames(file.path()).unwrap();
    for (index, (mass, radius)) in [(2., 0.1), (2., 0.1), (6., 0.5)].into_iter().enumerate() {
        let selected =
            crate::read_extended_xyz_window(file.path(), Some(index as u64), None, Some(0))
                .unwrap();
        for frame in [&full[index], &selected[0]] {
            assert_eq!(frame.snapshot.species_masses[0], mass);
            assert_eq!(frame.snapshot.species_radii[0], radius);
        }
    }
}
