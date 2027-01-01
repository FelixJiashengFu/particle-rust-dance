use std::io::Cursor;
use std::sync::Arc;

use hive_core::{BoundaryMode, ParticleSnapshot};

use super::{dense_table_len, reconstruct_periodic_unwrapped_positions};
use crate::export::{read_extended_xyz_frames_from_reader, ExtendedXyzFrame};
use crate::hydrate::{hydrate_trajectory, OrderHydrationPolicy, TrajectoryHydrationOptions};

fn make_frame(
    step: u64,
    boundary: BoundaryMode,
    box_size: [f32; 3],
    positions: Vec<[f32; 3]>,
    orig_ids: Vec<u32>,
    unwrapped_positions: Vec<[f32; 3]>,
    has_unwrapped_positions: bool,
) -> ExtendedXyzFrame {
    ExtendedXyzFrame {
        snapshot: ParticleSnapshot {
            positions,
            velocities: Vec::new(),
            forces: Vec::new(),
            potential_energies: Vec::new(),
            unwrapped_positions,
            types: Vec::new(),
            orig_ids,
            local_counts: Vec::new(),
            cluster_ids: None,
            step,
            sim_time: step as f64,
            box_size,
            is_3d: true,
            boundary,
            species_names: Arc::from([]),
            species_masses: Arc::from([]),
            species_radii: Arc::from([]),
        },
        order: None,
        order_complete: false,
        has_explicit_time: true,
        has_unwrapped_positions,
        has_velocities: false,
        has_box: true,
        has_boundary: true,
        has_mixed_boundary: false,
    }
}

#[test]
fn hydration_requires_unique_particle_ids_only_in_the_retained_frames() {
    let frame = |step, id| {
        format!("3\nProperties=pos:R:3:orig_id:I:1 Step={step}\n0 0 0 10\n1 0 0 2\n2 0 0 {id}\n")
    };
    let data = frame(0, 10) + &frame(1, u32::MAX) + &frame(2, u32::MAX);
    // Raw reads support files from tools where id is not a persistent key.
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(data)).unwrap();
    assert_eq!(frames[0].snapshot.orig_ids, [10, 2, 10]);
    let err = hydrate_trajectory(frames.clone(), &TrajectoryHydrationOptions::default())
        .expect_err("duplicate identities would corrupt the displacement origin");
    assert!(
        err.to_string().contains("duplicate particle ID 10"),
        "{err:#}"
    );

    let options = TrajectoryHydrationOptions {
        start_step: Some(1),
        ..Default::default()
    };
    let hydrated = hydrate_trajectory(frames, &options).unwrap();
    assert_eq!(hydrated.frames[1].orig_ids, [10, 2, u32::MAX]);
    assert_eq!(hydrated.msd_tracker.latest().unwrap().msd, 0.0);
}

#[test]
fn hydrating_extxyz_without_time_preserves_msd_order_and_mixing_histories() {
    // 4 frames, 2 species (A, B), 6 particles in 2D periodic box, omitting time= and unwrapped_pos.
    let mut xyz = String::new();
    for f in 0..4 {
        let shift = f as f32 * 0.2;
        xyz.push_str("6\n");
        xyz.push_str(
            "Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:id:I:1\n",
        );
        let coords = [
            ("A", (1.0 + shift) % 10.0, 2.0, 0),
            ("B", (2.0 + shift) % 10.0, 2.0, 1),
            ("A", (1.5 + shift) % 10.0, 2.9, 2),
            ("B", (2.5 + shift) % 10.0, 2.9, 3),
            ("A", (1.0 + shift) % 10.0, 3.8, 4),
            ("B", (2.0 + shift) % 10.0, 3.8, 5),
        ];
        for (sp, x, y, id) in coords {
            xyz.push_str(&format!("{sp} {x:.4} {y:.4} 0.0 {id}\n"));
        }
    }

    let parsed = read_extended_xyz_frames_from_reader(Cursor::new(xyz)).expect("parse extxyz");
    let hydrated = hydrate_trajectory(
        parsed,
        &TrajectoryHydrationOptions {
            name: Some("no_time.xyz"),
            order_policy: OrderHydrationPolicy::EmbeddedOrRecompute {
                max_heavy_particles: 64,
            },
            mixing_cutoff: Some(2.5),
            ..Default::default()
        },
    )
    .expect("hydrate trajectory without time=");

    assert!(hydrated.used_synthetic_timestamps);
    assert!(hydrated.reconstructed_unwrapped_positions);
    assert_eq!(hydrated.msd_tracker.history().len(), 4);
    assert_eq!(hydrated.order_history.len(), 4);
    assert_eq!(hydrated.mixing_history.len(), 4);
    let times: Vec<f64> = hydrated.frames.iter().map(|f| f.sim_time).collect();
    assert_eq!(times, vec![0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn hydrating_periodic_trajectory_without_unwrapped_pos_reconstructs_continuous_msd() {
    // 3D periodic box 10x10x10; two particles cross boundaries in +x and -y, with reordered rows.
    // Particle 10: x = 9.5 -> 0.5 -> 1.5 (true dx = +1.0 per frame -> total +2.0)
    // Particle 20: y = 0.4 -> 9.6 -> 8.8 (true dy = -0.8 per frame -> total -1.6)
    let xyz = "\
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:id:I:1 Step=0 Time=0.0
Ar 9.5 5.0 5.0 10
Ar 5.0 0.4 5.0 20
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:id:I:1 Step=1 Time=1.0
Ar 5.0 9.6 5.0 20
Ar 0.5 5.0 5.0 10
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:id:I:1 Step=2 Time=2.0
Ar 1.5 5.0 5.0 10
Ar 5.0 8.8 5.0 20
";
    let parsed =
        read_extended_xyz_frames_from_reader(Cursor::new(xyz)).expect("parse periodic xyz");
    let hydrated = hydrate_trajectory(parsed, &TrajectoryHydrationOptions::default())
        .expect("hydrate periodic trajectory");

    assert!(!hydrated.used_synthetic_timestamps);
    assert!(hydrated.reconstructed_unwrapped_positions);
    assert_eq!(hydrated.frames[0].boundary, BoundaryMode::Periodic);

    // Verify reconstructed unwrapped coordinates at final frame (frame 2).
    let f2 = &hydrated.frames[2];
    assert!((f2.unwrapped_positions[0][0] - 11.5).abs() < 1e-4);
    assert!((f2.unwrapped_positions[1][1] - (-1.2)).abs() < 1e-4);

    // Verify wrap-free MSD:
    // Frame 1: ((1.0)^2 + (-0.8)^2) / 2 = (1.0 + 0.64) / 2 = 0.82
    // Frame 2: ((2.0)^2 + (-1.6)^2) / 2 = (4.0 + 2.56) / 2 = 3.28
    let msd = hydrated.msd_tracker.history();
    assert_eq!(msd.len(), 3);
    assert!(msd[0].msd.abs() < 1e-6);
    assert!(
        (msd[1].msd - 0.82).abs() < 1e-4,
        "expected wrap-free MSD 0.82, got {}",
        msd[1].msd
    );
    assert!(
        (msd[2].msd - 3.28).abs() < 1e-4,
        "expected wrap-free MSD 3.28, got {}",
        msd[2].msd
    );
}

#[test]
fn explicit_time_and_unwrapped_or_non_periodic_leave_provenance_false() {
    // Explicit time= and unwrapped_pos on periodic box -> both provenance flags false.
    let explicit_periodic = "\
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:unwrapped_pos:R:3:id:I:1 Step=0 Time=0.0
Ar 9.5 0.0 0.0 9.5 0.0 0.0 0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:unwrapped_pos:R:3:id:I:1 Step=1 Time=0.5
Ar 0.5 0.0 0.0 10.5 0.0 0.0 0
";
    let parsed = read_extended_xyz_frames_from_reader(Cursor::new(explicit_periodic))
        .expect("parse explicit periodic");
    let hydrated = hydrate_trajectory(parsed, &TrajectoryHydrationOptions::default())
        .expect("hydrate explicit periodic");
    assert!(!hydrated.used_synthetic_timestamps);
    assert!(!hydrated.reconstructed_unwrapped_positions);
    assert!((hydrated.msd_tracker.history()[1].msd - 1.0).abs() < 1e-5);

    // Non-periodic (SoftWall) without unwrapped_pos -> reconstructed_unwrapped_positions is false.
    let soft_wall = "\
1
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"F F F\" Properties=species:S:1:pos:R:3:id:I:1 Step=0 Time=0.0
Ar 1.0 2.0 0.0 0
1
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"F F F\" Properties=species:S:1:pos:R:3:id:I:1 Step=1 Time=0.5
Ar 2.0 2.0 0.0 0
";
    let parsed =
        read_extended_xyz_frames_from_reader(Cursor::new(soft_wall)).expect("parse soft wall");
    let hydrated = hydrate_trajectory(parsed, &TrajectoryHydrationOptions::default())
        .expect("hydrate soft wall");
    assert!(!hydrated.used_synthetic_timestamps);
    assert!(!hydrated.reconstructed_unwrapped_positions);
    assert!((hydrated.msd_tracker.history()[1].msd - 1.0).abs() < 1e-5);
}

#[test]
fn sparse_high_orig_ids_fall_back_to_hash_map_and_match_dense_unwrapping() {
    let build = |ids: [u32; 2]| {
        vec![
            make_frame(
                0,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[9.5, 5.0, 5.0], [5.0, 0.4, 5.0]],
                vec![ids[0], ids[1]],
                Vec::new(),
                false,
            ),
            make_frame(
                1,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[5.0, 9.6, 5.0], [0.5, 5.0, 5.0]],
                vec![ids[1], ids[0]],
                Vec::new(),
                false,
            ),
            make_frame(
                2,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[1.5, 5.0, 5.0], [5.0, 8.8, 5.0]],
                vec![ids[0], ids[1]],
                Vec::new(),
                false,
            ),
        ]
    };

    let mut dense = build([0, 1]);
    let mut sparse = build([u32::MAX - 2, u32::MAX]);
    assert_eq!(dense_table_len(&dense), Some(2));
    assert_eq!(dense_table_len(&sparse), None);

    assert!(reconstruct_periodic_unwrapped_positions(&mut dense));
    assert!(reconstruct_periodic_unwrapped_positions(&mut sparse));

    for (d, s) in dense.iter().zip(sparse.iter()) {
        assert_eq!(
            d.snapshot.unwrapped_positions,
            s.snapshot.unwrapped_positions
        );
    }
    assert!((sparse[2].snapshot.unwrapped_positions[0][0] - 11.5).abs() < 1e-5);
    assert!((sparse[2].snapshot.unwrapped_positions[1][1] - (-1.2)).abs() < 1e-5);
}

#[test]
fn disappearing_reappearing_and_new_particles_match_between_dense_and_sparse() {
    let build = |id_a: u32, id_b: u32| {
        vec![
            // Frame 0: only particle A is present near +x boundary.
            make_frame(
                0,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[9.5, 1.0, 0.0]],
                vec![id_a],
                Vec::new(),
                false,
            ),
            // Frame 1: particle A disappears; new particle B appears near -y boundary.
            make_frame(
                1,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[2.0, 0.3, 0.0]],
                vec![id_b],
                Vec::new(),
                false,
            ),
            // Frame 2: particle A reappears wrapped across +x; particle B wraps across -y.
            make_frame(
                2,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[0.5, 1.0, 0.0], [2.0, 9.7, 0.0]],
                vec![id_a, id_b],
                Vec::new(),
                false,
            ),
        ]
    };

    let mut dense = build(3, 7);
    let mut sparse = build(u32::MAX - 10, u32::MAX);
    assert_eq!(dense_table_len(&dense), Some(8));
    assert_eq!(dense_table_len(&sparse), None);

    assert!(reconstruct_periodic_unwrapped_positions(&mut dense));
    assert!(reconstruct_periodic_unwrapped_positions(&mut sparse));

    for (d, s) in dense.iter().zip(sparse.iter()) {
        assert_eq!(
            d.snapshot.unwrapped_positions,
            s.snapshot.unwrapped_positions
        );
    }
    // Frame 1: new particle B seeds at its wrapped position.
    assert_eq!(dense[1].snapshot.unwrapped_positions, vec![[2.0, 0.3, 0.0]]);
    // Frame 2: A retains frame 0 state (9.5 -> 10.5); B unwraps from frame 1 (0.3 -> -0.3).
    assert!((dense[2].snapshot.unwrapped_positions[0][0] - 10.5).abs() < 1e-5);
    assert!((dense[2].snapshot.unwrapped_positions[1][1] - (-0.3)).abs() < 1e-5);
}

#[test]
fn partial_orig_ids_shorter_than_positions_include_fallback_indices() {
    // orig_ids has length 1 while positions has length 4, so fallback IDs are 1, 2, 3.
    let mut frames = vec![
        make_frame(
            0,
            BoundaryMode::Periodic,
            [10.0; 3],
            vec![
                [9.5, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [9.8, 0.0, 0.0],
            ],
            vec![0],
            Vec::new(),
            false,
        ),
        make_frame(
            1,
            BoundaryMode::Periodic,
            [10.0; 3],
            vec![
                [0.5, 0.0, 0.0],
                [9.8, 0.0, 0.0],
                [5.5, 0.0, 0.0],
                [0.2, 0.0, 0.0],
            ],
            vec![0],
            Vec::new(),
            false,
        ),
    ];

    assert_eq!(dense_table_len(&frames), Some(4));
    assert!(reconstruct_periodic_unwrapped_positions(&mut frames));
    let u = &frames[1].snapshot.unwrapped_positions;
    assert!((u[0][0] - 10.5).abs() < 1e-5);
    assert!((u[1][0] - (-0.2)).abs() < 1e-5);
    assert!((u[2][0] - 5.5).abs() < 1e-5);
    assert!((u[3][0] - 10.2).abs() < 1e-5);
}

#[test]
fn mixed_explicit_unwrapped_and_non_periodic_frames_preserve_continuity() {
    let build = |id: u32| {
        vec![
            // Frame 0: non-periodic frame seeds wrapped position 9.5.
            make_frame(
                0,
                BoundaryMode::SoftWall,
                [10.0; 3],
                vec![[9.5, 0.0, 0.0]],
                vec![id],
                Vec::new(),
                false,
            ),
            // Frame 1: periodic without unwrapped_pos unwraps across boundary -> 10.5.
            make_frame(
                1,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[0.5, 0.0, 0.0]],
                vec![id],
                Vec::new(),
                false,
            ),
            // Frame 2: periodic WITH explicit unwrapped_pos resets tracking to 21.5 without rewriting.
            make_frame(
                2,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[1.5, 0.0, 0.0]],
                vec![id],
                vec![[21.5, 0.0, 0.0]],
                true,
            ),
            // Frame 3: periodic without unwrapped_pos continues from frame 2 -> 22.5.
            make_frame(
                3,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[2.5, 0.0, 0.0]],
                vec![id],
                Vec::new(),
                false,
            ),
            // Frame 4: non-periodic frame is not rewritten and seeds 0.2.
            make_frame(
                4,
                BoundaryMode::SoftWall,
                [10.0; 3],
                vec![[0.2, 0.0, 0.0]],
                vec![id],
                Vec::new(),
                false,
            ),
            // Frame 5: periodic without unwrapped_pos continues from frame 4 -> -0.2.
            make_frame(
                5,
                BoundaryMode::Periodic,
                [10.0; 3],
                vec![[9.8, 0.0, 0.0]],
                vec![id],
                Vec::new(),
                false,
            ),
        ]
    };

    let mut dense = build(0);
    let mut sparse = build(u32::MAX);
    assert_eq!(dense_table_len(&dense), Some(1));
    assert_eq!(dense_table_len(&sparse), None);

    assert!(reconstruct_periodic_unwrapped_positions(&mut dense));
    assert!(reconstruct_periodic_unwrapped_positions(&mut sparse));

    for (d, s) in dense.iter().zip(sparse.iter()) {
        assert_eq!(
            d.snapshot.unwrapped_positions,
            s.snapshot.unwrapped_positions
        );
    }
    assert!((dense[1].snapshot.unwrapped_positions[0][0] - 10.5).abs() < 1e-5);
    assert_eq!(
        dense[2].snapshot.unwrapped_positions,
        vec![[21.5, 0.0, 0.0]]
    );
    assert!((dense[3].snapshot.unwrapped_positions[0][0] - 22.5).abs() < 1e-5);
    assert!(dense[4].snapshot.unwrapped_positions.is_empty());
    assert!((dense[5].snapshot.unwrapped_positions[0][0] - (-0.2)).abs() < 1e-5);
}
