#![allow(clippy::too_many_lines)]

use hive_analytics::scattering::reciprocal_plane;
use hive_core::{find_preset, parse_yaml_config, CpuSimulation, ParticleSnapshot};

fn snapshot(id: &str) -> ParticleSnapshot {
    let cfg = parse_yaml_config(find_preset(id).unwrap().yaml).unwrap();
    CpuSimulation::new(&cfg, 42).snapshot()
}

#[test]
fn projection_matches_every_signed_mode_and_omits_forward_scattering() {
    for (id, axes) in [("21", [0, 1]), ("22", [0, 2]), ("24", [1, 2])] {
        let s = snapshot(id);
        for sp in [None, Some(0)] {
            let plane = reciprocal_plane(&s, axes, 12, sp).unwrap();
            assert_eq!(plane.points.len(), 312);
            for point in plane.points {
                assert_ne!(point.index, [0; 2]);
                let mut re = 0.;
                let mut im = 0.;
                for (p, &kind) in s.positions.iter().zip(&s.types) {
                    if sp.is_some_and(|t| t != kind as usize) {
                        continue;
                    }
                    let theta = (0..2)
                        .map(|i| plane.spacing[i] * point.index[i] as f64 * p[axes[i]] as f64)
                        .sum::<f64>();
                    re += theta.cos();
                    im += theta.sin();
                }
                assert!(
                    (point.intensity - (re * re + im * im) / plane.particles as f64).abs() < 1e-9
                );
            }
        }
    }
    let s = snapshot("21");
    assert!(reciprocal_plane(&s, [0, 2], 12, None).is_err());
    assert!(reciprocal_plane(&s, [0, 1], i32::MAX, None).is_err());
    assert!(reciprocal_plane(&s, [0, 1], 12, Some(4)).is_err());
}

use hive_analytics::local::{local_map, Probe};
fn graphene_probe() -> Probe {
    Probe {
        center: None,
        neighbor: None,
        cutoff: 1.85,
        target: Some(3),
        angle_deg: Some(120.),
    }
}

#[test]
fn graphene_vacancy_disturbs_three_adjacent_sites() {
    let base = snapshot("21");
    let p = graphene_probe();
    let ideal = local_map(&base, None, p).unwrap();
    assert_eq!(ideal.stats.mismatches, Some(0));
    assert_eq!(ideal.stats.histogram, [0, 0, 0, 392]);
    assert!(ideal.stats.angle_rms_deg.unwrap() < 0.001);
    assert!(ideal.stats.mean_d2_min.is_none());
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let edit = hive_core::crystal::CrystalEdit {
        edits: 1,
        from: Some("C".into()),
        ..Default::default()
    };
    let damaged = CpuSimulation::new(&edit.apply(&cfg).unwrap(), 42).snapshot();
    let map = local_map(&damaged, Some(&damaged), p).unwrap();
    assert_eq!(map.stats.mismatches, Some(3));
    assert_eq!(map.stats.fitted, 388);
    assert!(map.stats.mean_d2_min.unwrap() < 1e-18);
    assert!(local_map(&damaged, Some(&base), p).is_err());
}

#[test]
fn local_reference_follows_ids_through_sorting_and_wrapping() {
    let base = snapshot("21");
    let mut now = base.clone();
    for (r, u) in now.positions.iter_mut().zip(&mut now.unwrapped_positions) {
        r[0] = (r[0] + 2.0) % now.box_size[0];
        u[0] += 2.;
    }
    now.positions.reverse();
    now.unwrapped_positions.reverse();
    now.orig_ids.reverse();
    let probe = graphene_probe();
    let result = local_map(&now, Some(&base), probe).unwrap();
    assert!(result.stats.mean_d2_min.unwrap() < 1e-10);
    assert!(result.stats.rms_shift.unwrap() < 1e-5);
    assert!(result.sites.iter().all(|p| p.lost == Some(0)));
    now.orig_ids[0] = now.orig_ids[1];
    assert!(local_map(&now, Some(&base), probe).is_err());
}

#[test]
fn partial_shells_and_invalid_geometry_have_explicit_semantics() {
    let s = snapshot("22");
    let species = |name| s.species_names.iter().position(|x| x == name);
    let mut probe = Probe {
        center: species("Mo"),
        neighbor: species("S"),
        cutoff: 2.22,
        target: Some(6),
        angle_deg: None,
    };
    let result = local_map(&s, Some(&s), probe).unwrap();
    assert_eq!(result.stats.centers, 100);
    assert_eq!(result.stats.fitted, 100);
    assert_eq!(result.stats.mean_coordination, 6.);
    assert!(result.stats.distance_sd.unwrap() < 1e-4);
    probe.cutoff = 0.1;
    let empty = local_map(&s, None, probe).unwrap();
    assert!(empty.stats.distance_sd.is_none());
    assert_eq!(empty.stats.mismatches, Some(100));
    for r in [f32::NAN, -1., 5., 10.] {
        probe.cutoff = r;
        assert!(local_map(&s, None, probe).is_err());
    }
}

#[test]
fn b2_odd_reflection_cancels_for_equal_weights_but_not_one_sublattice() {
    let s = snapshot("30");
    let peak = |sp, h| {
        reciprocal_plane(&s, [0, 1], 12, sp)
            .unwrap()
            .points
            .into_iter()
            .find(|p| p.index == [h, 0])
            .unwrap()
            .intensity
    };
    assert!(peak(None, 6) < 1e-9);
    assert!((peak(Some(0), 6) - 216.).abs() < 1e-9);
    assert!((peak(None, 12) - 432.).abs() < 1e-9);
}

fn opt_f64_bits(v: Option<f64>) -> Option<u64> {
    v.map(f64::to_bits)
}

fn assert_local_map_bit_identical(
    a: &hive_analytics::local::LocalMap,
    b: &hive_analytics::local::LocalMap,
) {
    assert_eq!(a.step, b.step);
    assert_eq!(a.reference_step, b.reference_step);
    assert_eq!(a.lengths.map(f32::to_bits), b.lengths.map(f32::to_bits));
    assert_eq!(a.is_3d, b.is_3d);
    assert_eq!(a.periodic, b.periodic);
    assert_eq!(a.species, b.species);
    assert_eq!(a.probe, b.probe);
    assert_eq!(a.sites.len(), b.sites.len());
    for (sa, sb) in a.sites.iter().zip(&b.sites) {
        assert_eq!(sa.id, sb.id);
        assert_eq!(sa.kind, sb.kind);
        assert_eq!(sa.position.map(f32::to_bits), sb.position.map(f32::to_bits));
        assert_eq!(sa.neighbors, sb.neighbors);
        assert_eq!(
            opt_f64_bits(sa.mean_distance),
            opt_f64_bits(sb.mean_distance)
        );
        assert_eq!(opt_f64_bits(sa.shift), opt_f64_bits(sb.shift));
        assert_eq!(opt_f64_bits(sa.d2_min), opt_f64_bits(sb.d2_min));
        assert_eq!(opt_f64_bits(sa.dilation), opt_f64_bits(sb.dilation));
        assert_eq!(sa.lost, sb.lost);
    }
    assert_eq!(a.stats.centers, b.stats.centers);
    assert_eq!(
        a.stats.mean_coordination.to_bits(),
        b.stats.mean_coordination.to_bits()
    );
    assert_eq!(a.stats.mismatches, b.stats.mismatches);
    assert_eq!(
        opt_f64_bits(a.stats.mean_distance),
        opt_f64_bits(b.stats.mean_distance)
    );
    assert_eq!(
        opt_f64_bits(a.stats.distance_sd),
        opt_f64_bits(b.stats.distance_sd)
    );
    assert_eq!(
        opt_f64_bits(a.stats.angle_rms_deg),
        opt_f64_bits(b.stats.angle_rms_deg)
    );
    assert_eq!(
        opt_f64_bits(a.stats.rms_shift),
        opt_f64_bits(b.stats.rms_shift)
    );
    assert_eq!(a.stats.fitted, b.stats.fitted);
    assert_eq!(
        opt_f64_bits(a.stats.mean_d2_min),
        opt_f64_bits(b.stats.mean_d2_min)
    );
    assert_eq!(a.stats.histogram, b.stats.histogram);
}

#[test]
fn local_map_is_bit_identical_between_single_and_multi_thread_rayon_pools() {
    use rayon::prelude::*;

    let cfg = parse_yaml_config(find_preset("22").unwrap().yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 42);
    let reference = sim.snapshot();
    assert!(reference.is_3d);
    sim.step(25);
    let now = sim.snapshot();

    let species = |name: &str| now.species_names.iter().position(|x| x == name);
    let probes = [
        Probe {
            center: species("Mo"),
            neighbor: species("S"),
            cutoff: 2.35,
            target: Some(6),
            angle_deg: Some(81.0),
        },
        Probe {
            center: None,
            neighbor: None,
            cutoff: 2.5,
            target: Some(6),
            angle_deg: Some(90.0),
        },
    ];

    let single_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let multi_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    for probe in probes {
        let single = single_pool.install(|| local_map(&now, Some(&reference), probe).unwrap());
        let multi = multi_pool.install(|| local_map(&now, Some(&reference), probe).unwrap());
        assert!(single.stats.centers > 0);
        assert!(single.stats.fitted > 0);
        assert!(single.stats.angle_rms_deg.is_some());
        assert!(single.stats.rms_shift.is_some());
        assert_local_map_bit_identical(&single, &multi);

        // Also verify nested par_iter execution on the multi-thread pool does not deadlock
        // and stays bit-for-bit identical.
        let nested: Vec<_> = multi_pool.install(|| {
            (0..4)
                .into_par_iter()
                .map(|_| local_map(&now, Some(&reference), probe).unwrap())
                .collect()
        });
        for item in &nested {
            assert_local_map_bit_identical(&single, item);
        }
    }
}
