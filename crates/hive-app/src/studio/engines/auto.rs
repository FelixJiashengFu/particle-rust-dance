//! Select a CPU cell index on entry, without advancing the live frame.
use super::{CpuEngine, CpuSimulation, GpuSimulation, Result};
use hive_core::EngineState;
use std::time::Instant;

fn preference(n: usize, cells: usize, occupied: usize) -> Option<CpuEngine> {
    if cells <= 64 || occupied * 2 >= cells {
        Some(CpuEngine::Grid)
    } else if cells >= 4 * n.max(1) || occupied * 8 <= cells {
        Some(CpuEngine::Sparse)
    } else {
        None
    }
}

pub(super) fn choose(gpu: &GpuSimulation, state: &EngineState) -> Result<CpuEngine> {
    let mut cfg = gpu.config().clone();
    cfg.simulation.size = state.box_size;
    let (sizes, grid) = cfg.effective_grid();
    let dims = if cfg.simulation.three_dimensions {
        3
    } else {
        2
    };
    let cells = grid.into_iter().product::<u32>() as usize;
    let n = state.particles.len();
    // A tiny grid or at most one particle per four cells has the same
    // answer for every possible arrangement. Avoid scanning the frame.
    if cells <= 64 {
        return Ok(CpuEngine::Grid);
    }
    if cells >= 4 * n.max(1) {
        return Ok(CpuEngine::Sparse);
    }
    let mut bits = vec![0u64; cells.div_ceil(64)];
    let mut occupied = 0;
    for p in &state.particles {
        let mut key = 0;
        for k in (0..dims).rev() {
            key = key * grid[k] as usize
                + ((p.pos_radius[k] / sizes[k]) as usize).min(grid[k] as usize - 1);
        }
        let mask = 1u64 << (key % 64);
        let word = &mut bits[key / 64];
        if *word & mask == 0 {
            occupied += 1;
            *word |= mask;
            if occupied * 2 >= cells {
                return Ok(CpuEngine::Grid);
            }
        }
    }
    if let Some(choice) = preference(n, cells, occupied) {
        return Ok(choice);
    }
    // Limit the cost of calibration on large scenes. Both alternatives
    // use exactly the same cell neighborhood, unlike direct summation.
    if n > 4096 {
        return Ok(if occupied * 4 < cells {
            CpuEngine::Sparse
        } else {
            CpuEngine::Grid
        });
    }
    let trial = |engine| -> Result<std::time::Duration> {
        let mut scratch = CpuSimulation::from_live_state(
            gpu.base_config(),
            &cfg,
            gpu.overrides(),
            gpu.seed(),
            engine,
            state.clone(),
        )?;
        let t = Instant::now();
        scratch.step(1);
        Ok(t.elapsed())
    };
    let dense = trial(CpuEngine::Grid)?;
    let sparse = trial(CpuEngine::Sparse)?;
    let sparse = sparse + trial(CpuEngine::Sparse)?;
    let dense = dense + trial(CpuEngine::Grid)?;
    Ok(if sparse.as_secs_f64() < 0.95 * dense.as_secs_f64() {
        CpuEngine::Sparse
    } else {
        CpuEngine::Grid
    })
}

#[test]
fn density_extremes_and_ambiguous_cases() {
    assert_eq!(preference(200, 64, 10), Some(CpuEngine::Grid));
    assert_eq!(preference(2048, 169, 168), Some(CpuEngine::Grid));
    assert_eq!(preference(8000, 216000, 8000), Some(CpuEngine::Sparse));
    assert_eq!(preference(1000, 1024, 45), Some(CpuEngine::Sparse));
    assert_eq!(preference(500, 1024, 335), None);
}
