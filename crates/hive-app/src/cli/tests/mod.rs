mod analyze_render_and_misc;
mod engines;
mod gui_and_run;
mod sweep_and_compare;
mod trajectory_startup;

impl super::RunArgs {
    pub(crate) fn cpu_test() -> Self {
        Self {
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: None,
            },
            steps: 0,
            backend: super::BackendChoice::Cpu,
            seed: 42,
            start_from: None,
            start_frame: Default::default(),
            out_f64: None,
            out_xyz: None,
            out_csv: None,
            out_json: None,
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
            out_mixing: None,
            out_dir: None,
            restart: Default::default(),
            include_curves: false,
            render_png: None,
            width: 320,
            height: 240,
            xyz_every: None,
            xyz_include_analytics: false,
            set: Vec::new(),
            analysis: crate::cli::AnalysisWindowArgs::default(),
            materials: Default::default(),
            analytics: Default::default(),
        }
    }
}
