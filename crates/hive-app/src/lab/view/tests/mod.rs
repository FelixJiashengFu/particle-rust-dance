mod a11y;
mod cache_and_render;
mod dialogs;
mod session;
mod trajectory;
mod trajectory_series;
mod workflow;

impl super::Laboratory {
    pub(crate) fn test_has_pending_studio_sync(&self) -> bool {
        self.pending_studio_sync.is_some()
    }
    pub(crate) fn test_seed(&self) -> u64 {
        self.seed
    }

    pub(crate) fn test_preset_id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    pub(crate) fn test_error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub(crate) fn test_poll(&mut self, lang: crate::ui::i18n::UiLang) {
        self.poll(lang);
    }

    pub(crate) fn test_loaded_study_name(&self) -> Option<&str> {
        self.last.as_ref().map(|study| study.name.as_str())
    }

    pub(crate) fn test_write_study_bundle(out_dir: &std::path::Path) -> String {
        let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut plan = crate::lab::study::Plan::new(&cfg);
        plan.parameter = Some(cfg.live_params[0].path.clone());
        plan.values = vec![4.0, 20.0];
        plan.seeds = vec![17];
        plan.steps = 6;
        plan.discard = 2;
        plan.samples = 2;
        plan.order = 6;
        let original = crate::lab::study::run_with_provenance(
            &cfg,
            plan,
            crate::lab::provenance::ProvenanceInput::default(),
            &|_, _| true,
        )
        .expect("run study fixture");
        crate::lab::export::write_study(&original, out_dir).expect("write study bundle");
        original.name
    }

    pub(crate) fn test_spawn_cancellable_job(
        &mut self,
        ctx: &egui::Context,
        cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        let job = super::Job::spawn(ctx, move |progress| {
            while progress(0, 1) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            cancelled.store(true, std::sync::atomic::Ordering::Release);
            anyhow::bail!("Cancelled")
        })
        .expect("spawn cancellable lab job");
        self.job = Some((super::Work::Study, job));
    }
}
