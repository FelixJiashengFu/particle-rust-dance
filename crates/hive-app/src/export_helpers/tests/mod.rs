use super::*;
use crate::app_state::{ActivePlotBrush, StudioState};
use crate::choices::ColorModeChoice;
use crate::ui::analytics_tab::AnalyticsCache;
use crate::ui::i18n::UiLang;
use hive_analytics::{
    compute_thermo, dbscan_clusters, ClusterOptions, DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::ParticleSnapshot;

mod bundle;
mod cli_params;
mod fanout;
mod selection;
