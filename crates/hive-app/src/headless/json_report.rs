use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};

/// Do not expose a partial JSON document, even when the destination appears
/// between the early path check and the end of a long run.
pub(super) fn publish(path: &Path, result: &impl serde::Serialize) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::with_capacity(64 * 1024, &mut file);
        serde_json::to_writer_pretty(&mut writer, result)?;
        writeln!(writer)?;
        writer.flush()?;
    }
    file.as_file().sync_all()?;
    file.persist_noclobber(path)
        .with_context(|| format!("cannot publish a new report at {}", path.display()))?;
    Ok(())
}
