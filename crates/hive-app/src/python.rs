//! Local Python tools run with a user-selected interpreter and isolated imports.
use anyhow::{ensure, Result};
use std::{
    path::Path,
    process::{Command, Stdio},
};

pub(crate) fn interpreter(text: &str) -> Result<Command> {
    // Do not canonicalize a virtual environment's python symlink to its base interpreter.
    let path = Path::new(text);
    ensure!(
        path.is_absolute() && path.is_file(),
        "Select an absolute Python interpreter path"
    );
    let filename = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let stem = if cfg!(windows) {
        filename.strip_suffix(".exe").unwrap_or_default()
    } else {
        &filename
    };
    ensure!(
        stem.strip_prefix("python")
            .is_some_and(|suffix| suffix.bytes().all(|x| x.is_ascii_digit() || x == b'.')),
        "Select python, python3 or python.exe from a trusted environment"
    );
    let mut cmd = Command::new(path);
    cmd.args(["-I", "-X", "utf8", "-u"]).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    Ok(cmd)
}
