use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};

/// Derive an output path by stripping `strip_suffix` from `input` (if present)
/// and appending `add_suffix`. The user-supplied `override_path` takes priority.
pub fn resolve_output(
    input: &Path,
    override_path: Option<&Path>,
    strip_suffix: &str,
    add_suffix: &str,
) -> Result<PathBuf> {
    if let Some(p) = override_path {
        return Ok(p.to_path_buf());
    }
    let s = input
        .to_str()
        .ok_or_else(|| anyhow!("input path is not valid UTF-8: {}", input.display()))?;
    let base = s.strip_suffix(strip_suffix).unwrap_or(s);
    Ok(PathBuf::from(format!("{}{}", base, add_suffix)))
}
