mod emit;
mod lex;
mod parse;
mod regs;

use std::{fs, path::Path};

use anyhow::{Context, Result};

use crate::paths::resolve_output;

pub fn run(input: &Path, output: Option<&Path>) -> Result<()> {
    let text =
        fs::read_to_string(input).with_context(|| format!("failed to read {}", input.display()))?;
    let bytes = assemble(&text)?;

    let out_path = resolve_output(input, output, ".x86.s", ".x86.o")?;
    fs::write(&out_path, &bytes)
        .with_context(|| format!("failed to write {}", out_path.display()))?;

    println!("wrote {} ({} bytes)", out_path.display(), bytes.len());
    Ok(())
}

pub fn assemble(text: &str) -> Result<Vec<u8>> {
    let items = parse::parse_source(text)?;
    emit::encode(&items)
}
