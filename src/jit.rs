use std::{fs, mem, path::Path, ptr::NonNull, sync::Arc};

use anyhow::{Context, Result, anyhow, bail};
use solana_sbpf::{
    elf::Executable,
    jit::JitProgram,
    memory_region::MemoryMapping,
    program::BuiltinProgram,
    verifier::RequisiteVerifier,
    vm::{Config, ContextObject},
};

use crate::paths::resolve_output;

struct DumpContext;

impl ContextObject for DumpContext {
    fn consume(&mut self, _amount: u64) {}
    fn get_remaining(&self) -> u64 {
        u64::MAX
    }
    fn active_mapping_ptr(&mut self) -> NonNull<MemoryMapping> {
        unreachable!("DumpContext is not executed")
    }
}

// Mirror of solana_sbpf::jit::JitProgram (v0.20.0, src/jit.rs:55-62).
// The JIT'd machine code is stored in the private `text_section` field; the
// crate exposes its length via `machine_code_length()` but not the bytes.
// We reach in via this shadow struct, then sanity-check the length.
#[allow(dead_code)]
struct JitProgramShadow {
    page_size: usize,
    pc_section: &'static mut [u32],
    text_section: &'static mut [u8],
}

fn jit_text_bytes(jit: &JitProgram) -> Result<&[u8]> {
    let len = jit.machine_code_length();
    let shadow: &JitProgramShadow = unsafe { mem::transmute(jit) };
    if shadow.text_section.len() != len {
        bail!(
            "JitProgram layout mismatch (shadow len {} vs machine_code_length {}); \
             solana-sbpf version drift?",
            shadow.text_section.len(),
            len,
        );
    }
    Ok(&shadow.text_section[..len])
}

pub fn run(input: &Path, output: Option<&Path>) -> Result<()> {
    let elf_bytes =
        fs::read(input).with_context(|| format!("failed to read {}", input.display()))?;

    // Make the JIT byte-output deterministic so the optimizer's pattern
    // counts and round-trip tests are reproducible. The default config seeds
    // a SmallRng from `thread_rng()` and uses it for two things, both of
    // which we disable:
    //   * `noop_instruction_rate=0`: no random start-padding NOPs, no
    //     periodic NOPs every ~256 bytes.
    //   * `sanitize_user_provided_values=false`: emit immediates verbatim
    //     instead of XORing them with a per-run random key.
    let config = Config {
        noop_instruction_rate: 0,
        sanitize_user_provided_values: false,
        ..Config::default()
    };
    let loader = Arc::new(BuiltinProgram::<DumpContext>::new_loader(config));
    let executable = Executable::<DumpContext>::load(&elf_bytes, loader)
        .map_err(|e| anyhow!("failed to load SBPF ELF: {:?}", e))?;
    executable
        .verify::<RequisiteVerifier>()
        .map_err(|e| anyhow!("verifier rejected program: {:?}", e))?;
    executable
        .jit_compile()
        .map_err(|e| anyhow!("JIT compile failed: {:?}", e))?;

    let jit = executable
        .get_compiled_program()
        .ok_or_else(|| anyhow!("no compiled program after jit_compile"))?;
    let bytes = jit_text_bytes(&jit)?;

    let out_path = resolve_output(input, output, ".so", ".x86.o")?;
    fs::write(&out_path, bytes)
        .with_context(|| format!("failed to write {}", out_path.display()))?;

    println!("wrote {} ({} bytes)", out_path.display(), bytes.len());
    Ok(())
}
