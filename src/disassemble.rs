use std::{
    collections::{BTreeSet, HashMap},
    fmt::Write as _,
    fs,
    path::Path,
};

use anyhow::{Context, Result};
use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Formatter, Instruction, NasmFormatter, SymbolResolver,
    SymbolResult,
};

use crate::paths::resolve_output;

pub fn run(input: &Path, output: Option<&Path>) -> Result<()> {
    let bytes = fs::read(input).with_context(|| format!("failed to read {}", input.display()))?;
    let asm = disassemble(&bytes);

    let out_path = resolve_output(input, output, ".x86.o", ".x86.s")?;
    fs::write(&out_path, &asm)
        .with_context(|| format!("failed to write {}", out_path.display()))?;

    println!("wrote {} ({} bytes asm)", out_path.display(), asm.len());
    Ok(())
}

pub fn disassemble(bytes: &[u8]) -> String {
    let labels = collect_labels(bytes);
    let resolver = Box::new(LabelResolver { labels: labels.clone() });
    let mut formatter = NasmFormatter::with_options(Some(resolver), None);
    {
        let opts = formatter.options_mut();
        opts.set_hex_prefix("0x");
        opts.set_hex_suffix("");
        opts.set_uppercase_hex(false);
    }

    let mut decoder = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE);
    let mut out = String::new();
    let mut instr = Instruction::default();
    let mut buf = String::new();

    while decoder.can_decode() {
        let start = decoder.position();
        decoder.decode_out(&mut instr);
        let end = decoder.position();
        let ip = instr.ip();

        if let Some(label) = labels.get(&ip) {
            let _ = writeln!(out, "{}:", label);
        }

        buf.clear();
        formatter.format(&instr, &mut buf);

        let hex: String = bytes[start..end]
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect::<Vec<_>>()
            .join(" ");

        let _ = writeln!(out, "{:08x}  {:<28}  {}", ip, hex, buf);
    }
    out
}

fn collect_labels(bytes: &[u8]) -> HashMap<u64, String> {
    let mut decoder = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE);
    let mut instr = Instruction::default();
    let mut targets: BTreeSet<u64> = BTreeSet::new();
    let end_ip = bytes.len() as u64;

    while decoder.can_decode() {
        decoder.decode_out(&mut instr);
        match instr.flow_control() {
            FlowControl::UnconditionalBranch
            | FlowControl::ConditionalBranch
            | FlowControl::Call => {
                let target = instr.near_branch_target();
                if target < end_ip {
                    targets.insert(target);
                }
            }
            _ => {}
        }
    }

    targets
        .into_iter()
        .map(|addr| (addr, format!("L_{:x}", addr)))
        .collect()
}

struct LabelResolver {
    labels: HashMap<u64, String>,
}

impl SymbolResolver for LabelResolver {
    fn symbol(
        &mut self,
        instruction: &Instruction,
        _operand: u32,
        _instruction_operand: Option<u32>,
        address: u64,
        _address_size: u32,
    ) -> Option<SymbolResult<'_>> {
        // Only resolve symbols for branch / call destinations. Without this
        // gate, the formatter calls us for memory-operand displacements too,
        // producing nonsense like `mov qword [rax+L_0], 1` whenever a disp
        // happens to match a branch-target offset.
        match instruction.flow_control() {
            FlowControl::UnconditionalBranch
            | FlowControl::ConditionalBranch
            | FlowControl::Call => {}
            _ => return None,
        }
        self.labels
            .get(&address)
            .map(|s| SymbolResult::with_str(address, s.as_str()))
    }
}
