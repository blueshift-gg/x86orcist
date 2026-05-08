//! Peephole optimizer for x86-64 JIT output.
//!
//! Six-pass pipeline per OPTIMIZE.MD:
//!   1. decode + classify (iced-x86 length decoder; relative branches detected
//!      from first byte per the spec's table)
//!   2. collect branch targets (for the safety invariant)
//!   3. apply patterns (single forward pass, multi-inst patterns first)
//!   4. layout: build old-offset → new-offset map
//!   5. relocate: rewrite surviving branch displacements
//!   6. emit: concat non-deleted new_bytes

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, OpAccess, Register,
    RflagsBits,
};

use crate::paths::resolve_output;

pub fn run(input: &Path, output: Option<&Path>) -> Result<()> {
    let blob =
        fs::read(input).with_context(|| format!("failed to read {}", input.display()))?;
    let (out_bytes, stats) = optimize(&blob)?;

    let out_path = resolve_output(input, output, ".x86.o", ".opt.x86.o")?;
    fs::write(&out_path, &out_bytes)
        .with_context(|| format!("failed to write {}", out_path.display()))?;

    let report_path = report_path_for(&out_path);
    let report = render_report(input, &out_path, blob.len(), out_bytes.len(), &stats);
    fs::write(&report_path, &report)
        .with_context(|| format!("failed to write {}", report_path.display()))?;

    println!(
        "wrote {} ({} bytes, was {})",
        out_path.display(),
        out_bytes.len(),
        blob.len()
    );
    println!("wrote {}", report_path.display());
    print!("{}", stats);
    Ok(())
}

fn report_path_for(out: &Path) -> PathBuf {
    let s = out.to_string_lossy();
    if let Some(base) = s.strip_suffix(".x86.o") {
        PathBuf::from(format!("{}.md", base))
    } else {
        let mut p = out.to_path_buf();
        p.set_extension("md");
        p
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

pub fn optimize(blob: &[u8]) -> Result<(Vec<u8>, Stats)> {
    let mut insts = decode_and_classify(blob)?;
    let targets: HashSet<usize> = insts
        .iter()
        .filter_map(|i| i.branch.as_ref().map(|b| b.target_old))
        .collect();

    let mut stats = Stats::default();
    apply_patterns(&mut insts, &targets, &mut stats);

    let off_map = build_layout(&insts, blob.len());
    relocate_branches(&mut insts, &off_map)?;

    let mut out = Vec::with_capacity(blob.len());
    for inst in &insts {
        if !inst.deleted {
            out.extend_from_slice(&inst.new_bytes);
        }
    }
    Ok((out, stats))
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub p1_drop_add_rsp_0: PatternCount,
    pub p2_xor_no_rex: PatternCount,
    pub p3_xor_rex: PatternCount,
    pub p5_drop_nop: PatternCount,
    pub b1_fold_r11_const: PatternCount,
    pub b2_lea_fold: PatternCount,
    pub b3_lea_cmp_fold: PatternCount,
    pub t1_imm_shrink: PatternCount,
    pub t2_mov_cmp_fold: PatternCount,
    pub t3_inc_dec: PatternCount,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PatternCount {
    pub hits: u32,
    pub bytes_saved: u32,
}

impl PatternCount {
    fn hit(&mut self, saved: usize) {
        self.hits += 1;
        self.bytes_saved += saved as u32;
    }
}

/// One pattern's metadata used both for the on-stdout summary table and the
/// `.opt.md` report. `description` lives next to the implementation in this
/// file so it doesn't drift from the code.
struct PatternEntry {
    short: &'static str,
    description: &'static str,
    count: PatternCount,
}

impl Stats {
    fn entries(&self) -> [PatternEntry; 10] {
        [
            PatternEntry {
                short: "T1 imm_shrink",
                description: DESC_T1,
                count: self.t1_imm_shrink,
            },
            PatternEntry {
                short: "T2 mov_cmp_fold",
                description: DESC_T2,
                count: self.t2_mov_cmp_fold,
            },
            PatternEntry {
                short: "T3 inc_dec",
                description: DESC_T3,
                count: self.t3_inc_dec,
            },
            PatternEntry {
                short: "B1 fold_r11_const",
                description: DESC_B1,
                count: self.b1_fold_r11_const,
            },
            PatternEntry {
                short: "B2 lea_fold",
                description: DESC_B2,
                count: self.b2_lea_fold,
            },
            PatternEntry {
                short: "B3 lea_cmp_fold",
                description: DESC_B3,
                count: self.b3_lea_cmp_fold,
            },
            PatternEntry {
                short: "P1 drop_add_rsp_0",
                description: DESC_P1,
                count: self.p1_drop_add_rsp_0,
            },
            PatternEntry {
                short: "P2 xor_no_rex",
                description: DESC_P2,
                count: self.p2_xor_no_rex,
            },
            PatternEntry {
                short: "P3 xor_rex",
                description: DESC_P3,
                count: self.p3_xor_rex,
            },
            PatternEntry {
                short: "P5 drop_nop",
                description: DESC_P5,
                count: self.p5_drop_nop,
            },
        ]
    }
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{:<20}  {:>5}  {:>11}", "pattern", "count", "bytes saved")?;
        let entries = self.entries();
        let mut total_hits = 0u32;
        let mut total_saved = 0u32;
        for e in &entries {
            writeln!(
                f,
                "{:<20}  {:>5}  {:>11}",
                e.short, e.count.hits, e.count.bytes_saved
            )?;
            total_hits += e.count.hits;
            total_saved += e.count.bytes_saved;
        }
        writeln!(f, "{:<20}  {:>5}  {:>11}", "total", total_hits, total_saved)?;
        Ok(())
    }
}

// --- Pattern descriptions --------------------------------------------------

const DESC_T1: &str = "Rewrites `OP r/m, imm32` (opcode 0x81) to `OP r/m, imm8` (opcode 0x83) \
when the immediate sign-extends from a single byte. Applies to all 8 sub-ops \
(add/or/adc/sbb/and/sub/xor/cmp). Saves 3 bytes per site, no semantics change.";

const DESC_T2: &str = "Folds `mov r11, K; cmp r10, r11` into `cmp r10, K`. Combined with T1, \
the surviving cmp shrinks further to a 4-byte 0x83 form when K fits simm8. \
Safe iff r11 is dead after the cmp (next access is a write before any read).";

const DESC_T3: &str = "Rewrites `add r/m, ±1` to `inc r/m` and `sub r/m, ±1` to `dec r/m`. \
Saves 1-4 bytes depending on whether the input was the 81-form (7B) or 83-form (4B). \
Safe iff CF is dead after the op (CF is overwritten by something before being read).";

const DESC_B1: &str = "Folds two consecutive `mov r11, K1; add r11, K2` into a single \
`mov r11, K1+K2`. Picks the `mov rm64, imm32` form when the sum fits, falling \
back to the 10-byte `mov r64, imm64` form otherwise.";

const DESC_B2: &str = "Folds `mov r11d, K; add r11, src` into `lea r11, [src + K]`. \
Skipped when K's high bit is set (sign-extend mismatch), when src is rsp/r12 \
(would force a SIB byte), or when src == r11 (alias with dst).";

const DESC_B3: &str = "Folds `lea r11, [rdi+disp]; cmp [r11], 0; pop r11` into \
`cmp [rdi+disp], 0; pop r11`. The `pop r11` after the cmp proves r11 is dead.";

const DESC_P1: &str = "Drops the no-op `add rsp, 0` (7 bytes).";

const DESC_P2: &str = "Rewrites `mov r32, 0` (5 bytes) to `xor r32, r32` (2 bytes) for the \
seven non-rsp legacy GPRs.";

const DESC_P3: &str = "Rewrites `mov rNd, 0` (6 bytes incl. REX.B) to `xor rNd, rNd` (3 bytes) \
for the eight extended GPRs r8d-r15d.";

const DESC_P5: &str = "Drops standalone single-byte NOPs (0x90).";

// ---------------------------------------------------------------------------
// Inst / Branch
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Inst {
    start: usize,
    len: usize,
    new_bytes: Vec<u8>,
    branch: Option<Branch>,
    deleted: bool,
    /// Decoded form (for register/flags-liveness queries by T2/T3).
    iced: Instruction,
}

#[derive(Debug, Clone, Copy)]
struct Branch {
    op_size: u8,
    disp_size: u8,
    target_old: usize,
}

// ---------------------------------------------------------------------------
// Pass 1: decode + classify
// ---------------------------------------------------------------------------

fn decode_and_classify(blob: &[u8]) -> Result<Vec<Inst>> {
    let mut decoder = Decoder::with_ip(64, blob, 0, DecoderOptions::NONE);
    let mut instr = Instruction::default();
    let mut insts = Vec::new();
    while decoder.can_decode() {
        let start = decoder.position();
        decoder.decode_out(&mut instr);
        let end = decoder.position();
        let bytes = &blob[start..end];
        let len = end - start;
        let branch = classify_branch(bytes, start);
        insts.push(Inst {
            start,
            len,
            new_bytes: bytes.to_vec(),
            branch,
            deleted: false,
            iced: instr,
        });
    }
    if decoder.position() != blob.len() {
        bail!(
            "decoder stopped at {:#x}, expected {:#x}",
            decoder.position(),
            blob.len()
        );
    }
    Ok(insts)
}

/// Detect a relative branch from the first byte(s) per OPTIMIZE.MD's table.
/// Indirect branches and mov-imm64+call-rax pairs are not relative.
fn classify_branch(bytes: &[u8], start: usize) -> Option<Branch> {
    if bytes.is_empty() {
        return None;
    }
    let (op_size, disp_size): (u8, u8) = match bytes[0] {
        0xEB => (1, 1),                          // jmp rel8
        0xE9 => (1, 4),                          // jmp rel32
        0xE8 => (1, 4),                          // call rel32
        0x70..=0x7F => (1, 1),                   // jcc rel8
        0xE0..=0xE3 => (1, 1),                   // loopne / loope / loop / jcxz
        0x0F if bytes.len() >= 2 && (0x80..=0x8F).contains(&bytes[1]) => (2, 4),
        _ => return None,
    };
    let total = op_size as usize + disp_size as usize;
    if bytes.len() != total {
        // Decoder length disagreed with the table — treat as non-branch and
        // surface no metadata. Pattern matching won't touch it.
        return None;
    }
    let disp_i64 = match disp_size {
        1 => bytes[op_size as usize] as i8 as i64,
        4 => i32::from_le_bytes(
            bytes[op_size as usize..op_size as usize + 4]
                .try_into()
                .unwrap(),
        ) as i64,
        _ => unreachable!(),
    };
    let target_old = (start as i64 + total as i64 + disp_i64) as usize;
    Some(Branch {
        op_size,
        disp_size,
        target_old,
    })
}

// ---------------------------------------------------------------------------
// Pass 3: pattern dispatch
// ---------------------------------------------------------------------------

fn apply_patterns(insts: &mut Vec<Inst>, targets: &HashSet<usize>, stats: &mut Stats) {
    let mut factory = InstructionInfoFactory::new();
    // Run to fixed point. Each pattern is monotone (only deletes/shrinks), so
    // the loop terminates when no new hits land. T2 in particular needs at
    // least two passes — B1 must collapse `mov r11, K1; add r11, K2` first.
    loop {
        let before = total_savings(stats);
        apply_patterns_pass(insts, targets, stats, &mut factory);
        if total_savings(stats) == before {
            break;
        }
    }
}

fn total_savings(stats: &Stats) -> u32 {
    stats.entries().iter().map(|e| e.count.bytes_saved).sum()
}

fn apply_patterns_pass(
    insts: &mut Vec<Inst>,
    targets: &HashSet<usize>,
    stats: &mut Stats,
    factory: &mut InstructionInfoFactory,
) {
    let mut i = 0;
    while i < insts.len() {
        if insts[i].deleted {
            i += 1;
            continue;
        }
        let consumed = if let Some(n) = try_b3(insts, i, targets, stats) {
            n
        } else if let Some(n) = try_b2(insts, i, targets, stats) {
            n
        } else if let Some(n) = try_b1(insts, i, targets, stats) {
            n
        } else if let Some(n) = try_t2_mov_cmp_fold(insts, i, targets, stats, factory) {
            n
        } else if let Some(n) = try_p1(insts, i, targets, stats) {
            n
        } else if let Some(n) = try_p2(insts, i, stats) {
            n
        } else if let Some(n) = try_p3(insts, i, stats) {
            n
        } else if let Some(n) = try_p5(insts, i, targets, stats) {
            n
        } else if let Some(n) = try_t3_inc_dec(insts, i, stats) {
            n
        } else if let Some(n) = try_t1_imm_shrink(insts, i, stats) {
            n
        } else {
            1
        };
        i += consumed;
    }
}

// ---------------------------------------------------------------------------
// Liveness helpers for OPTIMIZE2 #2 / #3
// ---------------------------------------------------------------------------

/// True iff r11 is "dead" starting at `start_idx`: scanning forward, the next
/// access to r11 is a pure write before any read, and that's reached without
/// crossing a control-flow edge (we can't reason past branches/calls/returns).
/// Bounded scan; fail closed if we don't conclude within `LIVENESS_BUDGET`.
fn r11_dead_after(
    insts: &[Inst],
    start_idx: usize,
    factory: &mut InstructionInfoFactory,
) -> bool {
    let mut budget = LIVENESS_BUDGET;
    for inst in &insts[start_idx..] {
        if inst.deleted {
            continue;
        }
        if budget == 0 {
            return false;
        }
        budget -= 1;
        let info = factory.info(&inst.iced);
        for ur in info.used_registers() {
            if ur.register().full_register() == Register::R11 {
                return matches!(ur.access(), OpAccess::Write);
            }
        }
        match inst.iced.flow_control() {
            // Fall-through paths we can keep walking.
            FlowControl::Next | FlowControl::ConditionalBranch => continue,
            // Linux SysV x86-64 makes r11 caller-saved — a call clobbers it,
            // so r11 is dead by the time we reach the call's next instruction.
            FlowControl::Call | FlowControl::IndirectCall => return true,
            // jmp / ret / iret / exception / hlt — control leaves us; abort.
            _ => return false,
        }
    }
    false
}

/// True iff CF is overwritten before being read from `start_idx` forward,
/// with the same fail-closed semantics as `r11_dead_after`.
fn cf_dead_after(insts: &[Inst], start_idx: usize) -> bool {
    let mut budget = LIVENESS_BUDGET;
    for inst in &insts[start_idx..] {
        if inst.deleted {
            continue;
        }
        if budget == 0 {
            return false;
        }
        budget -= 1;
        if inst.iced.rflags_read() & RflagsBits::CF != 0 {
            return false;
        }
        if inst.iced.rflags_modified() & RflagsBits::CF != 0 {
            return true;
        }
        match inst.iced.flow_control() {
            FlowControl::Next | FlowControl::ConditionalBranch => continue,
            // Calls clobber RFLAGS per ABI — CF is dead afterwards.
            FlowControl::Call | FlowControl::IndirectCall => return true,
            _ => return false,
        }
    }
    false
}

const LIVENESS_BUDGET: usize = 64;

// --- P1 -------------------------------------------------------------------
// drop `add rsp, 0` (48 81 C4 00 00 00 00)
fn try_p1(
    insts: &mut [Inst],
    i: usize,
    targets: &HashSet<usize>,
    stats: &mut Stats,
) -> Option<usize> {
    let inst = &insts[i];
    if inst.new_bytes.len() != 7 {
        return None;
    }
    if inst.new_bytes != [0x48, 0x81, 0xC4, 0x00, 0x00, 0x00, 0x00] {
        return None;
    }
    if targets.contains(&inst.start) {
        return None;
    }
    let saved = inst.len;
    let inst = &mut insts[i];
    inst.deleted = true;
    inst.new_bytes.clear();
    stats.p1_drop_add_rsp_0.hit(saved);
    Some(1)
}

// --- P2 -------------------------------------------------------------------
// mov r32, 0 → xor r32, r32 (no-REX, 5 → 2 bytes)
fn try_p2(insts: &mut [Inst], i: usize, stats: &mut Stats) -> Option<usize> {
    let inst = &insts[i];
    if inst.new_bytes.len() != 5 {
        return None;
    }
    if inst.new_bytes[1..5] != [0, 0, 0, 0] {
        return None;
    }
    let replacement: [u8; 2] = match inst.new_bytes[0] {
        0xB8 => [0x31, 0xC0], // eax
        0xB9 => [0x31, 0xC9], // ecx
        0xBA => [0x31, 0xD2], // edx
        0xBB => [0x31, 0xDB], // ebx
        0xBD => [0x31, 0xED], // ebp
        0xBE => [0x31, 0xF6], // esi
        0xBF => [0x31, 0xFF], // edi
        _ => return None,
    };
    let saved = inst.len - replacement.len();
    let inst = &mut insts[i];
    inst.new_bytes = replacement.to_vec();
    stats.p2_xor_no_rex.hit(saved);
    Some(1)
}

// --- P3 -------------------------------------------------------------------
// mov rNd, 0 → xor rNd, rNd (REX.B form, 6 → 3 bytes)
fn try_p3(insts: &mut [Inst], i: usize, stats: &mut Stats) -> Option<usize> {
    let inst = &insts[i];
    if inst.new_bytes.len() != 6 {
        return None;
    }
    if inst.new_bytes[0] != 0x41 {
        return None;
    }
    if inst.new_bytes[2..6] != [0, 0, 0, 0] {
        return None;
    }
    let replacement: [u8; 3] = match inst.new_bytes[1] {
        0xB8 => [0x45, 0x31, 0xC0], // r8d
        0xB9 => [0x45, 0x31, 0xC9], // r9d
        0xBA => [0x45, 0x31, 0xD2], // r10d
        0xBB => [0x45, 0x31, 0xDB], // r11d
        0xBC => [0x45, 0x31, 0xE4], // r12d
        0xBD => [0x45, 0x31, 0xED], // r13d
        0xBE => [0x45, 0x31, 0xF6], // r14d
        0xBF => [0x45, 0x31, 0xFF], // r15d
        _ => return None,
    };
    let saved = inst.len - replacement.len();
    let inst = &mut insts[i];
    inst.new_bytes = replacement.to_vec();
    stats.p3_xor_rex.hit(saved);
    Some(1)
}

// --- P5 -------------------------------------------------------------------
// drop standalone single-byte NOP
fn try_p5(
    insts: &mut [Inst],
    i: usize,
    targets: &HashSet<usize>,
    stats: &mut Stats,
) -> Option<usize> {
    let inst = &insts[i];
    if inst.new_bytes.len() != 1 || inst.new_bytes.first() != Some(&0x90) {
        return None;
    }
    if targets.contains(&inst.start) {
        return None;
    }
    let saved = inst.len;
    let inst = &mut insts[i];
    inst.deleted = true;
    inst.new_bytes.clear();
    stats.p5_drop_nop.hit(saved);
    Some(1)
}

// --- B1 -------------------------------------------------------------------
// mov r11, imm32 (49 C7 C3 ..) ; add r11, imm32 (49 81 C3 ..) → mov r11, K1+K2
fn try_b1(
    insts: &mut [Inst],
    i: usize,
    targets: &HashSet<usize>,
    stats: &mut Stats,
) -> Option<usize> {
    if i + 1 >= insts.len() {
        return None;
    }
    let (i_start, i_len, k1) = {
        let it = &insts[i];
        if it.new_bytes.len() != 7 {
            return None;
        }
        if it.new_bytes[0..3] != [0x49, 0xC7, 0xC3] {
            return None;
        }
        let k = i32::from_le_bytes(it.new_bytes[3..7].try_into().unwrap()) as i64;
        (it.start, it.new_bytes.len(), k)
    };
    let (j_start, j_len, k2) = {
        let jt = &insts[i + 1];
        if jt.new_bytes.len() != 7 {
            return None;
        }
        if jt.new_bytes[0..3] != [0x49, 0x81, 0xC3] {
            return None;
        }
        let k = i32::from_le_bytes(jt.new_bytes[3..7].try_into().unwrap()) as i64;
        (jt.start, jt.new_bytes.len(), k)
    };
    if j_start != i_start + 7 {
        return None;
    }
    if targets.contains(&j_start) {
        return None;
    }

    let total = k1.wrapping_add(k2);
    let new_bytes: Vec<u8> = if (i32::MIN as i64..=i32::MAX as i64).contains(&total) {
        let mut v = Vec::with_capacity(7);
        v.extend_from_slice(&[0x49, 0xC7, 0xC3]);
        v.extend_from_slice(&(total as i32).to_le_bytes());
        v
    } else {
        // mov r11, imm64 form (REX.W=1, REX.B=1, opcode B8+rb=BB, 8-byte imm)
        let mut v = Vec::with_capacity(10);
        v.extend_from_slice(&[0x49, 0xBB]);
        v.extend_from_slice(&(total as u64).to_le_bytes());
        v
    };
    let saved = (i_len + j_len) - new_bytes.len();

    insts[i].new_bytes = new_bytes;
    insts[i + 1].deleted = true;
    insts[i + 1].new_bytes.clear();

    stats.b1_fold_r11_const.hit(saved);
    Some(2)
}

// --- B2 -------------------------------------------------------------------
// mov r11d, K (41 BB ..) ; add r11, src (REX.W|REX.B + 01 + ModRM(mod=11, rm=011))
//   → lea r11, [src + K]
fn try_b2(
    insts: &mut [Inst],
    i: usize,
    targets: &HashSet<usize>,
    stats: &mut Stats,
) -> Option<usize> {
    if i + 1 >= insts.len() {
        return None;
    }
    let (i_start, i_len, k_unsigned, i_imm_bytes): (usize, usize, u32, [u8; 4]) = {
        let it = &insts[i];
        if it.new_bytes.len() != 6 {
            return None;
        }
        if it.new_bytes[0] != 0x41 || it.new_bytes[1] != 0xBB {
            return None;
        }
        let imm: [u8; 4] = it.new_bytes[2..6].try_into().unwrap();
        let k = u32::from_le_bytes(imm);
        (it.start, it.new_bytes.len(), k, imm)
    };
    let (j_start, j_len, j_rex, j_modrm) = {
        let jt = &insts[i + 1];
        if jt.new_bytes.len() != 3 {
            return None;
        }
        if jt.new_bytes[1] != 0x01 {
            return None;
        }
        let rex = jt.new_bytes[0];
        if rex & 0b1001 != 0b1001 {
            return None; // need REX.W and REX.B
        }
        let modrm = jt.new_bytes[2];
        if (modrm >> 6) != 0b11 || (modrm & 0b111) != 0b011 {
            return None; // need mod=11, rm=011 (dst is r11)
        }
        (jt.start, jt.new_bytes.len(), rex, modrm)
    };
    if j_start != i_start + 6 {
        return None;
    }
    if targets.contains(&j_start) {
        return None;
    }

    // src is encoded in the modrm.reg field combined with REX.R.
    let src_low3 = (j_modrm >> 3) & 0b111;
    let src_high = (j_rex >> 2) & 0b1;

    if k_unsigned >= 0x8000_0000 {
        return None; // sign-extension mismatch (LEA sign-extends, MOV r32 zero-extends)
    }
    if src_low3 == 4 {
        return None; // rsp/r12 → would force a SIB byte
    }
    if src_high == 1 && src_low3 == 3 {
        return None; // src == r11 = dst
    }

    let new_rex = 0x4C | src_high;
    let new_modrm = 0x80 | (3 << 3) | src_low3; // mod=10, reg=011 (r11), rm=src_low3

    let mut new_bytes = Vec::with_capacity(7);
    new_bytes.push(new_rex);
    new_bytes.push(0x8D);
    new_bytes.push(new_modrm);
    new_bytes.extend_from_slice(&i_imm_bytes); // disp32

    let saved = (i_len + j_len) - new_bytes.len();
    insts[i].new_bytes = new_bytes;
    insts[i + 1].deleted = true;
    insts[i + 1].new_bytes.clear();

    stats.b2_lea_fold.hit(saved);
    Some(2)
}

// --- B3 -------------------------------------------------------------------
// lea r11, [rdi+disp32] (4C 8D 9F ..) ;
// cmp qword [r11+0], 0  (49 81 7B 00 00 00 00 00) ;
// pop r11               (41 5B)
//   → cmp qword [rdi+disp32], 0 (48 83 BF .. 00) ; pop r11 (unchanged)
fn try_b3(
    insts: &mut [Inst],
    i: usize,
    targets: &HashSet<usize>,
    stats: &mut Stats,
) -> Option<usize> {
    if i + 2 >= insts.len() {
        return None;
    }
    let (i_start, i_len, i_disp): (usize, usize, [u8; 4]) = {
        let it = &insts[i];
        if it.new_bytes.len() != 7 {
            return None;
        }
        if it.new_bytes[0..3] != [0x4C, 0x8D, 0x9F] {
            return None;
        }
        (it.start, it.new_bytes.len(), it.new_bytes[3..7].try_into().unwrap())
    };
    let (j_start, j_len) = {
        let jt = &insts[i + 1];
        if jt.new_bytes.len() != 8 {
            return None;
        }
        if jt.new_bytes[0..4] != [0x49, 0x81, 0x7B, 0x00] {
            return None;
        }
        if jt.new_bytes[4..8] != [0x00, 0x00, 0x00, 0x00] {
            return None;
        }
        (jt.start, jt.new_bytes.len())
    };
    let (k_start, _k_len) = {
        let kt = &insts[i + 2];
        if kt.new_bytes.len() != 2 {
            return None;
        }
        if kt.new_bytes != [0x41, 0x5B] {
            return None;
        }
        (kt.start, kt.new_bytes.len())
    };
    if j_start != i_start + 7 {
        return None;
    }
    if k_start != j_start + 8 {
        return None;
    }
    if targets.contains(&j_start) {
        return None;
    }

    let mut new_bytes = Vec::with_capacity(8);
    new_bytes.extend_from_slice(&[0x48, 0x83, 0xBF]);
    new_bytes.extend_from_slice(&i_disp);
    new_bytes.push(0x00); // imm8 = 0

    let saved = (i_len + j_len) - new_bytes.len();
    insts[i].new_bytes = new_bytes;
    insts[i + 1].deleted = true;
    insts[i + 1].new_bytes.clear();
    // k stays untouched.

    stats.b3_lea_cmp_fold.hit(saved);
    Some(3)
}

// --- T1 -------------------------------------------------------------------
// `OP r/m, imm32` (opcode 0x81) → `OP r/m, imm8` (opcode 0x83) when imm fits simm8.
fn try_t1_imm_shrink(insts: &mut [Inst], i: usize, stats: &mut Stats) -> Option<usize> {
    let inst = &insts[i];
    let bytes = &inst.new_bytes;
    if bytes.is_empty() {
        return None;
    }
    let opcode_pos = if (0x40..=0x4F).contains(&bytes[0]) { 1 } else { 0 };
    // Need: [REX?] 81 ModRM .. imm32 — minimum 1+1+4 bytes after any REX.
    if bytes.len() < opcode_pos + 6 {
        return None;
    }
    if bytes[opcode_pos] != 0x81 {
        return None;
    }
    // imm32 occupies the last 4 bytes by structure of the 0x81 group.
    let imm_pos = bytes.len() - 4;
    if imm_pos < opcode_pos + 2 {
        return None;
    }
    let imm = i32::from_le_bytes(bytes[imm_pos..].try_into().unwrap());
    if !(i8::MIN as i32..=i8::MAX as i32).contains(&imm) {
        return None;
    }

    let mut new_bytes = Vec::with_capacity(bytes.len() - 3);
    new_bytes.extend_from_slice(&bytes[..opcode_pos]);
    new_bytes.push(0x83);
    new_bytes.extend_from_slice(&bytes[opcode_pos + 1..imm_pos]);
    new_bytes.push(imm as u8);

    let saved = bytes.len() - new_bytes.len();
    insts[i].new_bytes = new_bytes;
    stats.t1_imm_shrink.hit(saved);
    Some(1)
}

// --- T2 -------------------------------------------------------------------
// `mov r11, K (49 C7 C3 ..)` ; `cmp r10, r11 (4D 39 DA)` → `cmp r10, K`.
// Picks the imm8 form upfront when K fits simm8, since we don't revisit i.
fn try_t2_mov_cmp_fold(
    insts: &mut [Inst],
    i: usize,
    targets: &HashSet<usize>,
    stats: &mut Stats,
    factory: &mut InstructionInfoFactory,
) -> Option<usize> {
    // Match i = mov r11, K. Use new_bytes (which may already be a B1-folded form).
    let k = {
        let it = &insts[i];
        if it.deleted {
            return None;
        }
        if it.new_bytes.len() != 7 {
            return None;
        }
        if it.new_bytes[0..3] != [0x49, 0xC7, 0xC3] {
            return None;
        }
        i32::from_le_bytes(it.new_bytes[3..7].try_into().unwrap())
    };
    // Find the next non-deleted instruction. T2 fires only after B1 has
    // collapsed an `add r11, K2`, so we may have to skip a deleted entry.
    let j_idx = next_live(insts, i + 1)?;
    let j_inst = &insts[j_idx];
    if j_inst.new_bytes != [0x4D, 0x39, 0xDA] {
        return None;
    }
    if targets.contains(&j_inst.start) {
        return None;
    }
    if !r11_dead_after(insts, j_idx + 1, factory) {
        return None;
    }

    let i_len = insts[i].new_bytes.len();
    let j_len = j_inst.new_bytes.len();
    let new_bytes: Vec<u8> = if (i8::MIN as i32..=i8::MAX as i32).contains(&k) {
        vec![0x49, 0x83, 0xFA, k as u8] // cmp r10, imm8 (4 bytes)
    } else {
        let mut v = Vec::with_capacity(7);
        v.extend_from_slice(&[0x49, 0x81, 0xFA]); // cmp r10, imm32 (7 bytes)
        v.extend_from_slice(&k.to_le_bytes());
        v
    };
    let saved = (i_len + j_len) - new_bytes.len();
    insts[i].new_bytes = new_bytes;
    insts[j_idx].deleted = true;
    insts[j_idx].new_bytes.clear();
    stats.t2_mov_cmp_fold.hit(saved);
    Some(j_idx + 1 - i)
}

fn next_live(insts: &[Inst], from: usize) -> Option<usize> {
    let mut k = from;
    let mut hops = 0usize;
    while k < insts.len() {
        if !insts[k].deleted {
            return Some(k);
        }
        k += 1;
        hops += 1;
        if hops > 8 {
            // Sanity bound: in practice we step over at most one deleted
            // inst (B1's add). Anything further is suspicious.
            return None;
        }
    }
    None
}

// --- T3 -------------------------------------------------------------------
// `add r/m, ±1` / `sub r/m, ±1` (opcode 0x81 or 0x83, /0 or /5) → inc/dec r/m.
// Handles both reg-direct and memory destinations; preserves any SIB/disp.
fn try_t3_inc_dec(insts: &mut [Inst], i: usize, stats: &mut Stats) -> Option<usize> {
    let inst = &insts[i];
    let bytes = &inst.new_bytes;
    if bytes.is_empty() {
        return None;
    }
    let opcode_pos = if (0x40..=0x4F).contains(&bytes[0]) { 1 } else { 0 };
    if bytes.len() < opcode_pos + 2 {
        return None;
    }
    let opcode = bytes[opcode_pos];
    let modrm = bytes[opcode_pos + 1];
    let reg_field = (modrm >> 3) & 0b111;
    let is_add = reg_field == 0;
    let is_sub = reg_field == 5;
    if !is_add && !is_sub {
        return None;
    }

    let imm_size = match opcode {
        0x81 => 4usize,
        0x83 => 1usize,
        _ => return None,
    };
    if bytes.len() < imm_size {
        return None;
    }
    let imm_pos = bytes.len() - imm_size;
    if imm_pos < opcode_pos + 2 {
        return None;
    }
    let imm: i32 = match imm_size {
        4 => i32::from_le_bytes(bytes[imm_pos..].try_into().unwrap()),
        1 => bytes[imm_pos] as i8 as i32,
        _ => unreachable!(),
    };

    let is_inc = (is_add && imm == 1) || (is_sub && imm == -1);
    let is_dec = (is_add && imm == -1) || (is_sub && imm == 1);
    if !is_inc && !is_dec {
        return None;
    }
    if !cf_dead_after(insts, i + 1) {
        return None;
    }

    // FF /0 = inc, FF /1 = dec. Same mod/rm as input — just swap reg field.
    let new_reg_field: u8 = if is_inc { 0 } else { 1 };
    let new_modrm = (modrm & 0b1100_0111) | (new_reg_field << 3);

    let mut new_bytes = Vec::with_capacity(bytes.len() - imm_size);
    new_bytes.extend_from_slice(&bytes[..opcode_pos]);
    new_bytes.push(0xFF);
    new_bytes.push(new_modrm);
    new_bytes.extend_from_slice(&bytes[opcode_pos + 2..imm_pos]); // any SIB+disp

    let saved = bytes.len() - new_bytes.len();
    insts[i].new_bytes = new_bytes;
    stats.t3_inc_dec.hit(saved);
    Some(1)
}

// ---------------------------------------------------------------------------
// Report rendering
// ---------------------------------------------------------------------------

fn render_report(
    input: &Path,
    output: &Path,
    in_size: usize,
    out_size: usize,
    stats: &Stats,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Optimization report: {} → {}",
        input.display(),
        output.display()
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "## Summary");
    let _ = writeln!(out);
    let saved = in_size.saturating_sub(out_size);
    let pct = if in_size > 0 {
        (saved as f64) / (in_size as f64) * 100.0
    } else {
        0.0
    };
    let _ = writeln!(out, "- Input:  {:>7} bytes", in_size);
    let _ = writeln!(out, "- Output: {:>7} bytes", out_size);
    let _ = writeln!(out, "- Saved:  {:>7} bytes ({:.2}%)", saved, pct);
    let entries = stats.entries();
    let total_hits: u32 = entries.iter().map(|e| e.count.hits).sum();
    let total_saved: u32 = entries.iter().map(|e| e.count.bytes_saved).sum();
    let _ = writeln!(out, "- Total pattern hits: {}", total_hits);
    let _ = writeln!(out);

    let _ = writeln!(out, "## Per-pattern breakdown");
    let _ = writeln!(out);
    let _ = writeln!(out, "| Pattern | Sites | Bytes saved | % of savings |");
    let _ = writeln!(out, "|---------|------:|------------:|-------------:|");
    for e in &entries {
        let p = if total_saved > 0 {
            (e.count.bytes_saved as f64) / (total_saved as f64) * 100.0
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.1}% |",
            e.short, e.count.hits, e.count.bytes_saved, p
        );
    }
    let _ = writeln!(
        out,
        "| **total** | **{}** | **{}** | |",
        total_hits, total_saved
    );
    let _ = writeln!(out);

    let _ = writeln!(out, "## Pattern descriptions");
    let _ = writeln!(out);
    for e in &entries {
        let _ = writeln!(out, "### {}", e.short);
        let _ = writeln!(out);
        let _ = writeln!(out, "{}", e.description);
        let _ = writeln!(out);
    }

    out
}

// ---------------------------------------------------------------------------
// Pass 4: layout
// ---------------------------------------------------------------------------

fn build_layout(insts: &[Inst], blob_len: usize) -> HashMap<usize, usize> {
    let mut off_map = HashMap::with_capacity(insts.len() + 1);
    let mut new_off = 0usize;
    for inst in insts {
        off_map.insert(inst.start, new_off);
        new_off += inst.new_bytes.len();
    }
    off_map.insert(blob_len, new_off);
    off_map
}

// ---------------------------------------------------------------------------
// Pass 5: relocate
// ---------------------------------------------------------------------------

fn relocate_branches(insts: &mut [Inst], off_map: &HashMap<usize, usize>) -> Result<()> {
    for inst in insts.iter_mut() {
        if inst.deleted {
            continue;
        }
        let Some(branch) = inst.branch.as_ref() else {
            continue;
        };
        let new_start = *off_map
            .get(&inst.start)
            .ok_or_else(|| anyhow::anyhow!("missing off_map entry for inst start {:#x}", inst.start))?;
        let new_target = *off_map
            .get(&branch.target_old)
            .ok_or_else(|| anyhow::anyhow!(
                "branch at {:#x} points at unknown target {:#x}",
                inst.start, branch.target_old
            ))?;
        let next_ip = new_start as i64 + branch.op_size as i64 + branch.disp_size as i64;
        let new_disp = new_target as i64 - next_ip;
        let op = branch.op_size as usize;
        match branch.disp_size {
            1 => {
                if !(-128..=127).contains(&new_disp) {
                    bail!(
                        "rel8 branch at old offset {:#x} would need rel32 after shrinking ({})",
                        inst.start, new_disp
                    );
                }
                inst.new_bytes[op] = (new_disp as i8) as u8;
            }
            4 => {
                let bytes = (new_disp as i32).to_le_bytes();
                inst.new_bytes[op..op + 4].copy_from_slice(&bytes);
            }
            other => bail!("unexpected disp_size {}", other),
        }
    }
    Ok(())
}
