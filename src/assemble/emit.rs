use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};
use iced_x86::{
    Code, Instruction, MemoryOperand, Register,
    code_asm::{CodeAssembler, CodeLabel},
};

use super::parse::{Item, MemSize, MemSpec, Operand, Stmt};
use super::regs::{gpr_bits, is_mm};

pub fn encode(items: &[Item]) -> Result<Vec<u8>> {
    let mut a = CodeAssembler::new(64).map_err(|e| anyhow!("CodeAssembler::new: {}", e))?;

    // First pass: declare a CodeLabel for every label definition.
    let mut labels: HashMap<String, CodeLabel> = HashMap::new();
    for item in items {
        if let Item::Label(name) = item {
            if labels.contains_key(name) {
                bail!("duplicate label: {}", name);
            }
            labels.insert(name.clone(), a.create_label());
        }
    }

    // Second pass: walk in source order, planting labels and emitting instructions.
    for item in items {
        match item {
            Item::Label(name) => {
                let lbl = labels
                    .get_mut(name)
                    .ok_or_else(|| anyhow!("internal: label {} not in map", name))?;
                a.set_label(lbl)
                    .map_err(|e| anyhow!("set_label({}): {}", name, e))?;
            }
            Item::Instr(stmt) => emit_stmt(&mut a, stmt, &labels)?,
        }
    }

    a.assemble(0).map_err(|e| anyhow!("assemble: {}", e))
}

fn emit_stmt(a: &mut CodeAssembler, s: &Stmt, labels: &HashMap<String, CodeLabel>) -> Result<()> {
    match s.mnemonic.as_str() {
        "nop" => check_arity(s, 0).and_then(|_| add_raw(a, Instruction::with(Code::Nopd))),
        "ret" | "retn" => check_arity(s, 0).and_then(|_| add_raw(a, Instruction::with(Code::Retnq))),
        "int3" => check_arity(s, 0).and_then(|_| add_raw(a, Instruction::with(Code::Int3))),
        "cdq" => check_arity(s, 0).and_then(|_| add_raw(a, Instruction::with(Code::Cdq))),
        "cqo" => check_arity(s, 0).and_then(|_| add_raw(a, Instruction::with(Code::Cqo))),

        "push" => emit_push(a, s),
        "pop" => emit_pop(a, s),
        "neg" => emit_unary_rm(a, s, UnaryRm::NEG),
        "not" => emit_unary_rm(a, s, UnaryRm::NOT),
        "inc" => emit_unary_rm(a, s, UnaryRm::INC),
        "dec" => emit_unary_rm(a, s, UnaryRm::DEC),
        "mul" => emit_unary_rm(a, s, UnaryRm::MUL),
        "div" => emit_unary_rm(a, s, UnaryRm::DIV),
        "idiv" => emit_unary_rm(a, s, UnaryRm::IDIV),

        "mov" => emit_mov(a, s),
        "lea" => emit_lea(a, s),
        "movzx" => emit_movx(a, s, /*signed=*/ false),
        "movsx" => emit_movx(a, s, /*signed=*/ true),
        "movsxd" => emit_movsxd(a, s),

        "add" => emit_arith(a, s, ARITH_ADD),
        "sub" => emit_arith(a, s, ARITH_SUB),
        "and" => emit_arith(a, s, ARITH_AND),
        "or" => emit_arith(a, s, ARITH_OR),
        "xor" => emit_arith(a, s, ARITH_XOR),
        "cmp" => emit_arith(a, s, ARITH_CMP),
        "test" => emit_test(a, s),

        "shl" | "sal" => emit_shift(a, s, SHIFT_SHL),
        "shr" => emit_shift(a, s, SHIFT_SHR),
        "sar" => emit_shift(a, s, SHIFT_SAR),

        "imul" => emit_imul(a, s),

        "xchg" => emit_xchg(a, s),
        "movq" => emit_movq(a, s),

        "jmp" => emit_jmp(a, s, labels),
        "call" => emit_call(a, s, labels),

        "je" | "jz" => emit_jcc(a, s, labels, JCC_JE),
        "jne" | "jnz" => emit_jcc(a, s, labels, JCC_JNE),
        "jl" | "jnge" => emit_jcc(a, s, labels, JCC_JL),
        "jle" | "jng" => emit_jcc(a, s, labels, JCC_JLE),
        "jg" | "jnle" => emit_jcc(a, s, labels, JCC_JG),
        "jge" | "jnl" => emit_jcc(a, s, labels, JCC_JGE),
        "jb" | "jc" | "jnae" => emit_jcc(a, s, labels, JCC_JB),
        "jbe" | "jna" => emit_jcc(a, s, labels, JCC_JBE),
        "ja" | "jnbe" => emit_jcc(a, s, labels, JCC_JA),
        "jae" | "jnb" | "jnc" => emit_jcc(a, s, labels, JCC_JAE),
        "js" => emit_jcc(a, s, labels, JCC_JS),
        "jns" => emit_jcc(a, s, labels, JCC_JNS),
        "jo" => emit_jcc(a, s, labels, JCC_JO),
        "jno" => emit_jcc(a, s, labels, JCC_JNO),
        "jp" | "jpe" => emit_jcc(a, s, labels, JCC_JP),
        "jnp" | "jpo" => emit_jcc(a, s, labels, JCC_JNP),

        other => bail!("line {}: unsupported mnemonic {:?}", s.line_no, other),
    }
}

fn add(a: &mut CodeAssembler, instr: Result<Instruction, iced_x86::IcedError>) -> Result<()> {
    let i = instr.map_err(|e| anyhow!("build instruction: {}", e))?;
    add_raw(a, i)
}

fn add_raw(a: &mut CodeAssembler, instr: Instruction) -> Result<()> {
    a.add_instruction(instr)
        .map_err(|e| anyhow!("add_instruction: {}", e))
}

fn check_arity(s: &Stmt, n: usize) -> Result<()> {
    if s.operands.len() != n {
        bail!(
            "line {}: {} expects {} operand(s), got {}",
            s.line_no,
            s.mnemonic,
            n,
            s.operands.len()
        );
    }
    Ok(())
}

// --- Memory operand conversion ---------------------------------------------

fn to_memory(spec: &MemSpec) -> MemoryOperand {
    // Mirrors code_asm::AsmMemoryOperand::to_memory_operand: 0 for "no displ",
    // 1 for "smallest displ that fits", and 8 (in 64-bit mode) for disp-only
    // addressing. The encoder upgrades to disp8/disp32 as needed (e.g. forcing
    // an explicit zero-byte displacement when the base is RBP/R13).
    let is_disp_only = spec.base.is_none() && spec.index.is_none();
    let displ_size = if is_disp_only {
        8
    } else if spec.displacement != 0 {
        1
    } else {
        0
    };
    MemoryOperand::new(
        spec.base.unwrap_or(Register::None),
        spec.index.unwrap_or(Register::None),
        spec.scale,
        spec.displacement,
        displ_size,
        false,
        Register::None,
    )
}

fn mem_size_bits(spec: &MemSpec, line_no: usize, hint: &str) -> Result<u32> {
    match spec.size {
        MemSize::Byte => Ok(8),
        MemSize::Word => Ok(16),
        MemSize::Dword => Ok(32),
        MemSize::Qword => Ok(64),
        MemSize::None => bail!(
            "line {}: {} requires an explicit size prefix on the memory operand (byte/word/dword/qword)",
            line_no,
            hint
        ),
    }
}

// --- mov -------------------------------------------------------------------

fn emit_mov(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    check_arity(s, 2)?;
    match (&s.operands[0], &s.operands[1]) {
        (Operand::Reg(d), Operand::Reg(src)) => {
            let bits = same_gpr_size(*d, *src, s.line_no, "mov")?;
            // Canonical reg-reg: rm-as-dst form (opcode 89 family). Matches NASM.
            let code = match bits {
                64 => Code::Mov_rm64_r64,
                32 => Code::Mov_rm32_r32,
                16 => Code::Mov_rm16_r16,
                8 => Code::Mov_rm8_r8,
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, *d, *src))
        }
        (Operand::Reg(d), Operand::Imm(v)) => emit_mov_reg_imm(a, s.line_no, *d, *v),
        (Operand::Reg(d), Operand::Mem(m)) => {
            let bits = gpr_bits(*d).ok_or_else(|| anyhow!("line {}: non-GPR mov dst", s.line_no))?;
            let code = match bits {
                64 => Code::Mov_r64_rm64,
                32 => Code::Mov_r32_rm32,
                16 => Code::Mov_r16_rm16,
                8 => Code::Mov_r8_rm8,
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, *d, to_memory(m)))
        }
        (Operand::Mem(m), Operand::Reg(src)) => {
            let bits = gpr_bits(*src)
                .ok_or_else(|| anyhow!("line {}: non-GPR mov src", s.line_no))?;
            let code = match bits {
                64 => Code::Mov_rm64_r64,
                32 => Code::Mov_rm32_r32,
                16 => Code::Mov_rm16_r16,
                8 => Code::Mov_rm8_r8,
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, to_memory(m), *src))
        }
        (Operand::Mem(m), Operand::Imm(v)) => {
            let bits = mem_size_bits(m, s.line_no, "mov")?;
            let (code, imm): (Code, i32) = match bits {
                64 => (Code::Mov_rm64_imm32, fit_i32(*v, s.line_no, "mov mem,imm")?),
                32 => (Code::Mov_rm32_imm32, *v as i32),
                16 => (Code::Mov_rm16_imm16, *v as i16 as i32),
                8 => (Code::Mov_rm8_imm8, *v as i8 as i32),
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, to_memory(m), imm))
        }
        _ => bail!("line {}: unsupported mov operand combo", s.line_no),
    }
}

fn emit_mov_reg_imm(a: &mut CodeAssembler, line_no: usize, dst: Register, v: i64) -> Result<()> {
    let bits = gpr_bits(dst).ok_or_else(|| anyhow!("line {}: non-GPR mov dst", line_no))?;
    match bits {
        64 => {
            // Prefer the 7-byte sign-extended `mov rm64, imm32` when possible.
            if (i32::MIN as i64..=i32::MAX as i64).contains(&v) {
                add(a, Instruction::with2(Code::Mov_rm64_imm32, dst, v as i32))
            } else {
                add(a, Instruction::with2(Code::Mov_r64_imm64, dst, v))
            }
        }
        32 => add(a, Instruction::with2(Code::Mov_r32_imm32, dst, v as u32 as i32)),
        16 => add(a, Instruction::with2(Code::Mov_r16_imm16, dst, v as u16 as i32)),
        8 => add(a, Instruction::with2(Code::Mov_r8_imm8, dst, v as u8 as i32)),
        _ => unreachable!(),
    }
}

fn fit_i32(v: i64, line_no: usize, ctx: &str) -> Result<i32> {
    if (i32::MIN as i64..=i32::MAX as i64).contains(&v) {
        Ok(v as i32)
    } else {
        bail!("line {}: {}: immediate {:#x} doesn't fit in i32", line_no, ctx, v)
    }
}

fn same_gpr_size(a: Register, b: Register, line_no: usize, ctx: &str) -> Result<u32> {
    let ab = gpr_bits(a).ok_or_else(|| anyhow!("line {}: {}: non-GPR operand", line_no, ctx))?;
    let bb = gpr_bits(b).ok_or_else(|| anyhow!("line {}: {}: non-GPR operand", line_no, ctx))?;
    if ab != bb {
        bail!(
            "line {}: {}: operand size mismatch ({} vs {} bits)",
            line_no,
            ctx,
            ab,
            bb
        );
    }
    Ok(ab)
}

// --- lea -------------------------------------------------------------------

fn emit_lea(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    check_arity(s, 2)?;
    let (dst, mem) = match (&s.operands[0], &s.operands[1]) {
        (Operand::Reg(r), Operand::Mem(m)) => (*r, m),
        _ => bail!("line {}: lea requires reg, mem", s.line_no),
    };
    let bits = gpr_bits(dst).ok_or_else(|| anyhow!("line {}: lea dst not GPR", s.line_no))?;
    let code = match bits {
        64 => Code::Lea_r64_m,
        32 => Code::Lea_r32_m,
        16 => Code::Lea_r16_m,
        _ => bail!("line {}: lea dst must be 16/32/64-bit", s.line_no),
    };
    add(a, Instruction::with2(code, dst, to_memory(mem)))
}

// --- movzx / movsx / movsxd ------------------------------------------------

fn emit_movx(a: &mut CodeAssembler, s: &Stmt, signed: bool) -> Result<()> {
    check_arity(s, 2)?;
    let dst = match &s.operands[0] {
        Operand::Reg(r) => *r,
        _ => bail!("line {}: {} dst must be a register", s.line_no, s.mnemonic),
    };
    let dst_bits = gpr_bits(dst)
        .ok_or_else(|| anyhow!("line {}: {} dst not GPR", s.line_no, s.mnemonic))?;
    let (src_bits, src_is_mem) = match &s.operands[1] {
        Operand::Reg(r) => (
            gpr_bits(*r).ok_or_else(|| anyhow!("line {}: {} src not GPR", s.line_no, s.mnemonic))?,
            false,
        ),
        Operand::Mem(m) => (mem_size_bits(m, s.line_no, &s.mnemonic)?, true),
        _ => bail!("line {}: {} src invalid", s.line_no, s.mnemonic),
    };

    let code = if signed {
        match (dst_bits, src_bits) {
            (16, 8) => Code::Movsx_r16_rm8,
            (32, 8) => Code::Movsx_r32_rm8,
            (32, 16) => Code::Movsx_r32_rm16,
            (64, 8) => Code::Movsx_r64_rm8,
            (64, 16) => Code::Movsx_r64_rm16,
            _ => bail!(
                "line {}: movsx: unsupported sizes ({} <- {})",
                s.line_no,
                dst_bits,
                src_bits
            ),
        }
    } else {
        match (dst_bits, src_bits) {
            (16, 8) => Code::Movzx_r16_rm8,
            (32, 8) => Code::Movzx_r32_rm8,
            (32, 16) => Code::Movzx_r32_rm16,
            (64, 8) => Code::Movzx_r64_rm8,
            (64, 16) => Code::Movzx_r64_rm16,
            _ => bail!(
                "line {}: movzx: unsupported sizes ({} <- {})",
                s.line_no,
                dst_bits,
                src_bits
            ),
        }
    };
    let _ = src_is_mem; // Code is identical for reg- vs. mem-sourced; encoder picks rm form.
    let instr = match &s.operands[1] {
        Operand::Reg(src) => Instruction::with2(code, dst, *src),
        Operand::Mem(m) => Instruction::with2(code, dst, to_memory(m)),
        _ => unreachable!(),
    };
    add(a, instr)
}

fn emit_movsxd(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    check_arity(s, 2)?;
    let dst = match &s.operands[0] {
        Operand::Reg(r) => *r,
        _ => bail!("line {}: movsxd dst must be a register", s.line_no),
    };
    if gpr_bits(dst) != Some(64) {
        bail!("line {}: movsxd dst must be 64-bit GPR", s.line_no);
    }
    let instr = match &s.operands[1] {
        Operand::Reg(src) => {
            if gpr_bits(*src) != Some(32) {
                bail!("line {}: movsxd src reg must be 32-bit", s.line_no);
            }
            Instruction::with2(Code::Movsxd_r64_rm32, dst, *src)
        }
        Operand::Mem(m) => {
            // dword [...] expected; if size omitted, treat as dword.
            let bits = match m.size {
                MemSize::None | MemSize::Dword => 32,
                _ => bail!("line {}: movsxd src mem must be dword", s.line_no),
            };
            let _ = bits;
            Instruction::with2(Code::Movsxd_r64_rm32, dst, to_memory(m))
        }
        _ => bail!("line {}: movsxd src invalid", s.line_no),
    };
    add(a, instr)
}

// --- arithmetic family (add/sub/and/or/xor/cmp) ----------------------------

#[derive(Clone, Copy)]
struct ArithCodes {
    rm64_r64: Code,
    rm32_r32: Code,
    rm16_r16: Code,
    rm8_r8: Code,
    r64_rm64: Code,
    r32_rm32: Code,
    r16_rm16: Code,
    r8_rm8: Code,
    rm64_imm32: Code,
    rm64_imm8: Code,
    rm32_imm32: Code,
    rm32_imm8: Code,
    rm16_imm16: Code,
    rm16_imm8: Code,
    rm8_imm8: Code,
}

const ARITH_ADD: ArithCodes = ArithCodes {
    rm64_r64: Code::Add_rm64_r64, rm32_r32: Code::Add_rm32_r32,
    rm16_r16: Code::Add_rm16_r16, rm8_r8: Code::Add_rm8_r8,
    r64_rm64: Code::Add_r64_rm64, r32_rm32: Code::Add_r32_rm32,
    r16_rm16: Code::Add_r16_rm16, r8_rm8: Code::Add_r8_rm8,
    rm64_imm32: Code::Add_rm64_imm32, rm64_imm8: Code::Add_rm64_imm8,
    rm32_imm32: Code::Add_rm32_imm32, rm32_imm8: Code::Add_rm32_imm8,
    rm16_imm16: Code::Add_rm16_imm16, rm16_imm8: Code::Add_rm16_imm8,
    rm8_imm8: Code::Add_rm8_imm8,
};
const ARITH_SUB: ArithCodes = ArithCodes {
    rm64_r64: Code::Sub_rm64_r64, rm32_r32: Code::Sub_rm32_r32,
    rm16_r16: Code::Sub_rm16_r16, rm8_r8: Code::Sub_rm8_r8,
    r64_rm64: Code::Sub_r64_rm64, r32_rm32: Code::Sub_r32_rm32,
    r16_rm16: Code::Sub_r16_rm16, r8_rm8: Code::Sub_r8_rm8,
    rm64_imm32: Code::Sub_rm64_imm32, rm64_imm8: Code::Sub_rm64_imm8,
    rm32_imm32: Code::Sub_rm32_imm32, rm32_imm8: Code::Sub_rm32_imm8,
    rm16_imm16: Code::Sub_rm16_imm16, rm16_imm8: Code::Sub_rm16_imm8,
    rm8_imm8: Code::Sub_rm8_imm8,
};
const ARITH_AND: ArithCodes = ArithCodes {
    rm64_r64: Code::And_rm64_r64, rm32_r32: Code::And_rm32_r32,
    rm16_r16: Code::And_rm16_r16, rm8_r8: Code::And_rm8_r8,
    r64_rm64: Code::And_r64_rm64, r32_rm32: Code::And_r32_rm32,
    r16_rm16: Code::And_r16_rm16, r8_rm8: Code::And_r8_rm8,
    rm64_imm32: Code::And_rm64_imm32, rm64_imm8: Code::And_rm64_imm8,
    rm32_imm32: Code::And_rm32_imm32, rm32_imm8: Code::And_rm32_imm8,
    rm16_imm16: Code::And_rm16_imm16, rm16_imm8: Code::And_rm16_imm8,
    rm8_imm8: Code::And_rm8_imm8,
};
const ARITH_OR: ArithCodes = ArithCodes {
    rm64_r64: Code::Or_rm64_r64, rm32_r32: Code::Or_rm32_r32,
    rm16_r16: Code::Or_rm16_r16, rm8_r8: Code::Or_rm8_r8,
    r64_rm64: Code::Or_r64_rm64, r32_rm32: Code::Or_r32_rm32,
    r16_rm16: Code::Or_r16_rm16, r8_rm8: Code::Or_r8_rm8,
    rm64_imm32: Code::Or_rm64_imm32, rm64_imm8: Code::Or_rm64_imm8,
    rm32_imm32: Code::Or_rm32_imm32, rm32_imm8: Code::Or_rm32_imm8,
    rm16_imm16: Code::Or_rm16_imm16, rm16_imm8: Code::Or_rm16_imm8,
    rm8_imm8: Code::Or_rm8_imm8,
};
const ARITH_XOR: ArithCodes = ArithCodes {
    rm64_r64: Code::Xor_rm64_r64, rm32_r32: Code::Xor_rm32_r32,
    rm16_r16: Code::Xor_rm16_r16, rm8_r8: Code::Xor_rm8_r8,
    r64_rm64: Code::Xor_r64_rm64, r32_rm32: Code::Xor_r32_rm32,
    r16_rm16: Code::Xor_r16_rm16, r8_rm8: Code::Xor_r8_rm8,
    rm64_imm32: Code::Xor_rm64_imm32, rm64_imm8: Code::Xor_rm64_imm8,
    rm32_imm32: Code::Xor_rm32_imm32, rm32_imm8: Code::Xor_rm32_imm8,
    rm16_imm16: Code::Xor_rm16_imm16, rm16_imm8: Code::Xor_rm16_imm8,
    rm8_imm8: Code::Xor_rm8_imm8,
};
const ARITH_CMP: ArithCodes = ArithCodes {
    rm64_r64: Code::Cmp_rm64_r64, rm32_r32: Code::Cmp_rm32_r32,
    rm16_r16: Code::Cmp_rm16_r16, rm8_r8: Code::Cmp_rm8_r8,
    r64_rm64: Code::Cmp_r64_rm64, r32_rm32: Code::Cmp_r32_rm32,
    r16_rm16: Code::Cmp_r16_rm16, r8_rm8: Code::Cmp_r8_rm8,
    rm64_imm32: Code::Cmp_rm64_imm32, rm64_imm8: Code::Cmp_rm64_imm8,
    rm32_imm32: Code::Cmp_rm32_imm32, rm32_imm8: Code::Cmp_rm32_imm8,
    rm16_imm16: Code::Cmp_rm16_imm16, rm16_imm8: Code::Cmp_rm16_imm8,
    rm8_imm8: Code::Cmp_rm8_imm8,
};

fn pick_rm_r(c: &ArithCodes, bits: u32) -> Code {
    match bits {
        64 => c.rm64_r64,
        32 => c.rm32_r32,
        16 => c.rm16_r16,
        8 => c.rm8_r8,
        _ => unreachable!(),
    }
}
fn pick_r_rm(c: &ArithCodes, bits: u32) -> Code {
    match bits {
        64 => c.r64_rm64,
        32 => c.r32_rm32,
        16 => c.r16_rm16,
        8 => c.r8_rm8,
        _ => unreachable!(),
    }
}

fn emit_arith(a: &mut CodeAssembler, s: &Stmt, c: ArithCodes) -> Result<()> {
    check_arity(s, 2)?;
    match (&s.operands[0], &s.operands[1]) {
        (Operand::Reg(d), Operand::Reg(src)) => {
            let bits = same_gpr_size(*d, *src, s.line_no, &s.mnemonic)?;
            // Canonical reg-reg: rm-as-dst form (e.g. 01 for add). Matches NASM.
            add(a, Instruction::with2(pick_rm_r(&c, bits), *d, *src))
        }
        (Operand::Reg(d), Operand::Mem(m)) => {
            let bits = gpr_bits(*d)
                .ok_or_else(|| anyhow!("line {}: {} dst not GPR", s.line_no, s.mnemonic))?;
            add(a, Instruction::with2(pick_r_rm(&c, bits), *d, to_memory(m)))
        }
        (Operand::Mem(m), Operand::Reg(src)) => {
            let bits = gpr_bits(*src)
                .ok_or_else(|| anyhow!("line {}: {} src not GPR", s.line_no, s.mnemonic))?;
            add(a, Instruction::with2(pick_rm_r(&c, bits), to_memory(m), *src))
        }
        (Operand::Reg(d), Operand::Imm(v)) => {
            let bits = gpr_bits(*d)
                .ok_or_else(|| anyhow!("line {}: {} dst not GPR", s.line_no, s.mnemonic))?;
            emit_arith_rm_imm(a, s.line_no, &s.mnemonic, &c, bits, ImmTarget::Reg(*d), *v)
        }
        (Operand::Mem(m), Operand::Imm(v)) => {
            let bits = mem_size_bits(m, s.line_no, &s.mnemonic)?;
            emit_arith_rm_imm(
                a,
                s.line_no,
                &s.mnemonic,
                &c,
                bits,
                ImmTarget::Mem(m.clone()),
                *v,
            )
        }
        _ => bail!("line {}: unsupported {} operands", s.line_no, s.mnemonic),
    }
}

enum ImmTarget {
    Reg(Register),
    Mem(MemSpec),
}

fn emit_arith_rm_imm(
    a: &mut CodeAssembler,
    line_no: usize,
    mnemonic: &str,
    c: &ArithCodes,
    bits: u32,
    target: ImmTarget,
    v: i64,
) -> Result<()> {
    let fits_i8 = (i8::MIN as i64..=i8::MAX as i64).contains(&v);
    let (code, imm): (Code, i32) = match bits {
        64 => {
            if fits_i8 {
                (c.rm64_imm8, v as i32)
            } else {
                (c.rm64_imm32, fit_i32(v, line_no, mnemonic)?)
            }
        }
        32 => {
            if fits_i8 {
                (c.rm32_imm8, v as i32)
            } else {
                (c.rm32_imm32, v as i32)
            }
        }
        16 => {
            if fits_i8 {
                (c.rm16_imm8, v as i32)
            } else {
                (c.rm16_imm16, v as i16 as i32)
            }
        }
        8 => (c.rm8_imm8, v as i8 as i32),
        _ => unreachable!(),
    };
    let instr = match target {
        ImmTarget::Reg(r) => Instruction::with2(code, r, imm),
        ImmTarget::Mem(m) => Instruction::with2(code, to_memory(&m), imm),
    };
    add(a, instr)
}

// --- test ------------------------------------------------------------------

fn emit_test(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    check_arity(s, 2)?;
    match (&s.operands[0], &s.operands[1]) {
        (Operand::Reg(d), Operand::Reg(src)) => {
            let bits = same_gpr_size(*d, *src, s.line_no, "test")?;
            let code = match bits {
                64 => Code::Test_rm64_r64,
                32 => Code::Test_rm32_r32,
                16 => Code::Test_rm16_r16,
                8 => Code::Test_rm8_r8,
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, *d, *src))
        }
        (Operand::Reg(d), Operand::Imm(v)) => {
            let bits = gpr_bits(*d).ok_or_else(|| anyhow!("line {}: test non-GPR", s.line_no))?;
            let (code, imm): (Code, i32) = match bits {
                64 => (Code::Test_rm64_imm32, fit_i32(*v, s.line_no, "test")?),
                32 => (Code::Test_rm32_imm32, *v as i32),
                16 => (Code::Test_rm16_imm16, *v as i16 as i32),
                8 => (Code::Test_rm8_imm8, *v as i8 as i32),
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, *d, imm))
        }
        _ => bail!("line {}: unsupported test operands", s.line_no),
    }
}

// --- shifts (shl/shr/sar) --------------------------------------------------

#[derive(Clone, Copy)]
struct ShiftCodes {
    rm64_1: Code, rm32_1: Code, rm16_1: Code, rm8_1: Code,
    rm64_cl: Code, rm32_cl: Code, rm16_cl: Code, rm8_cl: Code,
    rm64_imm8: Code, rm32_imm8: Code, rm16_imm8: Code, rm8_imm8: Code,
}

const SHIFT_SHL: ShiftCodes = ShiftCodes {
    rm64_1: Code::Shl_rm64_1, rm32_1: Code::Shl_rm32_1,
    rm16_1: Code::Shl_rm16_1, rm8_1: Code::Shl_rm8_1,
    rm64_cl: Code::Shl_rm64_CL, rm32_cl: Code::Shl_rm32_CL,
    rm16_cl: Code::Shl_rm16_CL, rm8_cl: Code::Shl_rm8_CL,
    rm64_imm8: Code::Shl_rm64_imm8, rm32_imm8: Code::Shl_rm32_imm8,
    rm16_imm8: Code::Shl_rm16_imm8, rm8_imm8: Code::Shl_rm8_imm8,
};
const SHIFT_SHR: ShiftCodes = ShiftCodes {
    rm64_1: Code::Shr_rm64_1, rm32_1: Code::Shr_rm32_1,
    rm16_1: Code::Shr_rm16_1, rm8_1: Code::Shr_rm8_1,
    rm64_cl: Code::Shr_rm64_CL, rm32_cl: Code::Shr_rm32_CL,
    rm16_cl: Code::Shr_rm16_CL, rm8_cl: Code::Shr_rm8_CL,
    rm64_imm8: Code::Shr_rm64_imm8, rm32_imm8: Code::Shr_rm32_imm8,
    rm16_imm8: Code::Shr_rm16_imm8, rm8_imm8: Code::Shr_rm8_imm8,
};
const SHIFT_SAR: ShiftCodes = ShiftCodes {
    rm64_1: Code::Sar_rm64_1, rm32_1: Code::Sar_rm32_1,
    rm16_1: Code::Sar_rm16_1, rm8_1: Code::Sar_rm8_1,
    rm64_cl: Code::Sar_rm64_CL, rm32_cl: Code::Sar_rm32_CL,
    rm16_cl: Code::Sar_rm16_CL, rm8_cl: Code::Sar_rm8_CL,
    rm64_imm8: Code::Sar_rm64_imm8, rm32_imm8: Code::Sar_rm32_imm8,
    rm16_imm8: Code::Sar_rm16_imm8, rm8_imm8: Code::Sar_rm8_imm8,
};

fn emit_shift(a: &mut CodeAssembler, s: &Stmt, c: ShiftCodes) -> Result<()> {
    check_arity(s, 2)?;
    let dst = match &s.operands[0] {
        Operand::Reg(r) => *r,
        _ => bail!("line {}: {}: dst must be a register", s.line_no, s.mnemonic),
    };
    let bits = gpr_bits(dst)
        .ok_or_else(|| anyhow!("line {}: {} non-GPR", s.line_no, s.mnemonic))?;
    match &s.operands[1] {
        Operand::Reg(Register::CL) => {
            let code = match bits {
                64 => c.rm64_cl,
                32 => c.rm32_cl,
                16 => c.rm16_cl,
                8 => c.rm8_cl,
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, dst, Register::CL))
        }
        Operand::Reg(_) => bail!(
            "line {}: {}: variable count must be CL",
            s.line_no,
            s.mnemonic
        ),
        Operand::Imm(1) => {
            let code = match bits {
                64 => c.rm64_1,
                32 => c.rm32_1,
                16 => c.rm16_1,
                8 => c.rm8_1,
                _ => unreachable!(),
            };
            // The `_1` codes encode the constant in the opcode but iced still
            // models the instruction as taking two operands.
            add(a, Instruction::with2(code, dst, 1i32))
        }
        Operand::Imm(v) => {
            let code = match bits {
                64 => c.rm64_imm8,
                32 => c.rm32_imm8,
                16 => c.rm16_imm8,
                8 => c.rm8_imm8,
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, dst, *v as i32))
        }
        _ => bail!("line {}: {}: invalid count operand", s.line_no, s.mnemonic),
    }
}

// --- imul (2-operand form only for now) -----------------------------------

fn emit_imul(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    match s.operands.len() {
        1 => emit_unary_rm(a, s, UnaryRm::IMUL),
        2 => match (&s.operands[0], &s.operands[1]) {
            (Operand::Reg(d), Operand::Reg(src)) => {
                let bits = same_gpr_size(*d, *src, s.line_no, "imul")?;
                let code = match bits {
                    64 => Code::Imul_r64_rm64,
                    32 => Code::Imul_r32_rm32,
                    16 => Code::Imul_r16_rm16,
                    _ => bail!("line {}: imul r,r not valid for 8-bit", s.line_no),
                };
                add(a, Instruction::with2(code, *d, *src))
            }
            (Operand::Reg(d), Operand::Mem(m)) => {
                let bits = gpr_bits(*d).ok_or_else(|| anyhow!("line {}: imul dst", s.line_no))?;
                let code = match bits {
                    64 => Code::Imul_r64_rm64,
                    32 => Code::Imul_r32_rm32,
                    16 => Code::Imul_r16_rm16,
                    _ => bail!("line {}: imul r,m not valid for 8-bit", s.line_no),
                };
                add(a, Instruction::with2(code, *d, to_memory(m)))
            }
            _ => bail!("line {}: unsupported imul operands", s.line_no),
        },
        _ => bail!("line {}: imul arity {} not supported", s.line_no, s.operands.len()),
    }
}

// --- unary rm (neg/not/inc/dec/mul/div/idiv/imul-1op) -----------------------

#[derive(Clone, Copy)]
struct UnaryRm {
    rm64: Code, rm32: Code, rm16: Code, rm8: Code,
}
impl UnaryRm {
    const NEG: Self = Self { rm64: Code::Neg_rm64, rm32: Code::Neg_rm32, rm16: Code::Neg_rm16, rm8: Code::Neg_rm8 };
    const NOT: Self = Self { rm64: Code::Not_rm64, rm32: Code::Not_rm32, rm16: Code::Not_rm16, rm8: Code::Not_rm8 };
    const INC: Self = Self { rm64: Code::Inc_rm64, rm32: Code::Inc_rm32, rm16: Code::Inc_rm16, rm8: Code::Inc_rm8 };
    const DEC: Self = Self { rm64: Code::Dec_rm64, rm32: Code::Dec_rm32, rm16: Code::Dec_rm16, rm8: Code::Dec_rm8 };
    const MUL: Self = Self { rm64: Code::Mul_rm64, rm32: Code::Mul_rm32, rm16: Code::Mul_rm16, rm8: Code::Mul_rm8 };
    const DIV: Self = Self { rm64: Code::Div_rm64, rm32: Code::Div_rm32, rm16: Code::Div_rm16, rm8: Code::Div_rm8 };
    const IDIV: Self = Self { rm64: Code::Idiv_rm64, rm32: Code::Idiv_rm32, rm16: Code::Idiv_rm16, rm8: Code::Idiv_rm8 };
    const IMUL: Self = Self { rm64: Code::Imul_rm64, rm32: Code::Imul_rm32, rm16: Code::Imul_rm16, rm8: Code::Imul_rm8 };
}

fn emit_unary_rm(a: &mut CodeAssembler, s: &Stmt, u: UnaryRm) -> Result<()> {
    check_arity(s, 1)?;
    let (code, instr) = match &s.operands[0] {
        Operand::Reg(r) => {
            let bits = gpr_bits(*r)
                .ok_or_else(|| anyhow!("line {}: {} non-GPR", s.line_no, s.mnemonic))?;
            let code = match bits {
                64 => u.rm64, 32 => u.rm32, 16 => u.rm16, 8 => u.rm8,
                _ => unreachable!(),
            };
            (code, Instruction::with1(code, *r))
        }
        Operand::Mem(m) => {
            let bits = mem_size_bits(m, s.line_no, &s.mnemonic)?;
            let code = match bits {
                64 => u.rm64, 32 => u.rm32, 16 => u.rm16, 8 => u.rm8,
                _ => unreachable!(),
            };
            (code, Instruction::with1(code, to_memory(m)))
        }
        _ => bail!("line {}: {}: invalid operand", s.line_no, s.mnemonic),
    };
    let _ = code;
    add(a, instr)
}

// --- push / pop ------------------------------------------------------------

fn emit_push(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    check_arity(s, 1)?;
    match &s.operands[0] {
        Operand::Reg(r) => {
            let bits = gpr_bits(*r).ok_or_else(|| anyhow!("line {}: push non-GPR", s.line_no))?;
            let code = match bits {
                64 => Code::Push_r64,
                16 => Code::Push_r16,
                _ => bail!("line {}: push only supports 16/64-bit GPRs", s.line_no),
            };
            add(a, Instruction::with1(code, *r))
        }
        Operand::Mem(m) => {
            let bits = mem_size_bits(m, s.line_no, "push")?;
            let code = match bits {
                64 => Code::Push_rm64,
                16 => Code::Push_rm16,
                _ => bail!("line {}: push mem must be qword or word", s.line_no),
            };
            add(a, Instruction::with1(code, to_memory(m)))
        }
        Operand::Imm(v) => {
            if (i8::MIN as i64..=i8::MAX as i64).contains(v) {
                add(a, Instruction::with1(Code::Pushq_imm8, *v as i32))
            } else {
                add(
                    a,
                    Instruction::with1(Code::Pushq_imm32, fit_i32(*v, s.line_no, "push")?),
                )
            }
        }
        Operand::Label(_) => bail!("line {}: push label not supported", s.line_no),
    }
}

fn emit_pop(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    check_arity(s, 1)?;
    match &s.operands[0] {
        Operand::Reg(r) => {
            let bits = gpr_bits(*r).ok_or_else(|| anyhow!("line {}: pop non-GPR", s.line_no))?;
            let code = match bits {
                64 => Code::Pop_r64,
                16 => Code::Pop_r16,
                _ => bail!("line {}: pop only supports 16/64-bit GPRs", s.line_no),
            };
            add(a, Instruction::with1(code, *r))
        }
        Operand::Mem(m) => {
            let bits = mem_size_bits(m, s.line_no, "pop")?;
            let code = match bits {
                64 => Code::Pop_rm64,
                16 => Code::Pop_rm16,
                _ => bail!("line {}: pop mem must be qword or word", s.line_no),
            };
            add(a, Instruction::with1(code, to_memory(m)))
        }
        _ => bail!("line {}: invalid pop operand", s.line_no),
    }
}

// --- xchg ------------------------------------------------------------------

fn emit_xchg(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    check_arity(s, 2)?;
    match (&s.operands[0], &s.operands[1]) {
        (Operand::Reg(d), Operand::Reg(src)) => {
            let bits = same_gpr_size(*d, *src, s.line_no, "xchg")?;
            // Prefer the 1-byte 90+rd form when one operand is RAX (matches NASM/code_asm).
            if bits == 64 && *src == Register::RAX {
                add(a, Instruction::with2(Code::Xchg_r64_RAX, *d, *src))
            } else if bits == 64 && *d == Register::RAX {
                add(a, Instruction::with2(Code::Xchg_r64_RAX, *src, *d))
            } else {
                let code = match bits {
                    64 => Code::Xchg_rm64_r64,
                    32 => Code::Xchg_rm32_r32,
                    16 => Code::Xchg_rm16_r16,
                    8 => Code::Xchg_rm8_r8,
                    _ => unreachable!(),
                };
                add(a, Instruction::with2(code, *d, *src))
            }
        }
        // The 87 /r form is symmetric — iced only ships `Xchg_rm64_r64`, so
        // when the assembly source has the register first, swap it into the
        // rm slot (memory) here.
        (Operand::Reg(r), Operand::Mem(m)) => {
            let bits = gpr_bits(*r)
                .ok_or_else(|| anyhow!("line {}: xchg non-GPR", s.line_no))?;
            let code = match bits {
                64 => Code::Xchg_rm64_r64,
                32 => Code::Xchg_rm32_r32,
                16 => Code::Xchg_rm16_r16,
                8 => Code::Xchg_rm8_r8,
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, to_memory(m), *r))
        }
        (Operand::Mem(m), Operand::Reg(r)) => {
            let bits = gpr_bits(*r)
                .ok_or_else(|| anyhow!("line {}: xchg non-GPR", s.line_no))?;
            let code = match bits {
                64 => Code::Xchg_rm64_r64,
                32 => Code::Xchg_rm32_r32,
                16 => Code::Xchg_rm16_r16,
                8 => Code::Xchg_rm8_r8,
                _ => unreachable!(),
            };
            add(a, Instruction::with2(code, to_memory(m), *r))
        }
        _ => bail!("line {}: unsupported xchg operands", s.line_no),
    }
}

// --- movq (MMX/GPR moves; XMM left for later) ------------------------------

fn emit_movq(a: &mut CodeAssembler, s: &Stmt) -> Result<()> {
    check_arity(s, 2)?;
    match (&s.operands[0], &s.operands[1]) {
        (Operand::Reg(d), Operand::Reg(src)) if is_mm(*d) && is_mm(*src) => {
            add(a, Instruction::with2(Code::Movq_mm_mmm64, *d, *src))
        }
        (Operand::Reg(d), Operand::Reg(src)) if is_mm(*d) && gpr_bits(*src) == Some(64) => {
            add(a, Instruction::with2(Code::Movq_mm_rm64, *d, *src))
        }
        (Operand::Reg(d), Operand::Reg(src)) if gpr_bits(*d) == Some(64) && is_mm(*src) => {
            add(a, Instruction::with2(Code::Movq_rm64_mm, *d, *src))
        }
        (Operand::Reg(d), Operand::Mem(m)) if is_mm(*d) => {
            add(a, Instruction::with2(Code::Movq_mm_mmm64, *d, to_memory(m)))
        }
        (Operand::Mem(m), Operand::Reg(src)) if is_mm(*src) => {
            add(a, Instruction::with2(Code::Movq_mmm64_mm, to_memory(m), *src))
        }
        _ => bail!(
            "line {}: unsupported movq operands (only MMX <-> r64/mem supported)",
            s.line_no
        ),
    }
}

// --- jmp / call / jcc ------------------------------------------------------

#[derive(Clone, Copy)]
struct JccCodes {
    rel8: Code,
    rel32: Code,
}

const JCC_JE: JccCodes = JccCodes { rel8: Code::Je_rel8_64, rel32: Code::Je_rel32_64 };
const JCC_JNE: JccCodes = JccCodes { rel8: Code::Jne_rel8_64, rel32: Code::Jne_rel32_64 };
const JCC_JL: JccCodes = JccCodes { rel8: Code::Jl_rel8_64, rel32: Code::Jl_rel32_64 };
const JCC_JLE: JccCodes = JccCodes { rel8: Code::Jle_rel8_64, rel32: Code::Jle_rel32_64 };
const JCC_JG: JccCodes = JccCodes { rel8: Code::Jg_rel8_64, rel32: Code::Jg_rel32_64 };
const JCC_JGE: JccCodes = JccCodes { rel8: Code::Jge_rel8_64, rel32: Code::Jge_rel32_64 };
const JCC_JB: JccCodes = JccCodes { rel8: Code::Jb_rel8_64, rel32: Code::Jb_rel32_64 };
const JCC_JBE: JccCodes = JccCodes { rel8: Code::Jbe_rel8_64, rel32: Code::Jbe_rel32_64 };
const JCC_JA: JccCodes = JccCodes { rel8: Code::Ja_rel8_64, rel32: Code::Ja_rel32_64 };
const JCC_JAE: JccCodes = JccCodes { rel8: Code::Jae_rel8_64, rel32: Code::Jae_rel32_64 };
const JCC_JS: JccCodes = JccCodes { rel8: Code::Js_rel8_64, rel32: Code::Js_rel32_64 };
const JCC_JNS: JccCodes = JccCodes { rel8: Code::Jns_rel8_64, rel32: Code::Jns_rel32_64 };
const JCC_JO: JccCodes = JccCodes { rel8: Code::Jo_rel8_64, rel32: Code::Jo_rel32_64 };
const JCC_JNO: JccCodes = JccCodes { rel8: Code::Jno_rel8_64, rel32: Code::Jno_rel32_64 };
const JCC_JP: JccCodes = JccCodes { rel8: Code::Jp_rel8_64, rel32: Code::Jp_rel32_64 };
const JCC_JNP: JccCodes = JccCodes { rel8: Code::Jnp_rel8_64, rel32: Code::Jnp_rel32_64 };

fn emit_jcc(
    a: &mut CodeAssembler,
    s: &Stmt,
    labels: &HashMap<String, CodeLabel>,
    c: JccCodes,
) -> Result<()> {
    check_arity(s, 1)?;
    let code = if s.branch_short { c.rel8 } else { c.rel32 };
    let target = resolve_branch_target(&s.operands[0], labels, s.line_no, &s.mnemonic)?;
    add(a, Instruction::with_branch(code, target))
}

fn emit_jmp(
    a: &mut CodeAssembler,
    s: &Stmt,
    labels: &HashMap<String, CodeLabel>,
) -> Result<()> {
    check_arity(s, 1)?;
    match &s.operands[0] {
        Operand::Reg(r) => {
            let bits = gpr_bits(*r).ok_or_else(|| anyhow!("line {}: indirect jmp non-GPR", s.line_no))?;
            if bits != 64 {
                bail!("line {}: indirect jmp must use 64-bit GPR", s.line_no);
            }
            add(a, Instruction::with1(Code::Jmp_rm64, *r))
        }
        Operand::Mem(m) => {
            let bits = mem_size_bits(m, s.line_no, "jmp")?;
            if bits != 64 {
                bail!("line {}: indirect jmp mem must be qword", s.line_no);
            }
            add(a, Instruction::with1(Code::Jmp_rm64, to_memory(m)))
        }
        Operand::Imm(_) | Operand::Label(_) => {
            let code = if s.branch_short { Code::Jmp_rel8_64 } else { Code::Jmp_rel32_64 };
            let target = resolve_branch_target(&s.operands[0], labels, s.line_no, "jmp")?;
            add(a, Instruction::with_branch(code, target))
        }
    }
}

fn emit_call(
    a: &mut CodeAssembler,
    s: &Stmt,
    labels: &HashMap<String, CodeLabel>,
) -> Result<()> {
    check_arity(s, 1)?;
    match &s.operands[0] {
        Operand::Reg(r) => {
            let bits = gpr_bits(*r).ok_or_else(|| anyhow!("line {}: indirect call non-GPR", s.line_no))?;
            if bits != 64 {
                bail!("line {}: indirect call must use 64-bit GPR", s.line_no);
            }
            add(a, Instruction::with1(Code::Call_rm64, *r))
        }
        Operand::Mem(m) => {
            let bits = mem_size_bits(m, s.line_no, "call")?;
            if bits != 64 {
                bail!("line {}: indirect call mem must be qword", s.line_no);
            }
            add(a, Instruction::with1(Code::Call_rm64, to_memory(m)))
        }
        Operand::Imm(_) | Operand::Label(_) => {
            let target = resolve_branch_target(&s.operands[0], labels, s.line_no, "call")?;
            add(a, Instruction::with_branch(Code::Call_rel32_64, target))
        }
    }
}

/// Resolve a branch operand to the u64 expected by Instruction::with_branch.
/// For labels, returns the CodeLabel id (which CodeAssembler resolves).
/// For absolute imm, returns it directly.
fn resolve_branch_target(
    op: &Operand,
    labels: &HashMap<String, CodeLabel>,
    line_no: usize,
    mnemonic: &str,
) -> Result<u64> {
    match op {
        Operand::Label(name) => {
            let lbl = labels
                .get(name)
                .ok_or_else(|| anyhow!("line {}: {}: undefined label {}", line_no, mnemonic, name))?;
            Ok(label_id(lbl))
        }
        Operand::Imm(v) => Ok(*v as u64),
        _ => bail!("line {}: {}: branch target must be label or immediate", line_no, mnemonic),
    }
}

/// Read the private id field of CodeLabel via a layout-shadow. Required because
/// `CodeLabel::id()` is `pub(crate)` in iced-x86 — but we need it to feed
/// `Instruction::with_branch`, which is how code_asm itself uses it internally.
fn label_id(label: &CodeLabel) -> u64 {
    // Mirror of iced_x86::code_asm::CodeLabel { id: u64, instruction_index: usize }.
    #[repr(C)]
    struct Shadow {
        id: u64,
        _instruction_index: usize,
    }
    let s: &Shadow = unsafe { &*(label as *const CodeLabel as *const Shadow) };
    s.id
}
