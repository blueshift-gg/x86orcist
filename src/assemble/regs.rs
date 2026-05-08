use iced_x86::Register;

/// Returns the iced-x86 `Register` for a NASM-syntax register name (case insensitive).
pub fn parse_register(name: &str) -> Option<Register> {
    let n = name.to_ascii_lowercase();
    Some(match n.as_str() {
        // 64-bit GPRs.
        "rax" => Register::RAX,
        "rcx" => Register::RCX,
        "rdx" => Register::RDX,
        "rbx" => Register::RBX,
        "rsp" => Register::RSP,
        "rbp" => Register::RBP,
        "rsi" => Register::RSI,
        "rdi" => Register::RDI,
        "r8" => Register::R8,
        "r9" => Register::R9,
        "r10" => Register::R10,
        "r11" => Register::R11,
        "r12" => Register::R12,
        "r13" => Register::R13,
        "r14" => Register::R14,
        "r15" => Register::R15,
        // 32-bit GPRs.
        "eax" => Register::EAX,
        "ecx" => Register::ECX,
        "edx" => Register::EDX,
        "ebx" => Register::EBX,
        "esp" => Register::ESP,
        "ebp" => Register::EBP,
        "esi" => Register::ESI,
        "edi" => Register::EDI,
        "r8d" => Register::R8D,
        "r9d" => Register::R9D,
        "r10d" => Register::R10D,
        "r11d" => Register::R11D,
        "r12d" => Register::R12D,
        "r13d" => Register::R13D,
        "r14d" => Register::R14D,
        "r15d" => Register::R15D,
        // 16-bit GPRs.
        "ax" => Register::AX,
        "cx" => Register::CX,
        "dx" => Register::DX,
        "bx" => Register::BX,
        "sp" => Register::SP,
        "bp" => Register::BP,
        "si" => Register::SI,
        "di" => Register::DI,
        "r8w" => Register::R8W,
        "r9w" => Register::R9W,
        "r10w" => Register::R10W,
        "r11w" => Register::R11W,
        "r12w" => Register::R12W,
        "r13w" => Register::R13W,
        "r14w" => Register::R14W,
        "r15w" => Register::R15W,
        // 8-bit GPRs.
        "al" => Register::AL,
        "cl" => Register::CL,
        "dl" => Register::DL,
        "bl" => Register::BL,
        "ah" => Register::AH,
        "ch" => Register::CH,
        "dh" => Register::DH,
        "bh" => Register::BH,
        "spl" => Register::SPL,
        "bpl" => Register::BPL,
        "sil" => Register::SIL,
        "dil" => Register::DIL,
        "r8b" => Register::R8L,
        "r9b" => Register::R9L,
        "r10b" => Register::R10L,
        "r11b" => Register::R11L,
        "r12b" => Register::R12L,
        "r13b" => Register::R13L,
        "r14b" => Register::R14L,
        "r15b" => Register::R15L,
        // MMX registers.
        "mm0" => Register::MM0,
        "mm1" => Register::MM1,
        "mm2" => Register::MM2,
        "mm3" => Register::MM3,
        "mm4" => Register::MM4,
        "mm5" => Register::MM5,
        "mm6" => Register::MM6,
        "mm7" => Register::MM7,
        // RIP (memory operand only).
        "rip" => Register::RIP,
        _ => return None,
    })
}

pub fn is_mm(r: Register) -> bool {
    matches!(
        r,
        Register::MM0
            | Register::MM1
            | Register::MM2
            | Register::MM3
            | Register::MM4
            | Register::MM5
            | Register::MM6
            | Register::MM7
    )
}

/// Width in bits of a GPR (8/16/32/64). Returns None for non-GPRs.
pub fn gpr_bits(r: Register) -> Option<u32> {
    if r.is_gpr64() {
        Some(64)
    } else if r.is_gpr32() {
        Some(32)
    } else if r.is_gpr16() {
        Some(16)
    } else if r.is_gpr8() {
        Some(8)
    } else {
        None
    }
}
