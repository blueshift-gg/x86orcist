//! Round-trip tests for disassemble + assemble.
//!
//! Plus an `#[ignore]`d sanity check that walks every branch in moron.x86.o
//! and verifies the spec's `target_old = start + len + sign_extend(disp)`
//! formula matches iced-x86's own `near_branch_target()`.
//!
//! Each fixture is a hand-encoded sequence of x86-64 bytes. We assert byte
//! equality after a single round-trip — this is the gate for "the assembler
//! handles every encoding the disassembler emits". A failure here means we
//! either need a new mnemonic dispatch arm in `assemble::emit`, or the
//! disassembler is emitting a form the assembler doesn't recognize yet.

use crate::{assemble, disassemble};

fn roundtrip(label: &str, bytes: &[u8]) {
    let text = disassemble::disassemble(bytes);
    let result = assemble::assemble(&text);
    let bytes2 = match result {
        Ok(b) => b,
        Err(e) => panic!(
            "{}: assemble failed: {:#}\n--- disassembly ---\n{}",
            label, e, text
        ),
    };
    assert_eq!(
        bytes, bytes2.as_slice(),
        "{}: round-trip differs\n--- disassembly ---\n{}\n--- in  bytes: {:02x?}\n--- out bytes: {:02x?}",
        label, text, bytes, bytes2,
    );
}

#[test]
fn simple_mov_je_nop_ret() {
    roundtrip(
        "simple",
        &[
            0x48, 0xc7, 0xc0, 0x01, 0x00, 0x00, 0x00, // mov rax, 1
            0x74, 0x05, // je short +5 (-> 0x0e)
            0x90, 0x90, 0x90, 0x90, 0x90, // 5x nop
            0xc3, // ret
        ],
    );
}

#[test]
fn reg_reg_arith() {
    roundtrip(
        "arith reg-reg",
        &[
            0x48, 0x89, 0xd8, // mov rax, rbx
            0x48, 0x01, 0xd8, // add rax, rbx
            0x48, 0x29, 0xd8, // sub rax, rbx
            0x48, 0x21, 0xd8, // and rax, rbx
            0x48, 0x09, 0xd8, // or  rax, rbx
            0x48, 0x31, 0xd8, // xor rax, rbx
            0x48, 0x39, 0xd8, // cmp rax, rbx
            0x48, 0x85, 0xd8, // test rax, rbx
            0xc3, // ret
        ],
    );
}

#[test]
fn reg_imm_arith() {
    roundtrip(
        "arith reg-imm8",
        &[
            0x48, 0x83, 0xc0, 0x05, // add rax, 5
            0x48, 0x83, 0xe8, 0x05, // sub rax, 5
            0x48, 0x83, 0xe0, 0x0f, // and rax, 0xf
            0x48, 0x83, 0xc8, 0x0f, // or  rax, 0xf
            0x48, 0x83, 0xf0, 0x0f, // xor rax, 0xf
            0x48, 0x83, 0xf8, 0x0a, // cmp rax, 10
            0xc3, // ret
        ],
    );
}

#[test]
fn push_pop_prologue() {
    roundtrip(
        "prologue/epilogue",
        &[
            0x55, // push rbp
            0x48, 0x89, 0xe5, // mov rbp, rsp
            0x53, // push rbx
            0x41, 0x54, // push r12
            0x41, 0x5c, // pop  r12
            0x5b, // pop  rbx
            0x5d, // pop  rbp
            0xc3, // ret
        ],
    );
}

#[test]
fn memory_loads_and_stores() {
    roundtrip(
        "mem load/store",
        &[
            0x48, 0x8b, 0x03, // mov rax, [rbx]
            0x48, 0x8b, 0x43, 0x10, // mov rax, [rbx+0x10]
            0x48, 0x89, 0x18, // mov [rax], rbx
            0x48, 0x89, 0x58, 0x08, // mov [rax+8], rbx
            0x48, 0x8d, 0x43, 0x10, // lea rax, [rbx+0x10]
            0xc3, // ret
        ],
    );
}

#[test]
fn backward_branch_loop() {
    roundtrip(
        "loop with cmp + jne backward",
        &[
            0x48, 0x31, 0xc0, // xor rax, rax
            0x48, 0x83, 0xc0, 0x01, // add rax, 1
            0x48, 0x83, 0xf8, 0x0a, // cmp rax, 10
            0x75, 0xf6, // jne short -10  (back to add)
            0xc3, // ret
        ],
    );
}

#[test]
fn indirect_call_and_jmp() {
    roundtrip(
        "indirect call / jmp",
        &[
            0xff, 0xd0, // call rax
            0xff, 0xe1, // jmp  rcx
            0xc3, // ret
        ],
    );
}

#[test]
fn shift_forms() {
    roundtrip(
        "shift",
        &[
            0x48, 0xc1, 0xe0, 0x03, // shl rax, 3
            0x48, 0xd1, 0xe0, // shl rax, 1
            0x48, 0xd3, 0xe0, // shl rax, cl
            0x48, 0xc1, 0xe8, 0x05, // shr rax, 5
            0x48, 0xc1, 0xf8, 0x07, // sar rax, 7
            0xc3,
        ],
    );
}

/// Verify the spec's branch decoding table against iced-x86 on the JIT'd
/// blob. For every relative-branch first-byte in the table, compute
/// `target_old = start + len + sign_extend(disp)` and compare to
/// `Instruction::near_branch_target()`.
#[test]
fn spec_branch_formula_matches_iced_x86() {
    use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction};
    let path = std::path::Path::new("moron.x86.o");
    let blob = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => {
            eprintln!("moron.x86.o not present; skipping");
            return;
        }
    };
    let mut decoder = Decoder::with_ip(64, &blob, 0, DecoderOptions::NONE);
    let mut instr = Instruction::default();
    let mut total_branches = 0usize;
    let mut by_kind: std::collections::BTreeMap<&'static str, usize> = Default::default();
    while decoder.can_decode() {
        let start = decoder.position();
        decoder.decode_out(&mut instr);
        let end = decoder.position();
        let len = end - start;
        let bytes = &blob[start..end];
        let (op_size, disp_size, kind): (usize, usize, &'static str) = match bytes[0] {
            0xEB => (1, 1, "EB jmp rel8"),
            0xE9 => (1, 4, "E9 jmp rel32"),
            0xE8 => (1, 4, "E8 call rel32"),
            0x70..=0x7F => (1, 1, "7x jcc rel8"),
            0xE0..=0xE3 => (1, 1, "Ex loop/jcxz rel8"),
            0x0F if bytes.len() >= 2 && (0x80..=0x8F).contains(&bytes[1]) => (2, 4, "0F 8x jcc rel32"),
            _ => continue,
        };
        assert_eq!(op_size + disp_size, len, "len mismatch for {} at {:#x}", kind, start);
        let disp_start = op_size;
        let disp_i64 = match disp_size {
            1 => bytes[disp_start] as i8 as i64,
            4 => i32::from_le_bytes(bytes[disp_start..disp_start + 4].try_into().unwrap()) as i64,
            _ => unreachable!(),
        };
        let target_spec = (start as i64 + len as i64 + disp_i64) as u64;
        let target_iced = instr.near_branch_target();
        // Sanity: the instruction we matched must be a relative branch per iced too.
        assert!(
            matches!(
                instr.flow_control(),
                FlowControl::UnconditionalBranch
                    | FlowControl::ConditionalBranch
                    | FlowControl::Call
            ),
            "{} at {:#x}: iced flow_control = {:?}",
            kind, start, instr.flow_control()
        );
        assert_eq!(
            target_spec, target_iced,
            "{} at {:#x}: spec={:#x} iced={:#x}",
            kind, start, target_spec, target_iced
        );
        total_branches += 1;
        *by_kind.entry(kind).or_default() += 1;
    }
    eprintln!("verified {} branches across {} kinds:", total_branches, by_kind.len());
    for (k, n) in &by_kind {
        eprintln!("  {:24} {}", k, n);
    }
}

#[test]
fn movzx_movsx_movsxd() {
    roundtrip(
        "mov-extend family",
        &[
            0x48, 0x0f, 0xb6, 0xc3, // movzx rax, bl
            0x48, 0x0f, 0xb7, 0xc3, // movzx rax, bx
            0x48, 0x0f, 0xbe, 0xc3, // movsx rax, bl
            0x48, 0x0f, 0xbf, 0xc3, // movsx rax, bx
            0x48, 0x63, 0xc3, // movsxd rax, ebx
            0xc3,
        ],
    );
}
