//! Per-pattern tests for the peephole optimizer.
//!
//! Two flavours per pattern:
//!   * positive: hand-craft a sequence that should match exactly once and
//!     produce the spec's rewrite, byte-for-byte.
//!   * negative (where applicable): same sequence but with a branch into the
//!     instruction the pattern wants to delete — assert no match.
//!
//! Plus a relocation test: shrink a sequence sandwiched between a forward
//! `jmp rel8` and its target, verify the displacement is rewritten correctly.

use crate::optimize::{Stats, optimize};

/// Append a `ret` so the blob terminates cleanly under iced-x86.
fn with_ret(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes.push(0xC3);
    bytes
}

fn run(input: &[u8]) -> (Vec<u8>, Stats) {
    optimize(input).expect("optimize")
}

// --- P1: drop add rsp, 0 ---------------------------------------------------

#[test]
fn p1_drops_add_rsp_0() {
    let bytes = with_ret(vec![0x48, 0x81, 0xC4, 0x00, 0x00, 0x00, 0x00]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.p1_drop_add_rsp_0.hits, 1);
    assert_eq!(stats.p1_drop_add_rsp_0.bytes_saved, 7);
    assert_eq!(out, vec![0xC3]);
}

#[test]
fn p1_keeps_add_rsp_0_when_branch_target() {
    // `jmp 0` jumps to byte 0, then the optimizer would want to drop the
    // `add rsp, 0` at byte 0 — but doing so would invalidate the branch.
    // Layout: [add rsp,0 (7B)] [jmp -9 (2B)] -> target is offset 0.
    let bytes = vec![
        0x48, 0x81, 0xC4, 0x00, 0x00, 0x00, 0x00, // add rsp, 0 @ 0
        0xEB, 0xF7, // jmp -9 -> target 0 @ offset 7
    ];
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.p1_drop_add_rsp_0.hits, 0);
}

// --- P2: mov r32, 0 → xor r32, r32 -----------------------------------------

#[test]
fn p2_mov_eax_0_becomes_xor() {
    let bytes = with_ret(vec![0xB8, 0x00, 0x00, 0x00, 0x00]); // mov eax, 0
    let (out, stats) = run(&bytes);
    assert_eq!(stats.p2_xor_no_rex.hits, 1);
    assert_eq!(stats.p2_xor_no_rex.bytes_saved, 3);
    assert_eq!(out, vec![0x31, 0xC0, 0xC3]);
}

#[test]
fn p2_handles_all_table_rows() {
    // Each row: (opcode byte after BX, expected xor encoding)
    let cases = [
        (0xB8u8, [0x31u8, 0xC0u8]), // eax
        (0xB9, [0x31, 0xC9]),       // ecx
        (0xBA, [0x31, 0xD2]),       // edx
        (0xBB, [0x31, 0xDB]),       // ebx
        (0xBD, [0x31, 0xED]),       // ebp
        (0xBE, [0x31, 0xF6]),       // esi
        (0xBF, [0x31, 0xFF]),       // edi
    ];
    for (opcode, xor) in cases {
        let bytes = with_ret(vec![opcode, 0, 0, 0, 0]);
        let (out, _stats) = run(&bytes);
        assert_eq!(out, vec![xor[0], xor[1], 0xC3], "opcode {:#x}", opcode);
    }
}

// --- P3: mov rNd, 0 → xor rNd, rNd -----------------------------------------

#[test]
fn p3_mov_r11d_0_becomes_xor() {
    let bytes = with_ret(vec![0x41, 0xBB, 0x00, 0x00, 0x00, 0x00]); // mov r11d, 0
    let (out, stats) = run(&bytes);
    assert_eq!(stats.p3_xor_rex.hits, 1);
    assert_eq!(stats.p3_xor_rex.bytes_saved, 3);
    assert_eq!(out, vec![0x45, 0x31, 0xDB, 0xC3]);
}

// --- P5: drop standalone NOP -----------------------------------------------

#[test]
fn p5_drops_lone_nop() {
    let bytes = with_ret(vec![0x90]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.p5_drop_nop.hits, 1);
    assert_eq!(stats.p5_drop_nop.bytes_saved, 1);
    assert_eq!(out, vec![0xC3]);
}

#[test]
fn p5_keeps_nop_at_branch_target() {
    let bytes = vec![
        0xEB, 0x01, // jmp +1 -> target offset 3
        0xC3, // ret
        0x90, // nop @ offset 3 (branch target)
        0xC3, // ret
    ];
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.p5_drop_nop.hits, 0);
}

// --- B1: fold mov r11, K1 ; add r11, K2 -----------------------------------

#[test]
fn b1_folds_two_consts() {
    // mov r11, 3 ; add r11, 4 → mov r11, 7
    let bytes = with_ret(vec![
        0x49, 0xC7, 0xC3, 0x03, 0x00, 0x00, 0x00, // mov r11, 3
        0x49, 0x81, 0xC3, 0x04, 0x00, 0x00, 0x00, // add r11, 4
    ]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.b1_fold_r11_const.hits, 1);
    assert_eq!(stats.b1_fold_r11_const.bytes_saved, 7); // 14 → 7
    assert_eq!(
        out,
        vec![0x49, 0xC7, 0xC3, 0x07, 0x00, 0x00, 0x00, 0xC3]
    );
}

#[test]
fn b1_overflows_to_imm64_form() {
    // K1 + K2 = 0x100000000 doesn't fit in i32 — 10-byte mov r11, imm64.
    let mut k1 = (i32::MAX as u32).to_le_bytes().to_vec(); // 0x7fffffff
    let k2 = 1i32.to_le_bytes().to_vec();
    let mut bytes = vec![0x49, 0xC7, 0xC3];
    bytes.append(&mut k1);
    bytes.extend_from_slice(&[0x49, 0x81, 0xC3]);
    bytes.extend_from_slice(&k2);
    bytes.push(0xC3);

    let (out, stats) = run(&bytes);
    assert_eq!(stats.b1_fold_r11_const.hits, 1);
    // 14 → 10 bytes for imm64 form.
    assert_eq!(stats.b1_fold_r11_const.bytes_saved, 4);

    let mut expected = vec![0x49, 0xBB];
    expected.extend_from_slice(&0x8000_0000u64.to_le_bytes());
    expected.push(0xC3);
    assert_eq!(out, expected);
}

#[test]
fn b1_skips_when_add_is_branch_target() {
    // mov r11, K1 @ 0 (7B) ; add r11, K2 @ 7 (7B) ; jmp -9 -> target 7.
    let bytes = vec![
        0x49, 0xC7, 0xC3, 0x03, 0x00, 0x00, 0x00, // mov r11, 3
        0x49, 0x81, 0xC3, 0x04, 0x00, 0x00, 0x00, // add r11, 4 @ 7
        0xEB, 0xF7, // jmp -9 -> target offset 7
    ];
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.b1_fold_r11_const.hits, 0);
}

// --- B2: mov r11d, K ; add r11, src → lea r11, [src+K] -------------------

#[test]
fn b2_folds_into_lea() {
    // mov r11d, 0x10 ; add r11, rdi (src=rdi, low3=7, high=0)
    //   → lea r11, [rdi + 0x10]
    // `add r11, rdi`: REX.W|REX.B (0x49), opcode 01, modrm mod=11/reg=111(rdi)/rm=011(r11)=0xFB.
    let bytes = with_ret(vec![
        0x41, 0xBB, 0x10, 0x00, 0x00, 0x00, // mov r11d, 0x10
        0x49, 0x01, 0xFB, // add r11, rdi
    ]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.b2_lea_fold.hits, 1);
    assert_eq!(stats.b2_lea_fold.bytes_saved, 2); // 9 → 7

    // Expected: REX.W|REX.R = 0x4C, opcode 8D, modrm mod=10/reg=011(r11)/rm=111(rdi)=0x9F.
    assert_eq!(
        out,
        vec![
            0x4C, 0x8D, 0x9F, 0x10, 0x00, 0x00, 0x00, // lea r11, [rdi+0x10]
            0xC3,
        ]
    );
}

#[test]
fn b2_skips_when_imm_high_bit_set() {
    // K = 0x80000000 — sign-extend mismatch (LEA sign-extends, MOV r32 zero-extends).
    let bytes = with_ret(vec![
        0x41, 0xBB, 0x00, 0x00, 0x00, 0x80, // mov r11d, 0x80000000
        0x49, 0x01, 0xFB, // add r11, rdi
    ]);
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.b2_lea_fold.hits, 0);
}

#[test]
fn b2_skips_when_src_is_rsp() {
    // src=rsp, low3=4 (would force a SIB byte and blow the size budget).
    // add r11, rsp: REX=49 (W|B), modrm mod=11/reg=100(rsp)/rm=011(r11)=0xE3.
    let bytes = with_ret(vec![
        0x41, 0xBB, 0x10, 0x00, 0x00, 0x00, 0x49, 0x01, 0xE3,
    ]);
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.b2_lea_fold.hits, 0);
}

#[test]
fn b2_skips_when_src_is_r11() {
    // src=r11 (alias with dst). REX=4D (W|R|B), modrm: mod=11/reg=011(r11
    // src)/rm=011(r11 dst). add r11, r11 = 4D 01 DB.
    let bytes = with_ret(vec![
        0x41, 0xBB, 0x10, 0x00, 0x00, 0x00, 0x4D, 0x01, 0xDB,
    ]);
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.b2_lea_fold.hits, 0);
}

// --- B3: lea r11,[rdi+disp]; cmp [r11],0; pop r11 → cmp [rdi+disp],0 -----

#[test]
fn b3_folds_lea_cmp_pop() {
    let bytes = vec![
        // lea r11, [rdi+0x100]
        0x4C, 0x8D, 0x9F, 0x00, 0x01, 0x00, 0x00,
        // cmp qword [r11+0], 0
        0x49, 0x81, 0x7B, 0x00, 0x00, 0x00, 0x00, 0x00,
        // pop r11
        0x41, 0x5B,
    ];
    let (out, stats) = run(&bytes);
    assert_eq!(stats.b3_lea_cmp_fold.hits, 1);
    assert_eq!(stats.b3_lea_cmp_fold.bytes_saved, 7); // 7+8 -> 8
    let expected = vec![
        // cmp qword [rdi+0x100], 0
        0x48, 0x83, 0xBF, 0x00, 0x01, 0x00, 0x00, 0x00,
        // pop r11 unchanged
        0x41, 0x5B,
    ];
    assert_eq!(out, expected);
}

// --- T1: 81 → 83 shrink ---------------------------------------------------

#[test]
fn t1_shrinks_add_r10_5() {
    // add r10, 5 in 81-form: 49 81 c2 05 00 00 00 (7 bytes)
    // → 49 83 c2 05 (4 bytes)
    let bytes = with_ret(vec![0x49, 0x81, 0xC2, 0x05, 0x00, 0x00, 0x00]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.t1_imm_shrink.hits, 1);
    assert_eq!(stats.t1_imm_shrink.bytes_saved, 3);
    assert_eq!(out, vec![0x49, 0x83, 0xC2, 0x05, 0xC3]);
}

#[test]
fn t1_skips_when_imm_too_large() {
    // add rax, 0x100 (256) — doesn't fit in i8.
    let bytes = with_ret(vec![0x48, 0x81, 0xC0, 0x00, 0x01, 0x00, 0x00]);
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.t1_imm_shrink.hits, 0);
}

#[test]
fn t1_handles_negative_imm() {
    // and r10, -1 (i.e., 0xFFFFFFFF sign-extended to all bits set):
    //   49 81 e2 ff ff ff ff → 49 83 e2 ff
    let bytes = with_ret(vec![0x49, 0x81, 0xE2, 0xFF, 0xFF, 0xFF, 0xFF]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.t1_imm_shrink.hits, 1);
    assert_eq!(out, vec![0x49, 0x83, 0xE2, 0xFF, 0xC3]);
}

#[test]
fn t1_does_not_touch_83_form() {
    // Already 83-form — should not match.
    let bytes = with_ret(vec![0x48, 0x83, 0xC0, 0x05]);
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.t1_imm_shrink.hits, 0);
}

// --- T2: mov+cmp fold ------------------------------------------------------

#[test]
fn t2_folds_after_b1() {
    // mov r11, 3; add r11, 4; cmp r10, r11; mov r11, ... (overwrite)
    // First B1 collapses the mov+add into mov r11, 7. Then T2 folds (mov r11, 7) +
    // (cmp r10, r11) into (cmp r10, 7) — picks 4-byte 83-form because 7 fits simm8.
    // r11 dead-ness: next inst overwrites r11, so dead.
    let bytes = with_ret(vec![
        0x49, 0xC7, 0xC3, 0x03, 0x00, 0x00, 0x00, // mov r11, 3
        0x49, 0x81, 0xC3, 0x04, 0x00, 0x00, 0x00, // add r11, 4
        0x4D, 0x39, 0xDA, // cmp r10, r11
        0x49, 0xC7, 0xC3, 0x00, 0x00, 0x00, 0x00, // mov r11, 0 (overwrites)
    ]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.b1_fold_r11_const.hits, 1);
    assert_eq!(stats.t2_mov_cmp_fold.hits, 1);
    // Final layout: cmp r10, 7 (4B) + mov r11, 0 (now P3-shaped? no, 49 C7 → no P3 match) (7B) + ret (1B)
    let expected = vec![
        0x49, 0x83, 0xFA, 0x07, // cmp r10, 7
        0x49, 0xC7, 0xC3, 0x00, 0x00, 0x00, 0x00, // mov r11, 0
        0xC3,
    ];
    assert_eq!(out, expected);
}

#[test]
fn t2_skips_when_r11_read_before_overwrite() {
    // mov r11, 3; cmp r10, r11; <something that reads r11>
    // Should NOT fold: r11 is live after the cmp.
    let bytes = with_ret(vec![
        0x49, 0xC7, 0xC3, 0x03, 0x00, 0x00, 0x00, // mov r11, 3
        0x4D, 0x39, 0xDA, // cmp r10, r11
        0x4C, 0x89, 0xD8, // mov rax, r11   (READ of r11)
    ]);
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.t2_mov_cmp_fold.hits, 0);
}

#[test]
fn t2_skips_when_imm_too_big_emits_imm32() {
    // Force the imm32-form path of T2.
    let bytes = with_ret(vec![
        0x49, 0xC7, 0xC3, 0x00, 0x00, 0x10, 0x00, // mov r11, 0x100000
        0x4D, 0x39, 0xDA, // cmp r10, r11
        0x49, 0xC7, 0xC3, 0x00, 0x00, 0x00, 0x00, // mov r11, 0 (overwrite)
    ]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.t2_mov_cmp_fold.hits, 1);
    // Expect 7-byte cmp r10, imm32 form.
    assert_eq!(&out[..7], &[0x49, 0x81, 0xFA, 0x00, 0x00, 0x10, 0x00]);
}

// --- T3: ±1 → inc/dec -----------------------------------------------------

#[test]
fn t3_add_r10_1_becomes_inc() {
    // add r10, 1 (81-form, 7B) → inc r10 (3B)
    // Followed by a cmp that overwrites CF, so CF is dead.
    let bytes = with_ret(vec![
        0x49, 0x81, 0xC2, 0x01, 0x00, 0x00, 0x00, // add r10, 1
        0x49, 0x83, 0xFA, 0x05, // cmp r10, 5  (writes CF)
    ]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.t3_inc_dec.hits, 1);
    assert_eq!(stats.t3_inc_dec.bytes_saved, 4); // 7 → 3
    assert_eq!(&out[..3], &[0x49, 0xFF, 0xC2]); // inc r10
}

#[test]
fn t3_sub_r10_neg1_becomes_inc() {
    // sub r10, -1 → inc r10
    let bytes = with_ret(vec![
        0x49, 0x83, 0xEA, 0xFF, // sub r10, -1 (83-form 4B)
        0x49, 0x83, 0xFA, 0x05, // cmp r10, 5
    ]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.t3_inc_dec.hits, 1);
    assert_eq!(&out[..3], &[0x49, 0xFF, 0xC2]); // inc r10
}

#[test]
fn t3_add_r10_neg1_becomes_dec() {
    let bytes = with_ret(vec![
        0x49, 0x83, 0xC2, 0xFF, // add r10, -1 (83-form 4B)
        0x49, 0x83, 0xFA, 0x05, // cmp r10, 5
    ]);
    let (out, stats) = run(&bytes);
    assert_eq!(stats.t3_inc_dec.hits, 1);
    assert_eq!(&out[..3], &[0x49, 0xFF, 0xCA]); // dec r10
}

#[test]
fn t3_skips_when_cf_read_before_overwrite() {
    // add r10, 1 ; jb <somewhere> — jb reads CF set by add; can't fold.
    let bytes = vec![
        0x49, 0x81, 0xC2, 0x01, 0x00, 0x00, 0x00, // add r10, 1 @ 0
        0x72, 0x00, // jb +0  @ 7  (reads CF)
        0xC3, // ret
    ];
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.t3_inc_dec.hits, 0);
}

#[test]
fn t3_does_not_touch_other_imms() {
    // add r10, 5 — fits simm8 but is not ±1; T1 should shrink instead.
    let bytes = with_ret(vec![0x49, 0x81, 0xC2, 0x05, 0x00, 0x00, 0x00]);
    let (_out, stats) = run(&bytes);
    assert_eq!(stats.t3_inc_dec.hits, 0);
    assert_eq!(stats.t1_imm_shrink.hits, 1);
}

// --- branch relocation -----------------------------------------------------

#[test]
fn rel8_disp_shrinks_when_nop_dropped() {
    // [jmp +1] [nop] [ret]    ->   [jmp +0] [ret]
    // the jmp's disp goes from +1 to +0 because the NOP between it and the
    // target is dropped.
    let bytes = vec![
        0xEB, 0x01, // jmp +1 -> target offset 3
        0x90, // nop @ 2 (deleted by P5)
        0xC3, // ret @ 3 (branch target)
    ];
    let (out, stats) = run(&bytes);
    assert_eq!(stats.p5_drop_nop.hits, 1);
    assert_eq!(out, vec![0xEB, 0x00, 0xC3]);
}
