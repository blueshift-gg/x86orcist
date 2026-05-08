# x86orcist

A CLI for working with the x86-64 machine code that `solana-sbpf` produces from
SBPF programs. Four subcommands:

| Command       | Input        | Output         | Purpose                                                    |
|---------------|--------------|----------------|------------------------------------------------------------|
| `jit`         | `.so` (SBPF) | `.x86.o`       | JIT-compile an SBPF ELF and dump the raw x86-64 text.      |
| `disassemble` | `.x86.o`     | `.x86.s`       | Intel-syntax disassembly with annotated branch labels.     |
| `optimize`    | `.x86.o`     | `.opt.x86.o`   | Apply a peephole pass; also emits a `.opt.md` report.      |
| `assemble`    | `.x86.s`     | `.x86.o`       | Round-trip back to bytes (every form the disassembler emits). |

## Install

```sh
cargo install --path .
```

### Apple Silicon

`solana-sbpf`'s JIT module is gated on `target_arch = "x86_64"`. The repo's
`.cargo/config.toml` pins the build target to `x86_64-apple-darwin`, so the
binary runs under Rosetta on Apple Silicon hosts. Install the target first:

```sh
rustup target add x86_64-apple-darwin
```

## Quick start

```sh
x86orcist jit         path/to/program.so          # → program.x86.o
x86orcist optimize    program.x86.o               # → program.opt.x86.o + program.opt.md
x86orcist disassemble program.opt.x86.o           # → program.opt.x86.s
x86orcist assemble    program.opt.x86.s           # → program.opt.x86.o (round-trip)
```

`jit` runs `solana-sbpf` with `noop_instruction_rate=0` and
`sanitize_user_provided_values=false` so the byte output is deterministic
across runs.

## Real-world optimizer wins

Two SBPF programs JIT'd to x86-64, then passed through `optimize`:

### p-token (`pinocchio`-based SPL Token)

| Metric            | Value     |
|-------------------|-----------|
| Input             | 319 437 B |
| Output            | 260 266 B |
| **Saved**         | **59 171 B (18.52%)** |
| Total pattern hits | 14 976 |

| Pattern              |  Sites | Bytes saved | % of savings |
|----------------------|-------:|------------:|-------------:|
| T1 imm\_shrink       |  3 624 |      10 872 |        18.4% |
| T2 mov\_cmp\_fold    |  3 240 |       9 810 |        16.6% |
| T3 inc\_dec          |  1 090 |       4 360 |         7.4% |
| B1 fold\_r11\_const  |  3 893 |      27 251 |        46.1% |
| B2 lea\_fold         |  2 613 |       5 226 |         8.8% |
| B3 lea\_cmp\_fold    |     13 |          91 |         0.2% |
| P1 drop\_add\_rsp\_0 |     13 |          91 |         0.2% |
| P2 xor\_no\_rex      |    369 |       1 107 |         1.9% |
| P3 xor\_rex          |    121 |         363 |         0.6% |

### token (legacy SPL Token)

| Metric            | Value     |
|-------------------|-----------|
| Input             | 300 039 B |
| Output            | 277 855 B |
| **Saved**         | **22 184 B (7.39%)** |
| Total pattern hits | 7 424 |

| Pattern              |  Sites | Bytes saved | % of savings |
|----------------------|-------:|------------:|-------------:|
| T1 imm\_shrink       |  4 215 |      12 645 |        57.0% |
| T3 inc\_dec          |  1 282 |       5 128 |        23.1% |
| B2 lea\_fold         |  1 474 |       2 948 |        13.3% |
| B3 lea\_cmp\_fold    |     13 |          91 |         0.4% |
| P1 drop\_add\_rsp\_0 |     13 |          91 |         0.4% |
| P2 xor\_no\_rex      |    238 |         714 |         3.2% |
| P3 xor\_rex          |    189 |         567 |         2.6% |

The gap is informative: `pinocchio` lowers to many short scratch sequences in
`r11` (cheap to fold via B1 / B2 / T2), whereas the legacy program already
emits tighter immediates so the savings come almost entirely from `T1` and
`T3`.

## Optimization patterns

### T1 — imm_shrink

`OP r/m, imm32` (opcode `0x81`) → `OP r/m, imm8` (opcode `0x83`) when the
immediate sign-extends from one byte. Applies to all 8 sub-ops
(add/or/adc/sbb/and/sub/xor/cmp). Saves 3 B per site, no semantics change.

### T2 — mov_cmp_fold

`mov r11, K; cmp r10, r11` → `cmp r10, K`. Combined with T1 the surviving cmp
shrinks further to a 4-byte `0x83` form when `K` fits `simm8`. Safe iff `r11`
is dead after the cmp (next access is a write before any read).

### T3 — inc_dec

`add r/m, ±1` → `inc r/m`, `sub r/m, ±1` → `dec r/m`. Saves 1–4 B depending on
whether the input was the 81-form (7 B) or 83-form (4 B). Safe iff `CF` is
dead after the op.

### B1 — fold_r11_const

`mov r11, K1; add r11, K2` → `mov r11, K1+K2`. Picks the `mov rm64, imm32`
form when the sum fits, falls back to the 10-byte `mov r64, imm64` form
otherwise.

### B2 — lea_fold

`mov r11d, K; add r11, src` → `lea r11, [src + K]`. Skipped when `K`'s high
bit is set (sign-extend mismatch), when `src` is `rsp` / `r12` (would force a
SIB byte), or when `src == r11` (alias with dst).

### B3 — lea_cmp_fold

`lea r11, [rdi+disp]; cmp [r11], 0; pop r11` → `cmp [rdi+disp], 0; pop r11`.
The trailing `pop r11` proves `r11` is dead.

### P1 — drop_add_rsp_0

Drops the no-op `add rsp, 0` (7 B).

### P2 — xor_no_rex

`mov r32, 0` (5 B) → `xor r32, r32` (2 B) for the seven non-rsp legacy GPRs.

### P3 — xor_rex

`mov rNd, 0` (6 B incl. REX.B) → `xor rNd, rNd` (3 B) for the eight extended
GPRs r8d–r15d.

### P5 — drop_nop

Drops standalone single-byte `0x90` NOPs.

## Round-trip guarantee

The `assemble` and `disassemble` passes are mutual inverses on every encoding
the disassembler can emit — `roundtrip_tests.rs` asserts byte equality across
hand-encoded fixtures. A failure there means either a missing mnemonic in
`assemble::emit` or a disassembler form the assembler doesn't recognize yet.

## Layout

```
src/
  main.rs                CLI dispatch
  jit.rs                 SBPF → x86-64 (reaches into JitProgram via shadow struct)
  disassemble.rs         iced-x86 NasmFormatter with branch-label resolver
  assemble/              lex → parse → emit
  optimize.rs            6-pass peephole pipeline
  optimize_tests.rs      pattern-level unit tests
  roundtrip_tests.rs     disassemble ∘ assemble = id
  paths.rs               output-path suffix logic
```

## License

MIT — see [LICENSE](LICENSE).
