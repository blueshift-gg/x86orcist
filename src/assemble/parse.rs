use anyhow::{Result, anyhow, bail};
use iced_x86::Register;

use super::lex::{Token, tokenize};
use super::regs::parse_register;

/// One source-level item: a label definition or an instruction.
#[derive(Debug, Clone)]
pub enum Item {
    Label(String),
    Instr(Stmt),
}

#[derive(Debug, Clone)]
pub struct Stmt {
    pub line_no: usize,
    pub mnemonic: String,
    pub operands: Vec<Operand>,
    /// True if a `short` keyword preceded the (single label) operand.
    pub branch_short: bool,
}

#[derive(Debug, Clone)]
pub enum Operand {
    Reg(Register),
    Imm(i64),
    Mem(MemSpec),
    Label(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemSize {
    None,
    Byte,
    Word,
    Dword,
    Qword,
}

#[derive(Debug, Clone)]
pub struct MemSpec {
    pub size: MemSize,
    pub base: Option<Register>,
    pub index: Option<Register>,
    pub scale: u32,
    pub displacement: i64,
}

pub fn parse_source(text: &str) -> Result<Vec<Item>> {
    let mut items = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let payload = strip_columns(raw_line);
        if payload.is_empty() {
            continue;
        }
        let tokens = tokenize(payload, line_no)?;
        if tokens.is_empty() {
            continue;
        }
        // Label definition: `Ident :`
        if matches!(tokens.first(), Some(Token::Ident(_))) && tokens.get(1) == Some(&Token::Colon)
        {
            if tokens.len() != 2 {
                bail!("line {}: trailing tokens after label", line_no);
            }
            if let Token::Ident(name) = &tokens[0] {
                items.push(Item::Label(name.clone()));
            }
            continue;
        }
        items.push(Item::Instr(parse_stmt(line_no, &tokens)?));
    }
    Ok(items)
}

/// Strip the disassembler's address + hex-bytes columns, if present, leaving
/// just the assembly portion. Lines that don't match that format are returned
/// unchanged so hand-written .x86.s files are also accepted.
fn strip_columns(line: &str) -> &str {
    let bytes = line.as_bytes();
    if bytes.len() < 12 {
        return line.trim_end();
    }
    if !bytes[..8].iter().all(|c| c.is_ascii_hexdigit()) {
        return line.trim_end();
    }
    if &bytes[8..10] != b"  " {
        return line.trim_end();
    }
    // Scan hex-byte column: pairs of hex digits separated by single spaces,
    // ending at a 2+ space gap (or EOL).
    let mut i = 10;
    let mut saw_byte = false;
    while i + 1 < bytes.len() {
        if !bytes[i].is_ascii_hexdigit() || !bytes[i + 1].is_ascii_hexdigit() {
            break;
        }
        i += 2;
        saw_byte = true;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b' ' {
            // Two spaces => column boundary.
            if i + 1 < bytes.len() && bytes[i + 1] == b' ' {
                break;
            }
            i += 1;
        } else {
            break;
        }
    }
    if !saw_byte {
        return line.trim_end();
    }
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    line[i..].trim_end()
}

fn parse_stmt(line_no: usize, tokens: &[Token]) -> Result<Stmt> {
    let mut idx = 0;
    let mnemonic = match &tokens[idx] {
        Token::Ident(s) => s.to_ascii_lowercase(),
        t => bail!("line {}: expected mnemonic, got {:?}", line_no, t),
    };
    idx += 1;

    // Optional NASM jump-size hint (`short` = rel8, `near` = rel32).
    let mut branch_short = false;
    if let Some(Token::Ident(s)) = tokens.get(idx) {
        if s.eq_ignore_ascii_case("short") {
            branch_short = true;
            idx += 1;
        } else if s.eq_ignore_ascii_case("near") {
            // We let the encoder pick rel32 by default; the keyword is just a
            // disambiguator, no flag needed.
            idx += 1;
        }
    }

    let mut operands = Vec::new();
    if idx < tokens.len() {
        operands.push(parse_operand(line_no, tokens, &mut idx)?);
        while idx < tokens.len() {
            match tokens[idx] {
                Token::Comma => idx += 1,
                _ => bail!("line {}: expected ',' between operands", line_no),
            }
            operands.push(parse_operand(line_no, tokens, &mut idx)?);
        }
    }

    Ok(Stmt {
        line_no,
        mnemonic,
        operands,
        branch_short,
    })
}

fn parse_operand(line_no: usize, tokens: &[Token], idx: &mut usize) -> Result<Operand> {
    // Optional size prefix: byte / word / dword / qword.
    let size = match tokens.get(*idx) {
        Some(Token::Ident(s)) => match s.to_ascii_lowercase().as_str() {
            "byte" => Some(MemSize::Byte),
            "word" => Some(MemSize::Word),
            "dword" => Some(MemSize::Dword),
            "qword" => Some(MemSize::Qword),
            _ => None,
        },
        _ => None,
    };
    if size.is_some() {
        *idx += 1;
    }

    // Memory operand.
    if matches!(tokens.get(*idx), Some(Token::LBracket)) {
        *idx += 1;
        let mem = parse_memory(line_no, tokens, idx, size.unwrap_or(MemSize::None))?;
        return Ok(Operand::Mem(mem));
    }

    if size.is_some() {
        bail!(
            "line {}: size prefix without bracketed memory operand",
            line_no
        );
    }

    // Optional unary +/- on a number.
    let neg = match tokens.get(*idx) {
        Some(Token::Minus) => {
            *idx += 1;
            true
        }
        Some(Token::Plus) => {
            *idx += 1;
            false
        }
        _ => false,
    };

    match tokens.get(*idx).cloned() {
        Some(Token::Number(n)) => {
            *idx += 1;
            Ok(Operand::Imm(if neg { -n } else { n }))
        }
        Some(Token::Ident(s)) => {
            *idx += 1;
            if neg {
                bail!("line {}: cannot negate identifier {:?}", line_no, s);
            }
            if let Some(reg) = parse_register(&s) {
                Ok(Operand::Reg(reg))
            } else {
                Ok(Operand::Label(s))
            }
        }
        other => bail!("line {}: expected operand, got {:?}", line_no, other),
    }
}

fn parse_memory(
    line_no: usize,
    tokens: &[Token],
    idx: &mut usize,
    size: MemSize,
) -> Result<MemSpec> {
    let mut base: Option<Register> = None;
    let mut index: Option<Register> = None;
    let mut scale: u32 = 1;
    let mut displacement: i64 = 0;
    // Sign for the next term. NASM/Intel puts terms separated by + or -.
    let mut sign: i64 = 1;
    let mut first_term = true;

    loop {
        if matches!(tokens.get(*idx), Some(Token::RBracket)) {
            *idx += 1;
            break;
        }

        if !first_term {
            match tokens.get(*idx) {
                Some(Token::Plus) => {
                    sign = 1;
                    *idx += 1;
                }
                Some(Token::Minus) => {
                    sign = -1;
                    *idx += 1;
                }
                other => bail!(
                    "line {}: expected '+' or '-' inside memory operand, got {:?}",
                    line_no,
                    other
                ),
            }
        }
        first_term = false;

        match tokens.get(*idx).cloned() {
            Some(Token::Number(n)) => {
                *idx += 1;
                displacement = displacement.wrapping_add(sign.wrapping_mul(n));
            }
            Some(Token::Ident(s)) => {
                *idx += 1;
                let reg = parse_register(&s).ok_or_else(|| {
                    anyhow!("line {}: unknown register {:?} in memory operand", line_no, s)
                })?;
                // Optional `* scale` after register.
                let term_scale = if matches!(tokens.get(*idx), Some(Token::Star)) {
                    *idx += 1;
                    match tokens.get(*idx).cloned() {
                        Some(Token::Number(s)) if [1, 2, 4, 8].contains(&s) => {
                            *idx += 1;
                            s as u32
                        }
                        other => {
                            bail!("line {}: scale must be 1/2/4/8, got {:?}", line_no, other)
                        }
                    }
                } else {
                    1
                };
                if sign != 1 {
                    bail!(
                        "line {}: register term cannot be negated in memory operand",
                        line_no
                    );
                }
                if term_scale != 1 {
                    if index.is_some() {
                        bail!("line {}: memory operand has more than one index", line_no);
                    }
                    index = Some(reg);
                    scale = term_scale;
                } else if base.is_none() {
                    base = Some(reg);
                } else if index.is_none() {
                    index = Some(reg);
                    scale = 1;
                } else {
                    bail!(
                        "line {}: memory operand has too many register terms",
                        line_no
                    );
                }
            }
            other => bail!(
                "line {}: expected number or register inside [...], got {:?}",
                line_no,
                other
            ),
        }
    }

    Ok(MemSpec {
        size,
        base,
        index,
        scale,
        displacement,
    })
}
