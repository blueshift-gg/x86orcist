use anyhow::{Result, anyhow, bail};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token {
    Ident(String),
    Number(i64),
    Comma,
    LBracket,
    RBracket,
    Plus,
    Minus,
    Star,
    Colon,
}

/// Tokenize a single line of assembly text. Comments (`;` to EOL) are dropped.
pub fn tokenize(line: &str, line_no: usize) -> Result<Vec<Token>> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        match c {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b';' => break,
            b',' => {
                out.push(Token::Comma);
                i += 1;
            }
            b'[' => {
                out.push(Token::LBracket);
                i += 1;
            }
            b']' => {
                out.push(Token::RBracket);
                i += 1;
            }
            b'+' => {
                out.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Token::Star);
                i += 1;
            }
            b':' => {
                out.push(Token::Colon);
                i += 1;
            }
            b'0'..=b'9' => {
                // Numbers: 0x... (hex), or decimal.
                // We deliberately do not parse trailing-`h` NASM hex; the
                // disassembler is configured to emit `0x`-prefixed hex.
                let start = i;
                if c == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
                {
                    i += 2;
                    let hex_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                        i += 1;
                    }
                    if i == hex_start {
                        bail!("line {}: empty hex literal at byte {}", line_no, start);
                    }
                    let n = u64::from_str_radix(&line[hex_start..i], 16)
                        .map_err(|e| anyhow!("line {}: bad hex: {}", line_no, e))?;
                    out.push(Token::Number(n as i64));
                } else {
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let n: i64 = line[start..i]
                        .parse()
                        .map_err(|e| anyhow!("line {}: bad decimal: {}", line_no, e))?;
                    out.push(Token::Number(n));
                }
            }
            c if c.is_ascii_alphabetic() || c == b'_' || c == b'.' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
                {
                    i += 1;
                }
                out.push(Token::Ident(line[start..i].to_string()));
            }
            _ => bail!("line {}: unexpected character {:?}", line_no, c as char),
        }
    }
    Ok(out)
}
