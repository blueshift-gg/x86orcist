mod assemble;
mod disassemble;
mod jit;
mod optimize;
mod paths;

#[cfg(test)]
mod optimize_tests;
#[cfg(test)]
mod roundtrip_tests;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "x86orcist",
    version,
    about = "JIT, disassemble, optimize, and assemble SBPF / x86 programs"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// JIT-compile an SBPF .so into raw x86-64 machine code (.x86.o).
    Jit {
        /// Input SBPF ELF (.so).
        input: PathBuf,
        /// Output path. Defaults to <stem>.x86.o next to the input.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Disassemble a .x86.o blob into Intel-syntax assembly with annotated branch targets.
    Disassemble {
        /// Input raw machine code (.x86.o).
        input: PathBuf,
        /// Output path. Defaults to <stem>.x86.s next to the input.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Apply static optimizations to a .x86.o blob.
    Optimize {
        /// Input raw machine code (.x86.o).
        input: PathBuf,
        /// Output path. Defaults to <stem>.opt.x86.o next to the input.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Assemble a .x86.s file into a .x86.o blob.
    Assemble {
        /// Input assembly (.x86.s).
        input: PathBuf,
        /// Output path. Defaults to <stem>.x86.o next to the input.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Jit { input, output } => jit::run(&input, output.as_deref()),
        Command::Disassemble { input, output } => disassemble::run(&input, output.as_deref()),
        Command::Optimize { input, output } => optimize::run(&input, output.as_deref()),
        Command::Assemble { input, output } => assemble::run(&input, output.as_deref()),
    }
}
