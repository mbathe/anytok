use std::env;
use std::fs;
use std::path::Path;

use anytok_core::bpe::FlatRankTable;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("Usage: compile_ezbpe <input_tokenizer.json> <table_id:u8> <output.ezbpe>");
        std::process::exit(1);
    }
    let input = Path::new(&args[1]);
    let table_id: u8 = args[2].parse().expect("table_id must be u8");
    let output = Path::new(&args[3]);

    let tbl = FlatRankTable::from_hf_tokenizer_json_file(input, table_id)
        .expect("Failed compiling tokenizer.json");
    let ez = tbl.to_ezbpe_bytes();
    fs::write(output, &ez).expect("Failed writing .ezbpe");
    println!(
        "Compiled {} -> {} ({} entries, {:.1} KB)",
        input.display(),
        output.display(),
        tbl.entry_count(),
        ez.len() as f64 / 1024.0
    );
}
