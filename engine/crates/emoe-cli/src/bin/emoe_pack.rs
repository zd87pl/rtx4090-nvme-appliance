fn main() {
    let args: Vec<String> = std::env::args().collect();
    std::process::exit(emoe_cli::run_cli(args, Some("pack")));
}
