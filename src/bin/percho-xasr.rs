use percho_audio::{Result, xasr::serve};
use std::{env, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, dir] if cmd == "asr" => serve(Path::new(dir)),
        [cmd] if cmd == "version" => {
            println!("percho-audio {} protocol 1", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => Err("usage: percho-xasr asr PACK | version".into()),
    }
}
