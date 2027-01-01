use std::fs;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, name, aliases @ ..] = args.as_slice() else {
        return Err("usage: jhf2shx <in.jhf> <out.shx> <description> [--space=units] [from=to ...]".into());
    };
    let text = fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let mut glyphs = jhf2shx::parse_jhf(&text, 32)?;
    for alias in aliases {
        if let Some(units) = alias.strip_prefix("--space=") {
            let units: i32 = units.parse().map_err(|e| format!("{alias}: {e}"))?;
            let space = glyphs.iter_mut().find(|g| g.code == 32).ok_or("no space glyph")?;
            space.right = space.left + units;
            continue;
        }
        let (from, to) = alias.split_once('=').ok_or_else(|| format!("bad alias {alias}"))?;
        let parse = |s: &str| s.parse::<u16>().map_err(|e| format!("{alias}: {e}"));
        let (from, to) = (parse(from)?, parse(to)?);
        let mut copy = glyphs.iter().find(|g| g.code == from).ok_or_else(|| format!("no glyph {from}"))?.clone();
        copy.code = to;
        glyphs.push(copy);
    }
    let bytes = jhf2shx::shx_bytes(&glyphs, name, 21, 7, 9)?;
    let checked = jhf2shx::verify(&bytes, &glyphs, 21, 9)?;
    fs::write(output, &bytes).map_err(|e| format!("{output}: {e}"))?;
    println!("{output}: {} bytes, {checked} glyphs loaded back through acadrust and matched", bytes.len());
    Ok(())
}
