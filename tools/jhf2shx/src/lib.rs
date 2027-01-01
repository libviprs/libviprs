use acadrust::shx::{ShxFont, ShxKind};

#[derive(Debug, Clone, PartialEq)]
pub struct Glyph {
    pub code: u16,
    pub left: i32,
    pub right: i32,
    pub strokes: Vec<Vec<[i32; 2]>>,
}

pub fn parse_jhf(text: &str, first_code: u16) -> Result<Vec<Glyph>, String> {
    let mut glyphs = Vec::new();
    let mut lines = text.lines().map(|l| l.trim_end_matches('\r'));
    while let Some(line) = lines.next() {
        if line.trim().is_empty() {
            continue;
        }
        let mut record = line.to_owned();
        let count: usize = record
            .get(5..8)
            .ok_or_else(|| format!("short record: {line}"))?
            .trim()
            .parse()
            .map_err(|e| format!("bad vertex count in {line}: {e}"))?;
        while record.len() < 8 + 2 * count {
            record.push_str(lines.next().ok_or_else(|| format!("record cut short: {line}"))?);
        }
        let pairs: Vec<[u8; 2]> = record.as_bytes()[8..8 + 2 * count]
            .chunks(2)
            .map(|c| [c[0], c[1]])
            .collect();
        let at = |b: u8| i32::from(b) - i32::from(b'R');
        let mut strokes: Vec<Vec<[i32; 2]>> = vec![Vec::new()];
        for p in &pairs[1..] {
            if p == b" R" {
                strokes.push(Vec::new());
            } else {
                strokes.last_mut().unwrap().push([at(p[0]), at(p[1])]);
            }
        }
        strokes.retain(|s| s.len() >= 2);
        let code = first_code
            .checked_add(u16::try_from(glyphs.len()).map_err(|e| e.to_string())?)
            .ok_or("too many glyphs")?;
        glyphs.push(Glyph {
            code,
            left: at(pairs[0][0]),
            right: at(pairs[0][1]),
            strokes,
        });
    }
    Ok(glyphs)
}

fn byte(v: i32) -> Result<u8, String> {
    i8::try_from(v)
        .map(|b| b as u8)
        .map_err(|_| format!("displacement {v} does not fit a byte"))
}

pub fn shx_bytes(
    glyphs: &[Glyph],
    name: &str,
    above: u8,
    below: u8,
    baseline: i32,
) -> Result<Vec<u8>, String> {
    let mut records: Vec<(u16, Vec<u8>)> = vec![(0, {
        let mut r = name.as_bytes().to_vec();
        r.extend_from_slice(&[0, above, below, 0, 0]);
        r
    })];
    for g in glyphs {
        let mut r = vec![0u8, 2];
        let mut pen = [0, 0];
        for stroke in &g.strokes {
            let points: Vec<[i32; 2]> = stroke.iter().map(|p| [p[0] - g.left, baseline - p[1]]).collect();
            let start = points[0];
            if start != pen {
                r.extend_from_slice(&[8, byte(start[0] - pen[0])?, byte(start[1] - pen[1])?]);
            }
            r.extend_from_slice(&[1, 9]);
            pen = start;
            for p in &points[1..] {
                if *p != pen {
                    r.extend_from_slice(&[byte(p[0] - pen[0])?, byte(p[1] - pen[1])?]);
                    pen = *p;
                }
            }
            r.extend_from_slice(&[0, 0, 2]);
        }
        let end = [g.right - g.left, 0];
        if end != pen {
            r.extend_from_slice(&[8, byte(end[0] - pen[0])?, byte(end[1] - pen[1])?]);
        }
        r.push(0);
        records.push((g.code, r));
    }
    records.sort_by_key(|(code, _)| *code);
    let mut out = b"AutoCAD-86 shapes 1.0\r\n\x1a".to_vec();
    let last = records.last().map_or(0, |(c, _)| *c);
    for v in [0u16, last, u16::try_from(records.len()).map_err(|e| e.to_string())?] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for (code, r) in &records {
        out.extend_from_slice(&code.to_le_bytes());
        out.extend_from_slice(&u16::try_from(r.len()).map_err(|e| e.to_string())?.to_le_bytes());
    }
    for (_, r) in &records {
        out.extend_from_slice(r);
    }
    out.extend_from_slice(b"EOF");
    Ok(out)
}

pub fn verify(bytes: &[u8], glyphs: &[Glyph], above: u8, baseline: i32) -> Result<usize, String> {
    let font = ShxFont::parse(bytes).map_err(|e| e.to_string())?;
    if font.kind() != ShxKind::Shapes10 || font.above() != f64::from(above) || font.cut_records() != 0 {
        return Err(format!("unexpected font: {font:?}"));
    }
    for g in glyphs {
        let drawn = font.strokes(u32::from(g.code), false).map_err(|e| format!("{}: {e}", g.code))?;
        if drawn.stopped.is_some() || drawn.forgiven.is_some() {
            return Err(format!("glyph {} ended badly: {:?}", g.code, drawn));
        }
        let got: Vec<[f64; 4]> = drawn
            .strokes
            .iter()
            .filter(|s| s.pen_down && s.from != s.to)
            .map(|s| [s.from[0], s.from[1], s.to[0], s.to[1]])
            .collect();
        let want: Vec<[f64; 4]> = g
            .strokes
            .iter()
            .flat_map(|s| s.windows(2).filter(|w| w[0] != w[1]))
            .map(|w| {
                let p = |q: [i32; 2]| [f64::from(q[0] - g.left), f64::from(baseline - q[1])];
                let (a, b) = (p(w[0]), p(w[1]));
                [a[0], a[1], b[0], b[1]]
            })
            .collect();
        if got != want {
            return Err(format!("glyph {} strokes differ: got {got:?} want {want:?}", g.code));
        }
        if drawn.end != [f64::from(g.right - g.left), 0.0] {
            return Err(format!("glyph {} advance {:?}", g.code, drawn.end));
        }
    }
    Ok(glyphs.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: &str = "    8  9MWOMOV RUMUV ROQUQ\n";

    #[test]
    fn parses_the_documented_h() {
        let g = parse_jhf(H, 72).unwrap();
        assert_eq!(
            g,
            vec![Glyph {
                code: 72,
                left: -5,
                right: 5,
                strokes: vec![vec![[-3, -5], [-3, 4]], vec![[3, -5], [3, 4]], vec![[-3, -1], [3, -1]]],
            }]
        );
    }

    #[test]
    fn joins_a_record_wrapped_over_two_lines() {
        let wrapped = "    8  9MWOMOV RUMUV\n ROQUQ\n";
        assert_eq!(parse_jhf(wrapped, 72).unwrap(), parse_jhf(H, 72).unwrap());
    }

    #[test]
    fn numbers_records_from_the_first_code_and_skips_blank_lines() {
        let two = format!("    1  1JZ\n\n{H}");
        let g = parse_jhf(&two, 32).unwrap();
        assert_eq!((g[0].code, g[0].left, g[0].right, g[0].strokes.len()), (32, -8, 8, 0));
        assert_eq!(g[1].code, 33);
    }

    #[test]
    fn the_shx_loads_and_draws_the_source_strokes() {
        let g = parse_jhf(&format!("    1  1JZ\n{H}"), 32).unwrap();
        let bytes = shx_bytes(&g, "test", 21, 7, 9).unwrap();
        assert_eq!(verify(&bytes, &g, 21, 9), Ok(2));
        let font = ShxFont::parse(&bytes).unwrap();
        let info = font.info().unwrap();
        assert_eq!((info.name.as_str(), info.above, info.below), ("test", 21, 7));
        let h = font.strokes(33, false).unwrap();
        let down: Vec<_> = h.strokes.iter().filter(|s| s.pen_down).map(|s| (s.from, s.to)).collect();
        assert_eq!(down[0], ([2.0, 14.0], [2.0, 5.0]));
        assert_eq!(h.end, [10.0, 0.0]);
        assert_eq!(font.strokes(32, false).unwrap().end, [16.0, 0.0]);
    }

    #[test]
    fn verify_catches_a_wrong_glyph() {
        let g = parse_jhf(H, 72).unwrap();
        let bytes = shx_bytes(&g, "test", 21, 7, 9).unwrap();
        let mut other = g.clone();
        other[0].strokes[0][1] = [-3, 3];
        assert!(verify(&bytes, &other, 21, 9).is_err());
    }

    #[test]
    fn refuses_a_move_too_long_for_a_byte() {
        let g = vec![Glyph { code: 65, left: -200, right: 200, strokes: vec![] }];
        assert!(shx_bytes(&g, "x", 21, 7, 9).is_err());
    }
}
