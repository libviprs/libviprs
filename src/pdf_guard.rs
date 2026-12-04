//! A limit in front of lopdf's loader (issue #1742). Not written yet.

pub(crate) fn check(_bytes: &[u8]) -> Result<usize, usize> {
    Ok(0)
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::{Path, PathBuf};

    use lopdf::{Document, Object};

    use super::check;

    fn pdfs(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pdfs(&path, found);
            } else if path.extension().is_some_and(|e| e == "pdf") {
                found.push(path);
            }
        }
    }

    /// The streams of `bytes`, as loaded, that lopdf inflates by their type.
    fn loaded(bytes: &[u8]) -> usize {
        Document::load_mem(bytes)
            .unwrap()
            .objects
            .values()
            .filter(|o| {
                o.as_stream()
                    .is_ok_and(|s| s.dict.has_type(b"ObjStm") || s.dict.has_type(b"XRef"))
            })
            .count()
    }

    fn written(object: &Object, out: &mut Vec<u8>) {
        match object {
            Object::Null => out.extend_from_slice(b"null"),
            Object::Boolean(b) => out.extend(b.to_string().bytes()),
            Object::Integer(i) => out.extend(i.to_string().bytes()),
            Object::Real(r) => out.extend(format!("{r:.4}").bytes()),
            Object::Name(n) => {
                out.push(b'/');
                for b in n {
                    out.extend(format!("#{b:02x}").bytes());
                }
            }
            Object::String(s, _) => {
                out.push(b'<');
                for b in s {
                    out.extend(format!("{b:02x}").bytes());
                }
                out.push(b'>');
            }
            Object::Array(a) => {
                out.push(b'[');
                for o in a {
                    written(o, out);
                    out.push(b' ');
                }
                out.push(b']');
            }
            Object::Dictionary(d) => {
                out.extend_from_slice(b"<<");
                for (k, v) in d.iter() {
                    written(&Object::Name(k.clone()), out);
                    out.push(b' ');
                    written(v, out);
                    out.push(b' ');
                }
                out.extend_from_slice(b">>");
            }
            Object::Reference((n, g)) => out.extend(format!("{n} {g} R").bytes()),
            Object::Stream(_) => unreachable!("a stream cannot go in an object stream"),
        }
    }

    /// `doc` written again with everything but its streams in one object stream, behind a cross
    /// reference stream. Every name is written fully escaped.
    fn packed(doc: &Document) -> Vec<u8> {
        let container = doc.max_id + 1;
        let table = container + 1;
        let mut out = b"%PDF-1.7\n".to_vec();
        let mut entries = vec![(0u8, 0u32, 0xffffu16); table as usize + 1];
        let (mut index, mut held, mut count) = (String::new(), Vec::new(), 0u16);
        for (&(n, g), object) in &doc.objects {
            if let Ok(stream) = object.as_stream() {
                if stream.dict.has_type(b"ObjStm") || stream.dict.has_type(b"XRef") {
                    continue;
                }
                entries[n as usize] = (1, out.len() as u32, g);
                out.extend(format!("{n} {g} obj\n").bytes());
                let mut dict = stream.dict.clone();
                dict.set("Length", stream.content.len() as i64);
                written(&Object::Dictionary(dict), &mut out);
                out.extend_from_slice(b"\nstream\n");
                out.extend_from_slice(&stream.content);
                out.extend_from_slice(b"\nendstream\nendobj\n");
            } else {
                entries[n as usize] = (2, container, count);
                index.push_str(&format!("{n} {} ", held.len()));
                written(object, &mut held);
                held.push(b' ');
                count += 1;
            }
        }
        let first = index.len();
        let mut raw = index.into_bytes();
        raw.extend(held);
        let deflate = |raw: &[u8]| {
            let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
            e.write_all(raw).unwrap();
            e.finish().unwrap()
        };
        let push = |out: &mut Vec<u8>, n: u32, dict: String, data: Vec<u8>| {
            out.extend(
                format!(
                    "{n} 0 obj\n<<{dict} /Filter /FlateDecode /Length {}>>\nstream\n",
                    data.len()
                )
                .bytes(),
            );
            out.extend(data);
            out.extend_from_slice(b"\nendstream\nendobj\n");
        };
        entries[container as usize] = (1, out.len() as u32, 0);
        let dict = format!("/Type /ObjStm /N {count} /First {first}");
        push(&mut out, container, dict, deflate(&raw));
        let at = out.len();
        entries[table as usize] = (1, at as u32, 0);
        let mut rows = Vec::new();
        for (kind, field, last) in entries {
            rows.push(kind);
            rows.extend(field.to_be_bytes());
            rows.extend(last.to_be_bytes());
        }
        let mut trailer = Vec::new();
        for key in [b"Root".as_slice(), b"Info", b"ID"] {
            if let Ok(value) = doc.trailer.get(key) {
                trailer.push(b' ');
                written(&Object::Name(key.to_vec()), &mut trailer);
                trailer.push(b' ');
                written(value, &mut trailer);
            }
        }
        let dict = format!(
            "/Type /XRef /Size {} /W [1 4 2]{}",
            table + 1,
            String::from_utf8(trailer).unwrap()
        );
        push(&mut out, table, dict, deflate(&rows));
        out.extend(format!("startxref\n{at}\n%%EOF").bytes());
        out
    }

    /// The guard looks at no fewer cross reference and object streams than lopdf loads, on every
    /// PDF fixture as committed and on the same documents packed into those streams.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_guard_sees_every_stream_lopdf_loads_from_the_pdf_fixtures_1742() {
        let mut found = Vec::new();
        pdfs(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
            &mut found,
        );
        assert!(found.len() >= 14, "{} fixtures", found.len());
        let mut repacked = 0;
        for path in found {
            let bytes = std::fs::read(&path).unwrap();
            let name = path.display();
            let seen = check(&bytes).unwrap_or_else(|limit| panic!("{name}: over {limit}"));
            assert!(seen >= loaded(&bytes), "{name}: saw {seen}");
            let doc = Document::load_mem(&bytes).unwrap();
            if doc.is_encrypted()
                || doc.trailer.get(b"Encrypt").is_ok()
                || doc.encryption_state.is_some()
            {
                continue;
            }
            let again = packed(&doc);
            let loads = loaded(&again);
            assert!(
                loads >= 1,
                "{name}: lopdf loads no stream from the packed copy"
            );
            let reread = Document::load_mem(&again).unwrap();
            assert_eq!(reread.get_pages().len(), doc.get_pages().len(), "{name}");
            let seen = check(&again).unwrap_or_else(|limit| panic!("{name} packed: over {limit}"));
            assert!(
                seen >= loads.max(2),
                "{name} packed: saw {seen}, lopdf loads {loads}"
            );
            repacked += 1;
        }
        assert!(repacked >= 12, "{repacked} fixtures packed");
    }
}
