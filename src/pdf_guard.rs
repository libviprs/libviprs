//! A limit in front of lopdf's loader (issue #1742).
//!
//! lopdf inflates cross reference streams and object streams while it loads a file, with no
//! bound, so a small file can ask for gigabytes before any of our own limits get a look at it.
//! This reads those same streams first, through lopdf's object parser (so `#xx` name escapes
//! and `/Length` mean here what they mean to the load), inflates each with a hard stop and
//! refuses the file when one goes past it.
//!
//! This is hardening, not a guarantee. It is a second reader in front of the first, and the two
//! can disagree. It also bounds only the inflation: what lopdf builds from a stream that is
//! under the limit (an object stream whose index names one big object many times, say), and a
//! file with many references to one large uncompressed object, are not bounded here. The real
//! fix is a limit inside lopdf.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};
use std::io::Read;
use std::path::Path;

use lopdf::xref::XrefEntry;
use lopdf::{Document, Object, ObjectId, Reader, Stream};

use crate::pdf::PdfError;

/// The most one cross reference or object stream may inflate to, over all its filters.
const MAX_STREAM: usize = 64 << 20;
/// The most they may inflate to together, counting a stream once per reference that loads it.
const MAX_FILE: usize = 256 << 20;

/// [`Document::load`] with [`check`] in front of it.
pub(crate) fn load(path: &Path) -> Result<Document, PdfError> {
    let bytes = std::fs::read(path).map_err(|e| PdfError::Parse(e.to_string()))?;
    check(&bytes).map_err(|limit| PdfError::DecompressionLimitExceeded { limit })?;
    Document::load_mem(&bytes).map_err(|e| PdfError::Parse(e.to_string()))
}

/// Inflates, under the limits, every stream that loading `bytes` would inflate, and returns how
/// many it looked at. A file lopdf cannot read passes: the load itself reports it.
///
/// # Errors
///
/// The limit that was passed.
pub(crate) fn check(bytes: &[u8]) -> Result<usize, usize> {
    // lopdf counts every offset from the header.
    let start = bytes.windows(5).position(|w| w == b"%PDF-").unwrap_or(0);
    let buffer = &bytes[start..];
    let mut spent = 0;
    let mut seen = 0;

    // Cross reference streams first, since any load inflates them. lopdf inflates whatever
    // stream sits at such an offset, typed or not, so every offset the file names is followed.
    let mut skipped = 0;
    let mut headers = HashSet::new();
    for offset in xref_offsets(buffer, &mut skipped)? {
        let Some((id, at)) = header(buffer, offset, &mut skipped)? else {
            continue;
        };
        if !headers.insert(at) {
            continue;
        }
        // Read from the offset itself, which may be past what a table entry can hold.
        let mut reader = Reader {
            buffer: &buffer[offset..],
            document: Document::new(),
        };
        if let Some(stream) = stream_at(&mut reader, id, 0) {
            spend(&mut spent, inflate(&stream)?)?;
            seen += 1;
        }
    }

    // A load that keeps no stream gives lopdf's own cross reference table, and the encryption
    // state when the empty password opens the file, without inflating an object stream.
    let reader = Reader {
        buffer: bytes,
        document: Document::new(),
    };
    let Ok(document) = reader.read(Some(|id, object: &mut Object| {
        (!matches!(object, Object::Stream(_))).then_some((id, Object::Null))
    })) else {
        return Ok(seen);
    };
    let encryption = document.encryption_state.clone();
    let entries: Vec<(u32, u16, usize)> = document
        .reference_table
        .entries
        .iter()
        .filter_map(|(&number, entry)| match *entry {
            XrefEntry::Normal { offset, generation } => Some((number, generation, offset as usize)),
            _ => None,
        })
        .collect();
    let mut reader = Reader { buffer, document };
    // One entry at a time, because lopdf inflates an object stream once per entry that reaches it.
    for (_, _, offset) in entries {
        let Some((id, _)) = header(buffer, offset, &mut 0)? else {
            continue;
        };
        let Some(mut stream) = stream_at(&mut reader, id, offset) else {
            continue;
        };
        if !stream.dict.has_type(b"ObjStm") {
            continue;
        }
        if let Some(state) = &encryption {
            // lopdf can still find this length once the file is loaded, and this cannot.
            if stream.start_position.is_some() && stream.content.is_empty() {
                return Err(MAX_STREAM);
            }
            let mut object = Object::Stream(stream);
            if lopdf::encryption::decrypt_object(state, id, &mut object).is_err() {
                continue;
            }
            let Object::Stream(plain) = object else {
                continue;
            };
            stream = plain;
        }
        spend(&mut spent, inflate(&stream)?)?;
        seen += 1;
    }
    Ok(seen)
}

fn spend(spent: &mut usize, more: usize) -> Result<(), usize> {
    *spent = spent.saturating_add(more);
    if *spent > MAX_FILE {
        return Err(MAX_FILE);
    }
    Ok(())
}

/// The stream lopdf's parser reads at `offset`, under the object number found there.
fn stream_at(reader: &mut Reader<'_>, id: ObjectId, offset: usize) -> Option<Stream> {
    let entry = XrefEntry::Normal {
        offset: u32::try_from(offset).ok()?,
        generation: id.1,
    };
    let before = reader.document.reference_table.entries.insert(id.0, entry);
    let object = reader.get_object(id, &mut HashSet::new());
    match before {
        Some(entry) => reader.document.reference_table.entries.insert(id.0, entry),
        None => reader.document.reference_table.entries.remove(&id.0),
    };
    match object {
        Ok(Object::Stream(stream)) => Some(stream),
        _ => None,
    }
}

/// Past white space and comments. `skipped` bounds the work when many offsets land in one long run.
fn skip(buffer: &[u8], mut at: usize, skipped: &mut usize) -> Result<usize, usize> {
    let from = at;
    while let Some(&b) = buffer.get(at) {
        match b {
            b' ' | b'\t' | b'\n' | b'\r' | 0 | 0x0c => at += 1,
            b'%' => {
                while buffer.get(at).is_some_and(|&b| b != b'\r' && b != b'\n') {
                    at += 1;
                }
            }
            _ => break,
        }
    }
    *skipped = skipped.saturating_add(at - from);
    if *skipped > buffer.len().saturating_mul(4).saturating_add(1 << 20) {
        return Err(MAX_FILE);
    }
    Ok(at)
}

/// The unsigned number at `at`, and where it ends.
fn number(buffer: &[u8], at: usize) -> Option<(u64, usize)> {
    let digits = buffer
        .get(at..)?
        .iter()
        .take_while(|b| b.is_ascii_digit())
        .count();
    let text = std::str::from_utf8(&buffer[at..at + digits]).ok()?;
    Some((text.parse().ok()?, at + digits))
}

/// The object number and generation of the `n g obj` at `offset`, and where its digits start.
fn header(
    buffer: &[u8],
    offset: usize,
    skipped: &mut usize,
) -> Result<Option<(ObjectId, usize)>, usize> {
    let at = skip(buffer, offset, skipped)?;
    let Some((id, end)) = number(buffer, at) else {
        return Ok(None);
    };
    let Some((generation, _)) = number(buffer, skip(buffer, end, skipped)?) else {
        return Ok(None);
    };
    Ok(match (u32::try_from(id), u16::try_from(generation)) {
        (Ok(id), Ok(generation)) => Some(((id, generation), at)),
        _ => None,
    })
}

/// Every offset the file names as a cross reference section: after `startxref`, and as the value
/// of `/Prev` or `/XRefStm`. It takes more than lopdf follows, never less.
fn xref_offsets(buffer: &[u8], skipped: &mut usize) -> Result<BTreeSet<usize>, usize> {
    let mut offsets = BTreeSet::new();
    for at in 0..buffer.len() {
        let (after, named) = if buffer[at] == b'/' {
            let mut name = Vec::new();
            let mut end = at + 1;
            while name.len() <= b"XRefStm".len() {
                match buffer.get(end) {
                    Some(b'#') => {
                        let Some(byte) = buffer
                            .get(end + 1..end + 3)
                            .filter(|h| h.iter().all(u8::is_ascii_hexdigit))
                            .and_then(|h| std::str::from_utf8(h).ok())
                            .and_then(|h| u8::from_str_radix(h, 16).ok())
                        else {
                            break;
                        };
                        name.push(byte);
                        end += 3;
                    }
                    Some(&b) if !b" \t\n\r\0\x0c()<>[]{}/%".contains(&b) => {
                        name.push(b);
                        end += 1;
                    }
                    _ => break,
                }
            }
            if name != b"Prev" && name != b"XRefStm" {
                continue;
            }
            (end, true)
        } else if buffer[at..].starts_with(b"startxref") {
            (at + b"startxref".len(), false)
        } else {
            continue;
        };
        let mut value = skip(buffer, after, skipped)?;
        value += usize::from(buffer.get(value) == Some(&b'+'));
        let Some((offset, end)) = number(buffer, value) else {
            continue;
        };
        // `/Prev 12 0 R`, as an outline item writes it, is a reference and no offset.
        if named
            && let Some((_, generation)) = number(buffer, skip(buffer, end, skipped)?)
            && buffer.get(skip(buffer, generation, skipped)?) == Some(&b'R')
        {
            continue;
        }
        if let Ok(offset) = usize::try_from(offset)
            && offset < buffer.len()
        {
            offsets.insert(offset);
        }
    }
    Ok(offsets)
}

/// Runs the filters lopdf would run, keeping to [`MAX_STREAM`], and returns the bytes they made.
/// Like lopdf it keeps what a broken Flate or LZW stream gave, and stops at a filter it does
/// not have.
fn inflate(stream: &Stream) -> Result<usize, usize> {
    let Ok(filters) = stream.filters() else {
        return Ok(0);
    };
    let params = stream
        .dict
        .get(b"DecodeParms")
        .and_then(Object::as_dict)
        .ok();
    let mut data = Cow::Borrowed(stream.content.as_slice());
    let mut made = 0usize;
    for filter in filters {
        let room = MAX_STREAM - made;
        let mut out = Vec::new();
        match filter {
            b"FlateDecode" => {
                // In small reads, so a bad checksum at the end loses little of what was made.
                let mut decoder = flate2::read::ZlibDecoder::new(&*data);
                let mut chunk = [0u8; 8192];
                while out.len() <= room {
                    match decoder.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => out.extend_from_slice(&chunk[..n]),
                    }
                }
            }
            b"LZWDecode" => {
                let early = params
                    .and_then(|p| p.get(b"EarlyChange").and_then(Object::as_i64).ok())
                    .is_none_or(|v| v != 0);
                let mut decoder = if early {
                    weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
                } else {
                    weezl::decode::Decoder::new(weezl::BitOrder::Msb, 8)
                };
                let mut input = &*data;
                let mut chunk = [0u8; 8192];
                while out.len() <= room {
                    let step = decoder.decode_bytes(input, &mut chunk);
                    out.extend_from_slice(&chunk[..step.consumed_out]);
                    input = &input[step.consumed_in..];
                    if !matches!(step.status, Ok(weezl::LzwStatus::Ok)) {
                        break;
                    }
                }
            }
            b"ASCII85Decode" => {
                let body = data.strip_suffix(b"~>").unwrap_or(&data);
                let (mut word, mut digits) = (0u32, 0);
                for &b in body {
                    if out.len() > room {
                        break;
                    }
                    if b == b'z' && digits == 0 {
                        out.extend_from_slice(&[0; 4]);
                    } else if (b'!'..=b'u').contains(&b) {
                        let Some(next) = word
                            .checked_mul(85)
                            .and_then(|w| w.checked_add(u32::from(b - b'!')))
                        else {
                            break;
                        };
                        word = next;
                        digits += 1;
                        if digits == 5 {
                            out.extend_from_slice(&word.to_be_bytes());
                            (word, digits) = (0, 0);
                        }
                    } else if !b.is_ascii_whitespace() {
                        break;
                    }
                }
                // A last group of fewer than five digits adds under four bytes.
                out.extend(std::iter::repeat_n(0, usize::saturating_sub(digits, 1)));
            }
            _ => break,
        }
        if out.len() > room {
            return Err(MAX_STREAM);
        }
        made += out.len();
        if filter != b"ASCII85Decode"
            && let Some(params) = params
        {
            let int = |key: &[u8]| params.get(key).and_then(Object::as_i64).unwrap_or(1);
            if (10..=15).contains(&int(b"Predictor")) {
                // lopdf allocates two rows of whatever size the dictionary asks for.
                let colors = int(b"Colors").max(1) as u128;
                let bits = params
                    .get(b"BitsPerComponent")
                    .and_then(Object::as_i64)
                    .unwrap_or(8)
                    .max(8) as u128;
                let columns = int(b"Columns").max(1) as u128;
                let pixel = colors.saturating_mul(bits) / 8;
                if pixel.saturating_mul(columns) > MAX_STREAM as u128 {
                    return Err(MAX_STREAM);
                }
                let Ok(rows) =
                    lopdf::filters::png::decode_frame(&out, pixel as usize, columns as usize)
                else {
                    break;
                };
                out = rows;
            }
        }
        data = Cow::Owned(out);
    }
    Ok(made)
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
