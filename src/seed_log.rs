use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::planner::TileCoord;
use crate::resume::Durability;

pub const SEED_LOG_FILENAME: &str = ".libviprs-job.refs";

const MAGIC: &[u8; 8] = b"LVREFS01";
const TAG_LEN: usize = 8;
const FLAG_DIGEST: u8 = 1;
const FLAG_REF: u8 = 2;
const FLAG_DEDUPE: u8 = 4;
const FLAG_HOLDER: u8 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedDedupe {
    pub shared_key: String,
    pub holder: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedRecord {
    pub coord: TileCoord,
    pub digest: Option<[u8; 32]>,
    pub manifest_ref: Option<String>,
    pub dedupe: Option<SeedDedupe>,
}

pub fn seed_log_path(dir: &Path) -> PathBuf {
    dir.join(SEED_LOG_FILENAME)
}

fn tag(bytes: &[u8]) -> [u8; TAG_LEN] {
    let mut out = [0u8; TAG_LEN];
    out.copy_from_slice(&blake3::hash(bytes).as_bytes()[..TAG_LEN]);
    out
}

fn header(plan_hash: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(MAGIC.len() + 2 + plan_hash.len());
    body.extend_from_slice(MAGIC);
    body.extend_from_slice(&(plan_hash.len() as u16).to_le_bytes());
    body.extend_from_slice(plan_hash.as_bytes());
    let t = tag(&body);
    body.extend_from_slice(&t);
    body
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn encode_frame(record: &SeedRecord) -> Vec<u8> {
    let mut flags = 0u8;
    if record.digest.is_some() {
        flags |= FLAG_DIGEST;
    }
    if record.manifest_ref.is_some() {
        flags |= FLAG_REF;
    }
    if let Some(d) = &record.dedupe {
        flags |= FLAG_DEDUPE;
        if d.holder {
            flags |= FLAG_HOLDER;
        }
    }
    let mut payload = Vec::with_capacity(64);
    payload.extend_from_slice(&record.coord.level.to_le_bytes());
    payload.extend_from_slice(&record.coord.col.to_le_bytes());
    payload.extend_from_slice(&record.coord.row.to_le_bytes());
    payload.push(flags);
    if let Some(d) = &record.digest {
        payload.extend_from_slice(d);
    }
    if let Some(r) = &record.manifest_ref {
        put_str(&mut payload, r);
    }
    if let Some(d) = &record.dedupe {
        put_str(&mut payload, &d.shared_key);
    }
    let mut frame = Vec::with_capacity(4 + payload.len() + TAG_LEN);
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&payload);
    frame.extend_from_slice(&tag(&payload));
    frame
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let slice = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(slice)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Option<String> {
        let len = self.take(2).map(|b| u16::from_le_bytes([b[0], b[1]]))?;
        let raw = self.take(len as usize)?;
        String::from_utf8(raw.to_vec()).ok()
    }
}

fn decode_payload(payload: &[u8]) -> Option<SeedRecord> {
    let mut c = Cursor {
        bytes: payload,
        at: 0,
    };
    let coord = TileCoord::new(c.u32()?, c.u32()?, c.u32()?);
    let flags = *c.take(1)?.first()?;
    let digest = if flags & FLAG_DIGEST != 0 {
        let mut d = [0u8; 32];
        d.copy_from_slice(c.take(32)?);
        Some(d)
    } else {
        None
    };
    let manifest_ref = if flags & FLAG_REF != 0 {
        Some(c.string()?)
    } else {
        None
    };
    let dedupe = if flags & FLAG_DEDUPE != 0 {
        Some(SeedDedupe {
            shared_key: c.string()?,
            holder: flags & FLAG_HOLDER != 0,
        })
    } else {
        None
    };
    if c.at != payload.len() {
        return None;
    }
    Some(SeedRecord {
        coord,
        digest,
        manifest_ref,
        dedupe,
    })
}

fn scan(bytes: &[u8], plan_hash: &str) -> (Vec<SeedRecord>, usize) {
    let head = header(plan_hash);
    if bytes.len() < head.len() || bytes[..head.len()] != head[..] {
        return (Vec::new(), 0);
    }
    let mut records = Vec::new();
    let mut c = Cursor {
        bytes,
        at: head.len(),
    };
    let mut valid_len = head.len();
    while let Some(len) = c.u32() {
        let Some(payload) = c.take(len as usize) else {
            break;
        };
        let Some(stored) = c.take(TAG_LEN) else { break };
        if stored != tag(payload) {
            break;
        }
        let Some(record) = decode_payload(payload) else {
            break;
        };
        records.push(record);
        valid_len = c.at;
    }
    (records, valid_len)
}

pub fn load(dir: &Path, plan_hash: &str) -> Vec<SeedRecord> {
    let Ok(bytes) = std::fs::read(seed_log_path(dir)) else {
        return Vec::new();
    };
    scan(&bytes, plan_hash).0
}

pub fn heal(dir: &Path, plan_hash: &str) -> io::Result<()> {
    let path = seed_log_path(dir);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let (_, valid_len) = scan(&bytes, plan_hash);
    if valid_len == 0 {
        return std::fs::remove_file(&path);
    }
    if valid_len < bytes.len() {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)?
            .set_len(valid_len as u64)?;
    }
    Ok(())
}

pub fn append(
    dir: &Path,
    plan_hash: &str,
    records: &[SeedRecord],
    durability: &dyn Durability,
) -> io::Result<()> {
    if records.is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let path = seed_log_path(dir);
    let is_new = !path.exists();
    let mut buf = if is_new {
        header(plan_hash)
    } else {
        Vec::new()
    };
    for record in records {
        buf.extend_from_slice(&encode_frame(record));
    }
    {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        f.write_all(&buf)?;
        f.sync_all()?;
    }
    if is_new {
        durability.sync_dir(dir)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resume::RealDurability;

    fn record(n: u32, digest: bool, dedupe: Option<(&str, bool)>) -> SeedRecord {
        SeedRecord {
            coord: TileCoord::new(n, n + 1, n + 2),
            digest: digest.then_some([n as u8; 32]),
            manifest_ref: dedupe.map(|(k, _)| format!("_shared/{k}.png")),
            dedupe: dedupe.map(|(k, h)| SeedDedupe {
                shared_key: k.to_string(),
                holder: h,
            }),
        }
    }

    fn sample() -> Vec<SeedRecord> {
        vec![
            record(0, true, None),
            record(1, true, Some(("blank_aa", true))),
            record(2, true, Some(("blank_aa", false))),
            record(3, false, None),
        ]
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn round_trips_every_record_shape() {
        let dir = tempfile::tempdir().unwrap();
        let records = sample();
        append(dir.path(), "plan-a", &records, &RealDurability).unwrap();
        assert_eq!(load(dir.path(), "plan-a"), records);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_second_append_extends_the_same_log() {
        let dir = tempfile::tempdir().unwrap();
        let records = sample();
        append(dir.path(), "plan-a", &records[..2], &RealDurability).unwrap();
        append(dir.path(), "plan-a", &records[2..], &RealDurability).unwrap();
        assert_eq!(load(dir.path(), "plan-a"), records);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_missing_log_loads_empty() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load(dir.path(), "plan-a").is_empty());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn another_plan_hash_loads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        append(dir.path(), "plan-a", &sample(), &RealDurability).unwrap();
        assert!(load(dir.path(), "plan-b").is_empty());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_torn_tail_keeps_the_frames_before_it() {
        let dir = tempfile::tempdir().unwrap();
        let records = sample();
        append(dir.path(), "plan-a", &records, &RealDurability).unwrap();
        let path = seed_log_path(dir.path());
        let len = std::fs::metadata(&path).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len - 5)
            .unwrap();
        assert_eq!(load(dir.path(), "plan-a"), records[..3].to_vec());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_flipped_byte_stops_the_replay_at_that_frame() {
        let dir = tempfile::tempdir().unwrap();
        let records = sample();
        append(dir.path(), "plan-a", &records, &RealDurability).unwrap();
        let path = seed_log_path(dir.path());
        let mut bytes = std::fs::read(&path).unwrap();
        let first_frame = header("plan-a").len();
        let second_frame = first_frame + encode_frame(&records[0]).len();
        bytes[second_frame + 6] ^= 0xff;
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(load(dir.path(), "plan-a"), records[..1].to_vec());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn heal_cuts_a_torn_tail_so_the_next_append_stays_readable() {
        let dir = tempfile::tempdir().unwrap();
        let records = sample();
        append(dir.path(), "plan-a", &records[..3], &RealDurability).unwrap();
        let path = seed_log_path(dir.path());
        let len = std::fs::metadata(&path).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len - 3)
            .unwrap();
        heal(dir.path(), "plan-a").unwrap();
        append(dir.path(), "plan-a", &records[3..], &RealDurability).unwrap();
        let mut expected = records[..2].to_vec();
        expected.push(records[3].clone());
        assert_eq!(load(dir.path(), "plan-a"), expected);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn heal_removes_a_log_from_another_plan() {
        let dir = tempfile::tempdir().unwrap();
        append(dir.path(), "plan-a", &sample(), &RealDurability).unwrap();
        heal(dir.path(), "plan-b").unwrap();
        assert!(!seed_log_path(dir.path()).exists());
    }
}
