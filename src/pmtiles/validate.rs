use std::collections::BTreeSet;
use std::fmt;
use std::io;

use crate::pmtiles::directory::deserialize_entries;
use crate::pmtiles::metadata::vector_layers_problem;
use crate::pmtiles::{
    Entry, Header, Metadata, PmTilesError, RangeReader, TileType, header::HEADER_BYTES,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ValidationLimits {
    pub max_directory_bytes: usize,

    pub max_leaf_directories: usize,

    pub max_leaf_depth: usize,

    pub max_findings: usize,

    pub max_tracked_contents: usize,

    pub max_total_directory_bytes: u64,

    pub max_total_entries: u64,

    pub collect_entries: bool,
}

const DIRECTORY_INFLATION_ALLOWANCE: u64 = 64;

impl Default for ValidationLimits {
    fn default() -> Self {
        Self {
            max_directory_bytes: super::reader::MAX_DIRECTORY_BYTES,
            max_leaf_directories: 1 << 20,
            max_leaf_depth: 4,
            max_findings: 256,
            max_tracked_contents: 4 * 1024 * 1024,
            max_total_directory_bytes: 1 << 30,
            max_total_entries: 1 << 28,
            collect_entries: false,
        }
    }
}

impl ValidationLimits {
    pub fn with_collect_entries(mut self, collect: bool) -> Self {
        self.collect_entries = collect;
        self
    }

    pub fn with_max_directory_bytes(mut self, bytes: usize) -> Self {
        self.max_directory_bytes = bytes;
        self
    }

    pub fn with_max_leaf_directories(mut self, leaves: usize) -> Self {
        self.max_leaf_directories = leaves;
        self
    }

    pub fn with_max_total_directory_bytes(mut self, bytes: u64) -> Self {
        self.max_total_directory_bytes = bytes;
        self
    }

    pub fn with_max_total_entries(mut self, entries: u64) -> Self {
        self.max_total_entries = entries;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Section {
    Root,
    Metadata,
    LeafDirectories,
    TileData,
}

impl fmt::Display for Section {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Root => f.write_str("the root directory"),
            Self::Metadata => f.write_str("the metadata"),
            Self::LeafDirectories => f.write_str("the leaf directories"),
            Self::TileData => f.write_str("the tile data"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DirectoryRef {
    Root,
    Leaf(usize),
}

impl fmt::Display for DirectoryRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Root => f.write_str("the root directory"),
            Self::Leaf(index) => write!(f, "leaf directory {index}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Finding {
    ArchiveTooShort {
        size: u64,
        need: u64,
    },

    ArchiveSizeUnknown,

    BadMagic {
        found: [u8; 7],
    },

    UnsupportedVersion {
        found: u8,
    },

    SectionOutOfBounds {
        section: Section,
        offset: u64,
        length: u64,
        archive_size: u64,
    },

    SectionOverflow {
        section: Section,
        offset: u64,
        length: u64,
    },

    DirectoryTooLarge {
        directory: DirectoryRef,
        length: u64,
        limit: usize,
    },

    DirectoryUnreadable {
        directory: DirectoryRef,
        reason: String,
    },

    OverlappingRun {
        directory: DirectoryRef,
        index: usize,
        tile_id: u64,
        previous_run_ends_at: u64,
    },

    EntryOutOfTileData {
        directory: DirectoryRef,
        index: usize,
        offset: u64,
        length: u32,
    },

    LeafPointerOutOfBounds {
        directory: DirectoryRef,
        index: usize,
        offset: u64,
        length: u32,
    },

    LeafPointerWithoutLeafSection {
        directory: DirectoryRef,
        index: usize,
    },

    VectorMetadataUnreadable {
        reason: String,
    },

    VectorLayersInvalid {
        reason: String,
    },

    TooManyLeafDirectories {
        found: usize,
        limit: usize,
    },

    LeafDepthExceeded {
        directory: DirectoryRef,
        index: usize,
        limit: usize,
    },

    EntryCountMismatch {
        counted: u64,
        header: u64,
    },

    AddressedTilesMismatch {
        counted: u64,
        header: u64,
    },

    ContentsCountMismatch {
        counted: u64,
        header: u64,
    },

    LeafDirectoryRevisited {
        directory: DirectoryRef,
        index: usize,
        absolute_offset: u64,
    },

    TotalDirectoryBytesExceeded {
        directory: DirectoryRef,
        inflated: u64,
        budget: u64,
    },

    TotalEntriesExceeded {
        directory: DirectoryRef,
        visited: u64,
        budget: u64,
    },

    FindingLimitReached {
        limit: usize,
    },
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArchiveTooShort { size, need } => write!(
                f,
                "the file is {size} bytes, which cannot hold the {need}-byte v3 header"
            ),
            Self::ArchiveSizeUnknown => f.write_str(
                "the backend did not report an object size, so no section bound was checked",
            ),
            Self::BadMagic { found } => {
                write!(f, "not a PMTiles archive: magic is {found:?}")
            }
            Self::UnsupportedVersion { found } => write!(
                f,
                "PMTiles version {found}, and this reader implements version 3"
            ),
            Self::SectionOutOfBounds {
                section,
                offset,
                length,
                archive_size,
            } => write!(
                f,
                "{section} runs from {offset} for {length} bytes, past the end of a \
                 {archive_size}-byte archive"
            ),
            Self::SectionOverflow {
                section,
                offset,
                length,
            } => write!(
                f,
                "{section} claims offset {offset} plus length {length}, which does not fit in a u64"
            ),
            Self::DirectoryTooLarge {
                directory,
                length,
                limit,
            } => write!(
                f,
                "{directory} is {length} bytes, past the {limit} byte ceiling this check works under"
            ),
            Self::DirectoryUnreadable { directory, reason } => {
                write!(f, "{directory} could not be read: {reason}")
            }
            Self::OverlappingRun {
                directory,
                index,
                tile_id,
                previous_run_ends_at,
            } => write!(
                f,
                "{directory} entry {index} claims tile {tile_id}, which the previous run \
                 already covers (it ends at {previous_run_ends_at})"
            ),
            Self::EntryOutOfTileData {
                directory,
                index,
                offset,
                length,
            } => write!(
                f,
                "{directory} entry {index} points at {offset} for {length} bytes, past the end \
                 of the tile data"
            ),
            Self::LeafPointerOutOfBounds {
                directory,
                index,
                offset,
                length,
            } => write!(
                f,
                "{directory} entry {index} is a leaf pointer at {offset} for {length} bytes, \
                 outside the leaf directory region"
            ),
            Self::LeafPointerWithoutLeafSection { directory, index } => write!(
                f,
                "{directory} entry {index} is a leaf pointer, and the header says the leaf \
                 region is empty"
            ),
            Self::VectorMetadataUnreadable { reason } => {
                write!(f, "the vector archive's metadata cannot be read: {reason}")
            }
            Self::VectorLayersInvalid { reason } => {
                write!(f, "the vector archive's vector_layers is invalid: {reason}")
            }
            Self::TooManyLeafDirectories { found, limit } => write!(
                f,
                "the archive has at least {found} leaf directories, past the {limit} this check \
                 will follow"
            ),
            Self::LeafDepthExceeded {
                directory,
                index,
                limit,
            } => write!(
                f,
                "{directory} entry {index} is a leaf pointer {limit} levels deep, which is as \
                 far as this check follows"
            ),
            Self::EntryCountMismatch { counted, header } => write!(
                f,
                "the directories hold {counted} entries and the header says {header}"
            ),
            Self::AddressedTilesMismatch { counted, header } => write!(
                f,
                "the run lengths sum to {counted} and the header's addressed_tiles_count is \
                 {header}"
            ),
            Self::ContentsCountMismatch { counted, header } => write!(
                f,
                "the entries point at {counted} distinct offsets and the header's \
                 tile_contents_count is {header}"
            ),
            Self::LeafDirectoryRevisited {
                directory,
                index,
                absolute_offset,
            } => write!(
                f,
                "{directory} entry {index} is a leaf pointer at file offset {absolute_offset}, \
                 which another pointer already reached; it was read once"
            ),
            Self::TotalDirectoryBytesExceeded {
                directory,
                inflated,
                budget,
            } => write!(
                f,
                "the walk stopped at {directory} after decompressing {inflated} directory \
                 bytes, past the {budget} this archive's own section lengths allow"
            ),
            Self::TotalEntriesExceeded {
                directory,
                visited,
                budget,
            } => write!(
                f,
                "the walk stopped at {directory} after visiting {visited} directory entries, \
                 past the {budget} this check will walk"
            ),
            Self::FindingLimitReached { limit } => {
                write!(f, "stopped after {limit} findings; there may be more")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafReport {
    pub offset_in_section: u64,
    pub absolute_offset: u64,
    pub compressed_length: u64,
    pub entries: usize,
    pub decoded: Option<Vec<Entry>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Report {
    pub header: Option<Header>,
    pub findings: Vec<Finding>,
    pub root_entries: usize,
    pub tile_entries: u64,
    pub addressed_tiles: u64,
    pub tile_contents: Option<u64>,
    pub leaves: Vec<LeafReport>,
    pub directory_bytes: u64,
    pub entries_visited: u64,
    pub shared_leaf_pointers: u64,
}

impl Report {
    pub fn is_valid(&self) -> bool {
        self.findings.is_empty()
    }

    fn empty() -> Self {
        Self {
            header: None,
            findings: Vec::new(),
            root_entries: 0,
            tile_entries: 0,
            addressed_tiles: 0,
            tile_contents: Some(0),
            leaves: Vec::new(),
            directory_bytes: 0,
            entries_visited: 0,
            shared_leaf_pointers: 0,
        }
    }
}

struct SliceReader<'a>(&'a [u8]);

impl RangeReader for SliceReader<'_> {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let start = usize::try_from(offset)
            .map_err(|_| io::Error::new(io::ErrorKind::UnexpectedEof, "offset past this slice"))?;
        let end = start
            .checked_add(len)
            .filter(|end| *end <= self.0.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "range past this slice"))?;
        Ok(self.0[start..end].to_vec())
    }

    fn size(&self) -> io::Result<Option<u64>> {
        Ok(Some(self.0.len() as u64))
    }
}

pub fn validate_bytes(bytes: &[u8], limits: &ValidationLimits) -> Result<Report, PmTilesError> {
    validate(&SliceReader(bytes), limits)
}

pub fn validate<R: RangeReader + ?Sized>(
    reader: &R,
    limits: &ValidationLimits,
) -> Result<Report, PmTilesError> {
    let mut report = Report::empty();
    let mut walk = Walk {
        limits,
        offsets: BTreeSet::new(),
        tracking_offsets: true,
        visited_leaves: BTreeSet::new(),
        bytes_spent: 0,
        byte_budget: 0,
        entries_spent: 0,
        entry_budget: limits.max_total_entries,
        exhausted: false,
    };

    let size = reader.size()?;
    let header = match read_header(reader, size, &mut report)? {
        Some(header) => header,
        None => return Ok(report),
    };
    report.header = Some(header);

    if size.is_none() {
        push(&mut report, Finding::ArchiveSizeUnknown, limits);
    }

    let sections = [
        (Section::Root, header.root_offset, header.root_length),
        (
            Section::Metadata,
            header.metadata_offset,
            header.metadata_length,
        ),
        (
            Section::LeafDirectories,
            header.leaf_directories_offset,
            header.leaf_directories_length,
        ),
        (
            Section::TileData,
            header.tile_data_offset,
            header.tile_data_length,
        ),
    ];
    let mut root_in_bounds = true;
    for (section, offset, length) in sections {
        if !check_section(&mut report, limits, section, offset, length, size)
            && section == Section::Root
        {
            root_in_bounds = false;
        }
    }

    if !root_in_bounds {
        return Ok(report);
    }

    if header.tile_type == TileType::Mvt {
        check_vector_metadata(reader, &header, size, &mut report, limits)?;
    }

    walk.byte_budget = header
        .root_length
        .saturating_add(header.leaf_directories_length)
        .saturating_mul(DIRECTORY_INFLATION_ALLOWANCE)
        .max(limits.max_directory_bytes as u64)
        .min(limits.max_total_directory_bytes);

    let Some(entries) = read_directory(
        reader,
        &header,
        DirectoryRef::Root,
        header.root_offset,
        header.root_length,
        &mut report,
        &mut walk,
    )?
    else {
        report.directory_bytes = walk.bytes_spent;
        return Ok(report);
    };
    report.root_entries = entries.len();

    let complete = walk_directory(
        reader,
        &header,
        DirectoryRef::Root,
        &entries,
        0,
        size,
        &mut report,
        &mut walk,
    )?;

    report.tile_contents = if walk.tracking_offsets {
        Some(walk.offsets.len() as u64)
    } else {
        None
    };
    report.directory_bytes = walk.bytes_spent;
    report.entries_visited = walk.entries_spent;

    if complete {
        let counted_entries = report.tile_entries;
        if counted_entries != header.tile_entries_count {
            push(
                &mut report,
                Finding::EntryCountMismatch {
                    counted: counted_entries,
                    header: header.tile_entries_count,
                },
                limits,
            );
        }
        let counted_tiles = report.addressed_tiles;
        if counted_tiles != header.addressed_tiles_count {
            push(
                &mut report,
                Finding::AddressedTilesMismatch {
                    counted: counted_tiles,
                    header: header.addressed_tiles_count,
                },
                limits,
            );
        }
        if let Some(contents) = report.tile_contents
            && contents != header.tile_contents_count
        {
            push(
                &mut report,
                Finding::ContentsCountMismatch {
                    counted: contents,
                    header: header.tile_contents_count,
                },
                limits,
            );
        }
    }

    Ok(report)
}

fn check_vector_metadata<R: RangeReader + ?Sized>(
    reader: &R,
    header: &Header,
    size: Option<u64>,
    report: &mut Report,
    limits: &ValidationLimits,
) -> Result<(), PmTilesError> {
    let unreadable = |report: &mut Report, reason: String| {
        push(report, Finding::VectorMetadataUnreadable { reason }, limits);
    };
    let in_bounds = header
        .metadata_offset
        .checked_add(header.metadata_length)
        .is_some_and(|end| size.is_none_or(|s| end <= s));
    if header.metadata_length == 0 || !in_bounds {
        let reason = if header.metadata_length == 0 {
            "the metadata section is empty".to_owned()
        } else {
            "the metadata section runs past the end of the archive".to_owned()
        };
        unreadable(report, reason);
        return Ok(());
    }
    let cap = limits.max_directory_bytes;
    let Some(len) = usize::try_from(header.metadata_length)
        .ok()
        .filter(|l| *l <= cap)
    else {
        unreadable(
            report,
            format!(
                "the metadata section is {} bytes, past the {cap} this check reads",
                header.metadata_length
            ),
        );
        return Ok(());
    };
    let stored = reader.read_range(header.metadata_offset, len)?;
    let json = match header.internal_compression.decompress(&stored, cap) {
        Ok(json) => json,
        Err(e) => {
            unreadable(report, e.to_string());
            return Ok(());
        }
    };
    match Metadata::from_json(&json) {
        Ok(metadata) => {
            if let Some(reason) = vector_layers_problem(&metadata.extra) {
                push(report, Finding::VectorLayersInvalid { reason }, limits);
            }
        }
        Err(e) => unreadable(report, e.to_string()),
    }
    Ok(())
}

struct Walk<'a> {
    limits: &'a ValidationLimits,
    offsets: BTreeSet<u64>,
    tracking_offsets: bool,
    visited_leaves: BTreeSet<u64>,
    bytes_spent: u64,
    byte_budget: u64,
    entries_spent: u64,
    entry_budget: u64,
    exhausted: bool,
}

fn push(report: &mut Report, finding: Finding, limits: &ValidationLimits) -> bool {
    if report.findings.len() >= limits.max_findings {
        return false;
    }
    report.findings.push(finding);
    if report.findings.len() == limits.max_findings {
        report.findings.push(Finding::FindingLimitReached {
            limit: limits.max_findings,
        });
        return false;
    }
    true
}

fn read_header<R: RangeReader + ?Sized>(
    reader: &R,
    size: Option<u64>,
    report: &mut Report,
) -> Result<Option<Header>, PmTilesError> {
    let need = HEADER_BYTES as u64;
    if let Some(size) = size
        && size < need
    {
        report
            .findings
            .push(Finding::ArchiveTooShort { size, need });
        return Ok(None);
    }

    let bytes = match reader.read_range(0, HEADER_BYTES) {
        Ok(bytes) => bytes,
        Err(e) if size.is_none() && e.kind() == io::ErrorKind::UnexpectedEof => {
            report
                .findings
                .push(Finding::ArchiveTooShort { size: 0, need });
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };

    match Header::decode(&bytes) {
        Ok(header) => Ok(Some(header)),
        Err(PmTilesError::BadMagic { found }) => {
            report.findings.push(Finding::BadMagic { found });
            Ok(None)
        }
        Err(PmTilesError::UnsupportedVersion { found }) => {
            report.findings.push(Finding::UnsupportedVersion { found });
            Ok(None)
        }
        Err(PmTilesError::ShortHeader { got, .. }) => {
            report.findings.push(Finding::ArchiveTooShort {
                size: got as u64,
                need,
            });
            Ok(None)
        }
        Err(other) => Err(other),
    }
}

fn check_section(
    report: &mut Report,
    limits: &ValidationLimits,
    section: Section,
    offset: u64,
    length: u64,
    size: Option<u64>,
) -> bool {
    let Some(end) = offset.checked_add(length) else {
        push(
            report,
            Finding::SectionOverflow {
                section,
                offset,
                length,
            },
            limits,
        );
        return false;
    };
    match size {
        Some(size) if end > size => {
            push(
                report,
                Finding::SectionOutOfBounds {
                    section,
                    offset,
                    length,
                    archive_size: size,
                },
                limits,
            );
            false
        }
        _ => true,
    }
}

#[allow(clippy::too_many_arguments)]
fn read_directory<R: RangeReader + ?Sized>(
    reader: &R,
    header: &Header,
    which: DirectoryRef,
    offset: u64,
    length: u64,
    report: &mut Report,
    walk: &mut Walk<'_>,
) -> Result<Option<Vec<Entry>>, PmTilesError> {
    let limits = walk.limits;
    if walk.bytes_spent >= walk.byte_budget {
        push(
            report,
            Finding::TotalDirectoryBytesExceeded {
                directory: which,
                inflated: walk.bytes_spent,
                budget: walk.byte_budget,
            },
            limits,
        );
        walk.exhausted = true;
        return Ok(None);
    }
    let Ok(length_usize) = usize::try_from(length) else {
        push(
            report,
            Finding::DirectoryTooLarge {
                directory: which,
                length,
                limit: limits.max_directory_bytes,
            },
            limits,
        );
        return Ok(None);
    };
    if length_usize > limits.max_directory_bytes {
        push(
            report,
            Finding::DirectoryTooLarge {
                directory: which,
                length,
                limit: limits.max_directory_bytes,
            },
            limits,
        );
        return Ok(None);
    }

    let raw = match reader.read_range(offset, length_usize) {
        Ok(raw) => raw,
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            push(
                report,
                Finding::DirectoryUnreadable {
                    directory: which,
                    reason: e.to_string(),
                },
                limits,
            );
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };

    let plain = match header
        .internal_compression
        .decompress(&raw, limits.max_directory_bytes)
    {
        Ok(plain) => plain,
        Err(e) => {
            push(
                report,
                Finding::DirectoryUnreadable {
                    directory: which,
                    reason: e.to_string(),
                },
                limits,
            );
            return Ok(None);
        }
    };

    walk.bytes_spent = walk.bytes_spent.saturating_add(plain.len() as u64);

    match deserialize_entries(&plain) {
        Ok(entries) => Ok(Some(entries)),
        Err(e) => {
            push(
                report,
                Finding::DirectoryUnreadable {
                    directory: which,
                    reason: e.to_string(),
                },
                limits,
            );
            Ok(None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_directory<R: RangeReader + ?Sized>(
    reader: &R,
    header: &Header,
    which: DirectoryRef,
    entries: &[Entry],
    depth: usize,
    size: Option<u64>,
    report: &mut Report,
    walk: &mut Walk<'_>,
) -> Result<bool, PmTilesError> {
    let limits = walk.limits;
    let mut complete = true;

    walk.entries_spent = walk.entries_spent.saturating_add(entries.len() as u64);
    if walk.entries_spent > walk.entry_budget {
        push(
            report,
            Finding::TotalEntriesExceeded {
                directory: which,
                visited: walk.entries_spent,
                budget: walk.entry_budget,
            },
            limits,
        );
        walk.exhausted = true;
        return Ok(false);
    }

    let mut previous_end: u64 = 0;

    for (index, entry) in entries.iter().enumerate() {
        if walk.exhausted {
            return Ok(false);
        }
        if index > 0 && entry.tile_id < previous_end {
            complete = false;
            if !push(
                report,
                Finding::OverlappingRun {
                    directory: which,
                    index,
                    tile_id: entry.tile_id,
                    previous_run_ends_at: previous_end,
                },
                limits,
            ) {
                return Ok(false);
            }
        }
        previous_end = if entry.is_leaf() {
            entry.tile_id.saturating_add(1)
        } else {
            entry.tile_id.saturating_add(u64::from(entry.run_length))
        };

        if entry.is_leaf() {
            if !follow_leaf(
                reader, header, which, index, entry, depth, size, report, walk,
            )? {
                complete = false;
            }
            continue;
        }

        let end = entry.offset.checked_add(u64::from(entry.length));
        if end.is_none_or(|end| end > header.tile_data_length) {
            complete = false;
            if !push(
                report,
                Finding::EntryOutOfTileData {
                    directory: which,
                    index,
                    offset: entry.offset,
                    length: entry.length,
                },
                limits,
            ) {
                return Ok(false);
            }
        }

        report.tile_entries = report.tile_entries.saturating_add(1);
        report.addressed_tiles = report
            .addressed_tiles
            .saturating_add(u64::from(entry.run_length));
        if walk.tracking_offsets {
            if walk.offsets.len() >= limits.max_tracked_contents {
                walk.tracking_offsets = false;
                walk.offsets.clear();
            } else {
                walk.offsets.insert(entry.offset);
            }
        }
    }

    Ok(complete)
}

#[allow(clippy::too_many_arguments)]
fn follow_leaf<R: RangeReader + ?Sized>(
    reader: &R,
    header: &Header,
    which: DirectoryRef,
    index: usize,
    entry: &Entry,
    depth: usize,
    size: Option<u64>,
    report: &mut Report,
    walk: &mut Walk<'_>,
) -> Result<bool, PmTilesError> {
    let limits = walk.limits;

    if !header.has_leaves() {
        push(
            report,
            Finding::LeafPointerWithoutLeafSection {
                directory: which,
                index,
            },
            limits,
        );
        return Ok(false);
    }
    if depth >= limits.max_leaf_depth {
        push(
            report,
            Finding::LeafDepthExceeded {
                directory: which,
                index,
                limit: limits.max_leaf_depth,
            },
            limits,
        );
        return Ok(false);
    }
    if report.leaves.len() >= limits.max_leaf_directories {
        push(
            report,
            Finding::TooManyLeafDirectories {
                found: report.leaves.len() + 1,
                limit: limits.max_leaf_directories,
            },
            limits,
        );
        return Ok(false);
    }

    let within_section = entry
        .offset
        .checked_add(u64::from(entry.length))
        .is_some_and(|end| end <= header.leaf_directories_length);
    let absolute = header.leaf_directories_offset.checked_add(entry.offset);
    let within_archive = absolute
        .and_then(|absolute| absolute.checked_add(u64::from(entry.length)))
        .is_some_and(|end| size.is_none_or(|size| end <= size));

    if !within_section || !within_archive {
        push(
            report,
            Finding::LeafPointerOutOfBounds {
                directory: which,
                index,
                offset: entry.offset,
                length: entry.length,
            },
            limits,
        );
        return Ok(false);
    }
    let absolute = absolute.expect("the bound above proved the sum exists");

    if !walk.visited_leaves.insert(absolute) {
        report.shared_leaf_pointers = report.shared_leaf_pointers.saturating_add(1);
        push(
            report,
            Finding::LeafDirectoryRevisited {
                directory: which,
                index,
                absolute_offset: absolute,
            },
            limits,
        );
        return Ok(false);
    }

    let position = report.leaves.len();
    let leaf_ref = DirectoryRef::Leaf(position);
    let Some(entries) = read_directory(
        reader,
        header,
        leaf_ref,
        absolute,
        u64::from(entry.length),
        report,
        walk,
    )?
    else {
        report.leaves.push(LeafReport {
            offset_in_section: entry.offset,
            absolute_offset: absolute,
            compressed_length: u64::from(entry.length),
            entries: 0,
            decoded: None,
        });
        return Ok(false);
    };

    report.leaves.push(LeafReport {
        offset_in_section: entry.offset,
        absolute_offset: absolute,
        compressed_length: u64::from(entry.length),
        entries: entries.len(),
        decoded: limits.collect_entries.then(|| entries.clone()),
    });

    walk_directory(
        reader,
        header,
        leaf_ref,
        &entries,
        depth + 1,
        size,
        report,
        walk,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pmtiles::Compression;
    use crate::pmtiles::directory::serialize_entries;

    fn archive(entries: &[Entry], tile_data: &[u8]) -> Vec<u8> {
        let directory = serialize_entries(entries).expect("the entries serialize");
        let mut header = Header {
            internal_compression: Compression::None,
            ..Header::default()
        };
        header.root_offset = HEADER_BYTES as u64;
        header.root_length = directory.len() as u64;
        header.metadata_offset = header.root_offset + header.root_length;
        header.metadata_length = 0;
        header.leaf_directories_offset = header.metadata_offset;
        header.leaf_directories_length = 0;
        header.tile_data_offset = header.metadata_offset;
        header.tile_data_length = tile_data.len() as u64;
        header.tile_entries_count = entries.iter().filter(|e| !e.is_leaf()).count() as u64;
        header.addressed_tiles_count = entries.iter().map(|e| u64::from(e.run_length)).sum();
        header.tile_contents_count = entries
            .iter()
            .filter(|e| !e.is_leaf())
            .map(|e| e.offset)
            .collect::<BTreeSet<u64>>()
            .len() as u64;

        let mut out = header.encode().to_vec();
        out.extend_from_slice(&directory);
        out.extend_from_slice(tile_data);
        out
    }

    fn tile(tile_id: u64, offset: u64, length: u32, run_length: u32) -> Entry {
        Entry {
            tile_id,
            offset,
            length,
            run_length,
        }
    }

    fn leafy_archive(leaves: &[Vec<Entry>], pointers: &[usize], tile_data: &[u8]) -> Vec<u8> {
        let gzip = Compression::Gzip;
        let mut bodies = Vec::new();
        let mut offsets = Vec::new();
        let mut at: u64 = 0;
        for leaf in leaves {
            let body = gzip
                .compress(&serialize_entries(leaf).expect("a leaf serializes"))
                .expect("a leaf compresses");
            offsets.push((at, body.len() as u32));
            at += body.len() as u64;
            bodies.push(body);
        }
        let leaf_region_length = at;

        let root: Vec<Entry> = pointers
            .iter()
            .enumerate()
            .map(|(index, &which)| {
                let (offset, length) = offsets[which];
                Entry {
                    tile_id: index as u64,
                    offset,
                    length,
                    run_length: 0,
                }
            })
            .collect();
        let root_body = gzip
            .compress(&serialize_entries(&root).expect("the root serializes"))
            .expect("the root compresses");

        let mut header = Header {
            internal_compression: gzip,
            ..Header::default()
        };
        header.root_offset = HEADER_BYTES as u64;
        header.root_length = root_body.len() as u64;
        header.metadata_offset = header.root_offset + header.root_length;
        header.metadata_length = 0;
        header.leaf_directories_offset = header.metadata_offset;
        header.leaf_directories_length = leaf_region_length;
        header.tile_data_offset = header.leaf_directories_offset + leaf_region_length;
        header.tile_data_length = tile_data.len() as u64;
        header.tile_entries_count = pointers.iter().map(|&w| leaves[w].len() as u64).sum();
        header.addressed_tiles_count = pointers
            .iter()
            .map(|&w| {
                leaves[w]
                    .iter()
                    .map(|e| u64::from(e.run_length))
                    .sum::<u64>()
            })
            .sum();
        header.tile_contents_count = pointers
            .iter()
            .flat_map(|&w| leaves[w].iter().map(|e| e.offset))
            .collect::<BTreeSet<u64>>()
            .len() as u64;

        let mut out = header.encode().to_vec();
        out.extend_from_slice(&root_body);
        for body in &bodies {
            out.extend_from_slice(body);
        }
        out.extend_from_slice(tile_data);
        out
    }

    fn leaf_of(first: u64, count: u64) -> Vec<Entry> {
        (0..count).map(|i| tile(first + i, 0, 1, 1)).collect()
    }

    #[test]
    fn a_hand_built_archive_validates_clean() {
        let entries = [tile(0, 0, 4, 1), tile(1, 4, 4, 2)];
        let report = validate_bytes(&archive(&entries, &[0u8; 8]), &ValidationLimits::default())
            .expect("a slice reads");
        assert_eq!(report.findings, Vec::new());
        assert_eq!(report.tile_entries, 2);
        assert_eq!(report.addressed_tiles, 3);
        assert_eq!(report.tile_contents, Some(2));
        assert_eq!(report.root_entries, 2);
    }

    #[test]
    fn an_entry_past_the_tile_data_is_a_finding() {
        let entries = [tile(0, 0, 64, 1)];
        let report = validate_bytes(&archive(&entries, &[0u8; 8]), &ValidationLimits::default())
            .expect("a slice reads");
        assert!(report.findings.contains(&Finding::EntryOutOfTileData {
            directory: DirectoryRef::Root,
            index: 0,
            offset: 0,
            length: 64,
        }));
    }

    #[test]
    fn an_overlapping_run_is_a_finding() {
        let entries = [tile(0, 0, 4, 5), tile(2, 4, 4, 1)];
        let report = validate_bytes(&archive(&entries, &[0u8; 8]), &ValidationLimits::default())
            .expect("a slice reads");
        assert!(report.findings.contains(&Finding::OverlappingRun {
            directory: DirectoryRef::Root,
            index: 1,
            tile_id: 2,
            previous_run_ends_at: 5,
        }));
    }

    #[test]
    fn the_finding_limit_stops_the_walk_and_says_so() {
        let entries: Vec<Entry> = (0..64).map(|i| tile(i, 4096, 64, 1)).collect();
        let limits = ValidationLimits {
            max_findings: 4,
            ..ValidationLimits::default()
        };
        let report = validate_bytes(&archive(&entries, &[0u8; 8]), &limits).expect("a slice reads");
        assert_eq!(report.findings.len(), 5, "four findings plus the marker");
        assert_eq!(
            report.findings.last(),
            Some(&Finding::FindingLimitReached { limit: 4 })
        );
    }

    #[test]
    fn a_zero_length_archive_is_too_short_rather_than_an_error() {
        let report = validate_bytes(&[], &ValidationLimits::default()).expect("a slice reads");
        assert_eq!(
            report.findings,
            vec![Finding::ArchiveTooShort { size: 0, need: 127 }]
        );
        assert!(report.header.is_none());
    }

    #[test]
    fn a_leaf_reached_by_a_thousand_pointers_is_read_once() {
        let leaves = vec![leaf_of(0, 512)];
        let pointers = vec![0usize; 1000];
        let bytes = leafy_archive(&leaves, &pointers, &[0u8]);

        let report = validate_bytes(&bytes, &ValidationLimits::default()).expect("a slice reads");

        assert_eq!(report.leaves.len(), 1, "one distinct leaf, read once");
        assert_eq!(report.shared_leaf_pointers, 999);
        assert_eq!(
            report.tile_entries, 512,
            "the leaf's entries are counted once, not once per pointer"
        );
        assert!(
            report.directory_bytes < 64 * 1024,
            "the walk inflated {} bytes for a 512-entry leaf",
            report.directory_bytes
        );
        assert!(
            report
                .findings
                .iter()
                .any(|f| matches!(f, Finding::LeafDirectoryRevisited { .. })),
            "a repeat has to be reported, not swallowed: {:?}",
            report.findings
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_leaf_storm_seed_is_bounded_work_at_default_limits() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/fuzz/corpus/fuzz_pmtiles_reader/nocrash-leaf-fanout"
        );
        let bytes = std::fs::read(path).expect("the seed is committed next to the fuzz target");
        assert_eq!(bytes.len(), 21_620, "the seed changed size");

        let limits = ValidationLimits::default().with_max_directory_bytes(16 * 1024 * 1024);
        let report = validate_bytes(&bytes, &limits).expect("a slice reads");

        assert_eq!(report.leaves.len(), 1);
        assert_eq!(report.shared_leaf_pointers, 1_048_576);
        let budget = limits.max_directory_bytes as u64;
        assert!(
            report.directory_bytes <= budget + limits.max_directory_bytes as u64,
            "the walk inflated {} bytes against a {budget} byte budget",
            report.directory_bytes
        );
        assert!(
            report.directory_bytes > 16 * 1024 * 1024,
            "the walk only inflated {} bytes, so it never reached the leaf",
            report.directory_bytes
        );
        assert_eq!(report.tile_entries, 4_194_303);
        assert!(!report.is_valid());
    }

    #[test]
    fn the_total_byte_budget_stops_a_region_full_of_distinct_leaves() {
        let leaves: Vec<Vec<Entry>> = (0..32).map(|i| leaf_of(i * 1000, 256)).collect();
        let pointers: Vec<usize> = (0..32).collect();
        let bytes = leafy_archive(&leaves, &pointers, &[0u8]);

        let budget = 4096;
        let limits = ValidationLimits::default().with_max_total_directory_bytes(budget);
        let report = validate_bytes(&bytes, &limits).expect("a slice reads");

        assert!(
            report
                .findings
                .iter()
                .any(|f| matches!(f, Finding::TotalDirectoryBytesExceeded { .. })),
            "no budget finding in {:?}",
            report.findings
        );
        assert!(
            report.leaves.len() < 32,
            "the budget did not stop anything: {} leaves read",
            report.leaves.len()
        );
        assert!(
            !report.leaves.is_empty(),
            "the budget refused the first leaf too, so it is not a budget"
        );
        assert!(
            report.directory_bytes <= budget + limits.max_directory_bytes as u64,
            "spent {} against a {budget} byte budget",
            report.directory_bytes
        );
    }

    #[test]
    fn the_total_entry_budget_stops_a_region_full_of_distinct_leaves() {
        let leaves: Vec<Vec<Entry>> = (0..32).map(|i| leaf_of(i * 1000, 256)).collect();
        let pointers: Vec<usize> = (0..32).collect();
        let bytes = leafy_archive(&leaves, &pointers, &[0u8]);

        let limits = ValidationLimits::default().with_max_total_entries(1024);
        let report = validate_bytes(&bytes, &limits).expect("a slice reads");

        assert!(
            report
                .findings
                .iter()
                .any(|f| matches!(f, Finding::TotalEntriesExceeded { .. })),
            "no entry budget finding in {:?}",
            report.findings
        );
        assert!(report.leaves.len() < 32);
        assert!(!report.leaves.is_empty());
        assert!(
            report.entries_visited <= 1024 + 256,
            "visited {} entries against a 1024 budget",
            report.entries_visited
        );
    }

    #[test]
    fn an_honest_leafy_archive_never_reaches_a_budget() {
        let leaves: Vec<Vec<Entry>> = (0..64).map(|i| leaf_of(i * 1000, 256)).collect();
        let pointers: Vec<usize> = (0..64).collect();
        let bytes = leafy_archive(&leaves, &pointers, &[0u8]);

        let report = validate_bytes(&bytes, &ValidationLimits::default()).expect("a slice reads");

        assert_eq!(report.findings, Vec::new());
        assert_eq!(report.leaves.len(), 64);
        assert_eq!(report.shared_leaf_pointers, 0);
        assert_eq!(report.tile_entries, 64 * 256);
        assert!(report.directory_bytes > 0);
    }

    #[test]
    fn a_tiny_archive_whose_directories_compress_hugely_still_verifies() {
        let leaves = vec![leaf_of(0, 50_000), leaf_of(1_000_000, 50_000)];
        let bytes = leafy_archive(&leaves, &[0, 1], &[0u8]);

        let report = validate_bytes(&bytes, &ValidationLimits::default()).expect("a slice reads");

        assert_eq!(report.findings, Vec::new());
        assert_eq!(report.leaves.len(), 2);
        let header = report.header.expect("a header decoded");
        let derived =
            (header.root_length + header.leaf_directories_length) * DIRECTORY_INFLATION_ALLOWANCE;
        assert!(
            derived < report.directory_bytes,
            "the derived budget is {derived} and the archive only inflates {}, so the floor \
             is not what this test is measuring",
            report.directory_bytes
        );
    }

    #[test]
    fn every_finding_renders_something_a_person_can_read() {
        let samples = [
            Finding::ArchiveTooShort { size: 0, need: 127 },
            Finding::ArchiveSizeUnknown,
            Finding::BadMagic { found: *b"NOTPMTs" },
            Finding::UnsupportedVersion { found: 2 },
            Finding::SectionOutOfBounds {
                section: Section::Root,
                offset: 999_999,
                length: 35,
                archive_size: 1878,
            },
            Finding::SectionOverflow {
                section: Section::TileData,
                offset: u64::MAX,
                length: 2,
            },
            Finding::DirectoryTooLarge {
                directory: DirectoryRef::Root,
                length: 1 << 40,
                limit: 16,
            },
            Finding::DirectoryUnreadable {
                directory: DirectoryRef::Leaf(3),
                reason: "not gzip".to_owned(),
            },
            Finding::OverlappingRun {
                directory: DirectoryRef::Root,
                index: 1,
                tile_id: 2,
                previous_run_ends_at: 5,
            },
            Finding::EntryOutOfTileData {
                directory: DirectoryRef::Root,
                index: 0,
                offset: 0,
                length: 64,
            },
            Finding::LeafPointerOutOfBounds {
                directory: DirectoryRef::Root,
                index: 0,
                offset: 1,
                length: 2,
            },
            Finding::LeafPointerWithoutLeafSection {
                directory: DirectoryRef::Root,
                index: 0,
            },
            Finding::TooManyLeafDirectories { found: 2, limit: 1 },
            Finding::LeafDepthExceeded {
                directory: DirectoryRef::Leaf(0),
                index: 0,
                limit: 4,
            },
            Finding::EntryCountMismatch {
                counted: 1,
                header: 2,
            },
            Finding::AddressedTilesMismatch {
                counted: 85,
                header: 84,
            },
            Finding::ContentsCountMismatch {
                counted: 63,
                header: 62,
            },
            Finding::LeafDirectoryRevisited {
                directory: DirectoryRef::Root,
                index: 7,
                absolute_offset: 334,
            },
            Finding::TotalDirectoryBytesExceeded {
                directory: DirectoryRef::Leaf(1),
                inflated: 17_000_000,
                budget: 16_777_216,
            },
            Finding::TotalEntriesExceeded {
                directory: DirectoryRef::Leaf(1),
                visited: 5_000_000,
                budget: 4_194_304,
            },
            Finding::FindingLimitReached { limit: 256 },
        ];
        assert_eq!(samples.len(), 21);
        for finding in &samples {
            let text = finding.to_string();
            assert!(!text.is_empty(), "{finding:?} renders as nothing");
            assert!(
                text.len() > 12,
                "{finding:?} renders as {text:?}, which says nothing useful"
            );
        }
    }
}
