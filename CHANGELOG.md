# Changelog

All notable changes to libviprs are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking

- **`PvecConversionOutput` gains `thumbnail_stats`** (`Option<ThumbnailStats>`, behind `pvec-raster-thumbnail`, issue #1993), and the thumbnail PNG is no longer 8-bit RGB: it is greyscale (1, 4 or 8 bits), or an indexed ramp from paper to ink when a style is given. `pvec::thumbnail::ThumbnailError` gains `TooLarge`, `OverBudget` and `Cancelled`. The struct is not `#[non_exhaustive]`, so a struct literal outside this crate no longer compiles.
- **`ConversionReport` gains a public field `rows_dropped`** (`Option<RowsDropped>`, skipped when `None`, issue #1988), and `RowsDropped` is a new public type in `pvec::report`. The struct is not `#[non_exhaustive]`, so a struct literal outside this crate no longer compiles. A sheet that carries a source revision record also gets a different source revision hash than before when its set drops rows, because `keep_rows=0` is now part of the hashed conversion parameters, so its `.pvec` bytes differ.

### Added

- **A PDF page thumbnail, in the same monochrome look, whose cost follows the width asked for** (issue #1993). `pdf::render_page_thumbnail(path, page, &ThumbnailStyle, width_px)` (features `pvec-raster-thumbnail` and `pdfium`) opens the document through PDFium, renders page `page` (1-based, `/Rotate` applied) straight at `width_px` and the height its aspect gives, with the image cache limited and half-tone downsampling, turns the bitmap into coverage (ink on paper, every colour read as its grey) and returns the grey PNG the DWG drawer writes (1, 4 or 8 bits, indexed when a style is given). No full-size bitmap is made, so the bitmap is `4 w h` bytes whatever the page size. `PdfError` gains `ThumbnailZeroWidth` and `ThumbnailTooLarge { width, max }` (a width over 4096 px); a page taller than 4096 px at that width is scaled down to 4096 high, not refused, and the page count no longer goes through a lopdf parse of the whole file. Tests in `tests/pdf_1993_thumbnail.rs`.
- **A DWG or DXF thumbnail is monochrome, and its cost follows the size asked for** (issue #1993). Behind `pvec-raster-thumbnail`, `PvecConversion::thumbnail(width_px)` draws ink on paper (black on white by default, `thumbnail_style(ThumbnailStyle { ink, paper })` changes both) and reads no colour, no plot style table and no plot configuration, whatever the conversion was given. Lineweights still show: the entity's own, else its layer's, else 0.25 mm, and a line thinner than a pixel is drawn one pixel wide at a coverage that falls with its weight, never less than a quarter. The picture is drawn from the geometry the conversion already holds (the artifact is no longer re-read and every curve decoded into one vector), curves are flattened to a quarter of a pixel, a curve under half a pixel across becomes one dot, strokes go to the rasteriser in batches of at most 65,536 segments, the hidden carriers of texts and fills are skipped, a text is a 20 percent box, a hatch is a tint or a solid, and the canvas is checked against the conversion's allocation limit before it is made (`PvecConvertError::AllocationBudget` with stage `thumbnail`; a side over 4096 pixels is `ThumbnailError::TooLarge`). `PvecConversionOutput::thumbnail_stats` says what was drawn. Tests in `tests/pvec_1993_thumbnail.rs`.
- **A DWG pattern hatch carries its pattern lines in the PVEC** (issue #1989). Each pattern hatch written with fills on now has a tiling in the fill paint stream (capability 25): one period of the pattern's line families as uncoloured polylines, a cell whose steps repeat every family and its dashes, a transform that lays the cell on the sheet, and an even-odd assignment on the hatch record. Hatches of the same pattern share one tiling. The hatch record still holds the pattern's name, angle and scale, so a reader that skips stream 25 draws what it drew before. A pattern with no period within 64 cells, or more than 256 lines in a period, gets no tiling and the conversion counts it as `fill_paint.pattern-not-periodic` (a hatch that would need more than the 1,024 tilings the stream holds is counted as `fill_paint.too-many-tilings`). A family made only of gaps draws nothing and no longer stalls the conversion, and hatches whose origins differ by whole cells or rounding noise share a tiling. A dot (a zero dash) is a hairline a hundredth of the line spacing long. `PvecConversionOutput::hatch_patterns` stays, and a plot still reads the families from it. Tests in `tests/pvec_1989_hatch_tiling.rs`.
- **ROMANS and ROMAND text is set in Hershey Roman Simplex and Duplex when the fonts directory has no such file** (issue #1987). A real file in the directory always wins, any other style is untouched, and the plot no longer notes ROMANS.SHX or ROMAND.SHX as substituted. The font data (4435 and 7966 bytes) and the Hershey acknowledgement are in `data/hershey/` and in the package.
- **A DWG thumbnail without the full conversion** (issue #1997). Behind `pvec-raster-thumbnail`, `PvecConversion::convert_thumbnail(width_px)` returns the PNG and its `ThumbnailStats` and skips the writer, the publish and the report, so it creates no file and does not sync. The PNG is byte for byte the one `thumbnail(width_px).convert()` gives; `convert()` is unchanged. Tests in `tests/pvec_1997_thumbnail_only.rs`.
- **A thin line in a DWG thumbnail skips the stroker** (issue #1997). A line under a pixel wide is set into the canvas as a 4 by 4 sample coverage mask instead of going through tiny-skia, and the masks turn into alpha at each batch flush, so the batches composite as before. `ThumbnailStats::hairline_segments` counts the segments drawn this way. The counts, the allocation budget and the typed errors are unchanged, thick lines, fills, text, dots and the supersampled reference still use tiny-skia, and the edge antialiasing differs slightly from the stroker's (tests in `tests/pvec_1993_thumbnail.rs`).

### Fixed

- A sheet converted by a `PvecLayoutSet` with `keep_rows(false)`, and a sheet drawn for a plot, no longer writes its per entity rows and per entity diagnostics into `<artifact>.report.json`. A plot sheet of a real drawing had a 0.79 GB report next to a 3 MB artifact. The file keeps the totals, the summaries and the other diagnostics, and says what it left out in a new optional `rows_dropped` field (issue #1988).

## [0.9.0] - 2026-12-29

### Breaking

- **Stable keys change, and 0.8.0 id maps do not carry over** (issue #1834). Scheme 1 and scheme 2 key bytes differ from 0.8.0 and the scheme numbers stayed 1 and 2, so a map written by 0.8.0 is accepted and none of its keys match: every id retires. The bridge was dropped on purpose (identity is opt-in and it needs a PVec call that is not there). See "Id maps written by 0.8.0 do not carry over" in MIGRATION.md.
- **`InstanceStep` gains a public field `cell`** (`Option<(u32, u32)>`, the row and column of a MINSERT cell). A struct literal outside this crate stops compiling.
- **`PdfPathEntity` gains a public field `oc_groups`**, the optional content group names open around the path.
- **`ConversionReport` gains a field `identity`** (`Option<IdentitySummary>`, skipped when `None`).
- **`PdfTextRun` gains a public field `font`** (`Option<PdfFontIdentity>`, issue #1960): the class, bold, italic, narrow, weight, width and clean base name of the run's font, `None` for a Type3 font or one with no `/BaseFont`. `PdfFontIdentity` and `PdfFontClass` are new and exported from `pvec`. A struct literal outside this crate stops compiling.
- **`pvec::identity::entity_key` takes a `u16` generator** where it took a `u8`, and **`pdf_entity_key` takes `(page, curve, paint, part, twin)`** where it took `(page, curve, duplicate)`.
- **`PdfImageReport` gains two public fields, `text_faces` and `text_font_runs`** (issue #1961), the faces and runs of the text_font stream (capability 32) `pdf_page_to_pvec_report` wrote. The type is `#[non_exhaustive]`, so code outside this crate keeps compiling, but a report compared with one built from `Default` now differs on a page whose text states a font.
- **`TextStyleRef` gains two public fields, `bold` and `italic`** (issue #1962), read from the bold and italic bits of the style's TrueType flags. The type is not `#[non_exhaustive]`, so a struct literal outside this crate no longer compiles.
- **`PvecConversionOutput::text_faces` is now filled for every styled text**, also when the conversion was not given a fonts directory (it used to stay empty then), issue #1962.

### Added

- **`IdentityOptions` and `identity_options` on `PvecConversion` and `PdfConversion`**: the previous artifact and map as paths, a path to write the id map to, and `embed` to keep the map in the artifact.
- **`pvec::report::IdentitySummary` and the `identity` block of the report**: lineage, ordinal, carried, changed, retired, allocated, weak and successors, for DWG and PDF. PDF twins count as weak.
- **`pvec::identity::GEN_WIDTH_OUTLINE`, `GEN_VIEWPORT_PIECE`, `GEN_SEGMENT_SPLIT`, `GEN_TEXT_CARRIER` and `GEN_HATCH_LOOP`**: the generator bits a DWG key carries, OR-ed when rules stack.
- **`InstancePath::child_at`**, `child` with a MINSERT cell, and `pvec::writer::identity_summary`.

### Changed

- **The published crate is an allowlist** (issue #1963). `include` names `src/`, `fonts/`, the manifest, `LICENSE`, `README.md` and `CHANGELOG.md`, so tests, fixtures, oracle captures, the fuzz corpus, docs and tooling stay in the repository, and a new directory no longer ships by default. The `[[test]]` and `[[example]]` targets stay in the manifest for the repository; `cargo package` drops them from the published one. `tests/package_allowlist_1963.rs` holds the list and a 12 MiB ceiling on the packaged files.
- **acadrust is the crates.io release `=0.7.0`** (issue #1956), in place of the libviprs/acadrust fork by git at `4b2fea6a` (issue #1954) and of `libviprs-acadrust` `=0.1.0` before that. 0.7.0 has the public `shx` module and the proxy graphic commands the fork was carrying, so the git dependency is gone from `[dependencies]`. It needed three small source changes: the toolset entity classes are behind features that are off, `ShxFont::info` is a method, and a glyph name is bytes. Gate 0 was not rerun on 0.7.0.
- **`PvecLayoutSet::keep_rows(false)` also drops a finished sheet's per entity diagnostics** (issue #1973). It emptied `report.entities` but left every `report.diagnostics` entry of every written sheet in the output until the whole read ended. On a synthetic drawing of 30,000 entities a sheet (half of them unmapped) the peak over 8 sheets was 64.2 MB against 35.5 MB over 2, and 38.3 MB was still held when the set finished. It is now 30.7 MB either way and 34 KB held. Counts, the sheet summary and the report file are unchanged, and the diagnostics that are about the run and not an entity (an xref nothing attaches) stay. `keep_rows(true)` changes nothing. Tests in `tests/pvec_1704_layout_set_rows.rs` and `tests/pvec_1973_layout_set_memory.rs`.
- **The PVec crates are crates.io `=0.2.1`**, the newest release of every one of them. `pvec-scene` stays a git dev-dependency at the v0.2.1 commit, which cargo drops from the published crate. `acadsharp-rs` is a git dependency only in `[workspace.dependencies]`, for the unpublished `libviprs-dwg-acadsharp` crate, so `[dependencies]` has no git source left.

### Fixed

- **An attribute under an INSERT is drawn from its own ATTRIB** (issue #1969, PR #1970). Only the value used to come from the ATTRIB, while the height, position, width factor and justification came from the ATTDEF in the block, so an attribute that was resized or moved after the insert went out at the block's size and place. That is how the headings of a revisions table came out several times too big and ran over each other while the PDF of the same sheet was right. `inserted_attribute` now takes the ATTRIB's height, point, turn and width factor, maps them back into block space with the inverse of the insert's transform, and lays them out from there. It still falls back to the ATTDEF for constant attributes, array inserts, inserts or attributes that are not on the Z axis, a non-positive height and mirrored inserts. Plain TEXT, a style with height 0 and text in a scaled block already converted right and are unchanged. Tests in `tests/pvec_2388_text_size.rs`.
- **An MTEXT is drawn at the height its `\H` codes give** (issue #1969, PR #1972). `display_text` threw the codes away, so `\H0.5x;No.`, `\H2.5;No.` and `{\H0.5x;No.}` came out at the entity's own height. `cad::text::height_factor` reads the codes the way `display_text` scans them: a group closes at its brace, a relative code multiplies the current height and an absolute one is divided by the entity's. A line with two sizes still gets one record, so it takes the size most of its visible characters have. A table cell goes through the same path, since its text comes from the `*T` block's MTEXTs. Multi-leader text has the same gap and is not touched here, and an MTEXT still does not take its style's width factor. Tests in `tests/pvec_2388_second_cause.rs` and `tests/pvec_2388_exact_heading.rs`.

## [0.8.0] - 2026-12-19

0.7.0 was never published to crates.io (the newest release there is 0.6.1), so 0.8.0 carries everything 0.7.0 held as well.

### Breaking

- **The `dwg-acadsharp` feature and `cad::acadsharp` are gone from libviprs; the experimental ACadSharp provider is the `libviprs-dwg-acadsharp` crate** (issue #1826, part of #1819). `acadsharp-rs` is a git dependency whose build script links a NativeAOT archive, so it can't go to crates.io, and while libviprs named it libviprs couldn't either. The provider moved, unchanged, to `crates/libviprs-dwg-acadsharp`, a `publish = false` member of this workspace that implements the public `cad::CadDecoder` trait, so `libviprs::cad::acadsharp::{AcadSharpDecoder, ProviderLimits, SUPPORTED_DWG_VERSIONS, is_supported_version}` are now `libviprs_dwg_acadsharp::...` under the same names. `ProviderKind::AcadSharp` is gone with it: `decoder_for` and `default_decoder` only build acadrust, and a caller that wants ACadSharp builds `AcadSharpDecoder::new()` (with `with_limits(ProviderLimits::hardened())` where it used to pass `hardened`) and hands it to `convert` like any decoder. The native DWG lane runs the moved tests with `cargo test -p libviprs-dwg-acadsharp`. See "The ACadSharp provider is a crate of its own" in MIGRATION.md.

- **`PmTilesError::UnsupportedTileFormat` names the format as text** (issue #1853, PR #1872). The `format` field is a `&'static str` (`"raw"`) where it was a `sink::TileFormat`, so the PMTiles error type no longer reaches into the sink layer, and the message reads "raw has no PMTiles tile type". A match that names the field with a `TileFormat` stops compiling. See "`PmTilesError::UnsupportedTileFormat` names the format as text" in MIGRATION.md.

- **The PMTiles constructors lose the `try_` prefix** (issue #1853, PR #1881). Same signatures, new names: `Reader::try_open` and `Reader::try_new` are `Reader::open` and `Reader::new`, `Writer::try_new` is `Writer::new`, `FileRangeReader::try_open` and `FileRangeReader::try_from_file` are `FileRangeReader::open` and `FileRangeReader::from_file`, `Header::try_decode` is `Header::decode`, `TileType::try_from_tile_format` is `TileType::from_tile_format` and `Metadata::try_from_json` is `Metadata::from_json`. Nothing infallible sat next to any of them, so the prefix said nothing. The 0.6.1 crate has the old names, so this one hits a caller coming from crates.io.

- **`ValidationLimits::default().max_directory_bytes` is 4 MiB, down from 16 MiB** (issue #1853, PR #1881). The validator now shares the reader's `reader::MAX_DIRECTORY_BYTES`, so it no longer passes a directory the reader refuses. `with_max_directory_bytes` puts the old ceiling back.

- **`Writer::add_tile` takes four arguments and hashes the payload itself** (issue #1853, PR #1881). The old five-argument form, where you hand in a digest you already computed, is now `Writer::add_tile_with_hash(z, x, y, bytes, digest)`. A call that passed `content_hash(bytes)` of the same bytes can drop the last argument.

- **`PdfTextRun` and `PdfImagePlacement` gain a field, `text_clipped`** (issue #1844, PR #1868). It is true when the run or the picture was painted under a clip to the shapes of text (`Tr` 4 to 7). Neither type is `#[non_exhaustive]`, so a struct literal of either outside this crate no longer compiles.

- **`PvecConversionOutput` and `PdfConversionOutput` gain a field, `id_map`** (issue #1842). It holds the id map of a conversion that carries an identity, and `None` otherwise. Neither type is `#[non_exhaustive]`, so a struct literal outside this crate no longer compiles (both are only ever returned).

### Added

- **`cad::decode_escapes` is public** (issue #1826). It turns the MIF `\U+XXXX` and `%%c`/`%%d`/`%%p` codes of a DWG text into the characters a person reads, and a provider outside this crate (the ACadSharp one in `libviprs-dwg-acadsharp`) decodes its text with it the same way acadrust does.

- **`EngineEvent` is `Serialize` and `Deserialize` behind the `serde` feature, and `libviprs::wire` is new** (issue #1860, PR #1874). `PixelFormat` and `StripWorkUnit`, which the event carries, derive them too. `wire::JobDescriptor { job_id, plan, config, source }` is the message sent once per job (it carries the whole `PyramidPlan` and `EngineConfig`, and `config.cancel` is skipped), and `wire::TileBatch { job_id, batch_index, tiles }` is the repeated one, which names the plan by `job_id` and carries only `TileCoord`s. Transport, retries and the worker handshake stay out of tree. The default build is unchanged.

- **`pvec::identity` gives a DWG entity or a PDF path a stable key** (issue #1842, PRs #1883 and #1894, part of #1835). `identity::entity_key` makes the scheme 1 key of a DWG entity (viewport, block path, entity handle or its class and layer, generator, part number) and `identity::pdf_entity_key` the scheme 2 key of a PDF path (page, a hash of the curve, a counter for identical curves), as an `EntityKey { bytes, weak }`, with `SCHEME_DWG_HANDLE` and `SCHEME_PDF_CONTENT` naming the two schemes. `pvec::writer::write_geometry_keyed` writes geometry under those keys and returns the artifact with its id map, and takes the previous revision's artifact and map so a key that survives keeps its id. `docs/pvec-dwg-support.md` has the table of what happens to the keys when a drawing is edited.

- **`PvecConversion::identity(previous)`, `PdfConversion::identity(previous)` and `source_revision(label)`** (issue #1842, PR #1883). `identity` takes the bytes of the parent artifact and its id map, or `None` for the first revision, whose lineage seed is the SHA-256 of the source file, and the id map comes back in `id_map` on the output. `source_revision` records a revision label in the artifact (and `identity` turns the record on with an empty label when none is set). A conversion that spills to files carries the identity too, and an identity turns the streamed-leaves path off. When a derived part of a DWG entity is gone and part 0 is still live, the retired key points at part 0 (PR #1896).

- **`pvec::writer::write_geometry_streamed` takes its entities as an iterator of results** (issue #1831). The writer gets each entity as it is produced instead of a collected vector, and it needs `WriteConfig::leaves`. `WriteError` (already `#[non_exhaustive]`) gains `StreamNeedsLeaves`, `Source`, `MissingKey` and `PreviousRevision`.

### Changed

- **`PvecLayoutSet::identity` gives each sheet of a paper-layout run its own identity** (issue #1947). It takes a lookup from a sheet's file name (`plan.02-SHEET_A.pvec`) to the parent artifact and id map of that sheet, or `None` for a sheet with no parent, and each sheet's lineage seed is now the source digest plus its own file name, so two sheets of one drawing never share a lineage. A sheet with a parent stays in the parent's lineage. Setting it turns on the source revision record with an empty label when `source_revision` was not set. The lookup key includes the sheet number (`plan.02-SHEET_A.pvec`), so inserting or reordering a paper layout renames the sheet and it starts a new lineage. Tests in `tests/pvec_1947_layout_set_identity.rs`.

- **A PDF underlay page whose text can't be turned into characters now says so** (issue #1844). Text shown in a font with no usable character map (a composite font with no `ToUnicode`, a Type3 font with no `ToUnicode`, or text shown with no font selected) used to drop out of the plot with no note. The page reader counts those runs in the new public field `PdfVectorPage::texts_not_recovered`, and the underlay says `underlay-content-not-drawn` for the page when it is above zero. `PdfVectorPage` is not `#[non_exhaustive]`, so a struct literal of it outside this crate no longer compiles (the fuzz clip body was the only one in the workspace and now sets it). Tests in `tests/pvec_1844_left_out.rs`, which also pin the notes for soft-masked fills, glyph clips, mesh shadings and function shadings.

- **`pvec::flatten::Flattened` has three new public fields, `distinct_blocks`, `prototype_leaves` and `max_depth`** (issue #1832, E3.3). They say how much the flattener expanded: the block definitions opened, the leaf entities of those definitions counted once, and the deepest nesting. `Flattened` is not `#[non_exhaustive]`, so a struct literal of it outside this crate no longer compiles (nothing in the workspace builds one, and the type is only ever returned). What a conversion writes does not change.

- **The PVec crates come from crates.io at 0.2.0** (issue #1835, part of #1819). The nine crates libviprs builds against are published and pinned `=0.2.0`, the facade by its published name `pvec-facade`. `pvec-scene` stays a git dev-dependency at the v0.2.0 commit, and a `[patch]` sends its PVec dependencies to the registry so one copy of each builds.

- **acadrust comes from crates.io as `libviprs-acadrust` `=0.1.0`** (issue #1819). It is upstream acadrust at `6952c28d` plus one commit, published under our own crate name, so the manifest has no git source for it any more: `acadrust = { package = "libviprs-acadrust", version = "=0.1.0" }`.

- **CI, `tools/Dockerfile.ci` and the README install libpdfium 8212** (the `pdfium-8212` release of libviprs-dep, digests pinned), up from 8085 (issue #1823). The bindings stay on `pdfium_7881`, so `DECLARED_GAP` in `tests/pdfium_abi_and_binary_pins.rs` is now 7881 against 8212. From 8085 to 8212 the public headers change no function, signature or struct and the exported `FPDF_*` set is identical, and `cargo test --features pdfium` passes against the 8212 library on arm64 and x64.

- **A dedupe or checksum resume skips the tiles it already finished** (issue #1859, PR #1892). It used to re-render every finished tile just to rebuild the sink's refs and digests. A seed log (`.libviprs-job.refs`) now sits next to the segment log and grows at each checkpoint, and on resume the sink preloads it, so the encode, the write and the state rebuild are skipped for those tiles (the engine still hands over the rendered tile). A torn, short, corrupt or other-plan log falls back to rendering what it does not cover, and a checkpoint with no log still resumes.

- **With PSLTSCALE set, the shape and text elements of a complex linetype are placed per drawn window** (issue #1848, PR #1885). They used to be placed once in model units, so a viewport's map scale changed their size and spacing. Each window now places its elements with the paper pattern divided by that window's map scale, so the same element plots the same size at 1:2 and 1:4. Text elements take the host's layer and colour, and are dropped where the host's layer is frozen in that window. With PSLTSCALE clear nothing changes.

- **A PDF underlay page draws its `sh` paints, and notes a clip to the shapes of text** (issue #1844, PRs #1886 and #1868). Each `sh` becomes a page-sized fill with the shading as its pattern, in its place in the paint order, under the same clip, band cap, room and work limits as a pattern fill (axial and radial). An `sh` under a soft mask is still only noted. Text or a picture painted under a clip to the shapes of text used to be drawn uncut with no word, and the underlay now says it left that content out.

- **The PVec sink streams the artifact to staging** (issue #1850, PR #1867). `finish_to` used to build the whole artifact as one `Vec` and then write it, so finishing held it twice even with a spilling writer. It hands a buffered staging file to the writer's `finish_to` now, so the artifact is never built in memory, and the staging and spill roots stay empty on every exit path.

- **A conversion that spills and is indexed feeds the writer while it classifies** (issue #1831, PR #1887, and issue #1902). With no sheet frame and no IMAGE entity in the walk, the writer takes each outcome as the producer sends it, so the vector of every classified geometry is never built, and it no longer holds the view list, the string-keyed maps or the report rows behind it. Any other conversion keeps the in-memory path, and the bytes written do not change.

- **PMTiles reader leaf cache hits take a read lock** (issue #1854, PR #1873). The leaf cache was a `Mutex` that every lookup locked exclusively because a hit moved its entry to the front. It is a `RwLock` now, a hit stamps its slot from an atomic tick, and a miss under the write lock drops the oldest stamp when it is over the count or the entry budget. I did not time it, so there is no number here.

- **`Raster::conv` and `try_conv` at `Precision::Integer` on u8 rasters run a fixed-point path** (issue #1901, part of #1857). It accumulates in i32 straight off the u8 rows, and falls back to the old path when the worst-case sum would not fit an i32. The output is the same bytes, pinned by `tests/convolution_1901_fixed_digest.rs`.

- **The published package leaves out test data** (issue #1828, PR #1830). `tests/fixtures`, `conformance/`, `oracle-captures/convolution/`, `web/` and `docs/spikes` are in the `exclude` list, which took the `.crate` from 10.5 MiB to under crates.io's 10 MiB limit. `tests/package_size_1828.rs` holds it.

## [0.7.0] — 2026-12-04

Everything under `pvec` and `pvec_convert`, and the `pvec-*`, `dwg-acadrust`, `dwg-acadsharp` and `jbig2` features, is new since 0.6.1. So the entries under Breaking change types 0.6.1 did not have: code written against the 0.6.1 crate does not hit them, they only matter to code that built against `main` by git revision between the two releases. What a 0.6.1 build does pick up without asking is `dwg-acadrust` as a default feature (see Changed).

### Breaking

- **`Annotation::Text` gains a field, `oblique`** (issue #1790). It carries the slant in radians (0.0 for upright text and for MTEXT), so an SHX run is sheared like the TEXT or ATTDEF it comes from. `Annotation` is `#[non_exhaustive]` but its variants are not, so a downstream provider that builds `Annotation::Text { .. }` with a struct literal, or matches it without `..`, stops compiling until it adds `oblique: 0.0` (or the entity's oblique angle). See "`Annotation::Text` gains `oblique`" in MIGRATION.md.
- **`WriteConfig` gains a field, `producer_version`** (issue #1805). `WriteConfig` is not `#[non_exhaustive]`, so a downstream struct literal of it stops compiling until it adds `producer_version: None`, which records this crate's version in the manifest as before. The field and its builder twin `PvecConversion::producer_version` are `#[doc(hidden)]`: they exist so `tests/pvec_gate_determinism.rs` can pin the version it writes, and a version bump no longer moves the 56 artifact digests of `determinism.baseline` (re-blessed once for the pin, report digests unchanged). See "`WriteConfig` gains `producer_version`" in MIGRATION.md.

- **The PDF page reader's records gain fields** (issue #1742). `PdfPathEntity` (`pattern_unread`), `PdfTextRun` and `PdfImagePlacement` (`paint_order`) and `PdfFormClip` (`first_paint_order`, `end_paint_order`) are not `#[non_exhaustive]`, so code that builds or destructures them by hand has to name the new fields. See "The PDF page reader's records gain fields" in MIGRATION.md.

- **`Annotation::Fill` gains a field, `pattern_lines`, and `PvecConversionOutput` gains `hatch_patterns`** (issue #1670). `Annotation` is `#[non_exhaustive]` but its variants are not, on purpose (see MIGRATION.md): a downstream provider that builds `Annotation::Fill { .. }` with a struct literal, or matches it exhaustively, stops compiling until it adds `pattern_lines: vec![]` (or the pattern's lines), and a struct literal of `PvecConversionOutput` needs `hatch_patterns`. Nothing else about either type changed. See "`Annotation::Fill` gains `pattern_lines`" in MIGRATION.md.

### Added

- **A PDF underlay page plots its shading and tiling fills** (part of #1742). An axial or radial shading pattern fill is drawn as bands of flat colour, at most 64 a fill, and a tiling pattern fill as its cell repeated over the fill, at most 4096 tiles, through the same shade and clip as any other fill and counted against the 20,000 fills and text runs of an underlay, with a budget on the cutting for each page. A fill over a cap, a radial shading whose circles are not nested, a shading painted with `sh`, function and mesh shadings, tiling cells that show text or a picture and soft-masked fills set `underlay-content-not-drawn <file>`. A fill with a pattern that is not read is left out with the note. The shading fills of one underlay also share 4096 bands, the circles of a radial shading take only as many sides as their size on the page needs, and a fill over that budget is left out with the note. Tests in `tests/pvec_1742_pattern_fills.rs`, fixture `underlay-page-005.pdf`.
- **A PDF underlay plots its page's fills, text and pictures, not only its strokes** (issue #1806, part of #1742). With `underlays(dir)`, a filled path is drawn as a solid fill in its own colour (even-odd whatever the page's rule, a Bezier cut into 12 chords), a run of text as text fitted to the run's baseline at its cap height in the plot's own face (not the PDF's font), and a picture as a placed raster. Each goes through the entity's monochrome, contrast and fade (a picture pixel by pixel), its transform and its clip, on a sheet and in model space through a viewport. Fills and text follow the `fills` and `texts` switches, so a plain `PvecConversion`, which has them off, still says `underlay-content-not-drawn <file>` for them. A convex clip cuts a fill; any other clip, or an inverted one, keeps a fill it does not touch and leaves out one it cuts. A picture is cut by the clip pixel by pixel. Still left out, with the same note: soft-masked fills, pictures the image bake refuses, and anything over the caps of one underlay (20,000 fills and text runs together, the runs of text keeping their room when texts are on, 64 pictures, 16 Mpx a picture and 64 Mpx for all the pictures of a page). Tests in `tests/pvec_1806_underlay_fills.rs`, fixture `underlay-page-003.pdf`.
- **The PDF page reader says more about patterns and paint order** (part of #1742). `PdfPathEntity::pattern_unread` marks a fill whose pattern is selected and not read, `PdfTextRun::paint_order` and `PdfImagePlacement::paint_order` order text runs and pictures against each other, and `PdfFormClip::first_paint_order` and `end_paint_order` say which of them a form's box holds. Tests in `tests/pvec_1742_reader_flags.rs`.
- **A DWG's GEODATA is the PVEC georeference** (issue #1785, part of #1742). A model-space conversion with no caller calibration reads the drawing's GEODATA (the one on model space, when there are several) and writes a declared georeference: an affine from the design point, the reference point, the direction of grid north and the metres a drawing unit stands for, with the CRS id from the EPSG alias of the MapGuide definition (or a WKT1 definition), and a scale claim from it. A GEODATA it cannot place (geographic coordinates, an unknown coordinate type, a CRS not in metres, sea level correction, a scale method other than none or user specified, no CRS id, a zero north direction) writes nothing and says `geodata-not-applied <reason>` in `PvecConversionOutput::notes`; a paper sheet says `geodata-not-applied paper-sheet` in its notes. New provider hook `DwgProvider::geodata` (default: none) with `GeodataFact`. Tests in `tests/pvec_1785_geodata.rs`; the owner's drawing is read from `LIBVIPRS_GEOMAP_DWG` and never committed.
- **A SHAPE and the text and shape elements of a complex linetype are plotted** (issue #1751). `PdfPlot::fonts(dir)` and `PvecConversion::fonts(dir)` name the directory the compiled shape files are looked up in (the lookup of #1746). A SHAPE is stroked from the shape its style names, at its size, width factor, oblique angle and rotation. A complex linetype puts each text and shape element along the pattern where the table lists it, at its offset, scale and rotation (from the line, or absolute, or upright), times the entity's linetype scale and the header's, on lines, arcs, circles and polylines (a polyline with PLINEGEN off starts the pattern on each side). A shape file that is not in the directory is the note `shape-file-not-found <file>` for a SHAPE and `linetype-shape-not-drawn <linetype>` for a linetype, which then keeps its dashes; `shape-not-in-file <file> <number>` says a file lacks the shape. A text or shape element no longer draws a dot in the dash pattern. New provider hooks `DwgProvider::shape_fact` and `DwgProvider::complex_linetype` (defaults: none), with `ShapeFact`, `ComplexLinetype`, `LinetypeSymbol` and `SymbolContent`. The acadrust pin moves to the SHX reader. Tests in `tests/pvec_1751_shapes.rs`.
- **A sheet plots in the drawing's draw order** (issue #1747). The DWG sheet conversion writes the paint order stream (capability 23) from ACAD_SORTENTS, with INSERTs in place and what a viewport shows at the viewport's place, and the PDF plot follows it, so a later entity covers an earlier one. An artifact without stream 23 plots as before. New provider hook `DwgProvider::sort_handles` (default: handle order). Tests in `tests/pvec_1747_draw_order.rs`.
- **Xrefs in a plot, found from a directory** (issue #1741). `PvecConversion::xrefs(dir)` and `PdfPlot::xrefs(dir)` find each xref file under `dir` (its stored relative path first, then its file name, never outside `dir`), and `xref(name, source)` still wins for a name mapped by hand. An unloaded xref, an overlay nested under an attachment, a cycle, a nesting past the depth limit and a missing file are notes (`xref-unloaded`, `xref-overlay-skipped`, `xref-cycle`, `xref-too-deep`, `xref-not-found <path>`), at most 256 drawings are opened, each charged to the allocation budget first, and VISRETAIN decides whose layer row wins. An INSERT's XCLIP boundary cuts its block (any block, not only an xref), XCLIPFRAME 1 draws the boundary, and front and back planes are `xclip-planes-ignored`.
- **Wipeouts, text masks and a hatch's background colour** (issues #1743, #1763). A WIPEOUT blanks what is under it in the paper colour, in draw order, and its frame follows WIPEOUTFRAME (0 and 2 draw none; read once, from the lowest handle when a drawing has two, #1792). An MTEXT background fill gets a box behind its text, a rebuilt dimension gets one from DIMTFILL, and a pattern hatch with HATCHBACKGROUNDCOLOR gets a solid fill of that colour under its pattern. A monochrome plot makes them all white. In a PVEC the paper-coloured records are named in a `background_fill` stream (capability 27, issue #1777), so a reader that skips it draws what it drew before.
- **Tables, WMF previews and proxy graphics are drawn** (issues #1748, #1749, #1766). An ACAD_TABLE plots as an INSERT of its `*T` block (`table-block-missing` when that block is gone, `table-data-link <file>` for a linked table, whose spreadsheet is never opened). A WMF OLE preview is played by `pvec::wmf`, beside the EMF player and under the same caps. A custom object (an AEC wall, an RTEXT, any proxy entity) is drawn from the graphics it saved, through acadrust's checked decoder, with `proxy-graphics-box-only`, `proxy-graphics-missing` and `proxy-graphics-record-skipped` notes. 3D bodies and shaded viewports say `solid-not-drawn <class>` and `viewport-shadeplot-not-applied <layout>` on both the PDF and the PVEC path. The acadrust pin moves for the new proxy records.
- **Hyperlinks in the PDF plot and in the PVEC** (issues #1750, #1776). A drawing's PE_URL links become a `/Link` with a `/URI` action over each linked entity's box on the page, and an `entity_link` record (capability 28) in a PVEC. Only `http`, `https` and `mailto` are kept, a relative link is joined to HYPERLINKBASE only when that is http(s), anything else is `hyperlink-refused <reason>`, an address is at most 2048 bytes and a page keeps 10,000 links (`hyperlinks-capped <n>` for the rest). `hyperlinks(false)` turns them off; the default is under Changed.
- **Text in the font its style names** (issue #1744). `PdfPlot::fonts(dir)` and `PvecConversion::fonts(dir)` look fonts up the way images are looked up. An SHX font is drawn as strokes, a missing one falls back to `simplex.shx` from the same directory or the built-in face with `font-substituted <name>`, a big font covers the characters the primary font lacks (`big-font-not-found <name>` when it is missing), and a TrueType face a style names is embedded whole. A font file that is there and bad stops the plot before the PDF is written. An SHX is held to one 8 MiB cap as a font and as a shape file (#1793). `references()` lists the font files, and a PMP named in a PC3 says `pmp-not-read <name>`.
- **`PdfPlot::all_layers`, a bounded loader for plot files, and stored plot directories** (issues #1738, #1774). `all_layers(true)` plots every layer on, thawed and printing, xref layers included. `PlotImageBudget::load` holds an image file to a size, format and pixel cap, with totals for the run. `PlotDefaultFile` (`#[non_exhaustive]`) stores the images, xrefs, underlays and fonts directories as checked absolute paths and checks them again on every load.
- **An underlay keeps its page's colours, and its settings and limits apply** (issues #1784, #1795). An underlay stroke keeps the colour the PDF gives it, and contrast, fade and monochrome move it from there. A PDF with optional content says `underlay-layers-not-applied <file>` and draws every layer, a point cloud says `pointcloud-not-drawn <file>`, a coordination model `coordination-model-not-drawn <file>`, and a file over 256 MiB, the 65th underlay of a drawing or more than 1 GiB in all says `underlay-over-limits <file>` and draws nothing.
- **The IMAGE frame follows IMAGEFRAME** (issue #1794). At 1 the picture's outline (its clip boundary when it has one) is stroked in the entity's style. At 0 and 2 nothing is added, and neither is anything for a drawing with no RASTERVARIABLES object.
- **A complex linetype's elements follow an ellipse and a spline** (issue #1791). A flat ellipse or elliptical arc and a non-periodic B-spline now carry the pattern's shapes and text. A tilted ellipse, a periodic spline or bad knots keep `linetype-shape-not-drawn`.
- **`JBIG2Decode` behind the `jbig2` feature** (issues #1365, #1495). A JBIG2 image in a PDF is decoded through `hayro-jbig2` 0.4 in strict mode, embedded organisation with globals, with the page size checked and the region segments pre-scanned before decoding (#1493) and the globals stream inflated under a cap taken from the image size (#1492). The feature is off by default: the decoder can still use gigabytes or not return on a hostile file, so don't turn it on for untrusted PDFs (#1494).

- **An OLE2FRAME is drawn from the preview it carries** (issue #1705). `PvecConversion::ole_previews(bool)` and `PdfPlot::ole_previews(bool)` (off by default) draw an embedded object (an Excel table, say) from the picture the drawing cached for it, at the frame's corners. An enhanced metafile is played as vectors by `pvec::emf::play`, a bounded player for the 22 record types of such a table: lines become polylines, a pattern `BitBlt` or `Rectangle` a solid cell and `ExtTextOutW` a text run, so a plot gets fills and text and no picture. A raster or DIB preview is placed like an IMAGE (#1667) with the same pixel and count limits, and an uncompressed 8, 24 or 32 bit DIB is read by a small decoder here. A preview over 8 MiB, over 200000 records or 4096 shapes, or with a malformed record is a typed `EmfRefusal` and the frame draws nothing. A frame says what became of it on its row (`OLE2FRAME: drawn from its EMF preview`, `placed as a raster`, `not drawn, <why>`), a record type the player does not know is counted in a note, a Windows metafile is not played and a frame with no preview is a row and not an error. New provider hook `DwgProvider::ole_frame` with `OleFrame` and `OlePreview`. See `docs/pvec-dwg-support.md`.
- **`PdfPlot` draws the page a plotter draws** (issue #1670). New builder options: `limits(SourceLimits)`, `texts(bool)`, `fills(bool)`, `images(dir)` (the #1667 builder), `embedded_font(bool)` (on by default) and `hairline_below(mm)` (off by default: a stroke under that width is the thinnest line, `0 w`, as the owner's plotted PDF has for every line though its table gives ACI 7 0.10 mm), and `convert()`, which reads the unit from the drawing where `convert_with` asks for it. The page now has native Bezier paths for circles, arcs, ellipses and splines, dashes and phase from the linetype, round joins, solid fills in the hatch's own colour (the plot style table's colour and screening for its ACI, thinned by its transparency, and also stroked at `0 w` in that colour), pattern hatches drawn as their own lines cut to the boundary (a family of more than 20000 lines, a hatch of more than 250000 strokes or 60 million line-against-edge tests is filled instead and the plot's notes say `hatch-too-dense`), placed images as image XObjects, fills behind a viewport (cut to its edge when they cross it), text as text sized so a capital stands one text height, and Flate on every stream. A plot writes only to names it makes itself beside the destination (a scratch directory `.<stem>.work-<pid>-<n>`, and a temporary file renamed over the destination once the whole PDF is written, so a failed plot leaves an existing file alone), refuses a page that is not finite or is over the PDF limit of 14400 points with the new `PvecConvertError::PageRefused` (`PAGE_REFUSED`), and polls the cancel token and deadline while it draws a page, with a cap of 2 million strokes for the pattern hatches of one page. A layout rotated a quarter turn is a portrait box with `/Rotate 270` or `90`. `PvecConversion::project_plan(bool)` (off by default, on for a plot) draws a LINE whose ends are at different heights as the segment it covers from above, where a conversion refuses it as `geometry-3d`.
- **`PatternLine`, `PlacedPatternLine`, `PatternMap` and `PvecConversionOutput::hatch_patterns`** (issue #1670). The DWG hatch carries its pattern's own line definitions, which PVEC's hatch stream (name, angle and scale) does not. `pvec::PatternLine` is what a provider reads (angle, base point, offset between lines, dashes); `pvec::components::PlacedPatternLine` is the same placed in the artifact's space, and `PatternMap` maps the index of a hatch's first boundary entity in the artifact to its lines. They come back beside the artifact in `PvecConversionOutput::hatch_patterns` (empty without `fills(true)` and the component streams); no file format changed.
- **A bundled face for the text of a plot** (issue #1670). The crate's licence is now `MIT AND OFL-1.1` for it. `PdfPlot` embeds `fonts/LibviprsLatin-Regular.ttf`, a 16,472 byte Latin subset of Liberation Sans Regular 2.1.5 (SIL Open Font License 1.1, renamed because the licence reserves the name; the licence text is `fonts/LIBERATION-OFL.txt`, in the package). Its advance widths are Arial's, so a label takes the room it takes in a plotted PDF, and the text is selectable. A text record does not carry the face the drawing named, so every text uses it; `embedded_font(false)` goes back to the standard Helvetica.
- **`tools/plot_recall.py`** (issue #1670): ink recall and precision of a plotted PDF against a reference, page by page, at a chosen dpi and pixel tolerance (the plot work's gate is 150 dpi and 3 px). The owner-only tests in `tests/pvec_1670_owner_layouts.rs` run it when `LIBVIPRS_OWNER_PLOT_DIR` is set and assert a median of at least 93 percent with the default rules and 95 percent with the owner knob, which draws the no-plot layers the plotted PDF names.

- **A plot with no plot style table is monochrome, and the default pair can be written and stored** (issue #1670). **Behaviour change:** `PdfPlot` with no `plot_style_table` used to draw each object's own colour and lineweight. It now draws every stroke, text and solid fill black and every stroke 0.25 mm wide (pattern lines and a fill's edge included), a true colour object too, and the notes say `plot-style-default-monochrome`. `PlotStyleTable::identity` is the way back to the objects' own colours and widths, and a table the caller sets wins. `cad::plot_files::default_plot_style()` is that table as a real compressed CTB (255 black entries at lineweight 9) and `default_pc3()` a JSON PC3 for the PDF device on a full bleed A3 page, and both load through `load_plot_style` and `load_pc3` and write back byte for byte. A CTB passed explicitly (the generated one included) draws line strokes, text and solid fills the same as the built-in for every ACI object, but leaves a true colour object in its own colour, as a CTB does, and a fill's edge and pattern hatch lines are 0 w under a table where the built-in makes them 0.25 mm. The classic compressed PC3 (`PIAFILEVERSION_2.0,PC3VER1`) is now a binary kind kept as it is, not `plot-file-unrecognised`. New `cad::plot_defaults` (`dwg-acadrust`): `config_dir` works out the per-user directory from the environment it is handed (`LIBVIPRS_CONFIG_DIR`, XDG, Application Support, APPDATA), and `store`, `load` and `clear` keep a copy of the two files as `plot/default.ctb` and `plot/default.pc3` there. A file is validated going in and on every load (the #1673 caps, no STB, a PC3 with a readable device), written beside its place and renamed, private on unix, never through a symlink, and a stored file that no longer loads is `plot-default-unreadable` rather than a quiet fall back. `PdfPlot` reads none of it, so the caller walks its own precedence. Tests in `tests/pvec_1670_plot_defaults.rs`, `tests/plot_files_1670_defaults.rs` and `tests/plot_defaults_1670.rs`.

- **A plotted sheet can be written as PMTiles** (issue #1676). `PmTilesPlot` (with `pdfium`) plots each paper layout with `PdfPlot`, renders its page with pdfium at 36 to 600 dpi (300 by default) and writes one XYZ pyramid of 256 px PNG tiles per sheet through `PmTilesSink`, as `<stem>.<NN>-<slug>.pmtiles`. Zoom 0 is the one-pixel level, so a 2000 by 1000 px page runs from zoom 0 to 11. `RasterLimits` bounds the page's long side (14 400 pt), its pixels (2^28), the zoom levels (16) and the tiles (100 000), and each is a typed refusal with a stable code (`PLOT_PAGE_TOO_LARGE`, `PLOT_PIXELS`, `PLOT_ZOOM_LEVELS`, `PLOT_TILE_COUNT`, `PLOT_DPI_OUT_OF_RANGE`) checked on every page before the first is rendered. The stem must be a plain file name (`PLOT_STEM`). Cancel and deadline are honoured, and the archives are written under a scratch directory made inside the destination and moved into place when every sheet is done, so a plot that fails writes nothing and leaves an archive of the same name that was already there. Tests in `tests/pvec_1676_pmtiles_plot.rs`.

### Changed

- **`dwg-acadrust` is a default feature** (issue #1484). `default` was empty in 0.6.1 and is `["dwg-acadrust"]` now, so a plain dependency builds the acadrust DWG provider (and, on `wasm32`, `wasm-bindgen` through it). `dwg-acadsharp` stays opt-in. `default-features = false` gets the 0.6.1 footprint back.
- **The PMTiles dedupe window grows as it fills** (issue #1263). The default window and its repeat table start at 16 sets and double as distinct payloads come in, up to the same 8 MiB cap as before, so a small pyramid stops paying for memory it never uses. Under 16384 slots it stays exact. Tests in `tests/pmtiles_bounded_memory.rs`.
- **`zip` moves to 9.x** (issue #1213). The 7.x line stopped resolving, so a fresh resolve of the core failed; it is `zip = "9.0.3"` now. No public signature changed.
- **The provenance stream has a row for every entity written** (issue #1606). It had one per INSERT, against its first curve, so a pick on another member of a block reference found no handle. Block members still carry their outermost INSERT's handle, so the format and the viewport rows are unchanged.
- **Hyperlinks are on by default for a PVEC conversion** (issue #1787). `PvecConversion::new` now starts with hyperlinks on, as `PdfPlot` already did, so a conversion with the component streams writes each linked entity's address as an `entity_link` record (capability 28) and a refused address is a `hyperlink-refused <scheme>` note, with no call needed. **Behaviour change:** a PVEC of a drawing that carries `PE_URL` links gains stream 28 and those notes. `hyperlinks(false)` is the opt-out, on both `PvecConversion` and `PdfPlot`. Tests in `tests/pvec_1787_hyperlinks_default.rs`.

- **A plot's memory budget counts the opened drawing and what the model pass holds, and the pass is held compactly** (issue #1726). `max_allocation_bytes` charged the model pass at a flat 1 KiB a leaf and nothing for the drawing a plot had opened, so a 1.5 GiB budget let a real peak of 2.03 GiB through and a 512 MiB budget refused only after the process held 1.8 GiB. A plot now charges the opened drawing before it opens it (30 bytes for each byte of the file or the bytes, stage `drawing`, no layout) and carries that charge into every later stage; the model pass is charged at what it holds, counted as it is built; and the view pass and the flatten that read model space are bounded by what the opened drawing leaves of the budget, so a budget that cannot hold the model is refused as it is read. The pass keeps each leaf as a small record (a line, an arc, a circle or a polyline in the drawing's plane as its numbers alone, anything else boxed) with the instance path, map, style, class and layer held once and named by index, the view pass's decisions as a sorted table of small rows in place of its entities, and the box as single precision rounded outwards; a leaf is put back together when it is classified, so the pages are byte for byte what they were. **Behaviour change:** a source of more than about a thirtieth of the budget (68 MiB at the default 2 GiB) is now refused up front by `PdfPlot` and `PmTilesPlot`; raise `max_allocation_bytes` or use `SourceLimits::raised()`. Tests in `tests/pvec_1726_plot_budget.rs`.
- **A PDF plot streams its pages to the file and holds one sheet at a time** (issue #1704). `PdfPlot` kept every page's content (and every decoded raster), and left every sheet's artifact and per entity report in its scratch directory until the last sheet, which on a 64 sheet drawing meant 70 GB of scratch and a peak that grew with the page count. It now writes the PDF itself, as the sheets finish: the header and the font first, then per sheet the rasters, the Flate content stream (straight into the file, with an indirect `/Length`) and the page object, and the page tree, catalog, information dictionary, classic cross reference table and trailer at the end. The file is a temporary name beside the destination, synced and renamed over it only when whole, and it goes with the scratch directory on every other way out (error, cancel, deadline). The sheet's artifact and report are removed right after its page is written. A plot's conversion builds no per entity rows (the report it hands back has the counts and the sheet summary, and its `entities` is empty), since nothing in a plot reads them. **The bytes of a plot PDF change once**: lopdf wrote the page tree as object 1 and objects in id order, a streamed file cannot, so objects are numbered in the order they are written. Every page draws the same, and after this the output is a pure function of the drawing and the options (no date, no document id). `PmTilesPlot` plots into that scratch PDF and renders it a page at a time, so it holds one sheet's raster at a time as it did and now also gets the streamed plot. The report side gains public `ReportBuilder::counting()`, a builder that counts rows and keeps none (its report has an empty `entities` and totals with only `encountered`). A file whose objects would start at 10 GB or more is refused, since a classic xref entry holds ten digits. `PvecLayoutSet::keep_rows(false)` drops each written sheet's report rows from its outcome (they stay in the report file beside the artifact) so a set of dozens of sheets does not hold all of them; the default keeps them. Tests in `tests/pvec_1704_plot_memory.rs`, `tests/pvec_1704_plot_stream.rs` and `tests/pvec_1704_layout_set_rows.rs`.
- **A plot takes only the model leaves a viewport shows, and charges `max_allocation_bytes` at every stage** (issues #1713 and #1704). Each sheet of a plot rebuilt the model's view pass and flatten, and every drawn viewport classified every kept model leaf whatever it showed. A plot now builds the model pass once, keyed by the model side of the view profile, and keeps it between its sheets (a sheet with a different key drops it first); the pass holds the flattened leaves, their layers and colours and a conservative box per leaf, and drops the view pass's own rows. Each drawn viewport then takes only the leaves whose box, taken through the viewport's map, meets its window grown by a margin for the stroke, and keeps every leaf without a cheap box (text, hatches, INSERTs, curves off the drawing's plane, a rational spline with a weight that is not positive). This is plot mode only: a published sheet's rows and ids are as they were. The budget is the existing `SourceLimits::max_allocation_bytes`, charged from counts (so the same drawing and budget are refused the same way on every machine) at the model pass (1 KiB per leaf), the leaves a viewport takes (64 bytes each, on top of the pass), the artifact read in `read_page` (256 bytes per entity), each image before it is decoded (width times height times 4) and, in `PmTilesPlot`, the raster before pdfium renders it (width times height times 4, and `PmTilesPlot::source_limits` carries the limits). A refusal is the new `PvecConvertError::AllocationBudget` with the stable code `LIMIT_ALLOCATION_BYTES`, naming the stage and the layout. `PdfPlot` and `PmTilesPlot` fail whole and leave an existing output alone, and `PvecLayoutSet` records the sheet as failed and goes on. Tests in `tests/pvec_1713_plot_cull.rs` and `tests/pvec_1713_pmtiles_limits.rs`.

### Fixed

- **A DWG IMAGE bigger than a tile plots whole** (issue #1736). The plot took one tile of the full level and stretched it, so a logo over 256 px came out as its top-left corner, about four times too big. A picture that cannot be placed now says `image-not-placed <file>` or `ole-preview-not-drawn` in the plot's notes instead of only on a row the plot does not keep.
- **`pdf_page_to_pvec` keeps a white fill with alpha under 255** (issue #1613). Only a fully opaque white fill is dropped now, so a half white wash over a raster reaches the PVec.
- **`pdf_page_to_pvec` keeps a stroke that lies on a rectangular clip edge** (issue #1618). The PDF's numbers land a hair outside the clip, so a border on the edge was dropped. The clip is grown by 1e-4 source units and the ends are pulled back onto the edge.
- **An STB plot keeps its mask and hatch background colours** (issue #1740). An MTEXT background mask and a pattern hatch's background colour came out paper white on a plot with an STB table, because I treated "no table to apply" as "monochrome". Only a monochrome plot whitens them now. **Behaviour change:** a PVEC conversion with no plot style table keeps both colours too, since it keeps its strokes' colours, and a coloured mask there is no longer marked as the background. Tests in `tests/pvec_1740_stb_mask_colour.rs`.

- **A PDF underlay page is cut by its own clip paths** (part of #1742). Content a clip on the page hides was plotted in full. A clip path now cuts strokes exactly under its winding rule, cuts a fill when it is one convex ring (any other clip keeps or drops a fill, or leaves out one it goes through), and a form's `/BBox` cuts the form's strokes, fills, text and pictures. A run of text that a page clip or the underlay's own clip goes through now keeps the whole characters inside, placed by the plot font's advances fitted to the run, and the plot says `underlay-content-not-drawn <file>`; glyph outlines are not cut. A path painted under a clip to the shapes of text (`Tr` 4 to 7) sets the note too. A picture the page clips away no longer raises that note. Clipping work is capped for each underlay, and what is over the cap is left out with the note. Tests in `tests/pvec_1742_page_clips.rs`, fixture `underlay-page-004.pdf`.
- **A PDF underlay page plots in the order it paints** (part of #1742). Strokes went under every fill, and the fills, text and pictures of a page also covered whatever the drawing painted after the underlay. The page's parts now keep its order at the underlay's place in the draw order, and a fill has no outline of its own. An underlay with more than the 100,000 strokes it may add to a sheet says `underlay-content-not-drawn <file>` for the rest, where it used to drop them quietly. Tests in `tests/pvec_1742_page_order.rs`, fixture `underlay-page-006.pdf`.
- **Every PDF load has a limit in front of it** (part of #1742). lopdf inflates cross reference and object streams with no bound while it loads, so I inflate them first with a stop at 64 MiB a stream and 256 MiB a file, and a file past either is refused. This is hardening and not a guarantee, since it's a second reader in front of lopdf and it bounds only the inflation. `weezl` is a direct dependency now (lopdf already brought it in). Tests in `tests/pvec_1742_pdf_guard.rs`.
- **Saved plot style tables keep their text again** (part of #1742). I moved the acadrust pin to bring back the CTB round trip that got left behind at the #1705 pin move. A table read from a file saves as it was read, and a table that says `aci_table_available=FALSE` is refused as a plot default again. The bench corpus manifest (and the integration contract's pin of it) follows what the generators write at the new pin, and gate 0 is rerun on it.
- **A sheet that holds only pictures no longer plots blank** (part of #1742). A PDF plot of a paper sheet whose only content was an underlay's picture, an IMAGE or an OLE preview came out as an empty page with no note. Tests in `tests/pvec_1742_page_clips.rs`.
- **The streams behind a PDF underlay are decoded under a limit** (part of #1742). A tiling cell and a shading function stream get 1 MiB each, and the optional content scan gets 64 MiB for the whole file where it used to inflate page contents without a bound. Hex and ASCII85 streams are read there too, and a stream that is over its limit or fails its filters is not read instead of being taken as its stored bytes. **Behaviour change:** the layer scan no longer counts spans in LZW streams. Tests in `tests/pvec_1742_bounded_streams.rs`.
- **A map picture is noted** (part of #1742). A drawing that holds a GEOMAPIMAGE now says `geomap-image-not-drawn` on its sheet. The note is per drawing, so it repeats on every sheet. The picture itself is still not drawn: no public layout for it is known and I have no drawing that holds one. It waits for a drawing with a LiveMap image saved in it, and libviprs/acadrust#79 is the place to reopen. Tests in `tests/pvec_1742_geomap_note.rs`.
- **The #1481 output pin is taken with a pinned producer version** (part of #1742), so a version cut no longer moves it. The 0.6.1 to 0.7.0 cut was the only thing behind its red. I also brought the bench corpus manifest (and the integration contract's pin of it) back in line with what the generators write since the #1705 acadrust pin move.
- **A content stream behind `ASCIIHexDecode` is read, not refused** (issue #1811). lopdf 0.36 has no hex decoder, so a page or form XObject whose content stream had `ASCIIHexDecode` (or `AHx`) in its filter chain, alone or in front of `FlateDecode` or `ASCII85Decode`, came back as a refused page. `stream_bytes` now runs each ASCII stage through the reader the image path uses (one hex reader for both, and `A85` and `Fl` are read too), and the last one is held to what is left of the page's content budget: hex stops writing when it gets there, ASCII85 is checked as soon as lopdf has decoded it. A bad hex digit is still a content stream error and never a fall back to the raw text. **Behaviour change:** in the image path a non-empty `/DecodeParms` entry that lands on an `ASCIIHexDecode` or `ASCII85Decode` stage, a lone dictionary next to an array of filters included, is now refused by name (`decode-failed`, and the error names the stage and `/DecodeParms`) where it used to be dropped, so a Flate predictor behind an ASCII stage no longer bakes wrong samples. Content streams already refused it. Tests in `tests/pvec_1811_hex_content_streams.rs` and `tests/pvec_1811_decodeparms_lone_dict.rs`.
- **A PDF image behind an `ASCII85Decode` or `ASCIIHexDecode` stage is baked, not refused** (issue #1732). The image filter chain now reads those two stages around the Flate stage, in the image's own stream and in its `/SMask`, so an AutoCAD site plan whose RGB regions carry a `[/FlateDecode /ASCII85Decode]` soft mask keeps its colour instead of every picture coming back as `unsupported-filter:ASCII85Decode`. ASCII85 goes through lopdf's reader and hex through an own one (lopdf has none), the last ASCII stage is held to the room the image's size allows (ASCII85's `z` grows one character to four bytes, so the stages do not only shrink), and the pixel and stream limits hold as before. A `/Predictor` under an ASCII stage is a refusal. Tests in `tests/pvec_1732_pdf_image_ascii85.rs`.

- **A CCITT image whose `/Rows` is not its `/Height` is decoded** (issue #1734). `/Rows` is a hint (PDF 32000-1, table 11), so `pdf_page_to_pvec` now reads `/Height` scan lines and ignores it, as pdf.js, mupdf and poppler do. AutoCAD writes the width there, which refused the plot tables of its PDFs as `decode-failed`. `/Columns` that is not `/Width` is still `FilterError::Parms`, and a stream with fewer than `/Height` rows is still `ShortOutput`.
- **The library builds with `--no-default-features` again** (issue #1730). `pvec::emf` (#1705) was compiled in every build but needs `pvec-numeric`, which only `pvec-spline` and `pvec-normalized` bring in, so a dependent with `default-features = false` could not build the core. The module is now behind `pvec-normalized`, like the rest of the `pvec` modules that use it. Test in `tests/no_default_features_1730.rs`.
- **`read_page` in the PDF plot takes the plot instead of two of its settings** (issue #1722). It had eight arguments, one over clippy's `too_many_arguments` limit, and the lint only showed with `--features pvec-convert`. The hairline limit and the monochrome flag are now read from the `PdfPlot` it is given, so the signature has seven. No behaviour change.
- **A polyline's own width survives the built-in default plot style** (issue #1723). A `PdfPlot` with no `plot_style_table` drew every stroke at the default's 0.25 mm, which overrode the width a polyline carries (#1718), so a plain plot never showed it and the bulged-width spec of #1717 had to pass an identity table to see it. The default's 0.25 mm is now the lineweight of every stroke in a monochrome plot, not a fixed width at the page writer, so a polyline's constant width, geometry as it is, wins over it, as it does over a table's pen. A polyline of width 0, a line and every other stroke stay at 0.25 mm, and a plot with a table is unchanged. Tests in `tests/pvec_1723_default_width.rs`; the bulged-width spec of #1718 no longer passes an identity table.
- **A plot draws a polyline that has a repeated vertex** (issues #1706 and #1720). The conversion refused the whole LWPOLYLINE or 2D POLYLINE with `coincident-vertices` when two consecutive points were one point to PVec, so every such polyline vanished from a sheet. A plotter skips the zero length side and draws the rest. When the conversion is asked for the plan (`PdfPlot` does), one pass drops each vertex that repeats the one before it (and a closing vertex equal to the first), keeps the bulge of the side that starts at the survivor, and counts the repeats in a warning, then the extraction runs once more; a conversion that is not a plot still refuses the polyline, and one left with fewer than two distinct points is still refused without failing the plot. Amends P-1 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1706_repeated_vertex.rs`.
- **A plot draws a polyline with arc sides** (issue #1717). A polyline with a bulge is one composite curve and PVec's writer refuses a composite (`WRT-08`), so a plot holding only such polylines failed with "PVec's writer refused every curve", one holding more lost the polyline, and a bulged side cut by the sheet edge kept the arc and lost the straight side. `PdfPlot` now asks the conversion to write an LWPOLYLINE or POLYLINE with an arc side one record per side, a line record for each straight side and an arc record for each bulged side, with the entity's style, layer and provenance, the way #1691 already does for a PLINEGEN-off polyline. A polyline written this way draws its pattern anew on each side even with PLINEGEN on (a small break at each vertex beats a dropped polyline). A plain `PvecConversion` still writes the composite whole, so it still refuses it: stored geometry stays strict until PVec takes composite curves. Amends P-8 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1717_arc_sides.rs`.
- **A polyline's width plots as a width** (issue #1718). The converter read no constant, start or end width from a polyline, so a wide polyline plotted as a hairline. `DwgProvider::polyline_widths` (new, defaulting to `None`) reports one start and end width per vertex, with the entity's constant or default width where a vertex gives none, and the acadrust provider reads them from LWPOLYLINE and the 2D POLYLINE. A polyline of one width is stroked at that width in paper millimetres, after the block scale, the plot scale and any viewport's map, even when the layout does not print lineweights. One that tapers, or is wide on some sides only, is drawn as the outline of the polygon it covers, a bulged side following its arc. A width of 0 changes nothing. The outline ring is capped at 1 000 000 points, and a polyline over the cap or with a non-finite point falls back to a stroke at its widest width. The stroke on a bulged side needs the arc sides of #1717. ADR `docs/adr/pvec-print-profile.md`, amendment of #1718.

- **Two clippy lints in `pvec_convert`** (issue #1707). `explicit_counter_loop` in `layouts.rs` (the sheet counter is now a `zip` with `1..`) and `chunks_exact_to_as_chunks` in `dwg_image.rs` (the alpha mask walks `as_chunks_mut::<4>()`). Both showed under `--features pvec-convert`, which the pre-commit hook does not lint. No behaviour changes.
- **The DWG basic extractors use `detmath::hypot` for the planarity length** (issue #1702). #1695 compared a LINE's end Z and an ELLIPSE's major axis Z against a length taken with the libm `hypot`, which differs in the last bit between architectures, and `n_1471_no_geometry_libviprs_computes_goes_through_libm_hypot` caught it on main. Both calls now go through PVec's `detmath::hypot`; the tolerance is 1e-9 of the length, so no conversion changes.

- **Behaviour change: a CTB style's lineweight N now reads entry N - 1 of the table's lineweight list** (issue #1692). The plot style editor's list is "use the object's lineweight" and then the table from its first entry, so a style's number is one more than the index it picks. A conversion read the entry at the number itself, one too far: style 1 lines get thinner (they picked the second entry, now the first), the highest numbers now reach the last entry instead of falling back to the object's lineweight, and a table whose list starts at 0.0 now gives the thinnest line for style 1 (a plotter draws it as `0 w`) instead of 0.05 mm. Styles 0 and 255 still keep the object's lineweight, and a number past the list does too. The conversion reads the list itself with the same `apply_factor` rule, so it no longer depends on the acadrust fork's `resolve_lineweight` (acadrust#73); the call can go back to the fork's once it is fixed there. The three #1673 tests that called the fork's function and were ignored are removed, since `tests/pvec_1692_ctb_lineweight.rs` covers the same cases through the conversion.

- **A LINE, ELLIPSE or SPLINE whose Z differs by float noise converts as 2D** (issue #1695). The planarity test compared the two end Z values of a LINE (and an ELLIPSE's major axis Z against 0, and a SPLINE's control point Zs) exactly, so a line whose ends came back as 1.87e-13 and -1.75e-13 was refused as `geometry-3d` and dropped from the sheet, while a line whose ends happened to share the tiny Z converted. Two Z values now count as one plane when they differ by at most 1e-9 of the largest of the entity's plan length (the spline's control point extent), either Z and 1.0, the factor #1660 uses for a viewport's direction. The floor of 1.0 gives a zero length line a tolerance of a billionth of a unit (it is still reported as coincident vertices), and a real out of plane segment, such as 1.0 of Z on a 300 unit line or any rise on a vertical one, keeps the `geometry-3d` refusal. CIRCLE, ARC and the 2D polylines hold one elevation and had nothing to fix.
- **A restarted polyline side keeps its pattern period and centres the pattern** (issue #1699, replacing the stretch of #1694). The stretch was an assumption and the plot's measurement disproves it: a plotted PLINEGEN-off side keeps the linetype's own period (4.6875 mm for a 3.125 mm dash and a 1.5625 mm gap) and its first dash is longer than a full one (3.87 mm), where #1694 grew the period to 4.70 to 4.75 mm and left dashes near the far corner 0.62 to 0.75 mm early. A side of length L now holds n = floor((L + g) / p) whole periods (p the period, g the last gap) and its remainder r = L - (n p - g) is split between the first and the last dash, so both are their own length plus r / 2 and every dash starts exactly p after the one before. PVec's style is one cyclic dash array and a phase per record, and a phase cannot lengthen a dash, so a centred side is written as three records that join end to end: a solid lead of r / 2, the pattern at its own period over n p - g, and a solid tail of r / 2. A side shorter than one pattern, one that is already n p - g, a pattern that does not start on a dash or end on a gap after a dash, a PLINEGEN-on polyline, a LINE and a piece cut at a sheet or viewport edge are left as they were. Amends P-6 and P-8 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1694_pattern_fit.rs` (named `issue_1699_...`).
- **A restarted polyline side's dash pattern is fitted to its length** (issue #1694, superseded by #1699). #1691 restarted the pattern at every vertex but only lined it up at the start of each side, so a side whose length was not a dash plus whole periods reached its corner in a gap, where the plot has a dash and the corner reads as a solid L. Each side of a PLINEGEN-off polyline that the clip left whole now has its pattern stretched so the side ends on a dash: with the first dash d and the period p, a side of length L holds n = floor((L - d) / p) whole periods and every element grows by L / (n p + d), so the shape is kept and the last dash is longer than the first, as on the plot. A side that already is a dash plus whole periods, a side shorter than its first dash, a pattern that does not start on a dash, a PLINEGEN-on polyline, a LINE and a piece cut at a sheet or viewport edge are left as they were. The rule is derived from one plotted measurement (an end dash of about 3.9 mm where a full dash is 3.1 mm), not from a reference. Amends P-6 and P-8 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1694_pattern_fit.rs`.
- **A polyline's dash pattern restarts at every vertex when PLINEGEN is off** (issue #1691). libviprs never read PLINEGEN, so one pattern ran around a whole polyline and left a gap at the corners where the plot has every side start and end with a dash. The provider now reports the entity's own flag (`DwgProvider::polyline_linetype_generation`, bit 128 of an LWPOLYLINE or a 2D POLYLINE, the header's PLINEGEN only for a handle it cannot find, and continuous by default so another provider changes nothing). With it clear and a pattern in force each side of the polyline is written as a record of its own with the entity's style and provenance, so the pattern restarts on it, and arc sides stay arcs. A solid polyline, one with PLINEGEN set and every other entity are unchanged. Amends P-6 and P-8 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1691_plinegen.rs`.
- **A layout's paper image origin moves its sheet on the plot** (issue #1686). The converter placed the paper's lower left at -(margin + plot origin) and left out the layout's paper image origin (DXF groups 148 and 149), so a sheet at 1 : 0.04 with an image origin of (0, -0.0266) sat 0.665 mm higher on its frame than the plotted one (25 mm of paper to the unit). The image origin is in paper-space drawing units, so it now goes to the paper at the plot scale (the layout's or the caller's, in the sheet's unit) and joins the margin and the plot origin: the lower left is at -(margin + plot origin + image origin). A layout with an image origin of (0, 0) is byte-identical. `LayoutPlot` gains `paper_image_origin` and `limits` (the Layout object's minimum and maximum), both read by the acadrust provider; the limits are carried and do not place the sheet on their own, since the image origin is what the plot uses. The sheet report says `position: measured` for a sheet with no margins and no plot origin, and notes `paper-image-origin` when one was applied; a sheet with a margin or a plot origin is still `unmeasured`. **Breaking:** `LayoutPlot` is not `#[non_exhaustive]`, so a struct literal needs the two new fields. Amends P-6 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1686_paper_image_origin.rs`.

- **A header LTSCALE and PSLTSCALE reach the dash patterns** (issue #1685). #1683 left the sheet's own dashes at the plot scale but never read the header, so LTSCALE (the global linetype scale) was applied to nothing and a model-space line seen through a viewport drew its pattern in bare sheet units. The provider now reports the header's global linetype scale and PSLTSCALE (`DwgProvider::global_linetype_scale` and `paper_space_linetype_scaling`, with defaults of 1 and set, so a provider that doesn't read them changes nothing), and the converter multiplies every pattern by LTSCALE, model space included. With PSLTSCALE set a viewport's leaves get the same paper-unit treatment as the sheet's own, so at 1 : 0.04 with LTSCALE 0.5 a pattern of 0.375 plots 4.69 mm, 1.125 plots 14.06 mm and 0.5 plots 6.25 mm whatever the viewport's scale is. With PSLTSCALE clear the pattern is in model units and the viewport's own scale applies to it, which it didn't before. CELTSCALE is not applied a second time: the entity's own linetype scale already holds it. A layout at 1:1 with LTSCALE 1 is unchanged. Amends P-6 and P-8 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1685_header_ltscale.rs`.

- **PDF text in embedded CID TrueType fonts (Identity-H and Identity-V) is read** (issue #1687). A Type0 font whose `/ToUnicode` CMap is stored with no `/Filter` was read as having no map, so a plotted plan whose labels are all in such fonts gave 0 text runs while `pdftotext` read them fine; the CMap is now decoded the way the content streams are (a stored stream as it is, Flate and the ASCII filters inflated within a bound). `/Identity-V` is read like `/Identity-H` and advances down the page, one em a code (`/DW2` and `/W2` are not read, and the vertical position vector is not applied, so a vertical run starts at the text origin). A `/CIDToGIDMap` does not change the text, since codes are CIDs and the map is by CID. A Type0 font with no `/ToUnicode` still shows nothing decodable and stays flagged under `TEXT_CID_NO_TOUNICODE`. A hostile font is a typed refusal: the new `PdfVectorError::FontLimitExceeded { what, limit, observed }` says which of the decoded `/ToUnicode` and `/CIDToGIDMap` bytes (the new `PdfVectorLimits::max_font_bytes`, 16 MiB a page by default), 131 072 CMap entries, a CMap destination of more than 64 UTF-16 units (`cmap destination`), 131 072 `/W` widths or 65 536 glyphs was passed, and the bytes of the strings a CMap builds count against `max_font_bytes` before they are allocated, so one range over every code cannot repeat a long destination. An embedded font program is never read. **Breaking:** `PdfVectorLimits` gains the public field `max_font_bytes`, so a struct literal without `..PdfVectorLimits::default()` stops compiling. Tests in `tests/pvec_1687_cid_truetype_text.rs`.

- **DWG to PVec draws LEADER and MULTILEADER lines and the TOLERANCE frame** (issue #1671). A LEADER is its line through the stored vertices, with a closed arrowhead at the first one when the leader has arrows on (the size is the leader's own, or its dimension style's `DIMASZ` times `DIMSCALE`). A MULTILEADER draws each leader line from its arrow tip to the root's connection point, with an arrowhead of the line's, the context's or the entity's size, whichever is set first. A TOLERANCE draws its frame as one closed rectangle per row about the insertion point, a row being the text height plus the dimension gap above and below, with a divider between cells; cell widths come from the same Helvetica estimate the text stream uses, so they are close and not exact, and a frame off the Z axis is not drawn, like its text. The lines are polylines of the entity's own provenance, style and layer, so the layer rules, the view pass and viewports treat them as the entity, and they come through whether or not `texts` is on. The MULTILEADER and TOLERANCE rows no longer say their lines or frame are not drawn. New provider method `DwgProvider::annotation_lines` (default none). Tests in `tests/pvec_1671_leader_tolerance.rs`.
- **A PDF whose content streams carry `/DecodeParms` converts** (issue #1668). The vector reader refused any `/DecodeParms` on a page or form stream, so a plan whose streams are `/FlateDecode` with `<</Predictor 1>>` stopped on every page. A `null`, an empty dictionary or a `[null ...]` array is now no parameters, and the Flate stage reads `/Predictor` 1, 2 and 10 to 15 (the image decoder's predictor code, now shared). An unknown predictor is refused with a typed error that names it, and so is a parameter on an ASCII stage, an indirect entry or `/DP`. A predictor row longer than the inflated data is refused before anything is allocated, on the image path too, so a hostile `/Columns`, `/Colors` or `/BitsPerComponent` is a `Decode` refusal and no longer an allocation failure.

- **Dash patterns of a layout plotted at a scale other than 1:1 are paper units too** (issue #1683). #1665 drew a sheet's linework at its plot scale but left the line-style stream's dash lengths in drawing units, so the dashed and dash-dot lines of a 1 : 0.04 layout came out with a period of about 0.39 mm where the plot has 4.7 mm, and read as dotted. The sheet's own strokes now carry the plot scale on their linetype scale, so a dash period is paper in the sheet unit, with the entity's and the global linetype scale still applied on top. A plot style table's patterns (millimetres), strokes drawn through a viewport and a layout at 1:1 are unchanged. Amends P-6 and P-8 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1683_dash_plot_scale.rs`.

- **Breaking: a print layout plotted at a scale other than 1:1 draws at full paper size** (issue #1665). A layout's plot scale says how much paper one paper-space drawing unit prints as, and the converter framed the sheet in paper units but left the linework in drawing units, so a Tabloid sheet stored in millimetres at 1 : 0.04 (25 mm a unit) came out as linework 17 units across in the corner of a 431.8 mm frame. The sheet's linework, text heights included, its viewport windows, its extents and a plot window are now drawn at the plot scale, the layout's or the caller's `PlotScale`, so they span the paper in the sheet's unit; lineweights stay paper millimetres. Every layout whose plot scale isn't 1:1 converts to different coordinates, and the sheet report notes `plot-scale-applied`. The calibration record keeps the stored ratio and its metres per unit, which was already written for paper coordinates, so a length measured through it is now right. A layout at 1:1 is byte-identical. Amends P-6 and P-9 of `docs/adr/pvec-print-profile.md`. Tests in `tests/pvec_1665_layout_paper_units.rs`.

- **Breaking: DWG to PVec keeps DIMENSION, MULTILEADER and TOLERANCE text** (issue #1658). A DIMENSION is now reported by the acadrust provider as an INSERT of the anonymous block it names, placed by its insertion point, rotation, scale and normal, so its lines, arrowheads and the value AutoCAD printed (an MTEXT in that block) convert like any block content, through the view pass, the flatten walk and the viewport layer map. Its `DIMENSION_*` row is gone; the rows of its block's LINE, SOLID, MTEXT and POINT entities take its place, and `MTEXT.mapped` counts its text, while `DIMENSION.expanded` in the annotation counts says how many dimensions were expanded (`ViewOutcome::expanded_classes` carries them by class). A dimension inside another dimension's block is not followed (unmapped, with that reason). One whose block is missing has its text rebuilt from the measurement and its style, decimal units and decimal degrees only, with a warning saying so. With `texts(true)`, a MULTILEADER's text and a TOLERANCE's feature control frame text go in the text stream (`MULTILEADER.mapped`, `TOLERANCE.mapped`), the frame's gdt letters read as GD&T symbols and its cells joined with ` | `; their leader lines and frame are drawn since #1671. The raster decoder drops its own dimension walk, since the flatten walk does it now. `AcadrustProvider::dimension_block` is removed. Tests in `tests/pvec_1658_annotation_text.rs`.

- **A plan viewport with float noise in its view direction or twist is drawn** (issue #1660). A DWG stores a viewport's direction as camera minus target, so a plain plan view comes back as (5.8e-11, 0, 251705.56) with a twist of 1.6e-16, and a real sheet could lose its model windows to a `non-plan` or `twist` refusal (and the manifest listed them as refused). The direction now counts as plan when x and y over z are within 1e-9, and the twist when it is within 1e-9 rad of a whole turn (so `2 pi - 1e-15` is zero); a real lean or twist of 1e-6 rad is still refused, and so is a NaN, and so is an infinite lean. The reader still hands over the stored values untouched.

- **Sheet viewports and room detection on real plans** (issue #1610). A viewport whose view target is off the origin is drawn (`paper = centre + s * (model - target - view centre)`) instead of refused with `target`. The plot scale calibration counts drawing units in the drawing's own unit, so inches of model space on a millimetre sheet at 25.4:1 are 0.001 m per paper unit, not 0.001/25.4. The regions step falls back to every straight line that is not a column when no layer or block rule names a wall (the report's `regions.wall_source` says `geometry`), and `PvecConversion::element_rules` takes a layer mapping of its own.

### Added

- **Breaking: plot files load through `cad::plot_files`, and a PC3 fills a layout's page setup** (issue #1673). `load_pc3(bytes)` and `load_plot_style(name, bytes)` hold a PC3, CTB or STB to 1 MiB (8 MiB once a plot style table inflates, announced or actual) and refuse with a `PlotFileError` whose `code()` is one of `plot-file-too-large`, `plot-file-inflated-too-large`, `plot-file-too-deep`, `plot-file-unrecognised`, `plot-file-unreadable`; a binary PC3 used to be kept at any size. `PlotDevice::from_pc3` reads the paper, printable area, `Raster_Limit` and `Font_Capture` (`Pc3::custom(name)` looks one custom setting up), and `PlotSettings::device` takes it: it fills a layout with no paper or no margins and never replaces what the layout says, and the sheet notes `plot-device-paper` and `plot-device-margins` say when it did. Also new: `MAX_PLOT_FILE_BYTES` and `MAX_PLOT_STYLE_INFLATED_BYTES`. **Breaking:** `PlotSettings` gains the public field `device` and is not `#[non_exhaustive]`, so a struct literal without `..PlotSettings::default()` stops compiling. Tests in `tests/plot_files_1673.rs`. The acadrust fork's own `PlotStyleTable::resolve_lineweight` reads a CTB style's lineweight one table entry too far (acadrust#73); a conversion no longer calls it for that (issue #1692), and `tests/plot_style_lineweight_1673.rs` keeps only the cases that name no entry.

- **Error codes, sheet progress and a deadline for plot and layout conversions** (issue #1674). `code()` on `PvecConvertError`, `LayoutSetError`, `SheetSkip`, `LimitError` and `Pc3Error` gives a stable upper snake code (`LIMIT_ENTITIES`, `LAYOUT_NOT_FOUND`, `CANCELLED`, `DEADLINE`...), frozen by a test; a limit is named by its own code. `EngineEvent::ConversionSheetStarted` and `ConversionSheetFinished` (index, total, layout, status, code) are sent by `PvecLayoutSet` and `PdfPlot`. `deadline(Duration)` on `PvecConversion`, `PvecLayoutSet` and `PdfPlot` bounds the wall-clock time and fails with the new `PvecConvertError::Deadline` or `LayoutSetError::Deadline`, leaving the caller's cancel token alone. `PdfPlot` also takes `cancel` and `observer`. **Enum change:** `PvecConvertError`, `LayoutSetError` and `EngineEvent` are `#[non_exhaustive]` and gain variants. Tests in `tests/pvec_1674_codes_progress_deadline.rs`.

- **`check_layer_state` and `LayerStateNotFound`: an unknown layer state is an error** (issue #1675). `check_layer_state(&manifest, &choices)` returns `LayerStateNotFound` (`code()` is `LAYER_STATE_NOT_FOUND`, with the available state names) when the state named in the choices isn't stored in the drawing, instead of silently falling back to the file's layer table. **Public function change:** `apply_choices` no longer fills `LayerVisibility::viewport_overrides` in model mode, because per-viewport overrides belong to sheets.

- **`PvecConversion::images(dir)` places a DWG IMAGE as a raster** (issue #1667). The file the IMAGE's definition names is read from `dir` by its file name (the path the drawing carries is never followed), decoded, and written into the artifact's raster stream at the IMAGE's insertion point, pixel vectors and rotation, cut to its rectangular or polygonal clip, in the same frame as the linework around it, so a logo in a title block shows on the converted sheet. An IMAGE whose file is missing, does not decode or is switched off is not placed and its row says why. Off by default, and then an IMAGE is still only counted (#1328). `DwgProvider::image_frame` is the new provider hook, and `PvecConvertError::Rasters` the new error. Brightness, contrast, fade and the bitonal transparency flag are not carried.

- **`PdfPlot`: print layouts written as the pages of a PDF** (issue #1636). `PdfPlot::new(source, dest)` takes the same view profile, unit and `PlotSettings` a PVec plot does, and `layouts(names)` (matched the way `PvecLayoutSet::layouts` matches, tab order) writes one page per paper layout. The page is the sheet's paper, paper override included (a layout rotated a quarter turn is a portrait box with `/Rotate`, #1670); strokes, fills, text and dashes are drawn as #1670 describes below; the Producer names libviprs. A layout with nothing in its frame is a blank page. `PdfPlotOutput` carries the file, the page count and the sheet report's `notes`. `plot_style_table` applies a CTB the way a PVec conversion does (stroke colour with screening, and width per entity); an STB is reported as `plot-style-stb-unsupported`.

- **A PNG thumbnail of a sheet, for the server** (issue #1629). Behind the `pvec-raster-thumbnail` feature, `PvecConversion::thumbnail(width_px)` also fills `PvecConversionOutput::thumbnail` with an 8-bit RGB PNG: strokes only (no text, no hatch), black one pixel wide on opaque white, y up, the height following the frame's aspect. A paper layout fills the image edge to edge; model space (and a layout without plot settings) gets 2 percent of its longer side as a margin all round. A paper sheet with nothing to stroke gives a blank picture and no artifact. `pvec::thumbnail::thumbnail(artifact, width_px)` draws a published artifact with no margin. A zero width is refused (`PvecConvertError::Thumbnail`).

- **`PvecConversion::plot_style_table` applies a plot style table** (issue #1630). A CTB is applied per ACI colour: the entry's colour replaces the object colour, screening is written as an opaque blend toward white, and the entry's lineweight (with the apply factor) and linetype set the stroke width and dash. Object colour entries, true colours and a grayscale policy keep their own rules. An STB is not applied, and the sheet notes say `plot-style-stb-unsupported`. Without a table the conversion is what it was.

- **Plot settings on a paper sheet** (issue #1628, spec section 6). `PvecConversion::plot_settings` takes a `PlotSettings`: plot area (`PlotArea::Layout` or `Extents`), paper size override, orientation (`Orientation`), fit to paper, plot scale (preset or custom, a `PlotScale` with its own paper unit), the plot offset (it replaces the layout's own plot origin), centre, plot lineweights and paperspace last. Every field is `None` or off by default, which is the layout as it stands, and they only reach a paper sheet whose plot settings the drawing reports. Extents are the sheet's own kept geometry and the rectangles of its drawn viewports, and only plot area Extents uses them: centre is ignored under Layout (`plot-centre-not-applicable`), and fit under Layout fits the layout's own printable area to the new paper. Fit makes the frame the window of the drawing the paper shows, so `sheet.box` is not the paper under fit; the calibration stays the plot scale and the fit ratio is the note `plot-fit-ratio 1:N`. The report's `sheet.notes` say what was applied and `plot-settings-not-applied` when there was nothing to apply it to. Rotation 180 and the Window plot area stay reported, not applied. Amends P-6 and P-9 of `docs/adr/pvec-print-profile.md`.
- **Plot area Window and plotting upside-down** (issue #1632). `PlotArea::Window([x0, y0, x1, y1])` frames the box in the layout's paper units (a layout whose own plot type says window is framed by its own window), and an empty box is refused as `plot-window-empty`. Rotation 2 and 3 turn the sheet's content 180 degrees about the frame's centre, rotation 1 and 3 swap the paper's sides, and the `rotation-not-applied` note is gone.

- **Breaking: A DWG's text in the PVec text stream is as wide as it prints, justified, split into lines, and on the sheets too** (issue #1621). With `annotations(true)`, a TEXT, MTEXT or attribute is no longer squeezed onto an anchor one text height long: the anchor runs from where the printed baseline starts to where it ends, long as the run's printed width, which planviewer scales the glyphs to. The width comes from Helvetica's widths and the style's width factor (the drawing's own face is not read, so it is an estimate, a little wide for SHX). The start is after the TEXT's justification (72 and 73, the alignment point; aligned and fit stretch between their two points) or the MTEXT's attachment point and reference width, and an MTEXT is one record and anchor per printed line, spaced by its line spacing factor. Text is carried under a sheet clip and through viewport windows too, line by line when the line's start is inside the sheet, the viewport's rectangle and its polygon; a line outside is counted under `TEXT.clipped` (`MTEXT.clipped`, `ATTDEF.clipped`), not `.unmapped`. Hatches and SOLIDs are still model space only. `Annotation::Text` has five new fields (`width_factor`, `anchor`, `fit`, `block_width`, `line_spacing`, with `TextAnchorV` for the vertical reference) that acadrust fills, so a provider that builds one by hand needs them, and a struct literal of the variant no longer compiles without them (it is an enum variant, so there is no `..Default`). Tests in `tests/pvec_1621_dwg_text.rs`.

- **PDF optional content: a manifest, and layers that can be forced on or off** (issue #1637). `pvec::pdf_layers::pdf_manifest` lists the pages and the optional content groups of a PDF (default state, View and Print usage, `/Order` path, radio groups, span counts, membership dictionaries, `/Configs` names) with the answer for viewing and for printing, and `apply_pdf_layers` rewrites `/OCProperties /D` from a mode and per-name overrides as an incremental update. The vector conversion now honours the default configuration: hidden `/OC` spans are no longer drawn. A PDF with no `/OCProperties` converts as before.

- **A DWG conversion writes the stroke paint stream** (issue #1638). Each stroke gets a colour instead of the converter just counting the colours it ignored. `LeafPaint` carries it through the view pass, BYLAYER and BYBLOCK resolve through nested inserts on the effective layer (the layer colour is `LayerState::color`), and true colour is written as is. A colourless drawing stays byte-identical, and `colours_ignored` counts only colours that could not be resolved while the paint stream is on (with it off it counts every explicit colour index, as before).

- **A hidden entity is not drawn, and the view pass says so** (issue #1633). The entity invisible flag (DXF group 60) is now a view-profile knob, `entities.invisible`, `exclude` by default and in the print profile (row `entity-invisible`). An entity with the flag set is left out, a hidden INSERT takes its whole block, and each one is reported as `Exclusion::EntityInvisible` under that field (`ENTITY_INVISIBLE`). `ignore` draws them. A provider that cannot report the flag draws everything, as before. The layer stream also names the effective layer of a leaf now (a layer 0 leaf inside an INSERT is on the INSERT's layer), not the leaf's own.

- **The manifest carries the drawing's GUIDs and each layout's plot configuration name** (issue #1635). `ManifestFile` has `fingerprintGuid` and `versionGuid` from the drawing's header (a resaved drawing keeps its fingerprint and changes its version), and `layouts[].plot.configName` is the PC3 from the layout's page setup next to `styleSheet`, with an empty name, `None` and `none_device` counting as no configuration. `DwgProvider` gains `drawing_guids()` and `layout_plot_config(layout)`, both defaulted ("cannot report"), and the acadrust provider answers them. Code that builds a `ManifestPlot` by hand needs the new field.

- **Breaking: `LayerVisibility` has four new public fields, and `Exclusion` and `PolicyReason` a new variant** (issue #1627). `LayerVisibility` gains `overrides`, `state_overrides`, `state_frozen` and `viewport_overrides`, so code that builds one by hand needs them (`..LayerVisibility::default()` where it can). `Exclusion::LayerOverridden` and `PolicyReason::LayerOverridden` (field `layers.overrides`, code `LAYER_HIDDEN`) name an entity a layer override hid, so exhaustive matches need the arm, and `Exclusion::ALL` grows by one.

- **`apply_choices` turns the user's choices into a `ViewProfile`** (issue #1627). `pvec_convert::apply_choices(profile, &manifest, &choices)` applies the text switches, the per-layer overrides, the per-viewport overrides and a chosen layer state to a profile, and hands it back unchanged when nothing was chosen. A user's entry for a layer beats the state's, and a state's Visible never thaws a viewport. A layer a state only freezes is folded in as a frozen flag (`state_frozen`, reason `layers.frozen`) so its text still follows `frozenLayers`. The `layers.overrides` knob is in the profile's knob list and the docs tables. See `docs/pvec-conversion-api.md`.

- **Breaking: `LayerState` has eight new public fields and `DwgProvider` two new methods** (issue #1626). `LayerState` gains colour, linetype, lineweight, transparency, plot style, description and the new-viewport and xref flags, so code that builds one by hand needs them (`..LayerState::default()` does it). `DwgProvider` gains `layer_states()` and `layout_handle(layout)`, both defaulted ("cannot report" and `None`), so existing providers and mocks compile unchanged.

- **`cad_manifest` lists a drawing and `resolve_visibility` decides what shows** (issue #1626, EPIC C of iasbuilt/webapp #1434). `pvec_convert::cad_manifest::<P>(source)` opens the drawing once and returns a `CadManifest` without converting anything: layers with every flag and per-layer counts, layouts in tab order (skipped ones included, with `ManifestPaper` and `ManifestPlot`), each viewport with its frozen list and whether the print would draw, drop or refuse it, and the named layer states with their missing and unlisted layers. `CadChoices` is what the user picks (a layer state, the turn-off-the-rest flag, text switches and per-layer `LayerOverride`s, unknown fields refused), and `resolve_visibility(&manifest, &choices)` is the one place that applies the truth table: file flags, then the chosen state under its mask, then the overrides. Everything is `camelCase` serde, and `XREF_LAYERS` is the only manifest warning code. `LayerOverride` lives in `pvec::view_profile` and is re-exported by `pvec_convert`. See `docs/pvec-conversion-api.md`.

- **`PvecConversion::texts(bool)` and `fills(bool)` split `annotations(bool)`** (issue #1624). `annotations(true)` turned every HATCH and SOLID into a fill along with the text, with no way to ask for text alone. `texts(true)` now carries TEXT, MTEXT and ATTDEF, `fills(true)` carries HATCH and SOLID, and `annotations(on)` stays shorthand for both, so existing callers see no change. A class whose choice is off stays unmapped and its row warns `texts are off` or `fills are off`, and `components.annotations` counts only the classes asked for. `ComponentsSummary` gains `texts` and `fills`, each true only when that choice was on with the line style stream selected, and absent from the JSON otherwise. Code that builds a `ComponentsSummary` by hand needs the two fields.

- **Xref content draws, and the report says which xrefs it could not attach** (issue #1631). `PvecConversion::xref(block_name, source)` hands the converter the drawing an xref block stands for, matched to the host's xref block records by name, and its content is drawn as block content under `XREF|LAYER` names. `XrefSummary` has two new fields, `unattached` (supplied names no xref block carries) and `notes` (`xref-units-differ`), both left out of the JSON when empty, and `DiagnosticCode::XrefNotAttached` (`XREF_NOT_ATTACHED`, a warning) goes with the first. Code that matches `DiagnosticCode` exhaustively needs the new variant, and code that builds an `XrefSummary` by hand needs the two fields.

- **List a drawing's printable paper layouts without converting them** (issue #1622). `pvec_convert::paper_sheets::<P>(source)` gives every paper layout in tab order as a `PaperSheet { layout, tab_order, skip }`, where `skip` is `Empty` or `EmptyAfterView` by the rule `PvecLayoutSet` skips layouts by (now one function both use), and writes nothing. iasbuilt/server uses it to make one plan per print layout when a DWG is uploaded, before any sheet is converted.

- **A block set in a vertical plane is drawn the way a plan sees it** (issue #1609). An INSERT whose normal is not the Z axis used to be skipped as `extrusion-not-applied`. The conversion now places it in 3D (arbitrary axis algorithm, the INSERT's elevation and Z scale, nested INSERTs and MINSERT cells too) and drops z. In a vertical plane each curve is seen edge on, so it is written as the line it covers, in plan coordinates and `SupportedEquivalent` with a warning that says so; in a tilted plane, or below a nested INSERT that turns it back flat, the map is invertible and the curve maps exactly. A curve that is a point from above, and anything that is not a line, arc, circle, ellipse or polyline, is refused as `extrusion-not-applied`, one row per entity. Nothing about the PVec format changes: every map written is still an invertible 2x3. `BlockResolver::projecting(true)` turns it on (the conversion does), the default resolver still skips, and `Flattened::unplaced` lists what had nothing to draw. `BlockRef` has two new fields, `elevation` and `z_scale`, which acadrust fills. On the real plan this takes the 1,268 skipped INSERTs to 12,078 edge-on lines plus 3,882 curves that a nested INSERT puts back in a plane the plan can see (mapped exactly), with nothing refused.

- **Hatch loops with elliptic or spline edges, discs and noisy SOLIDs are carried** (issue #1609). A boundary loop's elliptic arcs and spline edges (B-spline, rational or by fit points) are sampled into short straight spans, and the carriers of every hatch and SOLID are straight polylines (an arc is cut into chords, a corner repeated up to rounding noise is one corner), because PVec's container refuses a ring with arcs in it and a hatch over a refused ring lost its boundary quietly. A disc made of two arcs is a hatch now. A fill whose corners are on one line is not carried and says so in its warnings. A block set in a vertical plane is skipped as `extrusion-not-applied` by the default resolver; the projecting resolver (see the entry above) draws it edge on.
- **`pdf_page_to_pvec` bakes the images by default, and the report says whether it did** (issue #1615). The page's images go into capability 21 at their own resolution, as PAINT.md 6.8 asks, so a viewer can skip the pyramid of the whole page for the pictures. `pdf_page_to_pvec_with(.., false)` keeps the old output, and `pdf_page_to_pvec_report` returns the bytes with the `PdfImageReport`. `PdfImageOptions` gets `max_images`, `max_image_bytes` and `max_image_pixels` (4096, 512 MiB and 2^30 pixels over the page): a page over any of them bakes nothing and `PdfImageReport::not_baked` says `max-images`, `max-image-bytes` or `max-image-pixels`. The images of a page are now baked on up to eight threads (blueprint-mix, 82 strips, went from 48 s to 8 s in release). `PdfImageReport::baked()` is true when every image on the page that can be seen was written (one a clip leaves nothing of does not count), and the JSON report's `pdf` section carries it as `images_baked` (plus `images_not_baked_reason`). A viewer reads `pdf.images_baked`.
- **A plan's text and fills reach PVec's text and hatch streams, and a Z normal with rounding in it is the Z axis** (issue #1609). `PvecConversion::annotations(true)`, with the line style stream selected, carries DWG `TEXT`, `MTEXT`, a visible `ATTDEF`, `HATCH` and `SOLID` (through INSERTs too): a text is a record on a hidden two point anchor, a hatch or SOLID is a record over one hidden closed polyline per boundary loop, solid or by pattern name, angle and scale, in the entity's colour. `DwgProvider::annotation(handle)` (defaulted) is where a provider says what an entity draws. The report's `components.annotations` counts source entities by outcome (`TEXT.mapped`, `HATCH.unmapped`). Off by default. A hatch with an elliptic or spline loop stays unmapped. Separately, an extrusion normal that is the Z axis up to rounding (`1.0000000000000002`, an `x` of `1e-16`) now counts as the Z axis for INSERTs and for the conics and polylines `dwg_basic` reads, so those expand and map instead of coming back `extrusion-not-applied`; a block set in a vertical plane is still skipped by the default resolver, and drawn edge on when `BlockResolver::projecting(true)` is on.
- **`pdf_page_to_pvec` writes the text of the page, and its images when asked** (issue #1578, L6 and L7). Each fill-mode `Tj`, `TJ`, `'` and `"` becomes a text record (capability 1) on a hidden two point anchor that carries the text colour through the stroke paint stream, with its own `pdf-text-anchor` line style next to the `pdf-clip-ring` and `pdf-fill-ring` ones. The text parameters (`Tc`, `Tw`, `Tz`, `TL`, `Tf`, `Ts`) are saved and restored on `q` and `Q`. The strings are decoded through `/ToUnicode`; a Type0 font without one stays omitted, as `docs/pvec-text-policy.md` says. Baking every image used to take minutes on a scanned sheet, so `pdf_page_to_pvec` left the images out; since issue #1615 it bakes them by default (on up to eight threads), and `pdf_page_to_pvec_with(.., false)` gives the output without them. Baked images go into the raster capability, each placed by its CTM. Tests in `tests/pvec_1578_e_text_images.rs` (blueprint-mix) and `tests/pvec_1578_e_text_state.rs` (small pages).
- **Curves are cut at a viewport or the sheet, and polygon clips print** (issue #1565, slice 6 of #1557). Under the print profile a circle, arc, ellipse, spline or bulged polyline that crosses a viewport's edge or the sheet's is split by `pvec::curve_clip` instead of being refused with 508: conics as arcs of their own carrier (`SupportedExact`), splines as sub-ranges of themselves (`SupportedEquivalent`, the parameter tolerance in the piece's row). A viewport clipped to a straight-edged polygon is drawn and cut by the polygon, then the sheet. A rational spline that crosses, a bulged or curved clip boundary (`clip-bulge`, `clip-circle`, ...) and a twisted viewport stay refused.
- **The print profile is held to the gold print-profile probes** (issue #1584, part of #1557). The vendored gold corpus moves to pvec-gold-fixtures a185ad4, which adds seven probes (pvec-gold-fixtures#101): a twisted viewport and a non-plan one (both still refused with `view-not-enabled` until a plotted reference print settles them), a layer frozen in one of two viewports, a hide_plot viewport beside one on a no-plot layer, a no-plot layer in model and paper space, and plot settings in millimetres and in inches. `tests/pvec_1584_print_probes.rs` converts each through `print_profile("Layout1")`, and the gate baselines have their model-space rows. `pvec::drift::live` now leaves out a truth entity marked `space: PAPER`, since a model-space conversion never draws one.
- **`pvec::pdf_page_to_pvec`** (issue #1578, the L4 mapping; L1 to L3 and L5 to L7 are still open). The mapping from a `PdfVectorPage` to PVec bytes that iasbuilt/server main's `convert_pdf` runs since server #336, now in the library behind `pvec-write`: polylines in inches, style 2 for a filled polygon and 1 for a stroke, white fills dropped (a stroked one keeps its outline), rectangular clips applied through `apply_clip_policy`, curves flattened to 16 steps, a 16 by 16 cell grid. The output matches server main's byte for byte on `blueprint-mix.pdf` (producer `iasbuilt-server` 1.0.3), pinned in the tests. It writes through `pvec-container` directly, the one file the API fence lets name it, because the facade's writer carries no style or cell.
- **Model space shows through the viewports of a sheet** (issue #1563, slice 4 of #1557). Under `ViewProfile::print_profile`, each plan-view, untwisted, rectangular viewport maps model space onto the sheet by its similarity (`paper = centre + s * (model - view centre)`, `s = height / view height`), composed onto every leaf's flatten map and cut to the viewport's rectangle by the sheet's clipper; a layer the viewport freezes is dropped inside it, and a model entity seen through two viewports is two entities. A viewport that is off, hidden when plotting or on a no-plot layer draws nothing; a non-plan, perspective, zero-height, twisted, off-target or non-rectangular one is refused with `view-not-enabled` (508); AutoCAD's own paper view is told apart from a window onto the model. `draw_viewports_first` puts what the viewports show under the sheet's own entities, the report's `sheet.viewports` is now one row per viewport with its status and scale, an entity row says which `viewport` it was drawn through, the provenance stream writes kind 2 rows (source handle then viewport handle), and with exactly one viewport onto the model its scale goes in the calibration note. Code that builds a `ComponentSource` or an `EntityRow` by hand needs the new `viewport` field, and `SheetSummary::viewports` (and the report's `sheet.viewports`) changes from a count to the rows, so code or JSON readers that took a number need the list's length.
- **One pvec per paper layout** (issue #1564, slice 5 of #1557). `PvecLayoutSet::new(source, dest_dir)` opens the drawing once and converts every paper layout in tab order under its print profile, each to `<stem>.<NN>-<slug>.pvec` with its report beside it: `NN` is the layout's position among all paper layouts, at least two digits, and the slug keeps `[A-Za-z0-9._-]` and turns the rest into `-`. `.layouts([...])` picks some (an unknown name fails the whole set, nothing written), `.stem(..)` is required for bytes, and `.sheets(|c| ...)` sets each sheet's `PvecConversion` options. A layout with nothing to print is `SheetSkip::Empty`, one whose content is all excluded is `EmptyAfterView`, a sheet that fails is `Failed` and the others go on; `LayoutSetOutput::written()` and `failed()` pick them out. `<stem>.sheets.json` is written last, listing every layout with its file, status, reason and sheet section. A drawing with no paper layout writes nothing, not even the index, and never falls back to model space.
- **A paper layout converts to its sheet** (issue #1562, slice 3 of #1557). `PvecConversion::view_profile(ViewProfile::print_profile(layout))` draws the layout's own block record instead of refusing it: the manifest box is the paper, `paper_width` by `paper_height` in the plot paper unit (inches or millimetres, else the drawing's unit), placed at `-(margin + plot origin)`, a placement nothing has measured yet, so the report says `unmeasured`. Lines and straight polylines are cut exactly at the sheet edge, one entity and one report row per piece; any other curve is kept wholly inside, dropped wholly outside and refused with `view-not-enabled` when it crosses. Entities on a no-plot layer are excluded under `layers.no_plot` (`Exclusion::LayerNoPlot`, counted per layer), each VIEWPORT is `Unsupported` with `view-not-enabled` (`ReasonCode::ViewNotEnabled`) until viewports land, a layout that does not print lineweights writes no widths, and the plot scale is the artifact's calibration record (`PlanScale`, reduced to coprime integers, or rounded with its uncertainty) unless the caller gives one. Without plot settings the frame is the kept geometry's extent and nothing is cut. The report's new optional `sheet` section says all of it. The default rules still refuse a paper layout, and `layers.no_plot = exclude` is applied now rather than refused.
- **Curves cut exactly against a viewport clip** (issue #1567, the geometry half of #1565). `pvec::curve_clip::clip_curve` takes a curve and a clip polygon (a rectangle is its four corners) and returns the pieces inside: circles, arcs and ellipses as arcs of the same carrier over the kept parameter intervals (`SupportedExact`, angles from `detmath::atan2`), lines and polylines as the kept runs, B-splines and Bezier curves as sub-ranges of themselves through PVec's knot insertion (`SupportedEquivalent`, with the parameter tolerance reported), and composites segment by segment. Pieces are kept by an even-odd test at their middle, so polygon clips work the same way. Nothing calls it yet; slice 6 wires it into the viewport path.
- **A DXF converts like a DWG** (issue #1561, part of #1557). The acadrust provider sniffs a DXF beside the DWG version stamp (the binary sentinel, or a text file's first `0`/`SECTION` pair after any `999` comments, exactly as acadrust's reader takes it) and opens it with acadrust's DXF reader, so `probe`, `open`, `PvecConversion` and the acadrust `CadDecoder` take DXF as they take DWG. A sniffed DXF the reader cannot read is an `Open` error; anything else is still `Unrecognised`. Eleven DXF twins of gold fixtures (ten text, one binary) in `tests/fixtures/pvec-dxf` have rows in the classification, view and determinism baselines.
- **The provider hands over what a sheet needs** (issue #1560, slice 2 of #1557). `DwgProvider::layout_plot(id)` (defaulted, `Facet::LayoutPlot`) gives a layout's plot settings as the drawing stores them in a `LayoutPlot`: paper size, units, plot type and window, plot scale, rotation, margins, origin, the CTB name and the print flags. `ViewportEntity` gains its paper rectangle, its own layer, its view (centre, height, target, direction, twist, perspective), `hide_plot` and `non_rectangular_clipping`, and its `clip` is a `ViewportClip`: a circle, ellipse or spline boundary is named by handle instead of coming back as the viewport's rectangle, and a polyline boundary keeps its bulges. `LayerState` gains `plottable`. `viewports()` now lists every viewport with its `id`, 1 included: a DWG does not store the number and the reader gives 1 to the first viewport of a layout's list, which in the gold viewport probes is a window onto the model and was dropped. Nothing is applied yet. Code that builds a `LayerState`, `ViewportEntity` or `ViewportInput` by hand needs the new fields.
- **The print profile is written down and pinned** (issue #1559, slice 1 of #1557). `docs/adr/pvec-print-profile.md` says what a paper layout printed in monochrome means, clause by clause (P-1 to P-9), and `ViewProfile::print_profile(layout)` pins it field by field beside `default_profile()`, which keeps its V1 values. `ViewportClipping::Exact`, `ViewportFreezeRule::Apply` and the `layers.no_plot` knob are new; the default profile carries `layers.no_plot = ignore`, which is what V1-3 already said. Applying the print profile is still refused with `PaperSpaceUnsupported` until the sheet lands (#1562), and `layers.no_plot = exclude`, `layers.frozen_in_viewport = apply` and `viewport_clipping = exact` are refused with `ViewProfileError::RuleNotEnabled` until the slices that apply them land. `docs/adr/pvec-unsupported-policy.md` no longer refuses paper space as a whole. Code that builds a `LayerVisibility` by hand needs the new field.
- **The calibration goes into the artifact** (issue #1552, slice 4 of #1543). PVec's calibration block (pvec#263) is written at conversion: a PDF stores what its page says (the point or plan scale, and the GeoPDF or LGIDict georeference, its `/GCS /WKT` tagged WKT1), a DWG stores the `Calibration` its caller passes to `PvecConversion::calibration` and nothing otherwise. `pvec_convert::recalibrate(path, Option<&Calibration>)` adds, replaces or removes it through PVec's rewrite, which keeps every other block's bytes and checksum and replaces the file atomically; putting back the calibration a conversion wrote gives back its bytes.
- **An LGIDict georeference, where it needs no table** (issue #1548, slice 3 of #1543). `extract_page_paths` reads a page's `/LGIDict` (one or an array, numbers or numeric strings) into `PdfVectorPage::lgidicts` (`PdfLgiDict`: the `/CTM` composed into page space, and the projection's type, datum, zone and hemisphere). When no viewport gave a georeference, `PdfConversion` maps UTM on WGS 84 to `EPSG:326zz` or `EPSG:327zz` as a declared affine; any other projection is reported as `lgidict-not-mapped` and nothing is written. A GeoPDF viewport wins over an LGIDict, and the report says so.
- **A PDF says its own scale and place** (issue #1547, slice 2 of #1543). `extract_page_paths` reads the page's `/VP` viewports into `PdfVectorPage::viewports` (`PdfViewport`, with an `/RL` or `/GEO` `PdfMeasure`, boxes and GeoPDF points in the same post-`/Rotate` page space as the paths) and `/UserUnit` into `user_unit`. `PdfConversion` picks the viewport that covers the page, else the largest, and its output's new `calibration` always has a scale: a `declared_unit` of 0.0254 / 72 m per point, or the plan scale an `/RL` measure states, with its ratio. A `/GEO` measure adds a georeference fitted to its control points (`Georeference::fit`: a similarity from two, least squares from three, with the residual), in (longitude, latitude), named by `/GCS /EPSG` or its `/WKT`; a projected GCS is named by its geographic base from the WKT, and with no WKT it's reported and left out. The report's `pdf.calibration` says which viewport was used and why anything was not. Writing it into the artifact comes with PVec's calibration writer. Code that builds a `PdfVectorPage` or `PdfSummary` by hand needs the new fields.
- **A calibration a caller can describe, and the projective refusal** (issue #1546, slice 1 of #1543). `pvec_convert::Calibration` holds a scale claim (`ScaleClaim`: metres per source unit, its `ScaleProvenance` with the evidence it needs, an optional uncertainty and a note), a georeference (`Georeference`: an affine in PVec's `[a b c d tx ty]` order, the `CrsKind`, the `GeoreferenceMethod`, an authority code or a `CrsDefinition`, the control points and the fit's residual) and the application's own id. `Calibration::new` refuses with a `CalibrationError` anything PVec's calibration block (pvec#263) will refuse, and `Georeference::affine_from_matrix` refuses a 3x3 with a perspective row as `CalibrationError::Projective`. Nothing is written into an artifact yet: that comes with PVec's calibration writer, and a DWG still gets nothing unless a caller supplies one.
- **A painted PDF path says what colour it was filled with** (issue #1544). `PdfPathEntity` gains `fill_colour: [u8; 3]`, the sRGB fill colour in force when the path was painted, taken from the same state the image masks already use, so `q`/`Q` and gray, RGB and CMYK all apply. Black until a colour operator sets it. A converter can now tell a white `re f` over a scan from a grey building fill. Code that builds a `PdfPathEntity` by hand needs the new field.
- **The vector release gate is ready** (issue #1038). `release/vector-gate.json` flips the web and mobile conformance row to met now that the iOS run is recorded beside web and Android, and `release_ready` is true. The raster regression row keeps its caveat: it says the gate script runs the suite, not that a given sha passed.
- **iOS PMTiles conformance harness** (issue #1037). `conformance/ios/` runs the golden archive with the shared black on white style in MapLibre Native iOS 7.0.0 on a simulator, in remote Range mode and as a downloaded `pmtiles://file://` archive, and records the result. `docs/mobile-pmtiles.md` reports the run.
- **The conversion writes the layer, line style and provenance streams** (issue #1525). `PvecConversion::components(StreamSelection)` writes
  any of the three beside the geometry, each on its own and off by default, and the decoded geometry and the manifest box are the same either way. The
  report gets an optional `components` section: the streams written, the rows PVec could not hold keyed `stream.reason`, and the colour
  indices the monochrome profile ignored. It is documented as ignorable, so the schema version does not move. The line style stream
  carries the DWG linetype name.
- **Rooms and corridors from the conversion** (issue #1526). `PvecConversion::regions(Some(RegionConfig))` classifies the walls with the
  default element rules, reads room names off TEXT (`DwgProvider::text_anchor`, defaulted), derives the regions and writes PVec's
  semantic class stream. The report gets an optional `regions` section with the counts, what was dropped by reason and any
  refusal (`regions.node-limit`), and the decoded geometry and the manifest box are the same with the step on and off. A room that runs along a door-gap
  segment is dropped as `derived-boundary`, since those segments are not written as geometry.
- **arm64 benchmark rows and a clean queue-capacity curve** (issues #1064, #1070). `docs/pvec-benchmarks.md` gains the provider, block-recursion, normalization and generation rows from mercury (aarch64, native), carried in `tests/fixtures/pvec_bench_baseline.json` under `aarch64-linux-mercury`, and the queue-capacity sweep taken on an idle host: capacities of 32 and above are flat within 0.5 percent, 16 and below are slower, and the default of 64 stays.
- **Twenty minutes of clean fuzz per conversion target** (issue #1070). `docs/pvec-limits.md` records 20 minutes each on `fuzz_pvec_provider`, `fuzz_pvec_spline`, `fuzz_pvec_clip` and `fuzz_pvec_spool` on arm64 with no crash.
- **The finite-value mutation line of N7.6** (issue #1070). `tests/pvec_normalization_proptest.rs` gains `composition_is_associative_when_a_level_is_not_finite`, which feeds NaN and infinite coefficients to composition and needs both groupings to refuse them or agree. With PVec's `Transform2::new` validation removed in a scratch copy of the pinned rev (nothing in `libviprs/pvec` touched), it goes red; unmutated it is green.
- **3D polylines and 3DFACE edges on the acadrust path, and a reason for every class left out** (issue #1523). The
  sample's 3D polylines and the visible edges of its 3DFACE now cross as lines (`sample_AC1018.dwg` goes from 86 to 94
  lines). POINT, ATTDEF, polyface and polygon meshes, MESH, 3DSOLID, REGION, RAY, XLINE, MLINE, SHAPE, WIPEOUT, IMAGE,
  PDFUNDERLAY and ACAD_TABLE stay out of scope, and each diagnostic now says why after `out of scope:`.
- **Solid hatches, 2D SOLID and the MTEXT anchor on the acadrust path** (issues #1034, #1527). A HATCH with the solid flag
  now reaches the tiles as a filled polygon in a new `fills` layer, with its islands as holes by even-odd (the normal and
  outer styles, outer being AutoCAD's default; the ignore style fills each loop on its own), a 2D SOLID is filled in its visible vertex order, and a patterned hatch stays an outline and
  says so with code 103. `cad::Polygon` gains `Fill` (`with_fill`, `fill`), `cad::Text` gains `TextAnchor` (`with_anchor`,
  `anchor`) and the tiler clips a fill per tile as a ring (`vector::clip::clip_ring_slab`). The `fills` layer and the text
  `anchor` property are declared only by an archive that uses them, so every other archive is byte for byte what it was.
  `black_on_white.style.json` gains a black `fills` layer and reads `anchor` for `text-anchor`. ACadSharp keeps drawing
  outlines, which `docs/vector-entities.md` records as a gap of the experimental provider.
- **A `CadDecoder` over acadrust, so `default_decoder` picks it** (issue #1485). `cad::acadrust::AcadrustDecoder`
  (feature `dwg-acadrust`) reads a drawing through `AcadrustProvider` and the PVec block walk, so INSERTs are expanded
  under the walk's bounds, layer and invisible state is applied, and DIMENSIONs are drawn from their blocks. It crosses
  lines, polylines, arcs, circles, ellipses, splines and text, refuses a curve under an unequal INSERT scale with
  `NON_UNIFORM_BLOCK_SCALE`, and reports every entity class it does not flatten. `vector::convert::default_decoder`
  returns it when `dwg-acadrust` is on (acadrust wins over ACadSharp), and `decoder_for(ProviderKind, hardened)` picks a
  provider by name. The hardened profile refuses an input over 256 MiB before reading it.
- **The report is written straight into its partial file** (issue #1520, a slice of #1481). `ConversionReport::write_json(&mut dyn Write)` writes the bytes `to_json_string` returns without building the string, and `pvec::publish::publish_streamed_with` takes a report writer and hands back the value the producer sealed, so a conversion no longer holds the whole report as one String (or two). `publish_streamed` is unchanged and sits on top of it. A report that fails to serialise or write now surfaces as `PvecConvertError::Publish(PublishError::Io)` and no longer as `PvecConvertError::Report`; the bytes of the report are unchanged.

### Fixed

- **The multi-viewport gold probe draws through the print profile** (issue #1579, follows #1563). The vendored gold corpus moves to pvec-gold-fixtures 133b551, whose viewport probes keep every view target at the origin (pvec-gold-fixtures#102); they used to put it on the view centre, so slice 4 refused all twenty viewports of `paper-space-multi-viewport-001` with `view-not-enabled` (`target`). Each one is now drawn where its authored record puts it, in the DWG and its DXF twin. A viewport whose target really is off the origin is still refused.
- **The viewport path reads each block definition once** (issue #1581). When a drawn viewport freezes a layer, the own layer of every INSERT a model leaf is reached through is looked up, and that lookup read a block definition once per instance path, so a block inserted a thousand times was read a thousand times. It now reads model space once and each block definition once by name; the INSERT layers it finds are the same.
- **Many viewports over a large model space hit the entity limit** (issue #1580). Each drawn viewport of a sheet classifies every kept model leaf once more, and nothing counted the product: the sheet and model space were each checked against `SourceLimits::max_entities` on their own, so a sheet with a hundred viewports could list a hundred times the ceiling. The sheet's items plus the model leaves times the drawn viewports are now checked before anything is listed, and a breach is `PvecConvertError::Flatten(FlattenError::Limit { limit: Limit::Entities, .. })` with the usual `BLOCKS_FAILED` `limit` diagnostic.
- **The determinism and drift baselines are current again** (issue #1573). The sidecar retirement (#1554) dropped the `georeference` line from every report, and the pvec pin at afd2fe6 (`detmath::hypot`) moved the x86_64 bytes and geometry of `general-affine-chain-001` and `nonuniform-scale-rotated-001` to what arm64 already gave, so both gates were red on x86_64. Re-blessed on native x86_64 and arm64; the arm64 override files are gone because both architectures now agree, and `tests/pvec_1471_reproducibility.rs` expects none.
- **The PDF image refusal keys are documented** (issue #1489). `docs/pvec-raster-producer.md` now lists `fully-clipped`, `too-large`, `invalid-placement`, `unsupported-colour-space:<name>` and `pyramid-refused` beside the keys it already named, so a reader of a conversion report can look each one up. A test walks every `PdfImageError` variant and checks its key is in a docs/pvec page.
- **The fill report no longer says a PDF image is not placed** (issue #1490). `FILL_POLICY` reported the PDF image XObject and inline image rows as `image-pdf-xobject-not-placed` and `image-pdf-inline-not-placed`, although `bake_page_images` has written their placements since #1332, so on the mixed blueprint the report said 89 images were not placed while the artifact held 82 rasters. The reasons are now `image-pdf-xobject-raster-bake` and `image-pdf-inline-raster-bake`: the report counts every image and says which step owns it, and the conversion report's `pdf` section says which were placed. `docs/pvec-hatch-policy.md` explains the decision and bucket columns for these rows. The DWG `IMAGE` row is unchanged, it really is frame only.
- **A memory budget now covers the cached `PdfiumStripSource`** (issue #1466). `.budget(..)` and
  `new_with_budget` on a cached source (the default of `new()`) checked only the worst-case strip, so a page whose
  whole raster was gigabytes passed. They now check `width * height * 4` and, under `AutoAdjustDpi`, lower the DPI
  until the raster fits. `StripSource` gains `resident_bytes()` (default `0`), and `EngineBuilder::run` returns
  `BudgetExceeded` under `BudgetPolicy::Error` when a source's resident bytes alone are over `with_memory_budget`.
- **A drawing PVec refuses every curve of is no longer "no geometry"** (issue #1480). When the writer
  refuses all of a drawing's curves (`bulge-arc-001`, one bulge polyline), `convert` used to return
  `Write(NoGeometry)` with no report. The writer funnel now returns the new `WriteError::AllRefused`
  with the refused ids, and `convert` returns the new `PvecConvertError::NothingStorable`, which carries
  the report and the fidelity counts with each entity counted as `pvec-cannot-store`. Nothing is
  published, so there is no artifact and no sidecar. `NoGeometry` keeps meaning that nothing carried
  geometry in the first place.
- **One unstorable curve no longer fails a whole drawing** (issue #1446). PVec's writer refuses a curve its
  container cannot store exactly and deterministically (`WRT-08`, for example an arc on a rotated frame),
  and `convert` used to return `Write(..)` for the entire drawing. The writer funnel now skips that curve,
  writes the rest under dense ids with a drawing box that matches what was written, and returns the
  refused ids in `GeometryArtifact::refused`. The report moves each one from its supported class to
  `RequiresPVecCapability` with the new reason code `pvec-cannot-store`, and the tally is sealed after the
  write so the counts still add up. `probe` cannot predict this (the rule is PVec's and is not copied),
  so a probe can count as supported what the conversion then refuses.

### Deprecated

- **`GeoreferenceHandoff` and `HandoffV1` are deprecated** (issue #1554). For one minor release `pvec_convert::import_sidecar(artifact, sidecar, resolve)` brings an old sidecar in: the application's resolver turns its `calibration_id` into a calibration, which is written into the artifact with that id as its `external_id`, and nothing is written when there is no id or nothing resolves (`SidecarImport`). Both go in the next minor release. `docs/pvec-georeference.md` describes the calibration block and the importer.

### Removed

- **Breaking: `PvecConversion::control_points` and the `GEOREFERENCE_FAILED` diagnostic are gone** (issue #1556). The builder was deprecated in #1554 and its points only ever fed the sidecar, so all it still did was fire `GEOREFERENCE_FAILED` for a point that wasn't finite. Control points go in a `Georeference` passed to `calibration`, with both sides. `DiagnosticCode::GeoreferenceFailed`, `PvecConvertError::Georeference` and `GeoreferenceError::NonFinite` go with it, `DiagnosticCode::ALL` has 13 codes, and `docs/pvec-diagnostics.md` lists the code under "Retired codes", so an old report naming it no longer parses.
- **Breaking: the georeference sidecar is retired** (issue #1554, slice 5 of #1543). A conversion no longer writes `<dest>.georef.json`; the calibration lives in the artifact's calibration block (#1552), and the report's `georeference` is always absent now. `GeoreferenceHandoff::write_to`, `GeoreferenceHandoff::recalibrate` and `UnitRecord::new` are gone with it.

### Changed

- **Breaking: `DwgProvider::declared_unit`** (issue #1631). A new defaulted method (`None`: the provider does not know) that says the unit a drawing declares for its coordinates, so an xref's unit can be compared with its host's. `AcadrustProvider` answers from the header. A provider that wraps another one needs to forward it.

- **Breaking: text on a frozen layer is drawn, and text on a no-plot layer is left out of a sheet** (issues #1621 and #1639, amends V1-3 of `docs/adr/pvec-view-profile.md` and P-3 of `docs/adr/pvec-print-profile.md`, Rom's calls of 2026-11-19 and 2026-11-20). `LayerVisibility` has two new knobs, `frozen_text` and `no_plot_text`, which take the place of `frozen` and `no_plot` for TEXT, MTEXT and attributes (an ATTDEF drawing its INSERT's ATTRIB value). `frozen_text` is `Ignore` in both profiles, so model mode and every sheet draw notes on frozen layers. `no_plot_text` is `Ignore` in `default_profile()` and `Exclude` in `print_profile()`, so model mode keeps the text of Defpoints and other no-plot layers, as V1-3 keeps their geometry, and a sheet leaves it out, as P-3 leaves out their geometry. Geometry keeps its old rules. An off layer still hides text, a viewport freeze still drops it inside that viewport, an INSERT on a frozen layer still takes its attributes with it, and DIMENSION and MULTILEADER follow their layer whole. The one layer filter decides it on the effective layer after flattening, so the annotation mapper only ever sees what it kept. A text dropped this way is `Exclusion::LayerNoPlotText` (`PolicyReason::LayerNoPlotText`, field `layers.no_plot_text`, `LAYER_HIDDEN`). Code that builds a `LayerVisibility` by hand needs the two fields, code that matches `Exclusion` or `PolicyReason` exhaustively needs the new variant, and the integration contract pins `frozen_text = ignore` and `no_plot_text = ignore` for the default profile.
- **`PvecLayoutSet` tells a blank layout by the paper-view rule** (issue #1583). The set now decides which viewport is a layout's paper view the way the conversion does (number 1, showing paper space 1:1 centred on itself). A layout whose only printing viewport is its paper view is listed `empty-after-view` straight away, without being converted, so it no longer fails for reasons that have nothing to do with it, such as a drawing with no unit. Any viewport onto the model still makes its layout a sheet, whatever its number.
- **Breaking: the paper view is `PolicyReason::PaperView`** (issue #1582). The paper view's row on a sheet took its `PAPER_VIEW` code from a string in the converter; it now comes from the new `PolicyReason::PaperView` (field `space`, code `PAPER_VIEW`), which `PolicyReason::ALL` and `counts_by_reason` include. The row itself reads the same. Code that matches `PolicyReason` exhaustively needs the new arm.
- **A viewport on a no-plot layer draws what it shows** (issue #1577, amends P-3 of `docs/adr/pvec-print-profile.md`). AutoCAD prints the content of a viewport on a no-plot layer such as Defpoints and leaves out only its border, so under `ViewProfile::print_profile` such a viewport is now drawn (or refused with 508) like any other, its VIEWPORT entity stays excluded by `layers.no_plot`, and its `sheet.viewports` row carries the new `border: "no-plot-layer"`. The `no-plot-layer` status is gone, and `PvecLayoutSet` counts such a viewport toward making its layout a sheet. Code that builds a `SheetViewport` by hand needs the new field.
- **Breaking: `PvecConversion::calibration` takes a `Calibration`** (issue #1552). It used to take the sidecar's opaque id, which is now the calibration's `external_id`, so an id needs a record beside it. Two calibrations no longer give identical artifact bytes: they differ in the calibration block, and nothing else. `DefinitionFormat::Wkt` is now `Wkt1`, with `Wkt2` beside it, as in pvec. libviprs links pvec at `07b7a82f`, the first revision with the calibration block.
- **The memory criterion of the conversion is restated** (issue #1481). The conversion's memory is linear in the entities, and the original ceilings (1.5 GiB RSS, 1.0 GiB tracked, under 10% growth on doubling) were not met and are withdrawn. After #1518, #1519 and #1520 `large_industrial` (1,025,000 entities) peaks at 1,323 MiB tracked (2,015 MiB before) and 1,706 MiB RSS on arm64 (1,687 MiB on x64), about 1,353 bytes an entity, and the benchmark now checks 1.4 GiB tracked, 1.75 GiB RSS and 1,450 bytes an entity instead. `docs/pvec-benchmarks.md` says what is not done and what a drawing needs. No code changes.
- **Breaking, public structs and one enum (issue #1525).** `regions::semantic_stream` returns `ComponentsError` where it returned `String`.
  `LineStyleComponent` gains `name`, `DwgStyleInput` gains `linetype_name`, `ConversionReport` gains `components` and `BuiltStreams` gains
  `names`; none of those structs is `#[non_exhaustive]`, so a literal of any of them needs the new field. `SourceLinetype::Pattern` gains a
  `name`. The enum is `#[non_exhaustive]` but its variant is not, so a `Pattern { .. }` built by hand needs the field.
- **One `tiff` in the graph** (issue #1367). The direct `tiff` pin moves from 0.10.3 to 0.11.3 so it
  matches the copy `image` 0.25.10 already pulls (with its default `fax` decoder). Before, every
  cell resolved both. `dependency_policy` now asserts exactly one `tiff` per cell. `tiff` 0.11 reads
  RGB+extra TIFFs itself, so the unit test that pinned its refusal is gone; the decode stays byte-exact.

### Added

- **One call turns a PDF page into a `.pvec` with its vectors and its rasters** (issue #1491). `pvec_convert::PdfConversion` (features `pvec-convert` and `pvec-raster`) runs `extract_page_paths_from_bytes`, `normalize_page`, `bake_page_images` and `write_rasters` and publishes the artifact and its report together, both or neither, the way `PvecConversion` does for a DWG. It takes `page`, `limits`, `image_options`, `cancel` and `observer`. The coordinates are the page's own, in points, with `metres_per_unit` 1.0 because PVec cannot declare points. The report gains an optional `pdf` section (page, images, rasters written, images refused by key, image notes, fills, omitted text), absent for a DWG, so `schema_version` stays 1. A page with no path is refused with `PdfConvertError::NoGeometry`, since PVec's artifact needs one entity.
- **A conversion reports each chunk it writes** (issue #1463, follow-up to #1048). `write_geometry` and
  `write_geometry_to` take one more plain argument, `on_chunk(entities, bytes)`, called after each batch of
  1024 pushed entities and after each write the flush makes to the sink. `PvecConversion` forwards it as
  `EngineEvent::ConversionChunkWritten { chunk, entities, bytes }`, before `ConversionArtifactWritten`. A
  cancel that fires on a chunk stops the write there, in the flush too, and leaves no spool file and no
  artifact. For a fixed input, config and budget the events are the same in every run.

- **Property tests for the conversion path** (issue #1457, part of #1070). `tests/pvec_normalization_proptest.rs`: a composed
  transform equals the sequential application of its levels and composition is associative (within `Policy::V1`), a
  singular transform never produces geometry, every entity of a generated drawing lands in exactly one of the six
  classes, the reported bounds contain every exact entity and stay within every entity's box, and a drawing converts to
  byte-identical output twice. Each property asserts that it ran every case.
- **The PVec integration documentation** (issue #1451, part of #1070). Twelve pages next to `docs/pvec-benchmarks.md`:
  architecture, the provider API, the ISO mapping, view semantics, the transform matrix, DWG support, the PDF loss
  model, components, the georeference handoff, the conversion API, limits and provider replacement, all linked from
  the README. The mapping table, the transform matrix, the v1 view profile and the resource limits are rendered from the
  code and `tests/pvec_docs_tables.rs` fails when a page differs (`DOCS_BLESS=1` rewrites them); a link check covers
  `README.md` and `docs/`.
- **Fuzz targets for the conversion path** (issue #1437, part of #1070). `fuzz_pvec_provider` drives an
  arbitrary in-memory drawing (layers, nested and recursive blocks, spline records, varying capabilities,
  a cursor that fails part-way) through the view profile, the flattener and the extractors under tight
  limits, `fuzz_pvec_spline` feeds `dwg_spline::extract` arbitrary degrees, knots, weights and flags, and
  `fuzz_pvec_clip` feeds `apply_clip_policy` arbitrary clips and compound paths. Each has a seed corpus
  and `tests/pvec_1437_fuzz_seeds.rs` runs the target bodies on it in the ordinary suite. The provider
  target found #1439 (fixed): `ViewProfile::apply` ignored the source limits, so a fan-out block bomb
  exhausted memory before `flatten` could refuse it, and `ViewProfileError::Limit` is new. `convert`
  also now carries a planar SPLINE (#1430) instead of dropping it as `UNMAPPED_SOURCE_CLASS`.
  `fuzz_pvec_spool` waits for the spool (pvec#235).
- **The DWG to PDF differential, with LibreDWG as the first real exporter** (issue #1405, part of #1086).
  Six `REAL_WORLD_DIFFERENTIAL` pairs are committed as static files under `tests/fixtures/pvec/pdf_loss/`
  (the DWG, the exported PDF, `exporter.txt` provenance with versions, options and the tarball sha256), and
  `tests/pvec_dwg_pdf_differential.rs` asserts each pair measures exactly its recorded loss
  (`expected_loss.toml`, a written reason per entry): primitive counts, N3.5 buckets, extent aspect with
  `/Rotate` composed, and entities outside the page. libviprs has no LibreDWG dependency of any kind, and
  `tests/pvec_1079_provider_default.rs` guards the build side. See `docs/pvec-dwg-pdf-differential.md`.
- **The conversion API** (issue #1048, slices #1413 to #1417). `libviprs::pvec_convert::PvecConversion`
  behind the new `pvec-convert` feature (`pvec-write` plus `dwg-acadrust`, acadrust stays the default
  provider): one call takes a DWG, a view profile and limits and publishes a `.pvec` with its
  conversion report. The allowed capabilities, `CapabilityPolicy` and the `Strict`, `Default` and
  `Permissive` profiles gate what may be written (new reason code `capability-not-allowed`), and
  `probe` returns the same per-class counts without writing. A georeference sidecar
  (`<dest>.georef.json`) carries the exact drawing box, the unit with its evidence and an opaque
  calibration id, and nothing of it reaches the artifact. Every entity that did not become geometry
  makes a `Diagnostic` with a stable code (`docs/pvec-diagnostics.md`), streamed to the observer as
  `EngineEvent::ConversionDiagnostic` and kept in the report's `diagnostics` section. The classifier
  and its consumer meet in a bounded queue whose peak depth is reported, the observer hears the
  stages, and the cancel token is polled per batch. New optional report fields `capabilities`,
  `georeference` and `diagnostics`, all ignorable, so `schema_version` stays 1.
  `ReasonCode::CapabilityNotAllowed` is new, `pvec::writer` re-exports PVec's `CapabilityId`, and
  the spool of #1092 is not built, so there is no spool flush to cancel yet.

- **A single-span SPLINE is a Bezier** (issue #1375). `Normalized2DGeometry::from_spline` maps a
  non-rational, non-periodic SPLINE with `degree + 1` control points and knots `0` and `1`, each
  `degree + 1` times, to PVec's `Bezier` (`SupportedExact`, the knot array is the only thing
  dropped), which is the class the known-truth corpus states for `bezier-d3-001`.
- **Periodic SPLINE extraction** (issue #1374). `dwg_spline::extract` takes the one-period layout
  of a non-rational periodic spline (`n` control points, `n + 1` knots), checks it with PVec's
  `BSpline::from_periodic`, and keeps it as authored. `Normalized2DGeometry::from_spline` builds the
  record (`SupportedEquivalent`, the unwrap changes the knot vector and not the locus). `pvec-spline`
  now also pulls `pvec-geometry`.
- **`JPXDecode` images in a PDF** (issue #1364, follow-up 3/6 to #1332). Decoded through the
  existing `jp2k` feature (`crate::jp2k::decode_jp2k`), so no crate enters the graph; the jp2k
  cell of `dependency_policy` is pinned to its two codec crates. Without the feature the reason is
  still `filter-not-enabled:JPXDecode`. `/SMaskInData` other than 0 is refused
  (`FilterError::SMaskInData`), and `FilterError::Source` carries the shared decode ceilings.
  `fuzz_pvec_pdf_image` takes `--features jp2k`.

- **`CCITTFaxDecode` images in a PDF** (issue #1363, follow-up 2/6 to #1332). Decoded through
  `hayro-ccitt` (plain Rust, no dependencies, in every build, no feature) into 1-bit samples that
  reach the 1-bit PNG tiles and the `Bilevel` note. `usace_swf_gpw_daca67-06-d-0029.pdf` now
  converts to seven underlays. **Changed report key:** `filter-not-enabled:CCITTFaxDecode` is gone;
  a fax stream is written (`written_by_filter["CCITTFaxDecode"]`) or refused as `decode-failed`.

- **The provider xref facet and xref open-and-flatten** (issue #1378, part of #1079). `DwgProvider::xref_blocks`
  and `Facet::XrefAttachments` surface the drawing's xref block records (acadrust fills them),
  `XrefRef::discover` builds the references from INSERTs so nobody hand-builds one, and
  `XrefSession::open_and_flatten` opens the cleared file through a provider and flattens it under
  the shared depth and cycle checks, nested xrefs included. The flattener now reports an INSERT of
  an xref block as `SkipReason::ExternalReference` instead of expanding it to nothing.
- **The provider differential harness** (issue #1395, part of #1079). `pvec::differential` runs any
  number of `DwgProvider`s over the same fixtures and compares, per entity, the structural parameters,
  the N3.5 bucket with its reason code and the PVec type of N6.2's table (`Matrix`, `Deltas`,
  `Verdict`). `tests/fixtures/pvec/provider_deltas.toml` is the allowed-difference list: an unlisted
  difference fails and so does a stale entry. A run with fewer than two providers is `PARTIAL`, never a
  pass, agreement is `DUAL_ORACLE_EQUIVALENT` and never source truth, and every result line records the
  platform and the corpus revision. `docs/pvec-providers.md` records that acadrust is the default
  provider and acadsharp-rs is opt-in, and `tests/pvec_1079_provider_default.rs` enforces it.
- **The text style across the provider boundary** (issue #1381, part of #1086). `DwgProvider::text_styles`
  and `Facet::TextStyle` report the style of every `TEXT` and `MTEXT` (`TextStyleRef`: style name, SHX
  font, big font, TrueType family), the acadrust provider fills it, and `TextReport::bucket_dwg_entities`
  buckets DWG text by its font so a style that names an SHX font that is not installed reaches
  `TEXT_SHX_MISSING` through a real drawing. `docs/pvec-text-policy.md` re-takes the DWG text numbers on the
  four corpus fixtures #1313 names.
- **Exact clip bounds, form boxes, text clips and the empty clip** (issue #1380, part of #1086).
  `pdf_clip::AnalyticBounds` answers `ExactBoundsSource` from PVec's closed-form Bezier extrema, so a
  curve is dropped only when its extent, not its control polygon, lies outside a clip. A Form XObject
  `/BBox` is recorded as a clip (`PdfVectorPage::form_clips`, `ClipReport::form_clips`, exact when its
  page-space image is axis aligned), text in render mode 4 to 7 marks later geometry `text_clip` as
  display fidelity, and an empty path under `W n` is kept as an empty clip that excludes everything
  after it. New fields: `PdfPathEntity::text_clipped`, `ClipRecord::empty`,
  `EntityClipDecision::{form_clips, text_clip}`.
- **Reason codes for the three frozen transform refusals** (issue #1379, part of #1079). `ReasonCode`
  gains `TransformNonFinite`, `TransformSingular` and `TransformConicIllConditioned`
  (`transform-non-finite`, `transform-singular`, `transform-conic-ill-conditioned`, all `Unsupported`),
  `TransformReason::reason_code` maps onto them and `ComposeError::classification` gives a refused INSERT
  map a classification of its own instead of a generic code.
- **The PDF filter seam** (issue #1362, follow-up 1/6 to #1332, part of #1329). The image decoder
  now goes through `FilterInput`, `FilterOutput` and one `decode_filter` `match`, with a module per
  codec under `src/pvec/pdf_filters/` (`dct` moved in, `ccitt`, `jbig2` and `jpx` are stubs). No
  trait: it meets none of the no-pass-through tests with one implementation per codec. New:
  `PdfImageError::FilterNotEnabled` and `PdfImageError::Filter(FilterError)`,
  `PdfImageReport::written_by_filter`, `PdfVectorLimits::max_image_stream_bytes` (64 MiB, an image
  over it is refused alone as `too-large`), one `DecodeLimits` derived from `max_pixels` in place of
  the DCT arm's own default budget, and `/DecodeParms` arrays matched to their filter by position.
  **Changed report keys:** `unsupported-filter:CCITTFaxDecode`, `unsupported-filter:JBIG2Decode` and
  `unsupported-filter:JPXDecode` are now `filter-not-enabled:CCITTFaxDecode`,
  `filter-not-enabled:JBIG2Decode` and `filter-not-enabled:JPXDecode`; every other filter keeps
  `unsupported-filter:<name>`. `PdfImageError::Source` is gone, a bad JPEG is
  `PdfImageError::Filter` (reason still `decode-failed`). Fuzz target `fuzz_pvec_pdf_image`.

- **1-bit tiles for bilevel PDF images** (issue #1332, RL2.1 of EPIC R-L). `RasterPyramidOptions`
  takes `bilevel_threshold`, which cuts a gray PNG pyramid at one bit per pixel through
  `Raster::encode_png_bilevel` (the collecting path and `PvecSink` both honour it). `bake_page_images`
  sets it for a 1-bit gray image without alpha and the report counts it (`bilevel`). The refusals of
  `CCITTFaxDecode`, `JBIG2Decode`, `JPXDecode`, `/DeviceN` and `/Pattern` are tested one by one, and the producer page records how many files of
  the PDF corpus carry the refused codecs (issue #1356), and says that a page of only refused images converts to an empty drawing (issue #1360).

- **Opacity and layer index on a raster placement** (issue #1347, a slice of libviprs-cli#130).
  `RasterPyramidOptions` takes `opacity` (255 by default) and `layer_index` (none by default),
  `RasterPyramid` carries them, and `write_rasters` and `PvecSink` store them in the placement.

- **The producer rules page** (issue #1345, a slice of #1333, RL2.2 of EPIC R-L). `docs/pvec-raster.md`
  lists what libviprs promises when it puts a raster into a PVec: the tile grid, the legal tile
  rows, the placement and its georeference composition, the PMTiles key for the stored
  `GeoTransform`, the PDF bake and refusals, and what a DWG `IMAGE` becomes. Its rules table is
  rendered from `raster_pvec::rules::RASTER_PRODUCER_RULES` and a test fails when the page drifts.
  The CLI reference and the benchmark row wait for the commands they document.
- **The PVec sink** (issue #1331, RL1.3 of EPIC R-L, part of #1329). `sink_pvec::PvecSink` (feature
  `pvec-raster`) is a `TileSink` that streams a raster pyramid into a PVec writer in any emission
  order and from any number of workers, with the same artifact bytes whichever; `finish_to` stages
  the artifact under a caller-supplied root and renames it into place. `skip_blanks` is applied in
  the sink, because the streaming engines ignore the engine setting. `raster_pvec::pyramid::prepare_raster`
  is the split of `produce_raster_pyramid` that decides everything but the tiles. The peak heap
  against the PMTiles sink is measured in `docs/pmtiles-benchmarks.md`; PVec's writer holds the
  encoded pyramid, so the sink is not flat in memory.
- **PDF image placements** (issue #1332, RL2.1 of EPIC R-L, ADR 0018 in libviprs/pvec). The
  images of a PDF page now become PVec rasters: `pvec::pdf_image::bake_page_images` decodes each
  image XObject and inline image (`DeviceGray`, `DeviceRGB`, `DeviceCMYK` at 1 to 16 bits,
  `/Indexed`, `/ICCBased`, `/CalGray`, `/CalRGB`, `/Lab`, `/Decode`, `/ImageMask` in the fill
  colour, `/SMask` into alpha, Flate with predictors and `DCTDecode`), places the unit square
  through the CTM, bakes the clips in force into alpha and `visible_box`, and cuts the pyramid. A
  `RasterId` follows content order and the band follows the paths (underlay before every path,
  overlay after, interleaved reported). `JPXDecode`, `JBIG2Decode`, `CCITTFaxDecode`,
  `/Separation`, `/DeviceN`, a graphics-state soft mask and a singular CTM are refused by name,
  and the report keeps the images on the page equal to the written plus the refused.
  `PdfVectorPage::images` now carries the entries the bake reads, `PdfVectorLimits` gains
  `max_images` and `max_image_bytes`, `RasterPyramid` gains a `band`, and
  `raster_pvec::container::write_rasters` takes any iterator of pyramids.
- **Tiles that pass PVec's sniffers** (issue #1330, RL1.1 of EPIC R-L, part of #1329).
  `Raster::encode_png_bilevel(threshold)` writes a 1-bit gray PNG from a `Gray8` raster (an encoding,
  not a new `PixelFormat`). `raster_pvec::tiles` holds the legal `(tile format, pixel format, bit depth)`
  table with a typed refusal for every other combination (rendered to `docs/pvec-raster-tiles.md`),
  and LIMIT-15 (`2 * 4 * edge^2 + 65,536` bytes) is checked on every tile `produce_raster_pyramid`
  keeps, before anything reaches PVec's writer. A 16-bit source's conversion is now reported as
  `converted-bit-depth: Gray16 -> Gray8`. The seed corpus for PVec's fuzz targets is under
  `tests/fixtures/pvec-raster-seeds/` with its provenance.
- **The GeoTransform in the PMTiles archive, the raster placement and the image counts** (issue
  #1328, R2.4 of EPIC R, ADR 0018 in libviprs/pvec). `PmTilesSink` can now store the source
  raster's `GeoTransform` in `vnd.libviprs` (`PmTilesSinkBuilder::geo_transform`, six coefficients
  and a named pixel origin, bit-equal on the way back through `Reader::geo_transform`; an archive
  without one reads as before), `raster_pvec::placement::pixel_to_source` composes the raster's
  pixel to source map from that transform and a drawing calibration in PVec's `Transform2` order
  (a raster in another CRS or under a projective calibration is a typed refusal, never a
  resample), `PdfVectorPage::images` counts image XObjects and inline images with their CTMs, and
  a DWG `IMAGE` is reported as an `Unmapped` record carrying its frame, and
  `raster_pvec::pyramid::produce_raster_pyramid` cuts a raster into the tiles and placement fields
  a PVec raster stream stores (Google layout, centring and overlap forced off, padding tiles
  dropped, `skip_blanks` as a not-stored tile, Placeholder and Raw refused). No placement is written
  for a PDF or DWG image yet, and the hand-off to PVec's writer waits on libviprs/pvec#218. `serde_json` now builds with `float_roundtrip`.
- **Basic DWG entities with a -z extrusion normal** (issue #1298, follow-up to #1073). A polyline, circle,
  arc or ellipse whose normal is exactly (0, 0, -1) is now mapped to world space (a mirror about the y
  axis through PVec's `Transform2`, elevation negated) instead of refused. Any other normal is 3D and
  still comes back as `extrusion-not-applied`.
- **The monochrome line-style component** (issue #1083, part of #1039). `pvec::style` is an
  independent, optional component keyed by `EntityId`: stroke width (`w 0` is `Thinnest`, never a
  zero and never absent), dash array and phase, and a visibility flag, all `f64` in source units.
  `PdfPathEntity` records the raw `w` and `d` next to the path, `PdfVectorPage` counts colour
  operators, and `pdf_line_styles` builds components and a report whose colour rows read
  `IgnoredByPolicy { reason: MonochromeProfile }`. A negative or non-finite dash entry (with its
  index), an all-zero dash array and a non-finite width are refused, not normalized.
  `dwg_line_style` takes lineweight and linetype as plain values until the provider reports them.
  Writing into PVec's `LineStyleStream` waits on PVec growing width, phase and visibility fields.
- **The v1 text capability policy** (issue #1084, part of #1039). v1 omits text and reports the
  counts: `pvec::text_policy` counts every PDF `Tj`, `TJ`, `'` and `"` (on `PdfVectorPage::text`,
  forms expanded) and every DWG `TEXT` and `MTEXT`, and buckets each by font situation (not
  embedded, subset, CID without `/ToUnicode`, missing SHX, plus embedded and unresolved). No string
  or outline reaches geometry and no font dependency is added. The decision, with measurements on
  26 licensed PDFs and the committed DWG probes, is in `docs/pvec-text-policy.md`.
- **A fence around what libviprs names from PVec** (issue #1088, part of #1039).
  `tests/pvec_api_surface.rs` scans `src/` for `pvec_*::` paths and fails on any crate root that
  is not `pvec_geometry` or `pvec_numeric`, or any path with a container, block, index or
  byte-layout segment, and `src/pvec/` may not define a curve evaluator, knot insertion or
  tessellation routine (NG-10). The writer funnel `src/pvec/writer.rs` waits on PVec's `pvec`
  facade crate (libviprs/pvec#52), which does not exist yet.
- **Limits and malformed-input handling on the PDF vector path** (issue #1087, part of #1039).
  `pvec::pdf_vector::PdfVectorLimits` gains `max_content_bytes` (decoded bytes across the page and
  every form, cut off while a Flate stream inflates) and `max_segments_per_path`, and the error
  type gains `ContentBytesExceeded`, `PathSegmentsExceeded`, `ResourceCycle` and `InvalidPageBox`,
  each naming the limit and the observed value. Operators and `q` depth are now counted before an
  operation list is built, so a 10 MiB stream of `q` refuses at the nesting bound without
  allocating in proportion to the stream. Unparseable or out-of-range number literals, a `/Contents`
  that is not a stream, a `cm` that overflows and a page box with no extent are typed errors instead
  of a shorter page. Filters other than Flate (alone, or after ASCIIHex/ASCII85) are refused as
  unbounded. Tests in `tests/pvec_pdf_limits.rs`, fuzz target `fuzz_pvec_pdf_vector`.
- **The hatch and fill policy** (issue #1085, part of #1039). `docs/pvec-hatch-policy.md` records
  what each fill construct becomes, and `pvec::fill_policy` is the same table as code plus
  `FillReport`, which counts DWG `HATCH`/`SOLID`/`TRACE` and PDF fills, shadings and patterns with a
  bucket and a reason. No fill becomes triangles: PDF fills keep their subpath geometry, everything
  else is counted and reported. `PdfVectorPage` now carries `shading_paints` and
  `pattern_selections`. No fill component and no kept hatch boundary yet (#1308).
- **One table from normalized geometry to PVec** (issue #1089, part of #1039).
  `pvec::mapping::NORMALIZED_TO_PVEC` has a row per kind of normalized curve: the PVec type it
  becomes, the conformance class it claims, the PVec capability it needs and what it is classified
  as when that capability is missing (only `RequiresPVecCapability`, `RequiresExtension` or
  `Unsupported`, so tessellation is unrepresentable). A new kind does not compile without a row,
  and `docs/pvec-mapping.md` is rendered from the table and compared byte for byte by a test.
- **The normalized geometry dump** (issue #1103, part of #1039). `pvec::dump::NormalizedDump`
  writes a line-oriented text dump of `Normalized2DGeometry` records (id, type, fidelity class,
  source-space parameters at round-trip `f64` precision, bounds, optional provenance) as each
  entity is pushed, so a conversion that fails while writing PVec still leaves a dump of what was
  normalized. Format in `docs/normalized-dump.md`; it is inspection output, not an interchange
  format, and nothing reads it back.
- **Exact extraction of the basic DWG entities** (issue #1073, part of #1039).
  `pvec::dwg_basic` (feature `pvec-normalized`) turns a `LINE`, `LWPOLYLINE`, 2D `POLYLINE`,
  `CIRCLE`, `ARC` or `ELLIPSE` into the PVec curve that is that entity: a trimmed line, a polyline
  (closed ones carry a copy of the first vertex), a composite of polylines and trimmed circles when
  bulges are present, a circle, a trimmed circle and an ellipse or trimmed ellipse kept as
  parameters. Nothing is sampled or fitted, and every construction and tolerance is PVec's. A
  zero radius, coincident vertices, a zero axis ratio, a bad bulge, too many vertices, a 3D entity
  or a non-+z extrusion normal comes back as a typed `BasicError` with an N3.5 classification and a
  report row. Eight new `ReasonCode`s, and the PVec pin moves to current main.
- **The xref and external-reference policy** (issue #1076, part of #1039). `pvec::xref` gives
  `XrefPolicy` three named outcomes and no silent one: `ExternalDependency` (the default) omits the
  geometry but always leaves a report row with the name, path, insert transform and layer, `Reject`
  fails naming the xref and its resolved path, and `Resolve` clears the path for the caller to open.
  Attachment paths are confined under a caller-supplied root before anything touches the disk
  (`..` escapes, absolute, UNC and drive-letter paths get typed refusals), cycles are caught on the
  resolved-path set and name every file in the chain, and nesting depth and instances count against
  the same `SourceGuard` as blocks. Opening and flattening the attached drawing waits for N4.4 (#1283).

- **The view-profile options type** (issue #1097, part of #1039). `pvec::ViewProfile`
  makes the view context an explicit input: space (model, or a named paper layout), viewport
  clipping, the off, frozen, viewport-frozen and layer-0 rules, the nested-insert depth and the
  xref policy, every field traceable to a row of the N1.4 decision table.
  `ViewProfile::default_profile()` is the v1 "visible flattened drawing" and a test pins every
  value. `apply` checks a provider's entities against the profile rather than trusting it: each
  excluded entity comes back naming the profile field that excluded it, the report counts them per
  field and per layer, and an absent paper layout is a typed error listing the layouts that exist.

- **Source validation and resource limits for CAD ingestion** (issue #1101,
  part of #1039). `pvec::SourceLimits` holds documented ceilings (block depth,
  entity count, polyline vertices, spline control points and knots, MINSERT grid,
  total expanded instances, cumulative allocation, name length), and
  `pvec::SourceGuard` meters a walk against them, including a case-insensitive
  block cycle detector. A breach is a `LimitError` naming the limit and the
  observed value, never a panic or a truncated result. Wiring the limits into
  the view-profile options waits on #1097 (tracked in #1277).
- **Wall and column classification from layer and block rules** (issue #1233,
  part of #1039). `pvec::ElementRules` maps layer and block name globs to
  `ElementClass::Wall` or `Column`, with a small default profile (`A-WALL*`,
  `S-WALL*`, `A-COL*`, `S-COL*`, `COLUMN*` blocks) a caller can replace. Every
  entity gets exactly one class in a fixed order (innermost block rule, then
  layer rule, then `Unclassified`), tagged `layer-rule` or `block-rule`, and
  `classify_all` returns the counts for the conversion report. Geometry is never
  touched. Colour and lineweight rules wait on the provider boundary (#1264).

- **A public Rust API for the vector path** (issue #1035, part of #1028).
  `vector::convert` is the one engine: `list_views`, `select_view`, `convert`
  (a view to a vector PMTiles archive, staged, synced and renamed into place,
  nothing left behind when it fails, is cancelled or passes its deadline),
  `report` (the same run with no file, for fidelity and budget numbers),
  `inspect` and `check` (an archive's description and its validation), and
  `default_decoder`, which is the ACadSharp provider when `dwg-acadsharp` is
  built and `ConvertError::ProviderNotBuilt` when it is not. Results come back
  as `Conversion`, `ArchiveInfo` and `CheckReport`, each with a `to_json()` that
  the `viprs vector` command prints, so the CLI and the library cannot give
  different answers. `tiler::report_view` and `tiler::MeasureTiles` are the
  tiler half of `report`. `docs/vector-providers.md` explains the provider
  dependency and how to build without it.

- **Hardening for large and hostile drawings** (issue #1036). The tiler takes a
  wall-clock `deadline` and a `cancel` token, polled inside a single primitive
  as well as between them (`TilerError::Cancelled`, `DeadlineExceeded`), and a
  cancelled or timed out `build_archive` leaves nothing at its destination.
  `max_level_bytes` bounds one zoom level by an estimate that counts the
  bookkeeping around every run and tile, which `max_level_points` does not (a
  line split over millions of tiles used to reach 6.5 GB before the point
  budget fired), and `LevelBudgetExceeded` now says whether the limit was
  points or bytes. `max_text_bytes` cuts one label (16 KiB by default) and
  reports it as `TEXT_TRUNCATED` (509) and `TilerReport::text_truncated`.
  `acadsharp::ProviderLimits::hardened()` sets every bound the DWG reader
  accepts. A worker test runs the conversion in a child under a memory ceiling
  and a wall-clock supervisor, a mutated-DWG corpus runs 1,920 hostile files
  through the real decoder in child processes, there is a `fuzz_vector_tiler`
  target, and `docs/vector-performance-report.md` has the measured numbers.
  `CancelToken` is now `PartialEq` (two tokens are equal when they are clones).

- **`pvec`, the replaceable DWG provider traits, and an acadrust provider behind
  `dwg-acadrust`** (issue #1072, part of #1039). `pvec::DwgProvider` and
  `pvec::EntityCursor` are the seam Epic N reads a drawing through: layouts,
  layer state, and one deterministic pass of `RawEntity` values (geometry
  parameters as the drawing stores them, INSERTs as references, never a decoder
  handle), each with a `ProvenanceStub` that carries handle, class name, layer
  and an `InstancePath` of block names and insert handles. `ProviderCaps` keeps
  "not in this drawing" apart from "this provider cannot report it". `cad::CadDecoder`
  and `cad::Origin` are unchanged. `pvec::dwg_acadrust::AcadrustProvider` is the
  first provider; its acadrust dependency is pinned by revision and its Gate 0
  run over the AutoCAD-authored corpus is `docs/spikes/acadrust-gate0.md`.

- **MTEXT formatting, font and glyph warnings, Model Space only, and a bound on
  repeated blocks** (issues #1231, part of #1034). `cad::display_text` reads
  MTEXT codes (`\P`, stacks, font and height changes) out of a string and
  reports what it dropped. The tiler files `FONT_SUBSTITUTED`,
  `GLYPH_UNAVAILABLE` and `TEXT_FORMAT_IGNORED` diagnostics, refuses a layout
  view (`VIEW_NOT_ENABLED`) until paper space is enabled, and holds one decode
  to `TilerConfig::max_primitives`. The `g13_*` DWG fixtures are committed.

- **A black-on-white MapLibre style and a React reference viewer** (issue
  #1033). `vector::style::black_on_white_style` returns the one fixed style
  (white paper, black linework, black text) using only properties MapLibre GL
  JS, Android and iOS all implement. `web/vector-viewer/` is a React and
  MapLibre harness that streams an archive with Range requests, with Playwright
  specs for Range and CORS behaviour (including against RustFS), a black on
  white pixel check, stroke crispness through every generated zoom plus two of
  over-zoom, visual regression in both themes, and measured WCAG contrast.

- **A vector tiler** (issue #1032). `vector::tiler::tile_primitives` and
  `build_archive` turn world-space primitives into MVT tiles: bounds fitted
  into a unit square with one scale on both axes, curves tessellated to a
  deviation set per zoom, runs clipped to a buffered tile grid, simplified and
  quantised. Every cull, cap and failure is a counter in `TilerReport`, tiles
  past a byte budget are detected, and `TilerConfig::precision` states the
  error budget in drawing units at any zoom. Measured error and the tested
  maximum zoom (22) are in the `vector::tiler` documentation. Adds
  `Ellipse::sweep`, which reduces each parameter before subtracting.

- **An MVT encoder and a vector PMTiles writer and reader** (issue #1031).
  `vector::mvt` writes and parses Mapbox Vector Tiles (lines, polygons with
  holes, points, string, number and boolean properties) with the winding set
  by the encoder and every parser count checked against the bytes that remain.
  `vector::VectorArchiveWriter` gzips each tile itself, labels the archive MVT
  with gzip tiles, and builds `vector_layers` from a declared schema, refusing
  a tile that strays from it. `vector::VectorArchive` opens an archive over any
  `RangeReader`. `pmtiles::validate` now reports an MVT archive whose metadata
  has no valid `vector_layers`; other tile types are validated as before.

- **`dwg-acadsharp`, the acadsharp-rs provider behind `CadDecoder`** (issue
  #1030). `cad::acadsharp::AcadSharpDecoder` opens a DWG from a path or bytes,
  lists its views and streams primitives, turning every reader warning and
  every refused primitive into a diagnostic and ending a short stream as
  truncated. Off by default; the CAD-neutral core builds without it.

- **The crate-root `cad` re-exports are closed under their own signatures**
  (issue #1108). `libviprs::PrimitiveSink` could be named from the root and
  not implemented, because `Primitive` was not exported, and `DecodeReport`
  could be named and not read. The root now also carries `Primitive`,
  `PrimitiveKind`, `PrimitiveCounts`, `Diagnostic`, `DiagnosticCode`,
  `Severity`, `ViewKind`, `Extents` and `ItemHandle`. Nothing was removed (the
  original seven shipped), and none of the new names collides with an existing
  root name. The eight primitive structs stay behind `libviprs::cad::`.

- **A severity pinned to each `DiagnosticCode`** (issue #1106).
  `DiagnosticCode::default_severity`, `Diagnostic::from_code` and
  `CadError::to_diagnostic` let a provider file a code and get the contract's
  severity instead of choosing one, so `DecodeReport::has_errors` answers the
  same for the same condition whichever layer noticed it. `NON_FINITE_GEOMETRY`
  is an error, the rest of the specification's own codes are warnings, and the
  codes libviprs allocates are errors. `has_errors` and `errors` now say they
  read severity, and that a gate should count codes.

- **`DiagnosticCode::DECODE_FAILED` (504), and `CadError::diagnostic_code` no
  longer has a catch-all arm** (issue #1114). `Io`, `Provider`, `Sink`,
  `NoSuchView` and `UnrecognisedSource` used to answer `PRIMITIVE_REFUSED`, the
  code a release gate counts as malformed entities. They answer `DECODE_FAILED`
  now. Every variant is spelled out, so a new `CadError` has to be given a code
  before this crate compiles.

- **`DiagnosticCode::provider(offset)`** (issue #1112). Allocates a code in the
  provider band by construction, saturating at the top of the `u32` line, so a
  provider numbering its own codes from 1 or 100 cannot alias a contract or
  libviprs code. `DiagnosticCode::new` stays, now documented as the wire
  round-trip constructor.

- **`DiagnosticCode::is_contract_allocated`, and the rule for which band a code
  goes in** (issue #1105). `NON_FINITE_GEOMETRY` stays 107, in the
  specification's band, because the provider and a primitive constructor catch
  the same condition and have to file the same number. The band documentation
  now states that rule, and says the 100 to 108 numbering is shared with the
  provider by agreement. The `NonFinite` arm of `CadError::diagnostic_code` is
  pinned by a test; nothing reached it before.

### Changed

- **The vector JSON has a written-down spelling and a version** (issue #1293,
  follow-up to #1035). `Conversion::to_json`, `ArchiveInfo::to_json` and
  `CheckReport::to_json` carry `"v": 1` (`vector::JSON_VERSION`), the primitive
  count keys are `PrimitiveKind::name()` and the layer field types are the
  now-public `FieldType::name()`, neither read off a `Debug` string, and
  `view_json` writes `"extents": null` for a view with no extent where it wrote
  `[0,0,0,0]`. `tests/vector_1293_json.rs` pins every key.

- **The `sha2` Miri backend pin is gone, and `sha2` is floored at 0.11.1**
  (issues #1248, #707, #731). sha2 0.11.1 loads its aarch64 round constants
  through slices of the right width, which is the fix the pin was waiting for,
  so `--cfg sha2_backend="soft"` is out of the `Makefile`'s `miri` recipe and
  `merge-gate.yml`'s `miri` job, and `Cargo.toml` no longer admits 0.11.0. The
  test that demanded exactly 0.11.0 now demands at least 0.11.1.

- **`PrimitiveKind::ALL` is a `&'static [PrimitiveKind]`** (issue #1107). It
  was `[PrimitiveKind; 8]`, which put the variant count in the public type of a
  `#[non_exhaustive]` enum, so a ninth shape would have broken anyone who
  annotated it. `for kind in PrimitiveKind::ALL` now yields `&PrimitiveKind`
  and `ALL.len()` still works. The `libviprs::cad` IR has no external consumer
  yet, so this is the cheap time to change it.

- **`CadSource` says the borrow has to outlive the drawing** (issue #1109), with
  the `E0515` shape a caller hits as a `compile_fail` doctest, the `Bytes` and
  `Path` asymmetry named, and the owning variant noted as the additive escape
  hatch. No signature changed.

- **`Extents::width` and `height` document that two finite extremes can span
  `inf`** (issue #1116), with `Extents::new([-1.7e308, -1.7e308, 1.7e308,
  1.7e308])` as the witness and the decision handed to L1.4's precision budget
  (#1032). Nothing is clamped.

- **The `!Sync` justification for `CadDrawing::decode(&self)` is corrected**
  (issue #1110). `!Sync` rules out concurrent overlap but not a sink calling
  back into the drawing from `primitive`, which compiles; the docs now show it
  as a doctest and state the contract instead: a sink must not call back into
  the drawing it is being fed by, and an implementation may hold a
  non-re-entrant handle. No signature changed.

### Fixed

- **`Spline::new` refuses a knot vector that spans nothing** (issue #1111). A
  constant knot vector such as `[7.0; 4]` was accepted, while `Arc` and
  `Ellipse` refused the same empty parameter range. It is now
  `CadError::EmptySweep { field: "knot vector", .. }`.

## [0.6.1] — 2026-10-09

### Fixed

- The Miri filesystem-test inventory lists the renamed pdfium dependency tests again (issue #1207).
- **`pdf_info` sizes a page by its CropBox, like the render** (issue #1209).
  `get_page_dimensions` read the MediaBox only, so for a page with a CropBox
  `pdf info`, `plan` and any buffer sized from `pdf_info` described a canvas
  that `render_page_pdfium`, `viprs pdf extract --dpi` and libvips
  `pdfload[dpi=N]` never produced (the A3 CropBox sheet is 3758x5127 at 300
  dpi from `info` and 3508x4961 from the render). It now reports the CropBox
  clipped to the MediaBox, both inherited through the page tree, then
  `/Rotate`. A missing, malformed (not four numbers), empty or disjoint CropBox
  falls back to the MediaBox, as in pdfium. The same walk fixes a MediaBox
  inherited from the `/Pages` node, which came back as 0x0. `/UserUnit` is
  still not applied: the render ignores it, and `info` matches the render. The
  arithmetic is `f32`, as pdfium's is, so a fractional box rounds to the same
  pixel. `pdf_info` on a cropped page reports a smaller size than before; see
  `MIGRATION.md`.

## [0.6.0] — 2026-10-09

### Breaking

- **A PDF page rendered at a DPI is the size libvips gives, not 0 to 2 px
  smaller** (issue #1199). The raster is now `rint(points * (dpi / 72.0))`
  per axis, computed in `f64` with ties to even, and pdfium stretches the page
  into a bitmap of exactly that size, the same call libvips makes. Letter at
  300 dpi is 2550x3300 (it was 2549x3299), A3 is 3508x4961 (3507x4959), ARCH D
  is 7200x10800 (7199x10799). Before, the size was the page times
  `dpi as f32 / 72.0` cut off at the decimal point, which loses a pixel when
  the product lands a hair under a whole number, and then pdfium's
  aspect-fit rounded a second time and pulled the other axis down with it.
  `render_page_pdfium`, `render_page_pdfium_budgeted`, `extract_page_image_dpi`
  and all four `PdfiumStripSource` constructors change, and so do the
  numbers `PdfiumStripSource::width()` and `height()` report, so the cached and
  streaming modes now agree with each other and with a planner that uses the
  same rule. The pixel budget is checked on the new size, so a page that only
  fit because of the truncation can now come back as `RenderBudgetExceeded`,
  and `render_page_pdfium_budgeted` steps the DPI down until the rounded size
  fits. Strips are scaled per axis (`px / pt`), so a streamed strip is the
  same pixels as the matching rows of a cached render.

  The new `PageSizing` enum (`#[non_exhaustive]`, `Exact` by default) names
  the rule, and `PageSizing::pixel_dims(width_pts, height_pts, dpi)` is the one
  function every site calls. `PageSizing::LegacyTruncated` runs the old
  pipeline as it was. The old function names delegate at `Exact`;
  `render_page_pdfium_with`, `render_page_pdfium_budgeted_with` and
  `extract_page_image_dpi_with` take the policy, and
  `PdfiumStripSource::builder(..).sizing(..)` does the same for a strip source
  (`PdfiumStripSource::sizing()` reads it back). `MIGRATION.md` has the recipe
  for keeping the old sizes. UserUnit is still ignored, as in pdfium, libvips
  and pdftoppm, and a fractional DPI still rounds to a whole one.

### Fixed

- **Extracting an embedded image from a PDF with pdfium no longer overflows
  on a huge bitmap** (issue #1203). `pdfium-render` 0.9.4 builds the byte
  slice behind `PdfBitmap::as_raw_bytes()` from `stride * height` as `c_int`,
  so a decoded image past `i32::MAX` bytes wrapped in release and panicked in
  debug. The 2^30 pixel cap lets 4 GiB of BGRA through, so it didn't help.
  The image path now checks `stride * height` in `u64` first and returns the
  same `PdfError::RenderTooLarge` the render path gives.

### Changed

- **CI, `tools/Dockerfile.ci` and the README install libpdfium 8085** (the
  `pdfium-8085` release of libviprs-dep, digests pinned), up from 8054. The
  crate still requests `pdfium-render`'s `pdfium_7881` bindings, because the
  crates.io 0.9.4 release has nothing newer. The 7881 bindings against the
  8085 library are a declared gap in `tests/pdfium_abi_and_binary_pins.rs`,
  with the measurements behind it (issue #1204).
- **The minimum supported Rust version is 1.99, up from 1.97** (issue #1200).
  This is breaking for anyone building on 1.97 or 1.98, who now get cargo's
  "requires rustc 1.99" refusal instead of a build. I've filed it here and
  not under `### Breaking` on purpose: a `### Breaking` section in
  `Unreleased` is what `tests/changelog_preamble.rs` reads as the release's
  breaking list, and this one entry isn't that list. `rust-version` in
  `Cargo.toml`, the README badge and Requirements line, `MIGRATION.md`, the
  `msrv` job's toolchain pin in `ci.yml`, `tools/Dockerfile.ci` and the
  Makefile all say 1.99 now. 1.99 is also the release that deprecates
  `AtomicU64::fetch_update`, so the `deprecated` lint now covers what only
  `deprecated_in_future` caught on 1.97. To stay on the old floor, pin
  libviprs 0.5.x, which still builds on 1.97.

## [0.5.1] — 2026-10-06

### Added

- **`DirectoryObjectStore`** (`object-store-sink` feature), an `ObjectStore`
  that keeps each object as a file under a root directory, so it can stand
  in for a bucket in tests and in builds with no network client (issue
  #1171). It implements the whole trait (put, list, ranged read and size),
  writes atomically through a staged file and a rename, and refuses any key
  that isn't a plain relative path, so nothing can land outside the root.
  `DirectoryObjectStore::for_bucket(root, bucket)` puts a bucket at
  `root/bucket` and refuses a bucket name that isn't one plain name.
  libviprs-cli carried its own copy of this for `--sink s3://`.
- `Raster::csv_load_with_limits` and `Raster::matrix_load_with_limits` take a
  caller's `DecodeLimits` (issue #1168). `csv_load` and `matrix_load` are
  those at `DecodeLimits::default()`.
- **`decode_file_with_limits` and `decode_bytes_with_limits` decode SVG**
  (issue #1170). SVG has no magic bytes, so it used to fall through to the
  `image` facade as an unknown format. When no magic matches and the first
  4 KiB hold an XML prologue (declarations, comments, a doctype) followed by
  an `svg` root element, both entry points now hand the bytes to the SVG
  rasteriser at its default options under the caller's limits, and a build
  without the `svg` feature gets its "enable the `svg` feature" refusal. The
  sniff is public as `looks_like_svg`, with its window as `SVG_SNIFF_BYTES`.
  A gzipped `.svgz` still isn't recognised.
- **`stream_verify::verify_from_strip_source` verifies a `skip_blanks`
  pyramid** (issue #1174). With `EngineConfig::skip_blanks` set, a planned
  tile that's absent is accepted when its re-render is blank (the test the
  engine used to drop it) and still fails when it has content. Without the
  flag every planned tile is still required.
- **Names and constants libviprs-cli used to copy** (issue #1169):
  `EngineEvent::name()` gives every event a stable snake_case name, with
  `EngineEvent::NAMES_VERSION` to version a format built on them;
  `WriterOptions::MIN_DEDUPE_MEMORY_BYTES` is the smallest dedupe budget the
  PMTiles writer doesn't round up (520 bytes), and `DEDUPE_BYTES_PER_PAYLOAD`
  is public beside `DEDUPE_WINDOW_WAYS`; `Manifest::locations(dir)` and
  `Manifest::locate(dir)` name the two files `FsSink` writes its manifest to,
  and the sink writes through them.
- **`probe_file` and `probe_bytes` read an image's header without decoding
  it** (issue #1173), returning an `ImageHeader` with the width, height, band
  count and pixel format the decode would give, and the page count where the
  container declares one (a TIFF's IFD chain). They route the way
  `decode_file_with_limits` does, from the leading bytes, and read only as
  much as the header needs for PNG, JPEG, TIFF, native `.v`, Netpbm and
  anything else the `image` facade reads. An SVG is parsed for its size and
  not rasterised. A container that can't answer without decoding (GIF, and
  the formats libviprs parses end to end itself) is refused with the new
  `SourceError::ProbeUnsupported` naming it. The
  `_with_limits` forms bound what the probe reads and walks; the geometry is
  reported, not refused.
- `pdf_info_with_password` and `extract_page_image_with_password` open an
  encrypted PDF with its password when the `pdfium` feature is on. They used
  to answer any non-empty password with "not available in this build". Two
  new `PdfError` variants say what went wrong: `PasswordRequired` (the file
  needs a user password and got none) and `WrongPassword` (including any
  password with a NUL byte in it, which pdfium can't take). Builds without
  `pdfium` behave as before.
- `SourceError::Pdf(PdfError)`. The extract helpers that return a decode
  error (`extract_page_image_dpi`, `extract_page_image_with_password` and the
  background variants) report a PDF failure through it, so a caller matches
  `SourceError::Pdf(PdfError::WrongPassword)` instead of downcasting.
- **The manifest and the PMTiles `vnd.libviprs` metadata record `centre` and
  `skip_blanks`** (issue #1162). Both are new `GenerationSettings` fields,
  taken from the plan's `with_centre` and the run's `EngineConfig::skip_blanks`,
  so anything that rebuilds the plan from a finished pyramid can lay it on
  the right grid and tell a dropped blank from a missing tile. They're
  additive inside schema v1: written only when `true`, read as `false` when
  absent, so older manifests still parse and older readers skip the keys.

### Changed

- **CI's Test job runs the `pdfium` feature's tests** (issue #1172). It used
  to lint and check `pdfium` and never run it, because the runner has no
  libpdfium, so a regression in the pdfium paths only showed up on a machine
  that had one. The job now downloads the pinned `pdfium-8054` build from
  libviprs-dep, checks it against the same sha256 `tools/Dockerfile.ci` uses,
  and runs `cargo test --features pdfium` with `PDFIUM_PATH` pointing at it.
  `tests/ci_feature_coverage.rs` expects the cell, and
  `tests/pdfium_abi_and_binary_pins.rs` holds its release and digest to the
  image's.
- **`extract_page_image_with_password` renders, rather than extracts, a page
  of a file that needs a user password** (`pdfium` feature). Its streams
  can't be read without decrypting, so the page comes back rendered at the
  72-DPI `pdfload` baseline (one pixel per point: a 300-DPI A4 scan comes back
  595 x 841, not 2480 x 3508). A file that opens without a password keeps
  extraction: unencrypted files and owner-password-only files `lopdf` can
  decrypt (RC4, AES-128) go through `lopdf` as before, and owner-password-only
  AES-256 files, which `lopdf` can't decrypt and used to fail with a corrupt
  deflate stream, now hand back their largest image object at its stored size,
  decoded by pdfium to 8 bits per sample. A password given for a file that
  doesn't need one is ignored there, as it is for an unencrypted file.
- **PDF failures from the decode-error extract helpers are `SourceError::Pdf`,
  not `SourceError::Io`.** They used to arrive as an `io::Error` carrying the
  `PdfError`'s message, so code matching `SourceError::Io` for them needs the
  new variant, and the message drops its `I/O error: ` prefix. The
  "not available in this build" refusals without `pdfium` stay
  `SourceError::Io` with `ErrorKind::Unsupported`.
- The pdfium render paths (`render_page_pdfium` and friends) report a
  password-protected file as `PdfError::PasswordRequired` instead of a
  stringly `PdfError::Pdfium`.

- **`jp2k` now needs `hayro-jpeg2000` 0.4.1 or later, and its decode
  price moves** (issue #1160). 0.4.1 came out on 2026-10-04, decodes two of
  the irreversible fixtures (`rgb_lossy_q48.jp2`, `chroma_tiny_sub_on.jp2`)
  to exactly vips's bytes, and stops holding a copy of each extra component
  per tile. I re-measured both against it on native x86_64, so the two
  fixtures pin as exact, the other two lossy ones pin at 0 and 1 counts, and
  the `max_alloc_bytes` price charges the per-tile working set once per
  tile (16 bytes a tile pixel) instead of once per band (10 a band). A
  512x512 RGB file prices at 11272192 bytes against a measured peak of
  6387780, where it used to price at 14942208, 2.34 times the peak. A
  single-band file goes the other way, 6553600 rather than 4980736 at
  512x512 (1.76 times its peak), because one band was charged 10 bytes a
  tile pixel, which only just covers the 9.2 it measures and doesn't cover
  the fixed overheads: a 64x64 greyscale file peaked above its old price. Across the 100 cases I measured, the price now sits
  between 1.05 and 1.80 times the peak. The manifest floor
  moves from `0.4.0` to `0.4.1` (still a caret), and CI's Test job no longer
  holds the decoder at 0.4.0.

### Fixed

- **`pdf_info` opened an encrypted PDF without its password** (issue #1188),
  and so did `extract_page_image` and `page_rotate`. `lopdf` reads the object
  structure of an encrypted file happily, because only strings and streams
  are encrypted, so a file that needs a user password came back as an
  ordinary document. All three now refuse it with
  `PdfError::PasswordRequired`, in every build; `pdf_info_with_password` and
  `extract_page_image_with_password` are the way in. A file with only an
  owner password still opens without one, AES-256 included: `pdf_info` and
  `page_rotate` read it in every build, and `extract_page_image` hands back
  its stored image through pdfium, or says it can't decrypt it in a build
  without `pdfium` instead of decoding ciphertext. Without `pdfium`,
  `pdf_info_with_password` and `extract_page_image_with_password` with an
  empty password had the same hole and get the same answer, and
  `pdf_info_with_password` ignores a password an owner-only file doesn't
  need rather than calling it unsupported.
- **`Raster::csv_load` padded a ragged grid out before checking its size**
  (issue #1168), so a ~135 KB file with one very wide first row could build a
  grid of several GB, and copy it once more to flatten it. It now works out
  the grid's size first, checks it against the limits, reserves one buffer
  fallibly and fills it row by row, with the same pad-and-truncate rule.
  `Raster::matrix_load` checks its header's geometry before parsing a value
  and stops at the first value past the declared count, instead of buffering
  the whole body first. **`csv_load` and `matrix_load` now refuse grids past
  `DecodeLimits::default()`** (512 MiB of `f32` samples, a gigapixel), which
  they used to load.
- **`stream_verify::verify_from_strip_source` panicked on a centred plan in
  debug builds** (issue #1163). It asserted the assembled top-level raster was
  the size of the top level, but that raster is the plan's canvas, which is
  bigger whenever the plan pads it: every centred plan, and every Google plan
  whose image isn't already a power-of-two number of tiles. It now checks the
  canvas size instead, as a typed error in every build, and verifying those
  pyramids works.
- **`EngineBuilder::with_config` dropped `EngineConfig::source_content_hash`**
  (issue #1165), so the source digest never reached the plan hash and a resume
  accepted a checkpoint made from a different image of the same size. The
  builder now keeps it (fill-if-unset, like every other knob) and has its own
  `with_source_content_hash` setter.
- **`ManifestBuilder::include_source_hash(true)` recorded nothing** (issue
  #1164): the flag was stored and never read, so `SourceMetadata::bytes_hash`
  was always null. The sink never sees the source, so it now records the
  digest it's told about: one given with the new
  `ManifestBuilder::with_source_hash`, else the run's
  `EngineConfig::source_content_hash`. The PMTiles sink records the run's
  digest in its `vnd.libviprs` source block the same way. With no digest the
  field stays null, as the docs now say.
- **The Netpbm decoder ignored `DecodeLimits::max_coord` and `max_pixels`, and
  the SVG rasteriser ignored `max_alloc_bytes`** (issue #1167). Netpbm now
  checks both ceilings on the header's declared geometry before pricing the
  buffer, and SVG prices its `width x height x 4` pixmap against the
  allocation budget before allocating it, so both refuse with the same typed
  errors as every other decoder. An ASCII Netpbm body with fewer bytes left
  than its header declares samples is now refused before the pixel buffer is
  reserved, instead of after reserving all of it.
- **`EngineEvent::TileSkippedOnResume` and `EngineEvent::RetryAttempted` were
  never emitted** (issue #1166). A resumed run reported the tiles its
  checkpoint already held as `TileCompleted`, so an observer counted them as
  done twice; it now gets `TileSkippedOnResume` for each. `RetryingSink`
  retried without telling anyone; it now emits `RetryAttempted { attempt }`
  (from 1, per tile) before each retry to an observer attached with the new
  `RetryingSink::with_observer`, and `EngineBuilder` attaches its own when it
  wraps a sink for a retry policy.
- **The crate didn't compile on stable 1.99** (issue #1157). 1.99 deprecates
  `AtomicU64::fetch_update` (std renamed it `try_update`), and with
  `[lints.rust] deprecated = "deny"` the two calls in `MemoryTracker::alloc`
  and `MemoryTracker::dealloc` became hard errors, so anything building core
  on current stable failed before it started, every CI job in libviprs-cli
  and libviprs-tests included. Both now call `AtomicU64::update` with the same
  `Relaxed` orderings and the same saturating closures. `update` and
  `try_update` have been stable since 1.95, so this builds the same on the
  1.97 MSRV, 1.99 and nightly. The crate also denies `deprecated_in_future`
  now, so a call std has only marked for a later deprecation fails on the
  MSRV too, instead of building there and breaking the day stable catches up.

## [0.5.0] — 2026-09-24

This is the largest breaking release libviprs has shipped, so every break is
gathered in `### Breaking` below rather than spread across the other sections.
There are four groups of them plus a handful of independent items, and most
readers only need one group.

- **Sample carriers and the counting ops** (issues #516, #532, #759, #887,
  #905, #931). `PixelFormat` grew signed and 32-bit carriers, so the ops that
  count pixels emit a 32-bit format and stop saturating at 65535, and the two
  typed refusals that existed only because a carrier was missing are gone
  (`ConversionError::UnsupportedSampleKind` and `Jp2kError::SignedComponent`).
  Anything asserting on `.format()` moves.
- **The interpretation decides, not the storage depth** (issues #531, #664,
  #667). The premultiply bracket's alpha ceiling and `Extend::White`'s ink come
  from the raster's tag now rather than from its byte width, and a pixel layout
  has one canonical spelling, so `PixelFormat::has_alpha` and
  `Interpretation::for_format` answer differently for the tuple spellings. An
  untagged raster keeps the answer it had.
- **Colour and rounding** (issues #547, #556, #561, #581, #583, #603, #604).
  Every conversion into `srgb`, `rgb16`, `b-w`, `grey16` and `hsv`, the
  Lab/LabS/Lch/Cmc routes, `cast`, the premultiply bracket, integer-precision
  convolution's scale and `smartcrop(Attention)` all produce different output
  bytes. No signature moves in this group, so a build that compiles keeps
  compiling and gives different answers.
- **Options structs and the `.v` container** (issues #501, #502, #535, #546,
  #563, #568, #609, #620, #630). Five entry points take an options struct
  instead of positional arguments (`encode_jp2k`, `encode_gif`, `encode_webp`,
  `encode_jxl` and `decode_svg`), every public options struct is
  `#[non_exhaustive]`, and two changes alter what goes into a `.v` file on
  disk.

The independent items are the allocation-refusal collapse (#686), the decode
budget becoming a real peak ceiling for jp2k, gif and avif (#944),
`AvifError` becoming `#[non_exhaustive]` (#946), the
`ConversionError::FloatUnsupported` rename (#730), `compass`'s `times` range
(#547), `arrayjoin`'s `across` clamp (#577), `decode_tiff_page`'s page index
(#566), `GifError::BadPageNumber` (#845), `csv_save`/`matrix_save` matching
`csvsave`/`matrixsave` (#958) and `TileFormat` gaining a `Webp` variant
(#1123).

The crate version moves to 0.5.0 in this window, and no single entry below is
why. The manifest still read 0.4.0 while this block had already collected four
groups of breaking changes, so the bump is the semver marker catching up.

The line between `Breaking` and `Fixed` is whether the old answer was
defensible. A `Fixed` entry can move output bytes too, but only where the old
bytes were wrong against libvips 8.18 and the entry says which numbers moved.
The two `.v` container breaks are invisible to `cargo semver-checks`, because
they live in the file format rather than in the API, which is why they are here
and not under `Fixed`: this file is the only place they can be caught.

### Breaking

- **An archive verify reads the index instead of the archive, and checks two
  numbers it used to drop** (issue #1130). Three findings from the four-expert
  review of #1124 and #1125, all in `pyramid_verify`.

  **It no longer reads every tile to learn every tile's length.** The sweep
  used to call `tile(coord)` for each planned coordinate and use the result
  only for `bytes.is_empty()`, so verifying a 21851-tile pyramid pulled the
  whole archive off storage to learn 21851 numbers the directories were
  already carrying. Over the ranged transport #1121 opened that is one round
  trip per tile, serially: about seven minutes of wall clock at a 20ms round
  trip, to check that no payload is zero bytes.

  It takes the length instead, **but only when the structural walk earned
  it**. Reading a payload proves one thing a length cannot, that the bytes at
  that offset are reachable, and that is redundant only when the walk
  bounds-checked every entry against a size the storage actually reported. A
  backend that could not say how large it is, and a backend with no structural
  walk at all, still get every payload read. Which one a run got is reported as
  `EngineResult::tile_evidence`, and a length-only run reports `bytes_read: 0`,
  because it did not read any.

  **It walks the archive's directories once** rather than twice, through the
  new `PyramidReader::structural_summary`.

  **And it refuses an archive of a different picture.** `PyramidDescription`
  dropped `vnd.libviprs.source.width` / `.height` and
  `vnd.libviprs.generation.overlap`, and `describe_matches_the_plan` therefore
  could not tell a 4000-pixel plan from a 4096-pixel archive: the level range
  and the grid both round, so both plan thirteen levels with identical grids
  and the same 349 coordinates, and every check passed. Overlap is worse,
  because it does not reach the grid at all: planning at overlap 1 and at
  overlap 0 gives byte-identical `levels` vectors while moving every tile's
  rectangle. Both are compared now, and a pyramid that does not record them is
  refused the way one that does not record its tile size already was.

  The refusal is the part worth checking before upgrading: an archive with no
  `vnd.libviprs.source` object, which is what an archive assembled from loose
  tiles rather than generated from a raster carries, verified before and does
  not now. [MIGRATION.md](MIGRATION.md) has the shape of it.

  **The cheap probe is taken for a local file only**, not for any backend that
  reports a size. The two are not the same promise: a bounds check against a
  reported size says an offset is inside the object, and over a transport that
  is an inference from the server's claim rather than a fact about any one
  range. So a verify of a remote archive still reads every payload, which is
  also the only thing that catches an archive whose index is intact and whose
  tile data is gone. `PyramidReader::self_check` is deprecated with it: nothing
  calls it now, and an override of it is a structural walk that silently
  stopped running.


- **`TileFormat` has a fourth variant, `Webp`** (issue #1123). `TileFormat` is
  not `#[non_exhaustive]`, so every exhaustive `match` on it outside this crate
  stops compiling until it grows an arm. That is the whole reason the variant
  was added this way rather than behind the attribute: the forced compile
  errors are the feature. The note further down this section about the twelve
  older exhaustive enums calls `TileFormat` a "genuinely closed set"; it was
  not, and this is the correction.

  `Raster::encode_webp` and `TileType::Webp` have both existed for a while and
  were never joined up, so `--format webp` was a documentation claim with an
  encoder behind it and no way to reach it. Lossless WebP is a real win on this
  crate's own inputs (scans, drawings, black-on-white CAD output), which is why
  it is worth a break.

  **No quality field, and that is deliberate.** `webp::Compression` is
  `#[non_exhaustive]` with the single variant `Lossless`, so `Webp { quality }`
  would be an argument the encoder throws away: ask for 10, get a lossless file
  possibly larger than the PNG you started from. It would also be a semver time
  bomb, because the day a lossy encoder lands every existing
  `Webp { quality: 10 }` starts emitting small lossy files in a patch release.
  A lossy mode joins `webp::Compression` as a variant instead.

  Two things ride along that are not breaking but are the point of the change.
  The probe list of tile extensions that Verify falls back to when a sink does
  not pin its format is now derived from `TileFormat` rather than written out
  in four places, so a WebP tree verified through a transparent wrapper finds
  its tiles instead of reporting the pyramid entirely absent, and a `.webp`
  manifest key resolves to the right `TileCoord` instead of a col/row-transposed
  one. And `PmTilesPyramidReader::describe` stops answering all-`None` for an
  archive written by a **newer** libviprs: when the metadata fails to parse and
  the raw bytes carry a `vnd.libviprs` key, it refuses with the new
  `PyramidReadError::MetadataFromANewerLibviprs` naming the version that wrote
  the file. With no such key, `None` stays `None`, so every foreign go-pmtiles
  archive reads exactly as it did. That distinction is the point: `format: None`
  was already the right answer for a foreign archive, so "made by another tool"
  and "made by libviprs and yours is too old" were indistinguishable and they
  want opposite reactions.

  It cannot help anyone on 0.5.x, who will get the silent downgrade forever.
  The payoff is at the next variant addition.

  `LIBVIPRS_META_VERSION` does **not** move, and the reason is vacuous rather
  than reassuring: nothing anywhere gates on it. It is written into every
  archive and read back by three test assertions that check it equals itself.
  The real version gate is serde's unknown-variant error, which fails the whole
  `Metadata` object rather than the one field that caused it.

- **`AvifError` is `#[non_exhaustive]`** (issue #946). It was the only public
  error enum in the crate without the attribute, and
  `tests/non_exhaustive_enums.rs`, which exists to hold exactly this rule, did
  not mention it: all 73 sibling growable enums carry it and this one did not.

  Breaking for anyone matching it exhaustively, which is the point. Its own
  `UnsupportedColour` doc says only two of the AV1 matrix encodings are
  measured, so it is going to grow, and without the attribute the next measured
  encoding would be a breaking change instead of an additive one. `AvifError`
  is re-exported from the crate root unconditionally, so this lands in every
  build, feature on or off.

  New this window rather than inherited, so it is this epic's own miss. The
  twelve older exhaustive public enums (`ChecksumMode`, `TileFormat`,
  `PageRotation` and friends) predate v0.4.0 and are mostly genuinely closed
  sets; they are out of scope here.

- **The JPEG 2000, GIF and AVIF decode budgets cover what the decode really
  holds, so each refuses files it used to accept** (issue #944).
  `DecodeLimits::max_alloc_bytes` is documented as "the maximum number of bytes
  the decoder may allocate at one time", and for these three it was the size of
  the one buffer libviprs fills. Measured with a counting global allocator at
  512x512, against the price each decoder reported for itself:

  | container | priced | peak | ratio |
  |---|---|---|---|
  | JPEG 2000 | 786,432 | 8,484,900 | **10.79x** |
  | AVIF, 4:4:4 | 786,432 | 3,062,683 | **3.89x** |
  | AVIF, 4:4:4 with alpha | 1,048,576 | 3,146,459 | **3.00x** |
  | AVIF, 4:2:0 | 786,432 | 1,860,371 | **2.37x** |
  | GIF | 786,432 | 1,873,784 | **2.38x** |
  | WebP, priced since #686 and #892 | | | under 1 |

  So a caller sizing a cgroup limit from `max_alloc_bytes` was killed at up to
  that factor, and the refusal message understated by the same one, which sends
  anyone tuning from the error to the wrong number.

  Each of the three now prices the whole live set. JPEG 2000 adds
  `hayro-jpeg2000`'s `f32` component data and its per-tile coefficient storage;
  AVIF adds the decoded YCbCr frame, whose planes follow `av1C`'s subsampling,
  and a second frame for an alpha item; GIF adds the canvas, the
  restore-to-previous snapshot and one frame of palette indices beside the roll
  it was already pricing.

  **This is the same trade #892 made for WebP**: the price is now between 1.27x
  and 1.76x the measured peak, so a file that fitted between the old price and
  the new one is refused. Raising `max_alloc_bytes` is the answer, and the
  number in the message is now the number to raise it to. A ceiling that is
  sometimes generous still bounds the process; one that is sometimes short
  bounds nothing.

  The refusals keep their labels (`"JPEG 2000 component buffers"`,
  `"AVIF frame buffer"`, `"GIF canvas"`, `"GIF animation"`,
  `"GIF frame indices"`) and keep reporting the geometry the price started
  from, so `needed_bytes` is now larger than the product of the geometry beside
  it. That is WebP's shape since #686 and not a new one.

  `tests/decode_working_set.rs` is the guard, and it reads the price out of the
  decoder's own refusal rather than restating a model, so it cannot pass by
  agreeing with itself.

- **`ConversionError::UnsupportedSampleKind` is removed** (issue #931). Nothing
  in the crate could construct it. It was the sibling of
  `ConversionError::FloatUnsupported` for the carriers that are not float, and
  issue #909 widened this module's sample helpers so those carriers are read
  rather than refused, leaving float as the only refusal and float with its own
  variant.

  Measured rather than assumed, with a positive control: scanning
  `src/conversion.rs` for the name finds the definition and two doc references
  and no construction, while the same scan for `FloatUnsupported`, which **is**
  constructed, finds 19 hits.

  Breaking for anyone matching it explicitly, and that is the right outcome,
  because their arm could not fire. The refusal itself is not lost:
  `BandError::UnsupportedSampleKind` and `ExtractError::UnsupportedSampleKind`
  are both still live and both still reach a caller of a `conversion` op,
  through `ConversionError::Band` and `ConversionError::Extract`.
  `ConversionError` is `#[non_exhaustive]`, so adding a variant back is not a
  breaking change if an eighth sample kind ever needs one.

- **`profile` emits `Int32` and stops saturating at 65535** (issues #516, #759).
  Breaking because the output format changes, and a live defect until now:
  positions on any axis longer than 65535 were wrong. On a 1x65537 all-zero
  image `vips profile` reports **65537** and this reported 65535.

  Note the signedness. vips emits `VIPS_FORMAT_INT` there for every one of the
  eight input formats, measured on `/opt/homebrew/bin/vips` 8.18.6, so closing
  this needed the **signed** carrier and not the unsigned one issue #532 widened
  the counters onto. That is the opposite of what #532 assumes about the counter
  family, and it is why `profile` was left out of that change with a mutation row
  asserting it had been.

- **`project` sums a signed input into `Int32`** rather than the float carrier
  (issue #516), which is the second row of the table #532 opened. The measured
  table is `UINT` for `uchar` / `ushort` / `uint`, `INT` for `char` / `short` /
  `int`, and `DOUBLE` for `float` and `double`. A negative sum survives now
  instead of clipping at zero. The float row is still a deviation: this crate
  has no `f64` carrier, so it sums into `FloatF32`.
- **`GifError::BadPageNumber` is gone**, folded into the
  `SourceError::PageOutOfRange` the WebP and JPEG XL loaders already report
  (issue #845). One refusal had two typed spellings, carrying the same three
  numbers under different names (`frames` against `pages`) with the same
  message bar the word before the colon, because GIF landed its animated load
  in the same batch as the other two and put its refusal where every
  self-decoded codec in this crate puts one.

  `GifError` is `#[non_exhaustive]`, so a caller with a wildcard arm is
  unaffected and a caller matching the variant by name moves to
  `SourceError::PageOutOfRange { format: "gif", page, n, pages }`. That is the
  same shape #686's collapse of five `AllocLimitExceeded` variants took.

  `gif::LoadOptions::window` was a second copy of `source::resolve_page_range`
  and is now a call to it. The two were written against each other field for
  field so that folding them would be a deletion rather than a redesign, and it
  was: the whole rule went, and every measurement behind it already lived on
  the shared one.
- **`hist_find_indexed` sums onto `FloatF32` instead of a 16-bit format**
  (issue #887). Breaking for the same reason #532 is: the output format changes.

  libvips emits **DOUBLE** there, and it does so whatever the value image's
  carrier is. Measured on `/opt/homebrew/bin/vips` 8.18.6, a 4-pixel value image
  `[10, 20, 30, 40]` binned by `[0, 1, 0, 1]` gives DOUBLE with bins 40 and 60
  for `uchar`, `ushort`, `uint` and `float` inputs alike. libviprs wrote 16-bit
  sums, so four `uchar` pixels of 255 in one bin already exceeded what a byte
  could say and a 300x300 image summed to 65535 instead of 22,950,000.

  **Why the float carrier rather than the wider integer one**, since this crate
  has no `f64`: `Uint32` is exact to 4,294,967,295 and then overflows, and a
  10000x10000 `uchar` image sums to 25,500,000,000, which is an image size
  libvips exists to handle. `f32` never overflows and its error is relative: sums
  stay exact to 2^24 and lose at most half a spacing above it, so it degrades
  where the integer carrier would fail outright. It also matches vips's *kind*,
  and it is the only one of the two that can hold a negative sum once the signed
  carriers of issue #516 land. Neither matches DOUBLE's exactness to 2^53, and
  that limitation is in the method's docs rather than left to be discovered.

  A float value image works now too. It used to reach the storage reader and
  panic on the kind, so `im.colourspace(Lab).hist_find_indexed(&idx)` was a
  panic out of a `Result`.

- **The counting ops emit `Uint32` instead of a 16-bit format, and stop
  saturating at 65535** (issue #532). `hist_find`, `hist_find_band`,
  `hist_find_ndim`, `hist_cum`, `project`, `hough_line` and `hough_circle` all
  count pixels, and a 16-bit counter is exhausted by any image over 256x256,
  which is to say every real image. A 300x300 raster is 90000 pixels and the
  count was 65535.

  Breaking because the output **format** of seven ops changes, so anything
  asserting on `.format()` moves. Sample *values* only change where they were
  previously wrong, and every new number is the one vips gives, measured on
  `/opt/homebrew/bin/vips` 8.18.6:

  | call | before | after and vips |
  |---|---|---|
  | `hist_find` on 300x300 | 65535 | **90000** |
  | `hist_find` on 256x256 of one value | 65535 | **65536** |
  | `hist_cum` of `[60000, 60000, 60000]` | 60000, 65535, 65535 | **60000, 120000, 180000** |
  | `project` down a 1x300 column of 255 | 65535 | **76500** |
  | `hough_line` on a 70000-wide lit line | 65535 | **70000** |

  That last row closes the accumulator deviation issue #495 recorded, which
  existed only because there was no unsigned 32-bit carrier to hold the count.

  **The issue's stated cause is partly wrong and the fix does not follow it.**
  It says all five ops emit `VIPS_FORMAT_UINT`. Only `hist_find`,
  `hist_find_ndim` and `hough_line` do that unconditionally; `hist_cum` and
  `project` run a format table keyed on the input carrier, measured:

  | op | uchar / ushort / uint | char / short / int | float | double |
  |---|---|---|---|---|
  | `hist_find`, `hist_find_ndim`, `hough_*` | UINT | UINT | UINT | - |
  | `hist_cum` | UINT | INT | FLOAT | - |
  | `project` | UINT | INT | DOUBLE | DOUBLE |

  So `project` takes its output carrier from its input rather than writing one
  constant, and `hist_cum` on a signed input is still a deviation until issue
  #516 lands the signed carriers.

  Two ops in the same family are deliberately **not** in this change:

  - `hist_find_indexed` stays 16-bit. vips emits **DOUBLE** there whatever the
    value image's carrier is, so it is a float decision rather than a `Uint32`
    one, and it is issue #887.
  - `profile` stays 16-bit. vips emits **INT** there for `uchar`, `ushort`,
    `uint` and `float` alike, so it needs the signed carrier of issue #516.
    Its values are coordinates bounded by the image dimension rather than
    counts, so its ceiling only bites above 65535 pixels on an axis. Widening
    it to `Uint32` would have been the wrong carrier for a reason no value
    assertion would have caught.

- Every public options struct is `#[non_exhaustive]` and grows a `with_*`
  builder setter per field, so a downstream struct literal no longer compiles
  (issue #630). Ten types: `gif::SaveOptions`, `jp2k::SaveOptions`,
  `jxl::SaveOptions`, `radiance::SaveOptions`, `uhdr::SaveOptions`,
  `webp::SaveOptions`, `SvgOptions`, `AffineOptions`, `ResizeOptions` and
  `MagickLoadOptions`.

  Five of them carried a doc line promising that later fields could be added
  without a breaking change, and two went further and said they were
  *deliberately* not `#[non_exhaustive]` so `..Default::default()` would keep
  working downstream. Half of that was true and the half that mattered was not:
  a `..Default::default()` literal does survive a new field, an exhaustive one
  stops compiling with `E0063`, and the docs advertised the exhaustive spelling.
  So the guarantee held only for callers who happened to pick the other form,
  with nothing making them.

  The crate proved it against itself: four integration tests were called
  `save_options_are_constructible_downstream`, each built its options both ways,
  and integration tests compile as an external crate. Measured on this tree,
  adding one field to the five save-options structs breaks eight of their twelve
  construction sites with `E0063`. `#[non_exhaustive]` refuses all twelve up
  front instead, which is the trade: one break now, before 0.5.0 and at a time
  somebody picks, against a break later at a time nobody does.

  **Migration.** Start from `default()` and chain a setter per field:

  ```rust
  // before
  let o = gif::SaveOptions { interlaced: true, ..Default::default() };
  let r = ResizeOptions { vscale: Some(0.5), ..ResizeOptions::default() };

  // after
  let o = gif::SaveOptions::default().with_interlaced(true);
  let r = ResizeOptions::default().with_vscale(Some(0.5));
  ```

  Reading a field is unchanged; only construction moves. `DecodeLimits` has had
  this shape since it was written and is where it comes from.

  Measured downstream cost inside this workspace: 12 sites in this repo's own
  `tests/`, all migrated here, plus three outside it, all `ResizeOptions`, in
  `libviprs-cli` (`src/ops/resample.rs`) and `libviprs-tests`
  (`tests/resample_nearest_alpha.rs`,
  `tests/resample_premultiplied_alpha_reference.rs`). Both are path
  dependencies, so they need the one-line change above; `libviprs-cli#46` and
  `libviprs-tests#181` carry the exact sites.

  `tests/non_exhaustive_options.rs` holds the attribute on all ten and
  exercises every setter from outside the crate, so a setter that goes missing
  fails to compile rather than failing quietly. `jp2k::SaveOptions` is the
  tenth: it landed in #783 while this was in flight, carrying the same promise
  word for word, which is how a rule with no check behind it spreads.

- `Raster::encode_jp2k(quality: u8, lossless: bool)` and
  `Raster::encode_jp2k_chroma(quality, lossless, subsample)` are **gone**,
  replaced by `Raster::encode_jp2k(options: jp2k::SaveOptions)` and its new
  sibling `Raster::save_jp2k` (issue #501). The two old ones lived in
  `crate::foreign_stubs` and always returned `EncodeError::Unsupported`, so
  nothing that called them ever produced bytes; the new one does.

  **Migration.** `encode_jp2k(q, true)` becomes
  `encode_jp2k(jp2k::SaveOptions::default())`. `encode_jp2k(q, false)` becomes
  `encode_jp2k(jp2k::SaveOptions { compression: jp2k::Compression::Lossy { ratio } })`,
  and `ratio` is a compression ratio rather than vips's `Q`: see Added below
  for why there is no `Q` to pass. `encode_jp2k_chroma`'s `subsample` argument
  has no replacement, because `openjpeg2-pure-rs` exposes no subsampling knob;
  it never did anything either way.


- `ConversionError::FloatFormatUnsupported` is renamed
  `ConversionError::FloatUnsupported` (issue #730). Three of the crate's four
  float-refusal variants already spelled it that way
  (`RasterError::FloatUnsupported`, `ArithmeticError::FloatUnsupported`,
  `ExtractError::FloatUnsupported`), and the odd one out meant a caller asking
  "did this refuse a float raster" had to carry an exception in the one
  `matches!` they wanted. The enum is `#[non_exhaustive]`, so a caller with a
  wildcard arm is unaffected; a caller matching the variant by name renames it.

  Four enums is not the thing being fixed: each module owning its error type is
  what gives a single-family caller a tight surface. A predicate per enum, the
  shape `SourceError::is_alloc_limit` took in #686, was considered and not
  taken: that one composes because it collapses five variants of *one* enum onto
  a question, where this is one variant of each of four, so it would be four
  impls that still cannot be called through a single type without a trait. The
  set is now written down in one place, `src/error.rs`'s `OpError` module doc,
  next to the existing note on matching raster failures.

- Catching "the decode allocation budget refused this file" takes one call
  instead of seven match arms. `GifError::AllocLimitExceeded`,
  `FitsError::AllocLimitExceeded`, `ExrError::AllocLimitExceeded`,
  `RadianceError::AllocLimitExceeded` and `JxlError::AllocLimitExceeded` are
  **gone**, collapsed onto `SourceError::AllocLimitExceeded`, which grows a
  `geometry: Option<DeclaredGeometry>` field carrying the width, height and
  band count the five used to carry separately (issue #686). There is a new
  `SourceError::is_alloc_limit()` that answers for every shape the budget can
  refuse in.

  #632 put one price and one comparison behind every declared-geometry
  decoder. That left five variants doing nothing but re-tagging a refusal
  computed elsewhere, in two field vocabularies (`needed` against
  `needed_bytes`, `channels` against `bands`), which is the cheapest they will
  ever be to delete. They now all go through one
  `DecodeLimits::check_image_alloc`, and so does the TIFF page reader, which
  reported no geometry before and reports its page's now.

  **Migration.** Match `SourceError::AllocLimitExceeded { .. }` where you
  matched any of the five, or call `err.is_alloc_limit()` and stop matching.
  `needed` becomes `needed_bytes`, and `width` / `height` / `bands` /
  `channels` move inside `geometry`. Both that struct and the enum are
  `#[non_exhaustive]`, so a destructuring match needs `..` in two places and
  the compiler error if you forget will not obviously say why:

  ```rust
  Err(SourceError::AllocLimitExceeded {
      geometry: Some(DeclaredGeometry { width, height, .. }),
      needed_bytes,
      ..
  }) => ...
  ```

  `DeclaredGeometry::new` builds one, so a caller can still construct the
  error in their own tests.

  The `what` label says which buffer was refused: `"GIF canvas"`,
  `"FITS pixel buffer"`, `"OpenEXR sample buffers"`,
  `"Radiance pixel buffer"`, `"JPEG XL frame buffer"`,
  `"WebP frame buffer"`, `"TIFF page pixel buffer"`, `"TIFF file body"`,
  `"image file body"`. It is a human-readable label rather than a
  compatibility promise: the wording may change and new decoders add new
  labels, so branch on `geometry` or on the variant, never on the string.

  **WebP comes along too**, which is what #686 asked for and what I initially
  got wrong. It looked like one of four formats reporting the `image` crate's
  shape, but the four are not alike underneath: JPEG, PNG and single-image
  TIFF are refused inside `image`'s own decoder through `Limits::reserve`, so
  there is genuinely no libviprs price and no declared geometry behind them.
  WebP had both, from `decoder.dimensions()` and
  `decoder.output_buffer_size()`, and fabricated an `image::ImageError` to
  look like the other three. Since the frames refused are set by the
  comparison and not by the error type, that consistency was costing a caller
  the geometry and the price and buying nothing.

  **Two things this does not do.** JPEG, PNG and single-image TIFF keep the
  `image` shape, for the reason above. `JxlError::DecoderAllocLimitExceeded`
  also stays, because it is `jxl-oxide`'s own tracker refusing an internal
  buffer at a size it does not report out, and a file can trip either without
  tripping the other. `is_alloc_limit` covers all three so a caller does not
  have to know the split, and it answers the same in a build with or without
  the `jxl` feature, since that variant exists in both.

  **What `is_alloc_limit` deliberately says no to**, since one of them looks
  like a false negative: `DimensionLimitExceeded` and `PageLimitExceeded` are
  different ceilings, and so is
  `SourceError::Raster(RasterError::ByteBudgetExceeded)`, which
  `Raster::ppm_load`, `csv_load` and `matrix_load` return through this same
  enum with a message reading "needs N bytes, exceeding the M-byte allocation
  budget". That M is `DEFAULT_MAX_ALLOC_BYTES`, the raster construction
  ceiling, not `DecodeLimits::max_alloc_bytes`, so raising the decode limit
  does nothing about it. The predicate's whole test is "does raising
  `max_alloc_bytes` fix this", and all three fail it.

  `geometry` is an `Option` rather than three flat fields because the
  whole-file read prices a file's length on disk, which says nothing about the
  geometry declared inside it. Reporting `0x0x0` there would have been a lie
  in a field a caller reads.

- `resize`, `shrink`, `reduce` and `affine` take the premultiply bracket's
  alpha ceiling from the raster's interpretation instead of from its storage
  depth, so a float raster tagged `ScRgb` brackets against `1.0` and one tagged
  `Rgb16` against `65535` (issue #664). An untagged raster resolves to the same
  ceiling it always had, and the unsigned carriers stay on the depth rule
  deliberately, so an 8-bit buffer someone labelled `Rgb16` still premultiplies
  against 255 rather than coming back black.

  `max_alpha` was derived from the depth, which is right for the unsigned
  carriers by accident: an untagged `Rgba8` resolves to `Srgb` and 255, an
  untagged `Rgba16` to `Rgb16` and 65535. A float carrier has no depth-implied
  ceiling at all, so the tag is the only thing that can say what "fully opaque"
  means, and `colourspace(Interpretation::ScRgb)` hands back exactly that
  combination: an `RgbaF32` of scene-linear 0..1 samples, which the old rule
  bracketed against 255.

  `vips_resize` premultiplies nothing of its own, and the binary confirms it:
  the same float RGBA resizes to identical bytes under `multiband`, `b-w`,
  `srgb`, `scrgb` and `rgb16`. The bracket lives in `vips_affine`
  (`affine.c:553`) and `vips_thumbnail` (`thumbnail.c:835`), both of which
  reach it through `vips_premultiply` / `vips_unpremultiply`, and those default
  `max_alpha` from `vips_interpretation_max_alpha` (`header.c:195`). Measured
  on vips 8.18.6, an 8x8 constant float RGBA `(100, 20, 3, 1.5)` through
  `premultiply | resize 0.5 | unpremultiply` comes back `100 20 3 1.5` untagged
  and `66.666671752929688 13.333333969116211 2 1` under scRGB, and
  `affine "0.5 0 0 0.5"` on its own gives the same three-tag table because
  `vips_affine` calls the pair itself.

  You do not need an out-of-range alpha to see it. lanczos3 rings, so resizing
  a hard transparency edge pushes the resampled alpha above the source's
  maximum, and the stored alpha is clipped to the ceiling on the way out: a
  16x2 edge fixture puts `1.0152533054351807` in the output untagged and
  exactly `1` under scRGB. So committed reference images of a resized float
  scRGB raster with alpha will need regenerating.

- The premultiply bracket rounds through `f32` where it used to compute in
  `f64` and round once at the store, and that moves **unsigned** output bytes
  as well as float ones (issue #664, found while measuring the above).
  `vips_premultiply` writes `OUT nalpha = (OUT) clip_alpha / max_alpha` with
  `OUT` = float for every carrier this crate has (only a DOUBLE input widens to
  DOUBLE, `premultiply.c:229-232`), and multiplies the colour by that
  already-rounded value; `vips_unpremultiply` mirrors it with `OUT factor`. So
  the bracket rounds twice on an 8-bit RGBA exactly as it does on a float one,
  the same shape #631 found in the standalone pair.

  Measured against the code this branched from, on pseudo-random data, a 64x64
  `Rgba8` `resize(2.0)` moves 6 of 65536 samples and a 32x32 `Rgba16`
  `resize(0.5)` moves 4 of 1024, every one of them by a single count. Those are
  the ones that were wrong: against `premultiply | resize | unpremultiply` on
  vips 8.18.6, read back as FLOAT and quantised the way libviprs quantises, the
  new bytes agree on 65536 of 65536 and 1024 of 1024 where the old ones agreed
  on 65530 and 1020. The two 8-bit samples that move in the pinned fixture sit
  on `59.500003814697266` and `226.5` in vips's float, and the old `f64`
  expression put both a hair below and rounded them the wrong way.

  Float output moves by an ulp on the same fixtures, and `affine` moves with
  it. `vips_affine` premultiplies into a FLOAT image, interpolates that, and
  lets `vips_unpremultiply` read the FLOAT result back, so there are three
  `f32` rounding points on that path rather than two, and the interpolation
  itself accumulates in `f64` because `BILINEAR_FLOAT` uses `double`
  coefficients. All three are reproduced now, and the 8x8 constant table and a
  4x4 `affine "0.8 0.15 -0.15 0.8"` fixture are both bit-exact against the
  binary. Dropping any one of them shows: without the accumulator rounding, 9
  of that fixture's 64 samples move off the binary's value.

- Every conversion into `srgb`, `rgb16`, `b-w`, `grey16` and `hsv` now
  produces different output bytes, because the linear -> sRGB store goes
  through the libvips lookup table instead of evaluating the transfer
  function (issue #581). This is a parity fix, not a change of intent: the
  new bytes are the ones vips 8.18.4 produces.

  libvips never evaluates the sRGB curve per pixel. `calcul_tables`
  (`colour/LabQ2sRGB.c:126-146`) rounds `range` samples of it to integer
  codes once, in `float`, and `vips_col_scRGB2sRGB` (`:282-353`) and
  `vips_col_scRGB2BW` (`:385-428`) then interpolate linearly between two of
  those already-rounded entries and finish the chord with `rintf`, which
  rounds halves to even. Three quantisations, none of which an analytic
  `f64` encode has. Sweeping the neutral LabS L codes against the binary,
  `Labs -> b-w` used to differ on 5434 of 32768 and `Labs -> sRGB` on 16295
  of 98304, always by exactly one count and in both directions; both are now
  exact. On a 21x21x21 Lab grid `grey16` went from 1323 of 9261 to 0 and
  `rgb16` from 3223 of 27783 to 25, the remainder being an unrelated
  `f32`-versus-`f64` difference in the scRGB value itself, which only a
  16-bit carrier is fine enough to see.

  `sharpen` moves with it. It was carrying its own tolerance on the grounds
  that it convolves 16-bit LabS, but the deviation was never in the
  convolution: it was in the sRGB store the result comes back through. The
  same goes for two `colourspace` cells that were pinned at one LSB. All
  three are exact now and the tolerances are gone.

  If you have committed reference images produced by an older libviprs, they
  will need regenerating against vips rather than against the previous
  output.

- sRGB -> HSV truncates its hue and saturation codes instead of rounding
  them (issue #581, found while fixing the above). `sRGB2HSV.c:113-117`
  writes both into an `unsigned char`, and the C drops the fraction on that
  store; libviprs was handing them out unrounded and letting the writer
  round, which missed vips on about a third of the two bands (measured
  45370 of 138528 codes over a 46176-pixel sRGB grid, now 0). The hue's
  ratio is an `f32` division there too, which decides another 299 of them.
  It stayed hidden until now because the analytic sRGB encode produced flat
  greys where the table produces a real spread, and a flat grey has no hue
  or saturation to get wrong.
- `MetadataValue` is `#[non_exhaustive]` (issue #609). An exhaustive `match`
  on it downstream needs a `_ =>` arm now. Nothing else changes: the attribute
  is on the enum rather than on its variants, so `MetadataValue::Int(3)`, the
  `From` impls and the `as_*` accessors all keep working untouched.

  Four is not the number of types a vips metadata field can have. A `.v`
  trailer this crate reads today can carry `VipsArrayInt`, `VipsArrayDouble`
  and `gboolean` fields, which it can only forward opaquely, and #573 needs an
  array variant for the per-frame GIF delays. Adding that variant to an
  exhaustive enum is a major bump, and it would be a major bump for a reason
  nobody enjoys explaining. Doing it now, while the cost is one `_` arm, is
  the cheap moment, and it puts the enum where every other growable public
  enum in the crate already sits: `tests/non_exhaustive_enums.rs` registers 21
  of them and this one had simply escaped the list.

  Unlike the on-disk half of the same question (#565), this break is one
  `cargo semver-checks` can see, which is exactly why it was safe to leave
  until it was worth doing and why it is worth doing before the variant lands
  rather than after.
- Integer-precision convolution divides by `rint(kernel.scale)`, the scale on
  the mask that was passed in, where it used to divide by the
  brightness-corrected scale `vips__image_intize` derives from it (issue #547).
  `conv`, `convsep` and `compass` move output bytes wherever rounding the
  coefficients changes the mask's overall gain, which takes at least one
  coefficient that does not already round to itself, and they move on every
  carrier: uchar, ushort and the float-input arm alike. `sobel`, `scharr`,
  `prewitt`, `canny`, `gaussblur` and `sharpen` do not move at all, because
  every mask they build has integer coefficients over an integer scale and the
  correction is a no-op there.

  The correction was never the divisor. `vips_convi_gen` reads the scale and
  the offset off `convolution->M`, the mask the caller handed in
  (`convolution/convi.c:757-760`); `vips_convi_build` shadows `M` with the
  intized copy only for as long as it takes to harvest the integer
  coefficients (`convi.c:1179-1181`) and never writes that copy back. So the
  `out_scale` `vips__image_intize` computes is dead for `convi` and live only
  for the approximate paths this crate does not implement, `conva` and
  `convasep`. libviprs threaded it into the division, which is a different
  operation from the one libvips performs.

  It was not a rounding nit either. On `Kernel { data: [[3.0, 0.4, 0.4, 0.4,
  0.4]], scale: 1.0 }` the correction lands on `-1`, so a 5x1 grey field of
  100s came back `[0, 0, 0, 0, 0]` where vips 8.18.4 answers
  `255 255 255 255 255`. Black where the reference is white, from a mask any
  caller can build out of the public two-field `Kernel`. Measured over 126
  fractional masks on four fixtures, 191 of 504 outputs disagreed with
  `VIPS_NOVECTOR=1 vips conv --precision integer` before this change and 30 do
  after, and all 30 are the corner below.

  That corner is the one place the new divisor cannot follow libvips, because
  there is nothing there to follow. `vips_convi_gen` holds the scale in an
  `int`, so a mask scale below 0.5 leaves it at `0` and C divides by it:
  measured on 8.18.4 at scale 0.4, the two integer arms answer `0` (aarch64
  `sdiv` returns zero instead of trapping, which is not a defined result, and
  x86 would trap) and the float-input arm prints `inf`. libviprs nudges a
  divisor of zero to `1`, which is the guard `vips__image_intize` writes for
  its own copy at `convi.c:895-897` and the only total answer available. A
  caller who wants a sub-unit scale at integer precision should scale the
  coefficients instead, or use `Precision::Float`, which has no `int` in the
  path and divides exactly.

- `Raster::compass` refuses a `times` outside `1..=1000` where it used to
  accept anything above zero (issue #547, found in review). That is the range
  libvips declares on the property,
  `VIPS_ARG_INT(class, "times", 101, ..., 1, 1000, 2)` at
  `convolution/compass.c:162-167`. GObject refuses to *set* an out-of-range
  value, which is not the same as refusing the call. Measured on 8.18.4 with
  a 3x3 ones mask over a 4x4 black image,
  `vips compass a.v o.v m.mat --times 1` and `--times 1000` run, while
  `--times 0`, `--times 1001` and `--times 100000` each draw
  `value "N" of type 'gint' is invalid or out of range for property 'times'
  of type 'gint'` out of GObject. The CLI carries on at the property's
  default of 2 rather than exiting, so the out-of-range number never reaches
  a convolution in vips at all.

  Checking the low end only left the high end wide open, and `times` is a
  `u32` on this surface. `u32::MAX` reserved a result vector of 4.29 billion
  rasters, on the order of 400 GB of address space, and then started that many
  whole-image convolutions: no error, no ceiling, and nothing back inside half
  a minute. The refusal is the typed
  `ConvolutionError::TimesOutOfRange { times, min, max }`, which replaces
  `ConvolutionError::ZeroTimes` and covers both ends of the range at once.
  ~~`ZeroTimes` has never been in a release~~, and the enum is
  `#[non_exhaustive]`.

  **The struck half was wrong when it was written** (issue #947), and it was
  the sentence a 0.4.0 caller matching that variant would have read to decide
  whether any of this reached them. It told them it could not.
  `ConvolutionError::ZeroTimes` shipped in `v0.4.0`: it is the enum's variant
  at `v0.4.0:src/convolution.rs:182`, constructed at `:839` and documented at
  `:821`, introduced on 2026-07-11 in `2b9f9caf`, nine days before the tag on
  2026-07-20, and `git tag --contains 2b9f9caf` answers `v0.4.0`. So anyone on
  0.4.0 who matched `ZeroTimes` does have to move to `TimesOutOfRange`, and
  the `#[non_exhaustive]` half is what makes that a behaviour change rather
  than a compile error: their match already carried a wildcard arm, so the
  variant they were naming simply stops arriving.

  It is struck through rather than deleted, following the #501 and #920
  entries below, which were annotated rather than rewritten when later PRs
  falsified them so the record shows what changed. What is different here is
  that this one was never true, so a reader needs to see both the sentence
  that shipped and the correction rather than only the correction.

  `tests/changelog_release_claims.rs` answers this class against `git tag`
  now. "Has this identifier ever been in a release" is decidable, and nothing
  was deciding it, which is the same shape as `merge-gate.yml` claiming the
  crate had no `unsafe` of its own when it had ten (#897).

  Worth being explicit that this is a divergence rather than a match, because
  the accepted range is identical and that makes it easy to skim past: vips
  hands back an image for `--times 1001`, computed at 2, and libviprs hands
  back an error. Convolving twice when a thousand rounds were asked for is a
  wrong answer wearing a warning, and the warning goes to stderr where a
  library caller never sees it. The `# Divergence from stock libvips` section
  in `crate::convolution` carries the measurement and the reasoning.
- `Raster::arrayjoin` no longer clamps `across` to the number of images
  (issue #577). A value larger than the list used to collapse into one full
  row; it now lays out that many cells wide and leaves the trailing ones
  background, which is what vips does. Anyone passing an `across` above their
  image count gets different output geometry out of the same call, with no
  error to notice it by, so it is worth grepping for.

  Measured against vips 8.18.4 on two inputs whose sizes differ, a 3x2 and a
  2x3, so the grid cell is 3x3 (`vips black a.v 3 2; vips black b.v 2 3;
  vips arrayjoin "a.v b.v" o.v --across N`):

  | `across` | vips | libviprs before | libviprs now |
  |---|---|---|---|
  | 1 | 3x6 | 3x6 | 3x6 |
  | 2 | 6x3 | 6x3 | 6x3 |
  | 3 | 9x3 | 6x3 | 9x3 |
  | 5 | 15x3 | 6x3 | 15x3 |
  | 10 | 30x3 | 6x3 | 30x3 |

  `shim` follows `across` rather than the image count with it, since
  `arrayjoin.c:259-260` sizes the row as `hspacing * across + shim *
  (across - 1)`: the same pair with `--across 4 --shim 2` is 18x3, where the
  clamp gave 8x3.

  An explicit `across` outside `1..=1000000` is now the typed
  `ConversionError::AcrossOutOfRange` instead of being silently clamped.
  That is the range libvips declares on the property
  (`VIPS_ARG_INT(class, "across", 4, ..., 1, 1000000, 1)` in
  `arrayjoin.c:400-406`), and GObject refuses both ends before the operation
  is built, so `--across 0` and `--across 1000001` never produce a grid there
  either. The default is unchanged and is not range checked, because vips
  assigns `join->across = n` straight to the struct field and bypasses its own
  property check the same way.

- `decode_tiff_page` indexes pages from **zero**, where it used to index from
  one (issue #566). `decode_tiff_page(p, 0)` is now the first image and used to
  be an error; `decode_tiff_page(p, 1)` is now the *second* image and used to be
  the first. Every call site that passed a page number has to lose one, and the
  break is silent on a multi-page file, so it is worth grepping for rather than
  waiting to be told.

  The old numbering disagreed with libvips, whose `page` argument is `min: 0`
  on `tiffload`, `pdfload`, `gifload`, `heifload` and `webpload` alike
  (measured against 8.18.4: `vips tiffload --page 0` loads the first image, and
  `--page 1` on a single-page file fails with "TIFF does not contain page 1").
  Anyone moving a pipeline across read the wrong page with no error to show for
  it. It also disagreed with the `tiff` crate underneath, where
  `seek_to_image(0)` is the first IFD, so the function was converting between
  the two conventions for nobody's benefit. A TIFF has no page numbers of its
  own to justify the offset either: the IFD chain is a linked list.

  The frames/page model in #564 is the reason to move it now rather than later.
  That model exposes frames as a sequence, a sequence in Rust is indexed from
  zero, and a `frames()` accessor starting at 0 sitting next to a
  `decode_tiff_page` starting at 1 would be a permanent source of off-by-ones.

  **PDF page numbers are unchanged and remain 1-based.** `extract_page_image`
  and its siblings read a numbering the document carries itself, `PdfInfo`
  reports that numbering, and the CLI's `--page` exposes it to users on those
  terms. The rule across the crate is that a document's own page number is
  1-based and a position in a sequence of frames is 0-based.

  A raster from `decode_tiff_page` now also carries `n-pages`, so the count
  that bounds `page` comes back with the pixels and is readable through
  `Raster::get_n_pages`. vips attaches the same field on every TIFF load,
  single-page files included. The out-of-range error names both the index and
  the count instead of relaying the `tiff` crate's seek failure.

- `Raster::encode_webp` takes a `webp::SaveOptions` carrying a `Compression`
  and a `Keep`, where it used to take a bare `quality: u8` (issue #568). There
  is no lossy WebP encoder reachable in pure Rust: `image-webp` 0.2.4's
  `encoder.rs` writes a `VP8L` chunk and has no quality knob anywhere in it. A
  `quality` argument the encoder throws away inverts the contract — ask for
  quality 10, get a lossless file possibly larger than the PNG you started
  with — and it is a semver time bomb, because the day a lossy encoder lands
  every existing `encode_webp(10)` would silently start emitting small lossy
  files in a patch release. Making quality unrepresentable turns that into a
  compile error now instead. `Compression` is `#[non_exhaustive]`, so
  `Lossy { .. }` can join it as a minor bump.

  A 16-bit raster is also refused rather than narrowed, with a message naming
  the remedy. vips narrows the same input by a right shift of 8, silently
  (measured: 255 becomes 0, 65535 becomes 255). The reason not to copy that is
  internal consistency: `Raster::cast` to an 8-bit format *clips*, so an
  automatic narrow inside the encoder would disagree with the crate's own cast
  while looking like it did the same thing. Cast first and the narrowing is
  yours.

- `Raster::encode_jxl` takes a `jxl::SaveOptions` carrying a `Compression`,
  where it used to take a bare `lossless: bool` and always return
  `EncodeError::Unsupported` (issue #620). It now encodes, and the argument it
  used to take could only ever have meant one thing: there is no lossy JPEG XL
  encoder reachable in pure Rust, because `zune-jpegxl` is a lossless modular
  encoder with no VarDCT path anywhere in it. `encode_jxl(true)` becomes
  `encode_jxl(jxl::SaveOptions::default())` and `encode_jxl(false)` has no
  spelling at all, which is the point: `jxlsave`'s `distance`, `Q`, `tier` and
  `effort` have nothing behind them here, so none of them is a field this crate
  accepts and discards. `Compression` is `#[non_exhaustive]`, so
  `Lossy { distance }` can join it as a minor bump the day there is an encoder
  for it.

- `decode_svg` takes a `SvgOptions` instead of a bare `Option<f64>` DPI
  (issue #502). It used to be `decode_svg(data, Some(144.0))`, and it is now
  `decode_svg(data, SvgOptions { dpi: 144.0, ..Default::default() })`. The old
  shape had nowhere to put `scale` or `unlimited`, which are two of the three
  load options vips `svgload` actually takes, and growing it to a third
  positional argument would have broken every call site anyway. The function
  also moved from `crate::foreign_stubs` to the new `crate::svg`, but the
  crate-root spelling `libviprs::decode_svg` is unchanged.

- `colourspace` to `labs` now truncates the LabS code toward zero instead of
  rounding it, so the output bytes of every conversion into `labs` change
  (issue #556). `Lab [50, 0, 0]` came out as `16384` and is now `16383`, which
  is what vips 8.18.4 prints: `50 * 32767/100` is exactly `16383.5`, and
  `colour/Lab2LabS.c:66-68` clips in `double` and then assigns into a
  `signed short`, so C drops the fraction rather than rounding it. The `a` and
  `b` channels had the same defect at the `256` scale. Truncation here is
  toward zero and not floor, which is a distinction LabS is the only space in
  this module to make, being the only signed carrier: `a = -0.501953125`
  scales to `-128.5` and vips answers `-128`, not `-129`.

  Every route into `labs` is affected, not only `Lab -> Labs`, because
  `vips_Lab2LabS` is the last stage of all of them (`colour/colourspace.c:229`
  onward). Expect codes to move by one count, and by at most one.

- `Lab <-> Labs` takes the direct route libvips gives it
  (`{ LAB, LABS, { vips_Lab2LabS } }` at `colour/colourspace.c:246` and
  `{ LABS, LAB, { vips_LabS2Lab } }` at `:310`) instead of meeting at the XYZ
  hub (issue #556). This is not the optimisation it looks like. `Lab -> XYZ ->
  Lab` leaves a residue of a few parts in 1e6, because `lab_f` switches at
  `t < 0.008856` and `lab_to_xyz` at `L < 8.0` and those rounded decimals are
  not mutual inverses. Rounding used to absorb that residue; truncation cannot,
  so a code that should land on a whole number loses a whole count whenever the
  residue is negative. `Lab [0, -128, 1]` is `[0, -32768, 256]` in vips and was
  `[0, -32767, 255]` through the hub. Coming back the other way the hub drifts
  in the shadow branch instead: `Labs [983, 256, -256]` is
  `[2.999969482421875, 1, -1]` in vips and was `[2.99994, 1.00052, -1.00021]`.

  `Lch <-> Labs` and `Cmc <-> Labs` are hub-free in libvips too (`:280`,
  `:297`, `:312`, `:313`); they took the hub until issue #583, below.

- `Lch <-> Labs` and `Cmc <-> Labs` take the direct routes too, so the output
  bytes of conversions between those spaces change (issue #583). libvips joins
  them without an XYZ step (`{ LCH, LABS }` at `colour/colourspace.c:280`,
  `{ CMC, LABS }` at `:297`, `{ LABS, LCH }` at `:312`, `{ LABS, CMC }` at
  `:313`) and this port sent them round the hub, which costs the same whole
  count issue #556 found on `Lab <-> Labs`: the `Lab -> XYZ -> Lab` residue is
  a few parts in 1e6 and truncation turns that into a lost count whenever the
  exact code is a whole number.

  Coming back out of `labs` the damage was larger and more visible, because a
  neutral LabS code is *exactly* neutral. vips answers `C = 0, h = 0` for
  `LabS [0, 0, 0]`; the hub pushed `a` and `b` off zero and then read a hue off
  the noise, giving `C = 5.57e-4, h = 338.199` at every `L`. Both `Lch` and
  `Cmc` inherited that. On a 700-pixel swept grid the hub missed vips on 181 of
  the 2100 `Lch -> Labs` channels, 748 of the `Labs -> Lch` ones and 681 of the
  `Labs -> Cmc` ones; all three are now exact.

  The LabS quantiser also rounds its input to `f32` before scaling, which moves
  a further count on some inputs into `labs` from any space. `Lab2LabS.c:59`
  reads a `float` image and every libvips route into LabS hands it one, so the
  quantiser never sees double precision. Under the old rounding that was
  invisible; under truncation it decides counts. `LCh [0, 1, 30]` is the case
  that shows it: `sin(30 deg)` is `0.49999999999999994` in `f64` and exactly
  `0.5` as `f32`, so `b * 256` is either `127.99999999999999` or `128.0`, and
  vips answers `128`.

  `Cmc -> Labs` is exact on the neutral axis and wherever libvips' CMC inverse
  tables agree with this crate's bisection, but not everywhere: libvips inverts
  `Lcmc`, `Ccmc` and `hcmc` through tables sampled every 0.1
  (`colour/UCS2LCh.c:66-135`) and this crate bisects the forward function
  instead, which is the more accurate of the two. Where a LabS code sits a hair
  above a whole number the two land on opposite sides of it. That divergence
  predates this change and is unrelated to the routing: handed libvips' own
  `Cmc -> Lch` output, this crate reproduces libvips' `Cmc -> Labs` codes on
  all 2100 channels of the same grid.

- `smartcrop(Attention)` picks a different crop on any image that carries an
  alpha band, and the pixels of `resize` / `reduce` / `shrink` / `affine` move
  wherever an alpha lands near zero (issues #603, #604). Both are parity fixes
  towards vips, so output that was wrong is now right, but output bytes for
  shipped operations do move and a caller pinning them will see it.

  `smartcrop` first. `vips_smartcrop_build` premultiplies once into float and
  hands the result to `vips_resize`, which explicitly does **not** premultiply
  ("This operation does not premultiply alpha. If your image has an alpha
  channel, you should use premultiply on it first", `libvips/resample/resize.c`),
  so the analysis image is still premultiplied when the argmax is taken and
  every transparent pixel is still at colour 0. libviprs' `resize` premultiplies
  on its own — a deliberate divergence from the C namesake, issue #458 — so it
  was un-premultiplying the already-premultiplied analysis image on the way out,
  the colour hiding behind transparent pixels came back amplified by
  `max / alpha`, and those bright fake regions dominated the edge and skin
  scores. On `rgba.png` at 80x60 that is the difference between (124, 84) and
  vips' (20, 124), which is now what you get. The fix drops the alpha band
  before the shrink, which is exactly what vips computes: it discards the band
  immediately after the resize anyway (`extract_band(0, "n", 3)`), and a
  resample that does not premultiply is per-band independent.

  That asymmetry is the real trap and it is now written down in the
  `resample` module docs, because it will catch the next operation that composes
  on `resize`: **never hand `resize` an image you have already premultiplied.**

  Second, the un-premultiply guards. libvips damps the factor to zero inside a
  dead zone, `factor = fabs(alpha) < 0.01 ? 0 : max_alpha / alpha`, and clips
  the alpha it stores with `VIPS_CLIP(0, alpha, max_alpha)`
  (`libvips/conversion/unpremultiply.c`). libviprs tested only `alpha == 0.0`
  and clipped neither end. That is not a theoretical gap: a lanczos resample
  undershoots, so an alpha dipping to 0.003 or going slightly negative at a hard
  transparency edge is ordinary, and dividing by it multiplies the colour by
  ~333 or flips its sign into a saturated result. The literal `0.01` is absolute
  in whatever units the alpha band carries and is deliberately not scaled by
  `max` — measured on 8.18.4, `alpha = 0.02` on a `(100, 100, 100, alpha)` pixel
  gives 5000 under scRGB, 1275000 under the 255 default and 327675008 under
  RGB16 — so it works out to `0.01 / 255` of full scale on the 8-bit and float
  carriers and `0.01 / 65535` on the 16-bit ones. The two guards stay separate,
  as they are in C: the factor divides by the raw alpha so that an alpha
  overshoot and the colour overshoot that came with it still cancel, and only
  the stored alpha is clipped.

  `premultiply` keeps no dead zone, and that asymmetry is libvips' rather than
  an omission: premultiply multiplies by the alpha, so a near-zero one damps
  instead of amplifying and there is no division to blow up. What it does have
  is the mirror-image clip — the normalising factor is built from a clipped
  alpha while the stored alpha stays raw, the other way round from
  un-premultiply — and that is now ported too, so the bracket cancels on a round
  trip. On the unsigned 8- and 16-bit carriers every one of these guards is
  inert, which is why nothing but the float resample paths moved.

- A pixel layout now has one spelling everywhere it is observed, so
  `PixelFormat::has_alpha`, `with_alpha`, `without_alpha` and
  `Interpretation::for_format` answer differently for the tuple spellings of a
  layout that also has a named variant (issue #531). `FloatF32(4).has_alpha()`
  was `false` and is now `true`; `Multi8(1).with_alpha()` was `Multi8(1)` and is
  now `Rgba8`; `Interpretation::for_format(FloatF32(4))` was `Multiband` and is
  now `Srgb`. `Raster::new`, `Raster::zeroed` and the decoders behind them store
  the canonical spelling, so `decode_exr` on an RGBA file reports `RgbaF32`
  rather than `FloatF32(4)`, and the manifest writes `"rgbaf32"` rather than
  `"floatf32:4"`.

  `PixelFormat`'s tuple variants are public, so `FloatF32(4)` is constructible
  and names exactly the layout `RgbaF32` names. `with_channels` canonicalises and
  direct construction did not, and nothing reconciled the two, so which answer
  you got depended on which spelling you happened to be holding. That is not
  only a wart in memory: `PixelFormat` is written into the persisted manifest,
  the writer emitted `"floatf32:4"` and the reader turned it back into
  `RgbaF32`, so the value read off disk was not the value written to it, hashed
  differently, and disagreed about alpha. Two places in this crate were already
  minting the alias: `decode_exr` built `FloatF32(n)` straight from the channel
  count, so a four-channel EXR reported no alpha while `resize` consults exactly
  that to decide whether to premultiply, and `invertlut` did the same from its
  column count.

  Reading is unchanged and deliberately so: `"floatf32:4"`, `"multi8:3"` and the
  rest still load, and still canonicalise, so a manifest written by an older
  build keeps working. Refusing them would have turned a silent mismatch into a
  hard failure on data already on disk.

  `PixelFormat::canonical` and `PixelFormat::is_canonical` are new and public.
  You need them only if you built a format yourself and want to compare it with
  one of ours, since `PartialEq` and `Hash` stay derived and so still tell the
  two spellings apart.

- `Extend::White` inks its fill from the raster's interpretation instead of
  from its sample depth, so a float raster tagged `ScRgb` fills with `1.0` and
  one tagged `Rgb16` with `65535` where both used to fill with `255` (issue
  #667). That covers `embed` and `gravity` in `extract`, and the white taps
  `affine` and the interpolating resamplers read outside the input. An untagged
  raster keeps the fill it always had.

  vips inks a white border with `(int) vips_interpretation_max_alpha(in->Type)`
  (`embed.c:280`), so the tag picks the ink and the depth never does. libviprs
  was reading the depth in two places that did not even agree with each other:
  `TapFetch::fill_value` gave 255 for every float carrier, and `embed` computed
  `bpc == 1 ? 255 : 65535`. Both go through one `white_ink` now, and
  `colourspace(ScRgb)` hands back exactly the raster that made it visible, an
  `RgbaF32` of scene-linear 0..1 samples that used to get a border 255 times
  too bright.

  There is a second half, and it is why the integer carriers move at all.
  `vips_region_paint` only writes that ink as a number when the image is float
  (`FILL_LINE(float, ...)`, `region.c:936`); on an integer image it `memset`s
  the buffer with it (`region.c:922`), which keeps the low byte of the ink and
  repeats that byte across every byte of the sample. On the ordinary tags it is
  invisible, since 255 memset over a `u16` is 65535 again, which is why a
  depth-derived ceiling has served this long. On scRGB it is very visible: the
  ink is 1, so a `u8` raster tagged scRGB fills with 1 and a `u16` one with
  `0x0101`, which is **257**.

  I ported the 257. It is not white in any sense and it is plainly an artefact
  of the paint mechanism, but it is what the oracle produces, and the other
  reading of the intent (clamp the ink into the carrier's range, giving 1) is
  not whiter, it is black. A `u16` buffer tagged scRGB is an incoherent thing
  to be holding in the first place, so neither answer serves anybody... and a
  port that quietly improves on the binary is one you can no longer check
  against it.

  Measured on vips 8.18.6, `vips embed in.v out.v 1 1 10 10 --extend white`,
  reading the corner:

  | carrier | multiband | srgb | rgb16 | grey16 | scrgb |
  |---|---|---|---|---|---|
  | uchar | 255 | 255 | 255 | 255 | 1 |
  | ushort | 65535 | 65535 | 65535 | 65535 | 257 |
  | float | 255 | 255 | 65535 | 65535 | 1 |

  Float `embed` stays unimplemented rather than newly wrong: `read_s` and
  `write_s` still panic on any depth that is not 1 or 2 bytes, so the float row
  is `resample`'s alone for now (issue #694).

  `vips affine --extend white` reproduces that table cell for cell **on a
  raster without an alpha band**, because it builds its resampling border with
  `vips_embed` (`affine.c:534`). It cannot once the raster carries alpha:
  `vips_image_hasalpha()` sends `vips_affine` through a premultiply into a
  **float** image before it paints the border, so `FILL_LINE(float, ...)` runs,
  the memset never happens, and the border lands on the plain interpretation
  maximum. Measured on 8.18.6 by solving the ink back out of a half-pixel
  bicubic shift over a constant input, since a plain identity never samples
  past the edge and shows no border at all:

  | bands | tag | alpha | `embed` | `affine` |
  |---|---|---|---|---|
  | 3 | `srgb` | no | 65535 | 65534.7 |
  | 4 | `srgb` | yes | 65535 | collapses to 255 |
  | 3 | `scrgb` | no | 257 | 256.0 |
  | 4 | `scrgb` | yes | 257 | collapses to 1 |
  | 1 | `b-w` | no | 65535 | 65534.7 |
  | 2 | `b-w` | yes | 65535 | collapses to 255 |

  The alpha rows differ in kind and not in degree, since `--extend white` and
  `--extend black` produce the same output there. libviprs paints the ink into
  the raster's own domain and premultiplies afterwards, so on an alpha raster
  it keeps the memset values, and `affine_white_on_an_alpha_raster_keeps_the_memset_ink`
  pins all three cells rather than leaving the gap implied. Moving the paint to
  the other side of the premultiply is a change to the ordering rather than to
  the ink, so it is issue #692's and not this one's.

- **`Jp2kError::SignedComponent` is gone**, replaced by
  `Jp2kError::MixedComponentSignedness` and `Jp2kError::SignedInverseYcc`
  (issue #905). A signed component is a carrier now rather than a refusal, so
  the variant that said "a raster has no signed sample carrier" was describing
  something that is no longer true. `Jp2kError` is `#[non_exhaustive]`, so a
  `match` with a wildcard arm is unaffected; one that named the variant moves
  to the two above, and the file that used to reach it, a plain signed
  codestream, now decodes.

- **Breaking (cast): a float sample narrowing to an integer format is now
  truncated toward zero, where it used to be rounded to nearest** (issue #561).
  `Raster::cast` and `Raster::try_cast` are the operations that move, and so is
  anything that narrows through them, `Raster::freqmult` included. This changes
  output bytes for a public API shipped in 0.4.0: casting `1.7` to `Gray8` now
  gives `1` where it used to give `2`, and `254.6` gives `254` where it used to
  give `255`. Roughly half of all fractional samples shift down by one.

  The old behaviour was simply wrong against libvips. `cast.c:566-567` says
  "Floats are truncated (not rounded). Out of range values are clipped", and
  vips 8.18.4 agrees on every row I measured: `1.7` to `1`, `2.5` to `2`,
  `3.999` to `3`, `254.6` to `254`, and on the wider target `300.9` to `300`.
  libviprs answered one above vips on all five. The rustdoc made it worse by
  claiming the rounding and claiming parity with `vips_cast` in the same
  paragraph, so it promised libvips compatibility while describing
  libvips-incompatible behaviour; both halves of that are corrected, and the
  doc now scopes the parity claim to the formats `PixelFormat` can actually
  carry.

  Clipping and the `NaN` pin do not move. Those already matched vips (below
  range to `0`, above range to `255` or `65535`, `NaN` to `0`), and there are
  now tests pinning each so the next change to this arm cannot quietly take
  them with it. The truncation is `f64::trunc`, not `f64::floor`, which reads
  as a distinction without a difference today because every carrier here is
  unsigned and a negative sample clips to `0` before the rounding mode can
  show. C's `(int)` conversion truncates toward zero, so `trunc` is the form
  that stays correct once a signed carrier lands (#516).

- **Breaking (WebP and GIF encode): `Raster::encode_webp` now takes a
  `webp::SaveOptions` instead of a `quality: u8`, and the three GIF stubs
  `encode_gif`, `encode_gif_interlaced`, and `encode_gif_dither` collapse into
  one `Raster::encode_gif(gif::SaveOptions)`** (issue #563). Both still return
  the same typed `EncodeError::Unsupported` they always have, so nothing that
  worked stops working, but the call sites have to be updated.

  The WebP change is the one with teeth. vips `webpsave` takes a `Q` factor
  *and* a `lossless` flag, and quality only means anything on the lossy path.
  The only pure-Rust WebP encoder libviprs can reach is lossless-only and has
  no quality knob at all, so the `quality` argument was going to be accepted
  and thrown away. That inverts the contract (ask for quality 10, get a
  lossless file possibly larger than the PNG you started from) and it is a
  semver time bomb: the day a lossy encoder lands, every existing
  `encode_webp(10)` silently starts producing small lossy files in a patch
  release. Quality is now unrepresentable rather than ignored, as a
  `#[non_exhaustive] webp::Compression` whose only variant is `Lossless`, so
  `Compression::Lossy { .. }` can be added later as a minor bump.

  **Upgrading:** `im.encode_webp(80)` becomes
  `im.encode_webp(webp::SaveOptions::default())`; `im.encode_gif()` becomes
  `im.encode_gif(gif::SaveOptions::default())`; `im.encode_gif_interlaced()`
  becomes `im.encode_gif(gif::SaveOptions { interlaced: true,
  ..Default::default() })`; and `im.encode_gif_dither(d)` becomes
  `im.encode_gif(gif::SaveOptions { dither: d, ..Default::default() })`.
  Neither options struct is `#[non_exhaustive]`, so struct literals and
  `..Default::default()` both work from outside the crate.

- **Breaking (`.v` container): a file tagged `OkLab` or `OkLch` now carries the
  real libvips interpretation codes `30` and `31` in its header `Type` word,**
  so it interoperates with vips instead of only with libviprs (issue #535).
  libvips 8.18 assigned those codes (`VIPS_INTERPRETATION_OKLAB` and
  `VIPS_INTERPRETATION_OKLCH`, `libvips/include/vips/image.h:115-116`), but
  libviprs still wrote the private extension codes `1000` and `1001` it had
  picked while libvips had none. The consequence ran both ways: a `.v` written
  by real vips came back tagged `Multiband`, because `30` matched no arm of the
  reader and the raster fell through to format inference, and a `.v` written by
  libviprs was unreadable as OkLab anywhere else. This changes what goes on
  disk: newly written files hold `30` / `31` where they used to hold `1000` /
  `1001`. The change is one-way. The reader keeps `1000` and `1001` as legacy
  aliases, so files libviprs has already written still load with their
  OkLab/OkLch tag intact, but nothing emits those codes any more, and a file
  written by this version does not read as OkLab on libviprs 0.4.0 or earlier.
  **Upgrading:** nothing to do to keep reading the files you already have. The
  aliases are permanent, not a deprecation window: `1000` and `1001` stay
  reserved for OkLab/OkLch forever and will never be reused, because retiring
  them would silently re-break every `.v` libviprs has already written. To make
  an already-written file readable by vips, re-encode it with this version
  (load it and save it again); there is no in-place header rewrite.

- **A `.v` written by this version does not hand its attached fields back to
  libviprs 0.4.0**, because the metadata trailer is now the XML document vips
  reads rather than libviprs's own JSON. That break lives in the file format
  rather than in the API, so `cargo semver-checks` cannot see it and this file
  is the only place it can be caught.

  A `.v` file libviprs writes is now readable by real vips, metadata and all,
  and no longer makes it print a warning on every open (issue #546). The
  trailer after the pixel data was libviprs's own JSON. libvips parses that
  slot as XML, so `vipsheader -a` on any file the crate wrote answered

      VIPS-WARNING **: error reading vips image metadata: VipsImage: XML parse error

  and then threw the whole metadata block away. Since `.v` exists for vips
  interop, and is the only format here that round-trips a float raster, that
  hit exactly the people moving compute intermediates between the two tools:
  they lost their ICC profile, their EXIF blob and their orientation, and got
  a warning they could not act on.

  The warning fired even for a raster with no metadata at all, because the
  writer always appended the 41 bytes of
  `{"orientation":1,"fields":{"entries":[]}}`. Nothing is written there now
  when there is nothing to say, which fixes the common case on its own.

  Everything else goes out as the XML document vips writes, `<root>` with a
  `<header>` and a `<meta>` block of `<field type="..." name="...">` elements.
  The four `MetadataValue` variants land on the four GTypes vips can
  round-trip: `gint`, `gdouble`, `VipsRefString`, and `VipsBlob` as base64.
  The reader takes both that and the old JSON form, so every `.v` already
  written keeps its metadata, and a `.v` vips itself wrote now reads whole
  rather than down to its orientation tag.

  Two places where this deliberately does not copy vips byte for byte. It
  escapes only what XML needs, so non-ASCII text survives: vips's own writer
  tests `*p < 32` on a signed `char` (`libvips/iofuncs/target.c:821`), which
  catches every byte of a multi-byte UTF-8 sequence, and `vips copy` over a
  `.v` carrying `café ☃ 日本` rewrites it as `caf&#x23c3;&#x23a9; …`
  irreversibly. And a field name containing a quote is escaped as `&quot;`
  where vips writes a backslash and leaves the attribute unterminated.

  **libviprs 0.4.0 reads a `.v` written now for its pixels, its geometry and
  its orientation, and not for its attached fields.** Its reader only takes a
  trailer as metadata when the first non-whitespace byte is `{`, and no byte
  sequence is both that and the XML vips requires, so vips interop and full
  field recovery on 0.4.0 cannot both hold. Nothing errors, and it runs one
  way only: this build reads every older file completely.

  Forward compatibility is kept and is better than it was. A `<field>` whose
  `type` this build does not know is carried opaquely and written back byte
  for byte, same as before, but now the carrier is vips's own encoding, so
  vips reads the carried field too. The one thing that cannot survive the
  format change is a value carried out of an *old JSON* trailer: spelling it
  in XML would mean interpreting it, which is the one thing a carried value
  does not allow, so a raster still holding one keeps the JSON trailer rather
  than losing it.

- **`csv_save` and `matrix_save` write what libvips `csvsave` and
  `matrixsave` write, which is not what they wrote before, and both now
  return `Result` instead of `Vec<u8>`** (issue #958). The bytes change for
  any raster with more than one band, `csv_save`'s bytes change for every
  raster, and both signatures move from infallible to
  `Result<Vec<u8>, EncodeError>`.

  Measured on the pinned 8.18.6 against a 3x2 sRGB ramp (pixels
  `(1,100,200) (11,101,201) (21,102,202)` over
  `(31,103,203) (41,104,204) (51,105,205)`): `vips csvsave` writes
  `102\t103\t105\n105\t107\t109\n` where `csv_save` used to write
  `1,11,21\n31,41,51\n`, and `vips matrixsave` writes
  `3 2\n102 103 105\n105 107 109\n` where `matrix_save` used to write
  `3 2\n1 11 21\n31 41 51\n`. Both saves carry libvips' `mono` saveable
  flag, so a wider image goes through the same sRGB -> linear -> Rec.709
  luminance -> sRGB lookup-table conversion
  `Raster::colourspace(Interpretation::Bw)` already keeps bit-exact against
  libvips (issue #581), not a band-0 read. `csv_save` also swaps its
  separator from a comma to a TAB, which is what `csvsave` writes despite the
  format's name; `csv_load` now reads either, so it still reads what it used
  to write as well as what it writes now. A one-band raster is untouched,
  whatever its interpretation tag, which is what libvips itself does too:
  measured the same way, `matrixsave` on a 1-band image writes identical
  values whether it is tagged `matrix`, `b-w` or `multiband`.

  The signature change is why both now return `Result`: a multi-band raster
  whose interpretation this crate's colourspace machinery has no route for
  (an untagged multiband raster is the ordinary case, since
  `Interpretation::for_format` tags one `Multiband` by default) has no mono
  conversion to perform. `vips_image_write` would still guess a colourspace
  from the band count for that case; this crate refuses
  ([`EncodeError::Encode`]) rather than guessing one with no oracle
  measurement behind it, the same "refuse rather than diverge silently"
  choice the rest of this crate already makes.

  The old behaviour was never a documented promise about matching vips; it
  was `matrix_save`'s own doc claiming libvips `matrix` format parity while
  writing band 0 in commas, which this closes rather than renaming away
  from. `.csv` and `.mat` are also save routes now; see the Added entry.

- **The PMTiles writer deduplicates within a window, not at any distance**
  (EPIC #1135, issues #1137, #1138, #1139, #1140, #1141, #1142). `Writer`
  stored every distinct payload exactly once however far apart two identical
  tiles arrived, because it kept a `HashMap<[u8; 32], u64>` of every payload it
  had ever seen. That table was the writer's memory: ten million distinct
  payloads cost about a gigabyte of peak RSS, and the table alone was the
  largest single allocation in the process. It is a fixed-capacity 8-way
  set-associative window now, LRU inside the set, sized by the new
  `WriterOptions::dedupe_memory_bytes` (8 MiB by default, which tracks 129,056
  payloads).

  **Two identical payloads further apart than the window are stored twice.**
  That is the break, and it has three consequences worth naming separately.

  **Archive size can grow.** A pyramid whose distinct payloads repeat at long
  range now writes some of them more than once, so the same tile set can
  produce a larger `.pmtiles` file than 0.4.0 wrote. The two cases that
  dominate are unaffected: a photograph has no duplicate tiles to miss, and a
  blank or solid-colour tile recurs constantly so it never leaves the window.
  Raise `dedupe_memory_bytes` past the number of distinct payloads to get the
  old behaviour exactly, at 65 bytes a payload.

  **The archive stops being a pure function of the tile set once either table
  evicts.** Whether two identical payloads share a blob depends on how far
  apart they *arrived*, so two different insertion orders of the same tiles can
  now produce different bytes. There are two tables that decide it and both are
  keyed on recency: the window, and the smaller repeat table that records which
  staged offsets a second tile pointed at. So a window large enough to catch
  every duplicate is not on its own enough, because an offset that falls out of
  the repeat table is placed twice as well. One budget covers both, at 65 bytes
  a payload, and byte-identity across shuffled insertion orders holds whenever
  it covers the whole job. That is the condition a **reproducible** or
  deterministic build has to meet deliberately rather than inherit. The data
  region is still laid out in tile id order and `clustered` is still true, so
  nothing about a reader changes.

  **`Writer::distinct_payload_count` is `Writer::staged_payload_count`.** The
  old name asserted the property that just stopped being unconditional. It
  counts payloads staged, which is the distinct count only when the window
  caught every duplicate.

  What the trade buys is a writer whose memory does not grow with the payload
  count at all. Measured on a counting allocator at two million distinct
  payloads, with a 4096-record sort buffer and a 1 MiB dedupe budget, peak live
  heap went from 274,850,044 bytes to 1,212,460, and that second figure is the
  same at 257 distinct payloads. Peak RSS at ten million distinct payloads is
  36.0 MB, at `WriterOptions::default()`, against the 1,083.8 MB this crate's
  own writer documentation used to quote. The two figures come from different
  options rather than different builds, and the build profile moves neither
  materially. Both harnesses ship beside the tests (`one_rss_row` and the cells
  around it in `tests/pmtiles_bounded_memory.rs`), so both tables can be taken
  again rather than believed.

  Two things in the writer do still grow with the **tile** count, and the
  review found them while checking that claim. The run table is 16 bytes per
  spilled run, so it grows as `tiles / sort_buffer_records`, and the leaf
  pointer list is 24 bytes per leaf. Both shrink as the option beneath them
  grows, which is the opposite of the sort buffer and makes
  `sort_buffer_records` a crossover rather than a direction: the sort costs
  about `24 * S + 16 * tiles / S`, smallest at `S = sqrt(2 * tiles / 3)`, and
  **lowering it past that point raises the writer's memory**. Measured at
  262,144 tiles, a 32-record buffer peaks 172,800 bytes higher than a
  512-record one. The field's rustdoc called itself "the writer's memory
  ceiling for the sort" and now carries the arithmetic instead.

### Added

- **A sink can ask the engine for its tiles in tile id order** (EPIC #1135,
  issue #1145). `TileSink::emission_order` answers with the new
  `sink::EmissionOrder`, which is `Cascade` by default: levels from full
  resolution down, row-major inside a level, which is the order every run has
  always used and costs nothing. A sink that answers `TileId` gets the overview
  level first, then each level below it, in Hilbert order inside a level, and
  strictly ascending across the whole run. `PmTilesSinkBuilder::ordered_emission`
  is the opt-in for an archive.

  It exists for `Layout::Arrival`, which appends each payload into the
  destination as it arrives, so the file's byte layout is the arrival order. An
  ordered run therefore gets back the two things that layout gave up: the
  archive is a pure function of the tile set rather than of the thread
  schedule, and its data region is in tile id order, with no reordering pass,
  no staging file and no copy.

  **It costs a third more raster memory.** The levels come out of the cascade
  in exactly the opposite order to the one tile ids run in, because each level
  is the downscale of the level above it, so an ordered run holds every level's
  raster at once rather than one at a time. The levels below the top sum to a
  third of it. `MemoryTracker` is charged for all of it, so
  `peak_memory_bytes` reports the real figure. Nothing else moves: the
  extraction is still parallel and the tiles in flight are still bounded by
  `EngineConfig::buffer_size`.

  Two smaller differences worth knowing. `LevelStarted` and `LevelCompleted`
  arrive smallest level first on an ordered run, because they describe the
  emission. And a coordinate the PMTiles id space cannot address sorts last
  rather than being reshuffled, so the sink refuses it exactly as it would
  have.

- **The tile-codec numbers, re-measured against the encoder that shipped**
  (issue #1134). `docs/tile-codec-benchmarks.md` is the procedure behind the
  JPEG, PNG and lossless WebP figures for a vector CAD sheet: one `viprs
  pyramid` run per cell over `blueprint.pdf` at 150 dpi, reporting tile bytes,
  deduped bytes, distinct payloads, archive size, allocated blocks and
  filesystem entries, with PSNR and an ink-mask IoU against the lossless tree
  beside it. `scripts/tile-fidelity.py` is the analysis half.

  It exists because #1132 replaced the JPEG encoder the day after the run
  behind #1134 was taken, so half of that record describes code that is no
  longer in the tree. The document says which cells that took out, and it
  carries the control that says the two runs saw the same pixels: this run's
  tiles through libjpeg at #1134's four knob settings reproduce its four
  totals to the byte.
- **`TileSink::check_resume_mode`** (issue #1150). A defaulted hook the engine
  asks once, before the run and before anything touches the output, with the
  `ResumeMode` it was configured with. A sink that cannot honour a mode refuses
  it there, and the engine surfaces the refusal as `EngineError::Sink`. It
  takes the mode rather than answering a `supports_resume` flag because a sink
  can have a different answer per mode: `PmTilesSink` honours `Overwrite` and
  `Verify` and refuses `Resume` alone. The default answers `Ok` and forwards
  through `TileSink::inner_sink`, so an existing sink behaves exactly as it
  did and an external one never has to know the method exists.

- **The PMTiles writer can append straight into the destination** (EPIC #1135,
  issue #1143). `WriterOptions::layout` and `WriterOptions::with_layout` take
  the new `pmtiles::Layout`, which is `TileId` by default and changes nothing
  for anyone who does not ask for the other one.

  `Layout::Arrival` opens the destination at the first `add_tile`, reserves the
  first 16384 bytes for the header and the root, and appends tile bytes from
  there. At finalize the metadata and the leaf section go **after** the tile
  data and the reserved prefix is filled in. So there is no `.data` staging
  file, every tile byte is written once and read never, and a run's scratch
  drops from a second copy of the tile data plus the index to the index alone.

  This is legal because v3 fixes the position of one thing, the 127-byte
  header, and requires the root inside the first 16384 bytes. Everything else
  may be relocated, and a tile entry's offset is relative to the start of the
  tile data section rather than to the file, so a payload's offset is settled
  the moment it is written. go-pmtiles v1.31.2 `verify` accepts it: its
  `lengthFromHeaderWithPadding` branch is exactly this layout's size.

  **One thing stops being true under it, which is why it is not the default.**
  The bytes depend on the arrival order, so two shuffled insertion orders of
  the same tiles no longer produce the same archive: that property is a
  statement about tile id order. `clustered` was the second one when this
  landed and is not any more, see the entry below.

  It also costs file size on small archives. An arrival archive is
  `16257 - root_length` bytes larger than the tile id one, because the unused
  part of the root budget is padding. On a pyramid with a full root that is
  nothing; on an archive of a few kilobytes it roughly quadruples the file.

- **`clustered` is measured rather than declared, so an arrival-order archive
  can earn it** (issue #1144). `pmtiles::Layout::Arrival` used to report
  `clustered = false` unconditionally, because the flag was read off the
  layout. It is computed now, as the writer settles each payload's offset:
  walking the entries in tile id order, a blob either starts where the blobs
  before it ended or lies wholly inside them, which is what a deduplicated
  back reference looks like, and anything else clears the flag.

  So a caller feeding tiles in tile id order under `Layout::Arrival` now gets
  an archive `pmtiles extract` accepts, where before it got a `false` that was
  wrong about its own bytes. A caller feeding them in any other order still
  gets `false`. `Layout::TileId` is unchanged and still always reports `true`,
  which the same tracker now has to earn rather than assert.

  Nothing about the archive's bytes moves except header byte 96, and only
  under `Layout::Arrival`.

- **A pyramid reader can be asked for a tile's length, and for its structure
  once** (issue #1130). Three additions to
  `libviprs::pyramid_reader`, all defaulted so no existing backend has to move:
  `PyramidReader::tile_len`, whose default is the length of what `tile`
  returns; `PyramidReader::structural_summary`, returning the new
  `StructuralSummary`; and three fields on `PyramidDescription`,
  `source_width`, `source_height` and `overlap`, reachable through
  `with_source_size` and `with_overlap`.

  `self_check` and `addressed_tiles` are defaulted views over
  `structural_summary` now. They were two questions about one walk and a
  verify was asking both, so an archive verify ran `validate::validate` twice,
  ten lines apart, under a run lock that guarantees the archive cannot change
  between them. Overriding either of them still works; overriding the summary
  pays for one walk.

  `PmTilesPyramidReader` implements `tile_len` through the new
  `pmtiles::Reader::tile_span`, a thin wrapper over the directory walk
  `get_tile` already does, and `DirectoryPyramidReader` implements it with
  `fs::metadata`. `EngineResult` gains `tile_evidence`, which is
  `Some(TileEvidence::LengthsFromTheIndex)` or
  `Some(TileEvidence::PayloadsRead)` for a `pyramid_verify` run and `None` for
  everything else.

- **The `CadDecoder` contract and the CAD primitive IR** (issue #1029). A new
  always-compiled `libviprs::cad` module carrying `CadDecoder`, `CadDrawing`,
  `CadSource`, `CadView`, `PrimitiveSink` and `DecodeReport`, and the eight
  primitives a drawing decodes into: `Line`, `Polyline`, `Arc`, `Circle`,
  `Ellipse`, `Spline`, `Polygon` and `Text`. No new dependency, and no new
  Cargo feature: the module is arithmetic, `Vec` and `thiserror`, all of which
  were already here.

  Curves stay curves. An `Arc` is a centre, a radius and two angles, a
  `Spline` is a degree, a knot vector and control points, and a `Polyline`
  carries its bulges verbatim. Tessellation needs a deviation budget and the
  budget depends on tile zoom, so a decoder that tessellated would bake in a
  tolerance it is not in a position to choose. Coordinates are 3D for the same
  reason: projecting to a plane is also a choice, and it belongs downstream.

  Every primitive has private fields and a validating constructor, so a
  malformed entity becomes a typed `CadError` its provider reports as a
  `Diagnostic` rather than geometry the tiler trusts. A `NaN` coordinate, a
  zero-length normal, a non-positive radius, an arc that sweeps nothing, a
  knot vector too short for its control points and a polyline of one vertex
  are all refused by name, with the value quoted.

  `DecodeReport` is structured from the start: bounded retained diagnostics
  with a dropped count so a hostile drawing cannot exhaust memory through the
  reporting channel, per-kind primitive counts so fidelity loss is measurable,
  and an `is_complete` that starts `false` — "the loop ended" and "the loop
  ended for a good reason" look identical from outside, so a truncated decode
  cannot pass itself off as a short drawing.

  `Text` carries a contract rather than a convention, because two independent
  readers of the same drawings disagreed about what the text said and both
  disagreements were silent. One returned `\U+220545,6` where the other
  returned `∅45,6`; one returned `""` for a multiline attribute whose text the
  file carried all along. So a primitive's text is the decoded, user-visible
  string: `Text::new` refuses a string carrying an undecoded `\U+XXXX` (MIF)
  or `\M+NXXXX` (CIF) transport escape, and refuses the empty string, and the
  provider files `DiagnosticCode::TEXT_ESCAPE_NOT_DECODED` or
  `TEXT_NOT_RECOVERED` instead. Both defects are unrepresentable in the IR.

  This is the contract only. Nothing in the crate reads a DWG yet: the
  ACadSharp provider, the MVT encoder, the tiler and the viewer land
  separately, and the provider is the part that gets a Cargo feature.
- **The PMTiles read-side transport seam** (issue #1121), behind the existing
  `object-store-sink` feature and adding no dependency. `ObjectStore` gains
  two defaulted methods, `get_range` and `size`, so the trait the write side
  already injects now answers reads too; `libviprs::pmtiles::ObjectStoreRangeReader`
  bridges it onto `RangeReader`; and `PmTilesPyramidReader` takes its transport
  as a defaulted type parameter with a new `try_from_object_store`
  constructor. `RangeReader` is also implemented for `Box<R>` and `Arc<R>`,
  which is what lets a runtime-chosen backend go into `Reader<R>` at all.

  Nothing existing moves. `ObjectStore`'s new methods are defaulted, and
  `PmTilesPyramidReader` still means `PmTilesPyramidReader<FileRangeReader>`,
  so every call site of `try_open`, `from_reader` and `reader()` compiles
  untouched.

  Still no HTTP or S3 client in this crate, and issue #1119 records that as a
  permanent decision rather than a gap: the transport belongs to the consumer
  that already has one, and `read_range` is the only method it has to write.

- **`ResumeMode::Verify` against a PMTiles archive** (issue #1122), through a
  new sink capability rather than a storage enum or a downcast.
  `TileSink::open_pyramid_reader` answers `Some(reader)` for a sink that can
  open what it wrote, and `verify::pyramid_verify` checks the pyramid through
  `PyramidReader` instead of stat-ing one file per coordinate under a
  checkpoint root. The method is defaulted to forward through
  `TileSink::inner_sink`, so a wrapper sink gets it free and an external sink
  keeps compiling; `FsSink` answers `None` and a tree verify still goes to
  `raster_verify`, which re-renders from the source and compares bytes.

  `PyramidReader` grows `self_check` and `addressed_tiles`, and
  `PyramidReadError` grows `StructuralDefects`. `addressed_tiles` is the check
  nothing had before, in either backend: a pyramid that addresses MORE tiles
  than the plan resolves every coordinate it is asked about and is still not
  the pyramid that plan produced, and no per-coordinate sweep can see it.

  `PmTilesSink` therefore stops refusing `ResumeMode::Verify` at `build()`.
  `ResumeMode::Resume` is still refused by name and the reason has not
  changed: the writer's staging is not reconstructible from a checkpoint, so
  a resumed run would publish an archive with every pre-crash tile silently
  absent. `PmTilesSink::checkpoint_root` is still `None`, because a Verify
  reads the archive and needs no root.

  One behaviour change to know about: a Verify run over an archive now builds
  a sink, so it takes the advisory run lock and creates `<archive>.job` for
  the life of the run, where before it was refused before anything was
  created. The sidecar is removed with the sink that took it.
- **`libviprs::pyramid_migrate`** (issue #1118), which turns a pyramid that
  already exists as a `{z}/{x}/{y}` tree into a PMTiles archive without going
  back to the source image. `migrate_to_pmtiles` takes any `PyramidReader`, a
  `PyramidPlan`, a destination and a `MigrateOptions`, so archive-to-archive
  works too; `migrate_directory_to_pmtiles` is the same call with the plan
  taken off the `DirectoryPyramidReader` that was already holding it. It walks
  one tile at a time, so a tree that does not fit in memory still converts, and
  it keys the archive's payload table on the content hash, which is where a
  mostly blank pyramid gets nearly free.

  `MigrateReport` carries `coords_visited`, `tiles_written`, `tiles_absent`,
  `distinct_payloads` and `spilled_run_count`. Those are positive controls
  rather than progress reporting: a migration that wrote nothing produces a
  structurally valid empty archive, and so does a migration over an empty tree,
  and without the counts every assertion downstream of either passes.

  The plan is a parameter and there is no flag to infer one. A directory of
  tiles does not say what its level indices mean, how big a tile is or which
  layout placed it, and each of those guessed wrong produces an archive that
  `pmtiles verify` passes with every tile at the wrong tile id. Reading such an
  archive back through this crate cannot catch it either, because the same
  wrong plan un-applies the permutation it applied.

  Four refusals, three of them the ones `PmTilesSink` already makes and with
  the same errors: a layout not addressed by `(z, x, y)`, `TileFormat::Raw`,
  and any resume mode but `Overwrite`. The fourth is
  `SinkError::MissingField("MigrateOptions::tile_format")` for a source that
  will not say what its bytes are, because defaulting to PNG there writes a
  `tile_type` byte nobody measured.

- **`libviprs::sink_pmtiles::layout_is_zxy`** (issue #1118) is public. The sink
  and the migration both have to refuse the same set of layouts, and a second
  copy of `matches!(layout, Xyz | Google)` is a second place to update the day
  that pair changes.

- **`libviprs::pmtiles::reader::MAX_CACHED_LEAVES` and
  `MAX_CACHED_LEAF_ENTRIES`** (issue #993), the two public constants the
  PMTiles reader's leaf cache is bounded by: how many decoded leaf directories
  it holds and how many directory entries it holds across all of them. The
  second is the memory bound and the first is derived from it.

  They replace `LEAF_CACHE_ENTRIES`, which was added and never released under
  that name. Both words in the old pair meant "entries" and neither meant the
  same thing, so the docs had to bold **count** and **entry** to keep them
  apart, and a name needing bold to disambiguate is a name failing.

- **PMTiles v3 format primitives** (issue #987). A new always-compiled
  `libviprs::pmtiles` module carrying the 127-byte v3 header, the `(z, x, y)`
  to `u64` Hilbert TileID mapping and its inverse, a bounded LEB128 varint, the
  directory `Entry` model with the spec's column-oriented delta encoding and
  its run-length rule, the libviprs metadata schema under a `vnd.libviprs` key,
  and an object-safe `RangeReader` with a positional-read `FileRangeReader`
  over a local file. No new dependency: the spec's gzip is `flate2`, which was
  already here.

  This is the format layer only. The indexed reader, the streaming writer and
  the sink integration land separately, and nothing in the crate writes a
  `.pmtiles` file yet.

- **A streaming PMTiles v3 writer** (issue #989). `libviprs::pmtiles::Writer`
  takes tiles in any order, stores one blob per distinct payload, and assembles
  a spec-correct archive at `finish()` through a staged temp file, an `fsync`
  and an atomic rename, so a run that is interrupted or fails leaves the
  destination untouched rather than a partial archive wearing a complete one's
  name. `Writer::create` is the path flavour and `Writer::try_new` writes into
  any `Write + Seek`.

  Peak memory does not grow with the tile count. The per-tile index is spilled
  to an append-only log and externally sorted at finalize, the entry list is
  spilled and streamed into leaf directories one chunk at a time, and payloads
  are copied one blob at a time. What does scale, and cannot not, is the
  content hash table, which is bounded by the number of *distinct* payloads the
  same way `DedupeIndex` already is.

  The data region is written in TileID order and `clustered` is `true`. The
  issue asked for arrival order and also for a byte-identical archive from two
  arrival orders, and those cannot both hold; the root has to fit in the first
  16384 bytes, so its size is unknown until the entries are sorted and the
  payloads are copied at finalize whichever layout is chosen. Given the copy
  happens anyway, TileID order costs one pass and buys determinism, an honest
  `clustered`, and read locality.

  Archive-level dedupe is unconditional and keyed on the content hash the
  caller passes in. It deliberately does not consult `DedupeStrategy`, which
  defaults to `None` and under which `DedupeIndex::record` returns `WriteNew`
  for every call by design: storing one blob per payload is a property of the
  archive, not of the engine's blank-tile policy. `DedupeIndex::content_digest`
  is new and exposes the digest the engine already computed, so nothing is
  hashed twice.

  The writer is pinned against `go-pmtiles` v1.31.2 rather than against this
  crate's own reader, byte for byte: fed the tiles out of a reference archive,
  it reproduces that archive's decompressed root directory and its tile data
  section exactly.

- **`PyramidStorage`, the type that names where a pyramid lands** (issue #992).
  A new always-compiled `libviprs::storage` module holding one enum.
  `PyramidStorage::PmTiles` is one indexed PMTiles v3 archive carrying every
  tile, the directories that index them and the pyramid's metadata, and it is
  what `default()` answers. `PyramidStorage::Directory` is the tree of loose
  files under `{z}/{x}/{y}` that `FsSink` has always written. Both re-export
  from the crate root, along with `PMTILES_EXTENSION`.

  **Purely additive, on purpose.** `EngineBuilder::new(source, plan, sink)`
  still writes the sink it is handed, `FsSink` and `Layout` are untouched, that
  third argument was always required, and no caller that compiles today
  produces a different byte after this. What is new is an answer to "and if I
  do not choose?", which nobody could ask before, because there was no way not
  to choose. EPIC F's compatibility section says the library stays
  sink-explicit with no silent default flip for downstream Rust consumers, and
  this is that: a stated policy other things derive from rather than a switch
  that redirects anybody's output.

  The behavioural flip is the command line's. `viprs pyramid input.tif` writes
  an archive where it used to write a tree, in libviprs/libviprs-cli#54, which
  is a different repository and a different release.

  Three questions that had nowhere to live before. `PyramidStorage::extension`
  answers `Some("pmtiles")` or `None`. `PyramidStorage::output_path` appends
  the extension rather than substituting it: `PathBuf::set_extension` replaces
  everything after the last dot, so a base of `tiles.v2` would come back
  `tiles.pmtiles` with the `v2` gone. A base that already ends in `.pmtiles` is
  handed back untouched, matched without case, because `city.PMTILES` and
  `city.PMTILES.pmtiles` are two names for one file on macOS and on Windows and
  appending there would write the archive over the base it was derived from.

  `PyramidStorage::accepts_layout` answers `true` for `Layout::Xyz` and
  `Layout::Google` and `false` for `Layout::DeepZoom`, `Layout::Zoomify` and
  `Layout::Iiif`, because an archive keys a tile on a single `u64` derived from
  `(z, x, y)` while those three index a tier rather than a zoom. Google differs
  from XYZ in the order it spells a path on disk and not in what it addresses,
  which is why it fits. And `TileFormat::Raw` has no tile type in the spec at
  all, so raw tiles stay on the directory tree. No method here has a wildcard
  arm, so a third storage or a sixth layout fails to compile rather than
  quietly inheriting somebody else's answer.

  What actually writes an archive is elsewhere: the format and the streaming
  writer are the `pmtiles` module (issues #987 and #989) and the sink is
  `PmTilesSink` (issue #990). `MIGRATION.md` has the upgrade note, including
  the one command that tells a caller how exposed they are, the path and
  extension table, and what to name to keep the tree. This comes out of the
  PMTiles epic, #986.

- **The PMTiles numbers, and the two proofs under them** (issue #993).
  `docs/pmtiles-benchmarks.md` is the procedure behind the figures
  libviprs.org publishes for archive storage: `FsSink` against `PmTilesSink`
  over one source and one plan, reporting wall time, tiles per second, the
  engine's tracked working set, process peak RSS, output bytes and the
  filesystem-entry count an archive collapses to one. Reads cover cold, warm,
  sequential, random and concurrent on both backends. A cheap profile runs in
  seconds and a larger one is opt-in through `LIBVIPRS_BENCH_PROFILE`, and the
  export is a JSON array whose first twelve fields are spelled the way the
  existing scalability data spells them.

  No `criterion` and no `benches/` directory. Criterion measures the
  distribution of many calls to one function, and the numbers that decide this
  comparison are properties of a single run: peak RSS, output size, entry
  count. The harness reuses the `#[ignore]`d wall-clock convention and the
  `MemoryTracker` the engine already reports through `EngineResult`.

  Two claims the format rests on are now measured rather than asserted in
  prose. The writer's memory is watched by a counting global allocator, and
  the peak is held to a formula built from the sort-buffer size and the
  distinct-payload count, with a control that fails a writer whose peak cannot
  move at all. And a read is shown to be the index and the tile: a fabricated
  6 GiB archive, served through a counting `RangeReader`, answers a lookup in
  one or two small ranged reads at offsets past `u32::MAX` and never touches
  its own metadata section. Neither costs a real 4 GiB archive on a CI run;
  the write half of that boundary is the opt-in profile the doc describes.
  This closes out the PMTiles epic, #986.

- **`.tif` and `.tiff` are save routes** (issue #948). `src/encode_tiff.rs` has
  had a working `Raster::save_tiff` with round-trip tests behind it all along,
  and neither save route ever grew a row, so `raster.save("out.tif")` answered
  `SaveError::UnsupportedExtension` from a crate that writes TIFF. Both
  suffixes are wired into `Raster::save`'s extension route and into
  `Raster::encode_to_buffer`'s format route.

  Both and no more: measured on the pinned vips 8.18.6, `tiffsave`'s `vips -l`
  line reads `nocache (.tif, .tiff)`, and `vips copy t.v out.EXT` over `.btf`,
  `.tf8`, `.bigtiff` and `.tfx` is refused with "is not a known file format"
  every time.

  The row writes **uncompressed strips**, which is `tiffsave`'s own default and
  is measured rather than read off the option list: `vips tiffsave t.v d.tif`
  and the same call with `--compression none` write byte-identical 240-byte
  files while `--compression deflate` writes a different 254. Same call as the
  JPEG row taking `jpegsave`'s quality of 75. [`Raster::tiff_save`] stays on
  Deflate for the reason its own doc gives; all three modes are lossless, so
  what separates them is file size.

  Nothing routes through `tiff_save` and nothing should: it is infallible and
  answers a raster it cannot encode with an **empty** buffer, so a save route
  built on it would have written a zero-byte `.tif` and returned `Ok`. The
  routes take a fallible helper and keep the typed refusal.

  `keep_metadata` has nothing to act on, and unlike the GIF, FITS, JPEG 2000,
  Radiance and Netpbm rows that is a **gap** rather than a property of the
  container: TIFF has somewhere to put an ICC profile and `tiffsave` uses it,
  while this build's encoder writes the colour tags and the strips and stops.
  `the_tiff_row_has_nothing_for_the_strip_flag_to_drop` pins the equality, so
  the day the encoder learns to embed one it goes red rather than the flag
  silently doing nothing.

- **A check that every public writer can be reached from a save route**
  (issue #948), `tests/save_route_coverage.rs`. TIFF was the **fourth** time a
  writer landed wired to nothing: #770 (jp2k), #809 (uhdr), #880 (radiance) and
  #882 (netpbm) were each exactly this.

  #881 put a guard behind the *doc*, so the format list a caller reads and the
  arms the dispatch has cannot drift apart, and it has since caught a live
  drift and two mutations. It could not catch TIFF, because a format that was
  never wired at all is absent from **both** halves it compares, and two source
  scans that agree on nothing agree perfectly.

  So this asks the other question. Every `pub fn save_*`, `encode_*`, `*_save`
  and `*save_buffer*` under `src/` needs a row with a `Reach`, checked by set
  equality, so a new writer with no row is red on the commit that adds it. It
  finds 44 today. A `Wired` row names the arms it is reached by and both are
  read back out of the two dispatches; a `Deferred` row means the writer always
  refuses, and the test **calls it** and requires the refusal, so implementing
  HEIF or BigTIFF turns this red and hands whoever does it the routing step
  that got skipped four times; an `Unrouted` row means it writes real bytes and
  has no route on purpose, with the measurement and the issue in the reason.

  The sweep turned up three more writers with no route, filed as issue #958:
  `Raster::csv_save`, `Raster::matrix_save` and `Raster::dzsave_buffer`. Two of
  them do not write what the vips saver they are named after writes, measured
  on a 3x2 RGB ramp on 8.18.6: `csvsave` writes TAB separators and the
  luminance where `csv_save` writes commas and band 0, and `matrixsave` writes
  the luminance too. That wants an answer before a route, so they are recorded
  rather than wired.

- **`.csv` and `.mat` are save routes** (issue #958). `csv_save` and
  `matrix_save` matched the vips saver they are named after (see the Breaking
  entry below), then both are wired into `Raster::save` and
  `Raster::encode_to_buffer`, the same as `.tif`/`.tiff` above: each
  `csvsave`/`matrixsave` registers exactly one suffix, measured on the pinned
  8.18.6 (`nocache (.csv)` and `nocache (.mat)`, both `priority=0, mono`).

  `.mat` carries a second wrinkle the entry closes rather than fixes: vips
  registers `.mat` for `matload` (the MATLAB binary reader) too, and
  disambiguates on the way in by content-sniffing (`is_a`). This crate's
  `SniffedFormat::Mat` sniffs the MATLAB binary signature only, so a `.mat`
  this crate now writes does not decode back through `decode_file` /
  `decode_bytes`. That is the asymmetry `.ppm` carried before #910 taught it
  to read what it writes, and it gets the same treatment here: pinned by
  `matrix_saved_bytes_do_not_decode_back_through_the_sniffer` in
  `tests/save_route_coverage.rs` rather than left as a silent surprise.

  `dzsave_buffer` stays unrouted and its own doc now says why in more detail:
  it writes one uncompressed tile at native resolution tagged `Format="raw"`,
  not a multi-level, per-tile-compressed pyramid, and building the real thing
  means reusing the checkpointed tiling machinery the object-store and
  packfile sinks already run for large distributed jobs, not retrofitting a
  synchronous `Vec<u8>` call into a project of its own.

- **`jp2ksave` labels the alpha channel**, writing the `cdef` box vips writes
  (issue #935). Found by the byte-identity check the tiled save brought in
  with issue #768: three of the
  first four whole-file comparisons matched `vips jp2ksave` exactly and the
  fourth, an `Rgba8` raster, was exactly 34 bytes shorter, which is one `cdef`
  box for four channels.

  The rule is narrower than it looks and it is measured rather than read off
  the source. Over six band counts and six interpretations, 36 files, exactly
  two carry the box: greyscale plus a band, and RGB plus a band. It is **not**
  `vips_image_hasalpha`, which is true for two bands whatever the tag and for
  anything past four, so CMYK plus a band gets no box and neither does a
  five-band image. It is keyed here on the raster's `Interpretation` for the
  same reason the `colr` box is, and that matters for one row: this module
  writes a greyscale `colr` for an untagged two-band raster where vips writes
  unspecified, so keying it on the box would give a compute intermediate an
  alpha channel it never claimed.

  Nine whole-file digests are now pinned against `vips jp2ksave`, four of them
  the shapes that carry the box.

- **`jp2ksave` writes a tiled codestream**, on `SaveOptions::tile_width` /
  `SaveOptions::tile_height`, which default to `jp2k::DEFAULT_TILE_SIZE` and
  so to vips's own 512 (issue #768). The parity gap was wider than the issue
  said: `jp2ksave` sets `tile_size_on` unconditionally, so vips tiles **by
  default** and a 600x600 image it writes reports `tile-width: 512` while this
  crate wrote one tile.

  There is no encoder knob behind it and no route to one. #768 said
  `openjpeg2-pure-rs` keeps `cp_tdx` / `cp_tdy` / `tile_size_on` `pub(crate)`;
  they are `pub`. A correction said they are therefore reachable through
  `pub mod openjpeg`; the module is `pub(crate)`, which a compile probe
  answers with `error[E0603]: module openjpeg is private`. What made the
  feature reachable anyway is the format: JPEG 2000 codes every tile
  independently, so the tile-part for a region is the same bytes whether it
  came from a tiled encode or from a standalone encode of that region placed
  at the same absolute grid coordinates. Each tile is encoded that way and the
  parts are spliced under one main header.

  The evidence is byte identity with the oracle rather than a round trip:
  over 800 combinations of image size, tile grid, band count and sample depth,
  **770 are byte-identical to the codestream `vips jp2ksave` writes**, and the
  other 30 are the one-pixel-wide-tile rows, which this encoder and vips both
  refuse with the same complaint about the resolution count. Three whole-file
  digests are pinned in the suite.

- **`jp2ksave` and `jp2kload` carry more than four bands** (issue #769). The
  ceiling was four and it was the loader's: `hayro-jpeg2000` refuses a
  component set it cannot map onto greyscale, RGB, CMYK or one of those plus
  alpha, so a wider file was one this crate could write and could not read
  back, and the encoder refused rather than writing it.

  Measured, that refusal is a property of the `colr` box and not of the
  decoder. With no colour specification at all the decoder answers
  `ColorSpace::Unknown { num_channels }` for any count and validates the count
  against itself, and that is the arm this module's `interpretation` already
  handled, because it is vips's own guess. So a file the decoder refuses on
  the channel count is handed to it a second time with the `colr` box removed,
  and a bare codestream, for which the decoder synthesises an sRGB box before
  validating anything, is wrapped in a container with an empty `jp2h` instead.
  The retry is gated on the refusal rather than on the count, so a five-
  component file tagged CMYK, which the decoder reads as CMYK plus alpha,
  still reaches it untouched.

  The encoder now stops where the format does, at `Csiz`'s 16384 components,
  so `jp2k::MAX_BANDS` is 16384 rather than 4. Measured against
  `/opt/homebrew/bin/vips` 8.18.6 on 5, 6 and 8 bands at both element widths:
  `N bands, srgb`, every sample identical.

- **`jp2ksave` and `jp2kload` carry signed components**, so `PixelFormat::Int8`
  and `PixelFormat::Int16` save and load through JPEG 2000 instead of being
  refused (issue #905). The format has a per-component `sgnd` flag and vips
  round-trips it exactly, which is what separates this from the 32-bit
  carriers below.

  The split is measured rather than assumed. On `/opt/homebrew/bin/vips`
  8.18.6, `jp2ksave --lossless` then `jp2kload` over a raster holding
  `[-5, 100, -100, 7]`:

  | carrier | reads back | |
  |---|---|---|
  | `char` | `[-5, 100, -100, 7]` | **exact** |
  | `short` | `[-5, 100, -100, 7]` | **exact** |
  | `int` | `[-10, 200, -200, 14]` | doubled |
  | `uint` | offset by 2^31 | no value survives |

  So `Int32` and `Uint32` stay refused because **vips cannot read its own
  files back** and matching it would mean writing a file nothing reads, while
  `Int8` and `Int16` were a gap in this encoder. The two refusals sit one arm
  apart in `sample_depth` and only the measurement separates them.

  On the way out the encoder sets `Ssiz`'s top bit and reads the samples at
  the raster's own signedness. The bytes are cross-checked rather than only
  round-tripped: the `Ssiz` this writes is the `Ssiz` vips writes, `0x87` for
  an 8-bit signed component and `0x8f` for a 16-bit one, and `vips jp2kload`
  reads the files this encoder writes back sample for sample. A round trip
  through one crate agrees with itself whatever convention it picked, so that
  cross-check is the assertion that matters.

  On the way in the loader takes the sign bit off the codestream's own `SIZ`,
  because `hayro-jpeg2000` does not report signedness, and picks the carrier
  by sample kind rather than by byte width. `hayro-jpeg2000` DC-level-shifts
  every component whatever `SIZ` says, so the file's own sample is what it
  returns less `2^(precision - 1)`; one clamp does both jobs, since clamping
  to `[0, 2^p - 1]` and subtracting the shift is exactly a clamp to the signed
  range. The committed `depth12s.j2k` decodes to `[-32768, -16, 0, 16, 32752]`
  now, which is what the capture records for vips, where it used to be
  refused.

  Two signed shapes are still refused and neither is a carrier gap.
  **Components that disagree about the sign bit** have no single carrier, and
  vips refuses the same file: measured, `rgb_lossless.jp2` with component 1's
  `Ssiz` bit flipped and nothing else touched fails with `jp2kload:
  components differ in precision`, while the untouched file decodes. **A
  signed file in the inverse-YCC shape** is refused because vips's answer
  there loses the picture: it subtracts the YCC offset inside the component's
  own signed carrier, so `-112 - 128` wraps to 16, then clamps the result into
  the unsigned range before storing it in a `char`. Measured on the committed
  `sub420.j2k` shape written signed, the red band is 0 at every pixel and the
  blue band wraps past 127 into negatives, `[0, 5, 28]` at pixel 0 against
  `[255, 87, 0]` unsigned.
- **The two frame-buffer prices in `decode_jxl` are pinned as two checks**
  (issue #901). The loader prices the declared frame before feeding any
  frame data and prices the stacked roll after the keyframe count is known,
  and the #748 mutation sweep found that charging one byte per sample in the
  **first** of them left the whole suite green.

  Nothing was wrong with the code. For a single-page file the two prices are
  the same product, so an under-charged pre-check leaves the second refusing
  the identical file at the identical threshold with the identical error, and
  every budget fixture in the module was single-page.

  `tests/jxl_frame_price.rs` uses a two-page 16-bit fixture, sixteen bits so
  a byte-per-sample mutation changes the product at all and two pages so the
  two products differ. The checks then answer at different budgets and report
  different geometry, one byte apart:

  | budget | refused by | geometry reported |
  |---|---|---|
  | 131071 | the frame pre-check | 256x256 |
  | 131072 | the roll check | 256x512 |

  All four mutations of the two calls are red against it, including the one
  that started this.


- **`MetadataValue::DoubleArray(Vec<f64>)`**, the `VipsArrayDouble` half of
  the pair `IntArray` opened in #787, with `as_double_array`,
  `Raster::get_double_array`, the `From` impls, type code 6 and the `.v`
  trailer both ways (issue #852). GIF's `background` is the field it was
  filed for and is attached with it, which makes **every header field
  `gifload` attaches now attached** by this loader.

- **Netpbm is a sniffed container**, so `decode_file` and `decode_bytes` read a
  `.ppm` or `.pgm` this crate wrote (issue #910). It was the only save row whose
  own output could not be read back: `source::sniff` had no variant for it, so
  the file fell through to `image`'s content guess, which recognised the
  container and refused it for want of the `pnm` feature.

  The route goes to `crate::textio`, not to `image`. Enabling `image`'s `pnm`
  would have cost nothing in the lock file, it is `pnm = []` with no dependency
  behind it, and it was still the wrong change: `Raster::ppm_load` has decoded
  `P2`, `P3`, `P5` and `P6` since #77, and the only thing the facade would add
  is `P1`, `P4` and the float `PF`, **none of which `encode_ppm` writes
  either**. A free-looking feature that buys decode paths with no matching
  encode paths still widens what the crate claims.
  The trailer text is measured. I hand-wrote a `VipsArrayDouble` into a `.v`
  and had vips rewrite it: `0.5`, `-1.25` and `3.0000000000000004` come back
  unchanged, `71.0` goes out as `71` and `1e300` as `1.0000000000000001e+300`,
  which is `%.17g`. This writes Rust's shortest round-tripping form instead,
  because that is what `xml_field_of` already does for a scalar `Double` and
  one trailer should not carry two conventions. Every one of those spellings
  parses back to the same `f64` on both sides, so the difference is spelling
  and not value.
- **The signed pixel carriers**, `PixelFormat::Int8`, `Int16` and `Int32`: the
  libvips `VIPS_FORMAT_CHAR`, `SHORT` and `INT` ones (issue #516). With issue
  #517's `Uint32` before them, **every `SampleKind` now has a `PixelFormat`
  behind it**, so `PixelFormat::with_kind` is total and never answers `None` for
  a kind.

  `with_channels` still cannot reach four of the seven, and that is deliberate:
  a byte width does not name a carrier. Two bytes answers `Rgb16` where the
  caller may have meant `Int16`, and four bytes answers the float carrier where
  they may have meant `Uint32` or `Int32`. `with_kind` is the constructor that
  cannot be asked ambiguously.

  Like the other tuple carriers these are compute intermediates with no named
  spelling, so `Int8(n)` is canonical at every band count, and they follow the
  same four-band alpha rule.

  Three refusals, each measured rather than assumed:

  - The `image` crate has **no signed colour type at any width**, so the PNG and
    JPEG encoders and both tile sinks refuse all three. `Int8` is one byte and
    there is still no signed L8, so this is not a width question.
  - JPEG 2000 refuses `Int32` and `Uint32` because vips does not read either
    back: with `--lossless`, `int` 7 returns as 14 and `uint` 7 as 2147483662.
  - JPEG 2000 refuses `Int8` and `Int16` for a different reason. With
    `--lossless`, `char` and `short` rasters holding `[-5, 100, -100, 7]`
    round-trip **exactly**, so the format carries signed samples and this
    encoder cannot write them. That is a gap rather than a limit and is issue
    #905; writing them unsigned would turn -5 into 251.

  The ops whose sample helpers return `u32` refuse the signed carriers with the
  typed error issue #517 added, rather than misreading them: `gamma`,
  `falsecolour`, `msb`, `addalpha`, `bandmean`, `bandbool`, `embed`, `insert`
  and the box filters. Widening those to `i64` is the remainder of #516's parity
  work.

  So the sniffer claims exactly the magics that decode, and the absences are
  asserted rather than implied, because a row in `SniffedFormat::ALL` that
  cannot decode breaks the table's own rule. #910 landed with four claimed and
  `P1`, `P4`, `PF` and `P7` unclaimed, and said the `P1`/`P4` half of that
  assertion was what would go red the day #919 landed. It did, in this same
  release: the entry below moved those two across and `PF` and `P7` are the
  two that stay out.

  The magic is two bytes and no more, which is as loose as `ppmload`'s own
  `is_a`: measured on 8.18.6, a file opening `P5xyzzy` is accepted as `ppmload`
  and then fails with `bad image dimensions`. A sniffer stricter than the
  reference makes files vips reads unreachable, so the refusal stays in the
  loader, where re-tokenising the header gives it a type.

- **A plain `P1` sample is one character**, so the file netpbm's own writers
  emit decodes here (issue #928). `pamtopnm -plain` and `pnmtopnm -plain` write
  a whole row as one unbroken run of digits, `101001010011`, which is what the
  plain-PBM specification says (each pixel is one ASCII `1` or `0`, and white
  space in the raster is *ignored* rather than required). `pnmtopnm` reads that
  straight back to the packed `P4` it came from, so the file is canonical
  rather than odd.

  **This is a deliberate divergence from the oracle.** Measured on the pinned
  vips 8.18.6, `ppmload` tokenises `P1` as whitespace-delimited integers, so it
  takes that row for the single number `101001010011`, calls the first pixel
  ink and invents every pixel after it:

  | source | first row vips reports |
  |---|---|
  | the `P4` it came from | `0 255 0 255 255 0 255 0 255 255 0 0` |
  | ImageMagick's spaced `P1` | `0 255 0 255 255 0 255 0 255 255 0 0` |
  | netpbm's unspaced `P1` | `0 0 255 255 255 255 255 255 255 255 255 255` |

  Neither row of the third is the picture. Copying that is not parity, it is
  keeping a bug the format's own implementation does not have, so this reads
  characters instead.

  The two parses agree wherever vips is right, because a legal sample is one
  character and a space-separated file tokenises identically either way; they
  differ only on files vips already garbles. And this half is the **stricter**
  one: a character that is neither `0` nor `1` is refused by name, where vips
  coerces `x` and `4294967296` into white. `P4` is unaffected, it is packed bits
  with no tokenisation.

- **Netpbm's bitmap forms decode**: `P1` (ASCII) and `P4` (binary) read through
  `Raster::ppm_load` and through the sniffed route, so a `.pbm` vips reads is a
  `.pbm` this crate reads (issue #919). They were the last two magics `ppmload`
  handles that nothing here could decode by any route, named or sniffed.

  **`0` is white and `1` is black**, inverted against every other format in this
  crate, and that is why this is an entry rather than a line. Measured on the
  pinned vips 8.18.6 rather than read out of the spec: a `P1` holding `0 1 1 0`
  comes back `255 0 0 255`. A reader that assumes `0` is black produces a
  perfectly plausible **negative image**, at the right width, the right height,
  the right band count and the right sample kind, so no dimension check, band
  check or allocation check notices. The polarity is one `const fn` carrying
  those four pixels, and it has a direct cell rather than only end-to-end
  coverage, because a direct cell fails on the mutation.

  `P4` packs eight pixels to a byte most significant bit first and pads **each
  row** out to a whole byte, so a 9-wide bitmap is two bytes a row and seven
  bits of the second byte are padding rather than pixels. The fixture is 9 wide
  for exactly that reason: at 8 a dropped `div_ceil` is the identity. Neither
  form carries a `maxval` field, and a file that wrongly has one gets its
  `maxval` read as the first pixel, which is what vips does with it too.

  A truncated `P4` body is refused, where vips accepts it and fills the rows
  that are not in the file with black. vips is not consistent about this: a
  short `P5` body errors on the first pixel read. Inventing pixels is worse than
  refusing bytes, and a short `P5` was already refused here.

  The bitmap route prices the raster it builds, not the body it reads. A `P4`
  body is about an eighth of what it unpacks into, so a budget check placed on
  the packed size would let a caller through at eight times its own ceiling. The
  refusal for a 1033x1031 bitmap names 1 065 023 bytes against the caller's
  512 KiB, not the 134 030 bytes on disk.

  **Decode only, and that is a decision rather than an omission.** The property
  #882 established and #910 restored is that everything this crate *writes* it
  can *read*. It has never been the converse: `P2` and `P3` have decoded since
  #77 and no route has ever written either, so the decode set was already
  strictly wider than the encode set and two more forms leave the invariant that
  matters alone.

  Writing `P4` would need a thresholding policy and there is no oracle to copy.
  Measured on 8.18.6, `vips ppmsave` to `.pbm` thresholds at 128 and then
  right-aligns the last partial byte of every row, where its own reader takes
  those bits from the top of the byte:

  | width | vips wrote | what vips then reads back from its own file |
  |---|---|---|
  | 4 | `0c` | all four white, for an input of `0 1 128 255` |
  | 5 | `1a` | `255 255 255 0 0`, for an input of `0 0 255 0 255` |
  | 9 | `80 01` | the ninth pixel white, where the input was black |
  | 12 | `b2 0c` | the last four white, where the input ended `255 255` |

  Only a width that is a multiple of eight survives that. Matching the oracle's
  bytes means writing files the oracle itself misreads, and writing correct
  bytes means diverging from it, so neither is parity. That is the same ground
  #882 stood on when it left `.pbm` and `.pfm` out of the save routes, that no
  encoder stands behind them.
  `the_bitmap_forms_decode_and_nothing_here_writes_them` pins the asymmetry, so
  the day an encoder does arrive it goes red and says so.

- **`.ppm` and `.pgm` are rows in `Raster::save`, and `"ppm"` and `"pgm"` are
  rows in `Raster::encode_to_buffer`** (issue #882). `Raster::encode_ppm` has
  written binary Netpbm since #77 and neither shared save route could reach it.

  Two of the five suffixes `ppmsave` registers, and the reason it is two is
  measured on the pinned vips 8.18.6. Those five are five different containers,
  not five spellings of one: from the same input, `.ppm` writes a `P6`, `.pgm` a
  `P5`, `.pbm` a `P4` and `.pfm` a `PF`, with a colourspace conversion behind
  each so the file matches the suffix whatever it was handed. `.pnm` writes
  nothing at all: it demands a `multiband` interpretation and was refused for
  `srgb`, for `b-w` **and** for an image explicitly copied to `multiband`, every
  time with `vips_colourspace: no known route from '...' to 'multiband'`.

  `encode_ppm` writes `P5` and `P6` and nothing else, so `.pbm` and `.pfm` have
  no encoder to route to and are not rows, and `.pnm` is not a row because vips
  has not got one either. The table stays what it has always been, a strict
  **subset** of what vips registers: every row is a row vips has, and the gap is
  always in the safe direction.

  **The suffix names the container, which no other row does.** `encode_ppm`
  picks `P5` or `P6` from the band count; `ppmsave` picks it from the suffix and
  converts to suit. Where the two disagree the row refuses, the same call `.hdr`
  makes: no row in this table converts, and these are not going to be the first.
  The alternative is a `P5` body in a file called `.ppm`, which is the one
  outcome neither vips nor Netpbm reads as correct. The refusal names the band
  count and does not read as `UnsupportedExtension`, because this build does
  have a Netpbm encoder.

  `keep_metadata` has nothing to act on: a binary Netpbm file is a three-line
  ASCII header and the raster body, with nowhere for a profile, an EXIF block or
  an XMP packet to live. Asserted, with `.webp` beside it as the control.

  **One asymmetry, pinned rather than left implicit.** Netpbm is the only save
  row whose output this crate cannot read back: `source::sniff` has no variant
  for it and `image` is built without its `pnm` feature, so `decode_bytes`
  recognises the container and refuses it, while `Raster::ppm_load` reads it
  fine. Measured with a probe rather than inferred from an absent grep hit, and
  filed as issue #910, which is a container addition and moves all six guarded
  sites. A check now says so, so the day #910 lands it is the thing that goes
  red.

- **`.hdr` is a row in `Raster::save` and `"hdr"` is one in
  `Raster::encode_to_buffer`** (issue #880). Radiance had a matched
  `float2rad` encoder since #589 and no shared save route could reach it, so
  `Raster::encode_radiance` by name was the only way to write one.

  One suffix, measured on the pinned vips 8.18.6: `radsave`'s entry in `vips -l`
  reads `nocache (.hdr)`, and `vips copy base.v x.rad`, `x.rgbe` and `x.pic` are
  each refused with "is not a known file format". `.pic` is worth saying out
  loud because #506's own title reads `.hdr/.pic`; that is a load spelling
  elsewhere and not a suffix `radsave` saves under. Ungated, because #589 wrote
  the encoder in this crate and it costs no feature.

  **The row refuses rather than casts, and it is the first row in that table
  with an input contract at all.** `radsave` declares `mono rgb` and vips casts
  whatever it is handed, so `vips copy base.v r.hdr` on a 3-band uchar raster
  writes a Radiance file. `Raster::encode_radiance` takes 3-band `f32` and
  refuses anything else, which is its contract since #589, and the extension
  route propagates that rather than growing a conversion: no row in that table
  converts, and this one is not going to be the first. The refusal names the
  raster and does **not** read as `UnsupportedExtension`, which would tell a
  caller this build has no Radiance encoder.

  `keep_metadata` has nothing to act on. A Radiance header carries `EXPOSURE`,
  `COLORCORR`, `PIXASPECT` and the primaries, surfaced as `rad-expos`,
  `rad-colcor-*`, `rad-aspect` and `rad-prims-*`, which are format records the
  way a FITS card is rather than an ICC profile or an EXIF block, and
  `radiance::SaveOptions::default` already takes them off the raster's own
  fields. Asserted, with `.webp` beside it as the control that does differ under
  the flag.

- **`"uhdr"` is a row in `Raster::encode_to_buffer`**, so Ultra HDR is reachable
  from a shared save route and not only through `Raster::encode_uhdr` by name
  (issue #809). It encodes at `uhdrsave`'s own default quality of 75, through
  `uhdr::SaveOptions::default`, and `Raster::encode_to_target` gets it too.

  One spelling and no file extension, both measured on the pinned vips 8.18.6.
  `uhdrsave` registers an **empty** suffix list, `vips copy base.v out.uhdr` is
  refused with "is not a known file format", and the four suffixes `uhdrload`
  claims on the way in (`.jpg`, `.jpeg`, `.jpe`, `.jfif`, at priority 100
  against `jpegload`'s 50) all route to `jpegsave` on the way out, whose output
  `vips uhdrload` then refuses. So `Raster::save` gets **no** Ultra HDR row and
  that absence is now pinned by a check rather than left as a gap somebody
  closes later by making `.jpg` conditional on the raster's shape.

  The row has an input contract the other rows do not, a 3-band `f32` raster
  holding linear-light scRGB, and a raster that misses it is refused with
  `EncodeError::InvalidParameter` naming the raster, not
  `EncodeError::Unsupported` naming the format. This build can write Ultra HDR;
  what is wrong is the input, and a caller can act on that.
- GIF load attaches the three deprecated compatibility fields `gifload`
  attaches beside the modern ones: **`gif-delay`**, **`gif-loop`** and
  **`palette-bit-depth`** (issues #865, #875). `gif-delay` is the first delay
  back in the centiseconds the wire counts, `gif-loop` is the NETSCAPE count
  rather than the play count, so `loop 1` and `loop 0` both give 0 and a block
  holding 3 gives 3, and `palette-bit-depth` is a second copy of
  `bits-per-sample`. GIF was the last animated loader without them, on the two
  fields that are named after GIF.

  Every number came from `vipsheader -f` on 8.18.6, because **`vipsheader -a`
  lists no deprecated compatibility field on any loader**, animated or not.
  Reading them that way produces the opposite finding, that vips had dropped
  the pair.

  `gif-delay` follows the loaded raster rather than the file, which is the same
  deliberate divergence `delay` already makes and the same call `src/webp.rs`
  makes: vips takes it from element 0 of the file's whole array, so
  `anim4.gif[page=2,n=2]` reports `gif-delay: 4` for a raster whose first page
  really has a delay of 80 ms.

- GIF load attaches **`gif-palette`**, the global colour table as one signed
  32-bit word per entry (issue #828). vips packs libnsgif's `R, G, B, A` byte
  quad as a machine integer, so on a little-endian host each entry reads
  `0xFF << 24 | B << 16 | G << 8 | R` and every one of them is negative:
  measured on vips 8.18.6, a table of `(71, 112, 76)` and `(60, 60, 60)` comes
  back `-11767737 -12829636`. The array is the table as it sits on the wire,
  padding included, so a three-colour table has four entries with an
  opaque-black fourth.

  It carries vips's presence rule, which is about the **file** and not the
  window that was loaded: the field is attached only when no frame anywhere in
  the file declares a colour table of its own, so a two-frame file whose frame
  0 has a local table reports no `gif-palette` at `[page=1]` either. Measured
  across seven files and three windows, including a local table byte-identical
  to the global one, which still suppresses it.

  `background` is the one `gifload` header field still not attached, and now
  for a measured reason rather than an expired one: vips stores it as a
  `VipsArrayDouble` and `MetadataValue` has an integer array and no
  floating-point one. Issue #852 is that variant.

- `src/gif.rs`'s module docs carry a table of every `gifload` header field and
  whether this loader attaches it, and the table is **checked**: a test parses
  it out of the source and requires every "attached" row to be present on a
  decoded raster and every "not attached" row to be absent (issue #801). The
  paragraph it replaces named a blocker that had already been removed and a
  field set that had already moved, because nothing held it.

- **`.jp2` is a row in `Raster::save` and `"jp2k"` is one in
  `Raster::encode_to_buffer`** (issue #770). JPEG 2000 was wired into the
  content sniffer on the way in but into nothing shared on the way out, so
  `save("x.jp2")` reported an unsupported extension and
  `encode_to_buffer("jp2k")` an unsupported format, and the only route to the
  encoder was `Raster::encode_jp2k` by name.

  All five suffixes `jp2ksave` registers are live rows, and they are one arm
  rather than five because vips writes the same bytes for all of them.
  Measured on the pinned 8.18.6: `vips copy base.v out.EXT` over `jp2`, `j2k`,
  `jpt`, `j2c` and `jpc` produces five files with one SHA-256 between them,
  while `out.jp2000` is refused as an unknown format. So this is the one row in
  the save table where the suffix does not pick the codec.

  The extension route is gated on the feature, so without it the five fall
  through to `UnsupportedExtension` like any other extension with no encoder
  and the refusal message stops naming them. The format dispatch is **not**
  gated, matching `"jxl"`: `encode_jp2k` without the feature already returns
  `EncodeError::Unsupported { format: "jp2k" }`, so the row stays live and
  reports the codec it cannot write rather than the caller's spelling.

  `save_stripped` writes the same bytes as `save` here, because `jp2ksave.c`
  has no code for an ICC profile, an EXIF block or an XMP packet. That is
  asserted, with the `.webp` row beside it as the control that does differ.

- **CI runs the non-default features it had been compiling out**, and a guard
  so the next one cannot be forgotten (issues #772, #816). `jp2k`, `avif`,
  `packfile`, `serde` and `tracing` all gate code behind
  `#[cfg(feature = ...)]`, and no job named any of them, so those bodies were
  compiled *out* and 53 assertions never ran: 24 for `jp2k`, 8 for `packfile`,
  6 for `serde` (all of `tests/serde_wire.rs`, which opens
  `#![cfg(feature = "serde")]`), 5 for `tracing`, and 10 for `avif` that are the
  codec's entire oracle comparison and are `ignore`d without the feature.

  The lint half was not hypothetical either: the first
  `cargo clippy --all-targets --features packfile` ever run on this tree came
  back **red**, on a `collapsible_if` in `src/sink_packfile.rs` that no job had
  ever compiled. That is fixed here too.

  The MSRV cells are measured rather than assumed. A feature needs one when it
  pulls in a crate declaring no `rust-version`, because that is exactly what the
  MSRV-aware resolver cannot see and `Cargo.lock` is not committed: `svg` adds
  12 such crates, `avif` 9, `packfile` 5 and `jp2k` 1 (`openjpeg2-pure-rs`
  0.1.1). All four pass `cargo +1.97 check --all-targets` today, so the cells
  are a guard rather than a fix.

  The same issue had already been filed three times, once per format (#502 for
  `svg`, #500 for `jxl`, #772 for `jp2k`), because nothing checked the class.
  `tests/ci_feature_coverage.rs` now does: it reads `Cargo.toml` and `ci.yml` at
  compile time and asserts that `[features]` holds exactly the names an explicit
  table covers, and that every cell the table claims is in the right job. A new
  feature fails there until somebody writes down which jobs it belongs in, and
  why.

- **Animated GIF save** (issue #573). `Raster::encode_gif` splits the raster by
  its page height and writes one GIF frame per page, taking the per-frame
  delays out of the `delay` field and the NETSCAPE loop block out of `loop`,
  which is where vips reads them too: `gifsave` has no argument for either and
  `cgifsave.c:753` reads them back off the image.

  A still built from scratch saves to the same bytes it always did, because a
  raster with no page split is one page and a raster with no `loop` field
  loops forever, which is the block cgif already wrote. A still that was
  *loaded* from a GIF is a different matter, and worth saying out loud: the
  loader attaches `loop`, so re-encoding one now honours it, and a source file
  carrying no NETSCAPE block round-trips to a file carrying none, where before
  it gained a block holding zero. That is the better match for vips, which
  writes no block for `loop = 1`, and
  `a_reloaded_still_carries_its_loop_count_back_out` pins all three cases.

  The frame geometry is the page, not the roll, so the GIF axis limit applies
  per frame: a 1x80000 roll of two 40000-row pages saves, and a 1x70000 still
  does not.

  **Four measured divergences from vips, each with a test carrying the
  measurement.** A `delay` array whose length is not the page count is refused
  where vips pads with zeros or truncates (a two-entry array on a four-page
  roll wrote `2 3 0 0`, a six-entry one wrote `2 3 4 5`). A negative delay or
  `loop` is refused where vips casts it unsigned, turning -10 ms into 655
  seconds and `loop = -1` into 65536 plays. A delay past what the wire holds
  saturates where vips wraps, turning 655360 ms into no delay at all and
  700000 ms into 44.64 seconds. And a stored `page-height` that does not
  divide the raster is refused at `try_set_page_height` rather than silently
  collapsing at the save, which is what `vips gifsave --page-height 5` on a
  12-row image does.

  A field of the *wrong type* is ignored rather than refused, matching the
  `page-height` and `n-pages` readers: an untrusted `.v` can leave anything
  under any name, so a wrong type means "this is not the field I read", where
  a negative integer means "this is the field and its value is impossible".

  Disposal follows cgif, measured over five files: restore-to-background on
  every frame but the last when the animation carries transparency, keep
  otherwise. Under "keep" a transparent pixel on page 2 would show page 1
  through it, because every frame written here covers the whole screen.

  **`Raster` drops `delay` wherever it drops `page-height`.** The array holds
  one entry per page, so it describes the page split rather than the image,
  and an op that changes the shape hands on an array that no longer indexes
  anything. `roll.extract_page(0).encode_gif(..)` found it: the extracted page
  arrived carrying the roll's four delays and the save refused it. Dropping is
  the same call the page split already gets, and for the same reason; keeping
  it would have been worse than refusing, since the first delay would then be
  written onto a page that is not the first. `merge_fields_from` refuses to
  import one for the matching reason, so joining a still to an animation
  cannot give the still that animation's timings.

- **Animated GIF load** (issue #572). `decode_gif_with` takes `gif::LoadOptions`
  carrying vips's `page` and `n`, composites the frames it selects and stacks
  them into one raster whose `page-height` is the logical screen height, which
  is the page roll `src/frames.rs` landed for. `decode_gif` is that with the
  vips defaults, so a still load is unchanged down to the bytes.

  **Delays come back in milliseconds**, which is the whole point of the issue.
  The graphic control extension counts centiseconds and vips's `delay` counts
  milliseconds, so a decoder that passes the number through is a silent factor
  of ten that every other assertion still agrees with. `FrameDelay` carries the
  unit in the type across that boundary, and `4 6 8 10` on the wire has to come
  back `40 60 80 100`.

  **The delay array covers the pages the raster holds**, one entry per page,
  and that diverges from vips deliberately. vips reports the whole file's array
  whatever window was loaded: `anim4.gif[page=2,n=2]` loads frames 2 and 3 and
  still says `delay: 40 60 80 100`, so re-saving it writes 40 and 60
  centiseconds onto frames whose real delays are 80 and 100. Both halves of
  that were measured on the pinned 8.18.6 binary. Making `delay[i]` loaded page
  `i`'s delay is what makes the array usable on the raster carrying it, and it
  is the split `n-pages` already has: `n-pages` describes the file,
  `pages_loaded` describes the raster.

  Disposal and blending are libnsgif's, each rule measured by building the
  fixture, running it through vips and pinning what came back. The one that
  needs saying out loud is restore-to-background, which has two arms a single
  fixture cannot see: the clear is transparent when the disposed frame declares
  a transparent index and the background colour when it does not, and an index
  past the end of the colour table is black. Reserved disposal codes 5, 6 and 7
  keep the canvas, matching vips; code 4 is a tracked divergence (issue #827),
  because the `gif` crate maps every code it does not know onto
  `DisposalMethod::Any` and it arrives here indistinguishable from 0.

  A window the file cannot serve is `GifError::BadPageNumber` rather than a
  clamp, matching vips, which fails `[page=4]`, `[n=99]`, `[n=0]` and
  `[page=3,n=3]` on a four-frame file with `bad page number`.

  **That variant is gone as of #845, inside this same release**, folded into
  `SourceError::PageOutOfRange`, which carries the same three numbers under
  different names and is what all three multi-page loaders report now
  (issue #950). The refusal and the four cases it covers are unchanged; only
  the variant a caller matches moved. Left standing rather than rewritten,
  since the fields of the shared variant were shaped field for field against
  this one so that folding them would be a deletion rather than a redesign.

  **The frame walk is bounded now, where the still loader's was not.** A GIF's
  frame list has no count in its header, so the only way to know how long it
  is, is to walk it, which is the exposure `DecodeLimits::max_pages` exists
  for and which `decode_tiff_page` already honours for the IFD chain. GIF was
  the one multi-page loader that did not consult it, and now does. The
  per-frame index buffer is priced too: a frame may declare a rectangle far
  larger than the logical screen (libnsgif clips such a frame rather than
  refusing the file, and libviprs matches that), so a forty-byte file
  declaring a 65535x65535 frame on a 1x1 screen used to allocate 4 GiB
  through a budget that had only seen the 3-byte screen.

- **Animated WebP and animated JPEG XL load** (issues #569, #621).
  `webp::decode_webp_with` and `jxl::decode_jxl_with` take a `LoadOptions`
  carrying libvips's `page` and `n`, decode the frames asked for and stack
  them into one toilet-roll raster with the page geometry #564's model
  derives. `decode_webp` and `decode_jxl` are those functions at their
  default, which is page 0 and one frame, so nothing about the still path
  moved.

  Both structs are `#[non_exhaustive]` with `with_page` / `with_n` builders,
  as #630 requires, and they are `gif::LoadOptions` field for field: same
  `page: u32`, same `n: i32` with `-1` meaning every remaining page, same
  argument order on the entry point. Three sibling loaders spelling one
  libvips argument two ways is worse than carrying its sentinel, and
  `non_exhaustive_options.rs` now asserts the three defaults against each
  other rather than restating them.

  An animation now carries `page-height` (when more than one page was
  loaded), `delay` as a `MetadataValue::IntArray` of milliseconds, `loop`,
  and the `gif-delay` / `gif-loop` compatibility fields vips attaches beside
  them. `n-pages` still counts the pages of the *file*, as #635 pinned it.

  **The delay array is subset to the pages actually loaded, and vips's is
  not.** Measured on 8.18.6, `vipsheader -f delay 'anim4.webp[page=1,n=2]'`
  prints the file's whole `45 67 200 12` onto a raster holding pages 1 and
  2. Nothing on that raster records the offset, so that array cannot be
  lined up with the pages that are there and a saver reading it writes the
  wrong two delays, silently. Here `delay[i]` is the delay of loaded page
  `i` and `delay.len() == pages_loaded()` always holds.

  **Both formats are read-only and that is a decision, not an oversight.**
  No pure-Rust encoder writes a WebP `ANIM`/`ANMF` or a JPEG XL animation
  header, so an animation can be loaded and transformed and not saved back
  in its own format. `encode_webp` and `encode_jxl` write a roll as **one
  tall still image** rather than refusing it, which is a divergence from
  `vips webpsave` and `vips jxlsave` on the same raster and is pinned as
  one; refusing would fire on the ordinary path of loading two pages and
  saving the result, and the pixels are a perfectly good image. A caller
  who wants one frame uses `Raster::try_extract_page`, and a caller who
  wants an animation saves GIF, which is the one animated format in this
  crate with a pure-Rust encoder behind it.

- `SourceError::PageOutOfRange` is the typed refusal for a `page` or
  `page + n` naming pages a file does not have, shared by the animated
  loaders (issues #569, #621). Distinct from `SourceError::PageLimitExceeded`,
  which is the configured ceiling rather than the file's own count. vips
  refuses the same requests, with `webp: bad page number`, and clamps none of
  them: `[page=4]`, `[page=2,n=5]` and `[n=0]` on a four-page file all fail
  there too.

- **Analyze 7.5 (`.hdr` + `.img`) load** (issues #510, #640, #764).
  `decode_analyze_file` takes either half of the pair or the bare stem and
  resolves the other, `analyze::decode_analyze` takes the two buffers, and a
  `.hdr` becomes a live row in the content sniffer so `decode_file` loads an
  Analyze image without being told what it is. There is no save half: `vips`
  registers no `analyzesave`.

  **The decode seam grew a route kind for it**, which is the part of this
  worth reading. Analyze is the only container in the crate that is
  inherently two files: a `.hdr` has a geometry and no pixels, an `.img` has
  pixels and no geometry, and `Decoder::Native(fn(&[u8], DecodeLimits))`
  cannot express either. The route table now has a `Paired` kind carrying two
  function pointers, one the file entry point calls with the path and one the
  buffer entry point calls with the header half alone; the alternatives, a
  path-only entry point with no sniff row and a sniff row that always
  refuses, both leave `decode_file` unable to load an Analyze image at all,
  which is the format's whole normal use.

  `decode_bytes` on a `.hdr` therefore reports
  `AnalyzeError::PixelsAreInASiblingFile`, after validating the header in
  full, so a malformed one still reports its malformation. And one divergence
  falls out that is unavoidable rather than chosen: `vips` loads `fred.img`
  as well, because its `is_a` rewrites whatever name it is handed, and a
  content sniff has nothing to look at in a raw pixel array.
  `decode_analyze_file` takes all three names, so only the sniffing entry
  point is narrower.

  **Big-endian, always, with no flag and no escape hatch.** Every field of
  the 348-byte header and every pixel of the `.img` is big-endian whatever
  the host is; a little-endian `.hdr` is refused because its `sizeof_hdr`
  reads back as 0x5C010000. This is the single most likely thing for a port
  on a little-endian host to get backwards and both halves are pinned.

  The rest of the measured contract: the rank is `dim[0]` and must be 2..=7,
  the width is `dim[1]` and the height is `dim[2]` multiplied by every extent
  up to the rank, so a volume flattens into a toilet roll with nothing but
  the `dsr-image_dimension.dim[]` metadata recording that it was ever 3-D.
  `vox_offset` is parsed, attached and then ignored, so the pixels come from
  byte 0 of the `.img` on every file that sets one. `bitpix` is attached and
  never consulted. `DT_RGB` is the only multi-band datatype and its `.img` is
  interleaved, not planar. A short `.img` is an error and a long one is not.

  63 `dsr-<section>.<member>` metadata fields and the 348-byte `dsr` blob are
  attached, with both of `getstr`'s traps reproduced: an 80-byte `descrip`
  loses its last byte to `g_strlcpy`'s size argument, and every byte that is
  not printable ASCII becomes `@`, which is lossy and not reversible. The
  capture's own prose states that second rule with an `||` where its measured
  data needs an `&&`; that is issue #797, fixed in the same wave.

  Three of the nine datatypes `analyzeload` reads have a carrier here
  (`DT_UNSIGNED_CHAR`, `DT_FLOAT`, `DT_RGB`) and the rest are refused **by
  name**: `DT_SIGNED_SHORT` and `DT_SIGNED_INT` need #516, `DT_DOUBLE` needs
  #518, and `DT_COMPLEX` has no carrier and no issue. `DT_SIGNED_SHORT` is
  what most real Analyze volumes use, so it is the refusal a caller meets
  first.

  One deliberate divergence, the same one `matload` carries: a zero or
  negative dimension is refused rather than clamped to 1 by GObject's
  property range check, which in vips leaves the load exiting 0 with a
  silently wrong geometry.

  The declared geometry is priced against every `DecodeLimits` ceiling
  **before the `.img` is opened**, because a 348-byte header can declare
  1.07 gigapixels in front of a six-byte image, so a header that prices past
  the budget costs no second read.

  No new dependency.

- **MATLAB level 5 (`.mat`) load** (issues #510, #640, #763). `decode_mat`
  reads the first variable of rank 1, 2 or 3 out of a MAT-5 container, in
  either byte order, bare or inside a `miCOMPRESSED` zlib element, and `.mat`
  becomes a live row in the content sniffer so `decode_bytes` and
  `decode_file` reach it without being told what the bytes are. There is no
  save half: `vips` registers no `matsave`.

  **The sniff is the shipped binary's, not the C source's**, and that is the
  sharp edge of this port. `vips__mat_ismat` in the reference checkout reads
  ten bytes and compares them with `MATLAB 5.0`; the 8.18.6 dylib that
  shipped reads 128 and validates the version word and the endian indicator
  as well, and the 8.18.4 it replaced did not (issue #650). A port written
  from the source would claim `MATLAB 5.1`, `matlab 5.0`, `MATLAB_5.0`, a
  file with a bogus endian indicator and a 127-byte file, all of which
  8.18.6 refuses. The whole predicate lands as two route-table rows, because
  the version and the indicator are one four-byte constant per byte order and
  the 128-byte length floor falls out of the offset.

  The container is a transpose and a de-planarisation, not a copy.
  `mat2vips_get_header` takes the height from `dims[0]` and the width from
  `dims[1]`, so a MATLAB 2x3 becomes a 3x2 image and element `(r, c)` is
  pixel `(c, r)`; rank 3 makes `dims[2]` the band count and the file holds
  the planes one after another where a libviprs raster is interleaved.

  The behaviours a spec reading gets wrong are the point. One variable loads
  and there is no way to pick it. The rank filter runs in the search loop and
  the class check runs *after* it, so a loadable `uint8` variable behind an
  `int64` one fails outright. The logical flag is read and ignored. And
  read-info validates the array-flags, dimensions and name subelements and
  never the data one, so a file truncated mid-element reports a full header
  and fails only at the pixels.

  Four deliberate divergences, all refusals where `matload` carries on.
  A complex array is refused: vips never reads the complex bit and memcpys
  out of a `mat_complex_split_t`, so its pixels are the raw bytes of two heap
  addresses and change from run to run under ASLR. A non-positive dimension
  is refused rather than clamped to 1 by GObject. A band count other than 1,
  3 or 4 is refused rather than pushed onto a multiband carrier the decode
  path does not produce. And a stored element type that does not match the
  array class is refused rather than widened.

  Three of the eight classes `matload` reads have a carrier here (`mxUINT8`,
  `mxUINT16`, `mxSINGLE`) and the other five are refused **by name** with the
  issue that would add the carrier: `mxINT8`, `mxINT16` and `mxINT32` need
  #516, `mxUINT32` needs #517, and `mxDOUBLE`, which is what MATLAB writes
  unless told otherwise, needs #518.

  The allocation budget matters twice here rather than once.
  `dims_100000x100000.mat` declares ten gigapixels behind eight bytes of
  data, so the declared geometry goes through `DecodeLimits::check_coord`,
  `check_pixels` and `check_image_alloc` before anything is reserved; and a
  `miCOMPRESSED` element's inflated size is not declared anywhere in the
  container, so every inflate stops at `max_alloc_bytes` and is refused
  rather than grown past it.

  No new dependency. `flate2` was already a required dependency of this
  crate, and nothing else in the format needs one.

- `UhdrError::BadSaveInput`, so `uhdr::encode_uhdr`'s input refusal names the
  operation that actually failed (issue #810). It reused `UhdrError::BadInput`,
  whose Display is `uhdr2scRGB: {reason}`, so a failed **save** reported the
  **expand** operation and reported it first:
  `uhdr2scRGB: uhdrsave needs a 3-band float image, got Rgb8`. It now reads
  `uhdrsave: needs a 3-band float image, got Rgb8`. `UhdrError` is
  `#[non_exhaustive]`, so a caller with a wildcard arm is unaffected; a caller
  matching `BadInput` to catch a save refusal moves to the new variant.

- `Raster::encode_uhdr(quality)` and `Raster::encode_uhdr_gainmap_scale(quality,
  scale_factor)` **write an Ultra HDR container** instead of returning
  `EncodeError::Unsupported` (issue #757). #508 landed the writer in
  `crate::uhdr` with no new dependency and libvips reads its output back
  (`vipsheader -a` reports `vips-loader: uhdrload`), but the documented
  `Raster` surface still refused, so a caller was told this build cannot write
  Ultra HDR while the crate demonstrably could.

  The input is a **3-band `f32`** raster holding linear-light scRGB, which is
  what a gain map is computed from. Anything else is
  `EncodeError::InvalidParameter` naming the format it got, not `Unsupported`:
  the build can write the format, this raster is the wrong shape for it, and
  those are different answers. libvips gates on the interpretation tag instead
  and it does not buy correctness there. Measured on 8.18.6: a 1-band scRGB
  float image saves as an all-black container, and a `uchar` scRGB image is
  re-linearised on the way in, so a constant 128 comes back as 0.2137 rather
  than 0.502.

  `scale_factor` is the libvips `gainmap-scale-factor` and is refused outside
  1..=128. libvips declares that same range and then silently substitutes the
  default: `--gainmap-scale-factor 0` and `--gainmap-scale-factor 200` both
  exit 0 and write the same 2630 bytes as the plain call, with
  `gainmap-scale-factor: 2` in the header. `quality` is clamped to 1..=100 the
  way `Raster::encode_jpeg` clamps its own.

- A page model for multi-frame images (issue #564). A multi-frame image is one
  `Raster` whose rows are a whole number of equal-height pages stacked top to
  bottom, the layout libvips calls a toilet roll, and the split is now a
  derived, checked value rather than an integer riding along in the metadata.
  `Raster::page_layout`, `Raster::get_page_height`, `Raster::pages_loaded`,
  `Raster::page`, `Raster::try_extract_page` / `Raster::extract_page` and
  `Raster::try_set_page_height` / `Raster::set_page_height` /
  `Raster::clear_page_height` are the surface, and the new `frames` module
  holds `PageLayout`, `FrameDelay` and `LoopCount`.

  `Raster::get_page_height` ports `vips_image_get_page_height`, sanity check
  included: a stored `page-height` counts only when it is positive and divides
  the raster's height exactly, and otherwise the raster is one page. Measured
  against 8.18.6 through `ctypes` on a 4x12 image, where every divisor of 12
  comes back as stored and 5, 7, 11, 13, 24, 100, 0 and the negatives all come
  back as 12. So the split can never fail to tile the rows it describes, and a
  caller sweeping `0..raster.pages_loaded()` cannot land off the end.

  `Raster::pages_loaded` is **not** `Raster::get_n_pages`. The first counts the
  pages this raster holds; the second counts the pages the file held (#635).
  They differ whenever a loader was asked for a subset: `vips copy
  'anim3.webp[n=2]' out.v` reports `n-pages: 3` on a raster holding two pages.

  `FrameDelay` holds milliseconds and says so in the type, because the two wire
  formats disagree: `gifsave` writes `round(ms / 10)` centiseconds with halves
  to even (measured: `35 55 15 25` ms wrote `4 6 2 2`, `45 67 5 1` wrote
  `4 7 0 0`), where `webpsave` writes milliseconds straight into `ANMF` and
  instead clamps anything at or under 10 ms up to 100 ms (measured: `8 9 10 11`
  went out as `100 100 100 11`). `LoopCount` counts plays, `0` meaning forever,
  and carries the GIF off-by-one: the NETSCAPE2.0 block holds
  repeats-after-the-first and a single play carries no block at all, where
  WebP's `ANIM` chunk holds the play count unshifted.

  All four consumers are landed, and `tests/animation_dialect.rs` now holds
  them to **one** dialect: it loads the same four-frame animation as a GIF, a
  WebP and a JPEG XL and compares the answers at four windows, rather than
  taking three separate agreements measured module by module. That is what
  found the drift the model was meant to prevent, because the compatibility
  pair diverges three ways: `gifload` attaches `gif-delay` and `gif-loop` and
  this crate's GIF loader attaches neither (issue #865), where the WebP loader
  attaches both and the JPEG XL loader attaches one, those two matching their
  oracles exactly.

  Two things are worth carrying out of that measurement. **`vipsheader -a` is a
  broken probe for `gif-delay` and `gif-loop`**: it lists neither on any file,
  on any loader, while `vipsheader -f gif-loop` returns the value, so reading
  the absence in `-a` gives the exact inverse of the truth. And geometry alone
  does not prove a roll: stacking a four-page WebP backwards leaves the height,
  the page count, `page-height`, `n-pages`, `delay`, `loop` and both
  compatibility fields untouched, so the guard walks the pages through
  `Raster::try_extract_page` and checks their pixels.

- JPEG 2000 load and save, behind a new non-default **`jp2k`** feature (issue
  #501). Build with `--features jp2k` and `decode_jp2k` reads both container
  forms, the RFC 3745 JP2 box structure and the bare `SOC` + `SIZ` codestream,
  `.jp2` and `.j2k` become live rows in the content sniffer, and
  `Raster::encode_jp2k` and `Raster::save_jp2k` write a JP2 container. The
  `Raster::encode_jp2k(quality, lossless)` and `Raster::encode_jp2k_chroma`
  typed-`Unsupported` stubs are gone; see Breaking above.

  Without the feature nothing about the surface moves: every entry point still
  exists at the same signature and returns a typed refusal naming the feature.
  `decode_jp2k` reports `Jp2kError::FeatureNotEnabled`, the encoders report
  `EncodeError::Unsupported { format: "jp2k" }`, and the sniffer still routes a
  JPEG 2000 file here so it reads as "this build has no JPEG 2000" rather than
  "these bytes are not an image".

  **It is the cheapest codec feature in the crate.** Measured with
  `cargo generate-lockfile` on a clean tree, 288 packages before and 290 after:
  **+2 lock entries, and both of them are the two crates themselves**, because
  neither has a dependency of its own. `svg` costs +29 and `jxl` costs +21.
  Neither compiles C, declares a `links` key, runs a build script or carries a
  `-sys` suffix. It is non-default for compile time alone, which is what `svg`
  argued on its own: 9.7k lines of decoder and 36.9k of translated encoder is
  real build time and nobody who does not read or write JPEG 2000 should pay
  it.

  The two halves are split the way `crate::jxl`'s are, and on the same line.
  `hayro-jpeg2000` decodes, because it is `#![forbid(unsafe_code)]` at the
  settings this build uses and the decoder is the half that eats
  attacker-controlled bytes. `openjpeg2-pure-rs`, a translation of OpenJPEG's
  own C, encodes, because the encoder only ever sees a `Raster` this crate
  already owns. Three other pure-Rust encoders were measured and rejected;
  `justjp2` is the one worth naming, because it looks ideal and is not: its own
  `lossless: true` round trip is not lossless, `hayro-jpeg2000` refuses its
  output outright, and OpenJPEG 2.5.4 through `vips jp2kload` decodes it to a
  flat mid-grey with every coefficient gone.

  Measured against `vips` 8.18.6 over the 27 fixtures in
  `oracle-captures/foreign-jp2k/`, the result splits by wavelet. The
  **reversible 5/3** path is byte-identical to what `vips rawsave` writes, for
  seven fixtures covering greyscale, RGB, RGBA, CMYK, tiled, subsampled and
  multi-resolution, so its pins carry no tolerance at all. The
  **irreversible 9/7** path is float-specified and agrees with OpenJPEG to
  within 4 counts at worst, pinned per fixture at the number each one actually
  reaches. The encoder goes the other way too: every carrier it writes reads
  back through `vips jp2kload` bit for bit, including 16-bit greyscale and
  4-band CMYK.

  Four loader behaviours are ports rather than side effects, and each one is
  invisible to an 8-bit RGB test. A precision-N component is **left-justified**
  into its element, so a 12-bit 4095 comes back as 65520 and the real depth
  survives in `bits-per-sample`. A bare codestream with **subsampled chroma**
  gets OpenJPEG's inverse YCC, coefficient for coefficient and with its
  truncating casts, because a rounding implementation is one count out. The
  **tile geometry** is attached only when the image is more than one tile,
  which is what `vipsheader` shows. And the **ICC profile** comes out of a
  `METH=2` `colr` box verbatim and unvalidated, which is what `jp2kload` does
  and is why the fixture carrying 24 bytes that are not a profile still has
  one.

  Two refusals are carrier gaps in this crate rather than format ones, and both
  would otherwise be silently wrong answers. A **signed component** is refused
  with `Jp2kError::SignedComponent`: `PixelFormat` has no signed carrier and
  the decoder reports every component DC-level-shifted into the unsigned range,
  so decoding one anyway comes back offset by half the range. More than **16
  bits** of precision is refused with `Jp2kError::PrecisionNotSupported`: there
  is no 32-bit integer carrier, and the decoder's `f32` container cannot hold a
  31-bit sample either.

  Both halves of that paragraph have since moved inside this same release, so
  it is left standing as what #501 shipped rather than rewritten. Issue #516
  gave `PixelFormat` its signed and 32-bit carriers, and issue #905 turned the
  signed refusal into a round trip and deleted
  `Jp2kError::SignedComponent`; the precision ceiling stays, but its reason is
  now only the decoder's `f32` container.

  The resolution count travels as **`jp2k-resolutions`**, not as `n-pages`.
  `vipsheader` calls it `n-pages` and vips's `page` selects a resolution level
  rather than a frame, and this crate reserves that key for counts a zero-based
  `page` argument can select (issue #635), which `decode_jp2k` does not have
  yet.

  Lossy is a **compression ratio and not a `Q`**. `jp2ksave --Q` sets
  OpenJPEG's `cp_fixed_quality` with a distortion ratio in decibels;
  `openjpeg2-pure-rs` exposes `cp_disto_alloc` with a compression ratio and
  keeps the rest `pub(crate)`. Those are different numbers, so
  `Compression::Lossy` carries a `ratio` and there is no `Q` field for this
  crate to accept and reinterpret, which is the same answer `jxl` gave to
  `jxlsave`'s `distance`.

  Known limits, each filed: the image origin is read as the standard defines it
  and vips subtracts it twice (#766); the `colr` box's enumerated colour space
  does not override the component count here (#767); tiled save has no encoder
  parameter behind it (#768); and more than four bands is refused on the way
  out because the loader cannot read it back, though `jp2ksave` writes it
  (#769).

- AVIF still-image load, behind a new non-default **`avif`** feature
  (issue #605). Build with `--features avif` and `decode_avif` reads an AV1
  keyframe out of an ISOBMFF container, with alpha from an `auxl`-linked
  auxiliary item, at 8, 10 and 12 bits; `.avif` becomes a live row in the
  content sniffer, matching `ftyp` + the major brand `avif` at offset 4.

  **It is deliberately not `heifload` parity, and the module says so at its
  own entry point.** `heifload` also reads HEVC, AVC and JPEG payloads and
  `heifsave` writes HEVC by default, so this covers one of four inputs and
  none of the default output. An HEVC payload is refused by name rather than
  as a generic parse failure, because that is the wall issue #498 closed on
  and it has not moved. There is no save side and none is deferred: no
  pure-Rust AV1 encoder is worth shipping in a pyramiding engine.

  Pixels match vips exactly rather than approximately, which almost nothing
  else in the foreign-format roadmap can claim. AV1 decode is bit-exact by
  specification, and the colour step that is *not* fixed by any specification
  is pinned against `oracle-captures/foreign-avif` frame by frame. That step
  turned out to need two implementations: libheif reaches 4:4:4 and 4:2:0
  through different arithmetic, float with round-to-nearest for one and 8.8
  fixed point for the other, and measured over 1024 pixels each way the wrong
  one is wrong on 103 and 124 pixels respectively, always by exactly one.
  Chroma is upsampled nearest-neighbour, deeper bit depths left-justify the
  way `heifload` does, and a monochrome AVIF still returns three bands.
  Colour encodings that nothing in the tree can measure, which is 4:2:2,
  limited range, BT.709 and BT.601 above 8 bits, are refused rather than
  approximated.

  The decoder is `rav1d` (BSD-2-Clause), +16 lock entries, cheaper than `jxl`
  at +21 and `svg` at +29. It is taken with `default-features = false` so its
  `asm` feature stays off, which means no assembler is required and no native
  code is compiled: a debug build emits zero object files under
  `target/debug/build/rav1d-*`. The ISOBMFF container walk is hand-rolled
  rather than taken from `avif-parse`, which is MPL-2.0.

- **`MetadataValue::IntArray`, the array variant every animated codec was
  waiting on** (issue #787). `MetadataValue` had four variants and none of
  them could hold a per-frame `delay`, so #572, #573, #569 and #621 all had a
  page-geometry half they could land and a delay half they could not. It now
  has five, and the fifth is an ordered list of `i64`.

  The spelling is measured against the pinned vips 8.18.6 rather than read out
  of the C. `vips copy 'anim3.webp[n=-1]' out.v` writes
  `<field type="VipsArrayInt" name="delay">100 100 100 </field>`, one space
  after every element including the last, so that is what the writer produces
  and it is pinned as bytes. The reader is looser, because vips's is: a
  trailer carrying `40 60 80`, `40 60 80 ` or `  40   60   80  ` reads back as
  the same three elements in both libraries, and an empty element list is an
  empty array rather than a missing field.

  Two answers here are libviprs's own, and both are measured:

  - **an element that will not parse keeps the whole field opaque.** vips
    hands back an *empty* array for `40 x 80` (`vipsheader -f delay` prints
    nothing and `vips copy` writes the field back out empty), losing the two
    elements that did parse. libviprs carries the text through untouched, the
    same rule `gint`, `gdouble` and `VipsBlob` already follow when their text
    will not parse.
  - **the elements are `i64`, not `u32` or `i32`.** vips's `gint` is 32 bits
    and wraps rather than refusing: a trailer carrying `3000000000` reads back
    through vips as `-1294967296`, and
    `9223372036854775807 -9223372036854775808` as `-1 0`. A narrower carrier
    would lose data on a file libviprs did not write and could not warn about.

  `Raster::get_int_array` reads one borrowed, the way `get_int` does since
  #635, so reading a delay does not deep-copy whatever blob happens to sit
  under the same name. `MetadataValue::as_int_array` is the panicking
  accessor beside `as_blob`, `type_code` gets a fifth code, and `len` reports
  the element count.

  Naming the variant also releases files from the legacy JSON trailer. The
  fallback is keyed on what is *still* carried, so a `.v` whose only
  unnameable value was an `{"IntArray":[...]}` delay is read as a value now
  and its rewrite comes back out as the XML vips reads. Nothing about the
  format moved: #565's trailer already carried this exact field opaquely, and
  #609's `#[non_exhaustive]` already made the variant additive.

- **NIfTI (`.nii`) load** (issues #510, #641). `decode_nifti` reads both
  versions of the single-file form, NIfTI-1 and NIfTI-2, in either byte order,
  and `.nii` becomes a live row in the content sniffer, so `decode_bytes` and
  `decode_file` reach it without being told what the bytes are. There is no
  save half: the format is load-only here, the way Analyze and MAT are
  load-only in libvips.

  **The oracle is deliberately not libvips**, and that is measured rather than
  assumed. The pinned `vips` 8.18.6 reports `NIfTI load/save with libnifti:
  false` and registers neither `niftiload` nor `niftisave`, so a `.nii` handed
  to it falls through the sniffing chain to `magickload`, which guesses TGA.
  The reference is `nifti_clib` (`v3.0.1-91-g8f72d11`, the NIH implementation
  and the library libvips itself would have linked), captured in
  `oracle-captures/foreign-nifti/`, which re-measures the vips half on every
  run so a build that gains libnifti announces itself.

  What that buys is the *repair* rules, which are the part of this format a
  spec reading gets wrong. Non-finite `FLOAT32` samples are rewritten to zero
  before a caller sees them, so an infinity or a NaN stored in a file never
  comes back. `vox_offset` is truncated toward zero and floored at the header
  length, so `-8` and `100` both mean 348. `bitpix` is decoration and the
  datatype alone fixes the sample width. `scl_slope` and `scl_inter` are
  carried and never applied, because the scaling rule lives in FSL rather than
  in the reference. Rank 0 is a one-voxel image, a non-positive `dim[1]` is
  refused, and a zero extent on any higher axis is silently clamped to 1.

  And one where the capture's own prose was wrong and its measurements were
  right: on NIfTI-1 the byte order comes from `dim[0]`, not from the
  `sizeof_hdr` sentinel, with the sentinel only as a fallback. A file with
  only its four sentinel bytes swapped loads little-endian. That prose is
  corrected in the capture (issue #752) and the correction is held against
  this module by a test rather than by hope.

  NIfTI is a volume format and `Raster` is two-dimensional, so the axes above
  the second fold into the height, `dim[1]` wide by `dim[2] * .. * dim[rank]`
  high. That is `analyzeload`'s measured rule for the sibling format rather
  than an invention, it moves no bytes, and the collapsed axes stay readable
  as `nifti-dim[N]` metadata beside every other header field.

  Five datatypes have a carrier here (`UINT8`, `UINT16`, `FLOAT32`, `RGB24`,
  `RGBA32`) and the rest are refused **by name** through
  `NiftiError::UnsupportedCarrier`, naming the issue that would add the
  carrier, exactly as `crate::fits` refuses a signed BITPIX. `INT16` is the
  most common datatype in real NIfTI files and it is one of them: it needs
  #516. Narrowing it into 8 bits would lose data silently, which is worse than
  failing.

  The allocation budget is the interesting part rather than a checkbox. 348
  bytes can declare a 35-teravoxel volume in front of a 12-byte payload, so
  the declared geometry goes through `DecodeLimits::check_coord`,
  `check_pixels` and `check_image_alloc` before anything is reserved, and the
  refusal is the shared `SourceError::AllocLimitExceeded` rather than a sixth
  per-format variant.

  No new dependency. The whole format is a fixed-offset header and a raw
  array, so `crate::nifti` is field offsets, a byte-order flag and a copy
  loop; a NIfTI crate would supply the free half and leave every measured
  repair here anyway.

- `PixelFormat::kind()` and the `SampleKind` enum it returns (`U8`, `U16`,
  `F32`), plus `PixelFormat::with_kind()` alongside `with_channels()` (issue
  #607). Reach for `kind()` whenever the question is how to *interpret* a
  sample, and keep `bytes_per_channel()` for a stride or a buffer size.

  Byte width has been standing in for sample kind throughout the crate, and it
  cannot: four bytes means `f32` today and would mean `u32` under a uint
  carrier (issue #517) or `i32` under the signed ones (issue #516). A `match`
  keyed on the width needs a trailing `_` arm, and that arm reads a four-byte
  integer as a float without a word from the compiler. `SampleKind` gives the
  question one answer that a new carrier cannot slip past: every mapping off
  it is a total match.

  `SampleKind` also carries the per-kind constants the sample code used to
  keep private copies of: `bytes()`, `is_float()`, `max_value()`,
  `hist_bins()`, and `promote()`, which is the `vips__formatalike` order for
  a two-image op whose inputs disagree. `max_value()` and `hist_bins()` are
  `Option`, and `None` on `F32` is a statement rather than a gap: a float
  carrier has no depth-implied ceiling and no value-indexed bin table.

  `src/arithmetic.rs` and `src/histogram.rs` are converted and no longer name
  a byte width at all: no `bytes_per_channel()`, and no `with_channels()`
  either, since handing a width *back* to the constructor is the same
  ambiguity in the other direction. Nothing they do changes; what changes is that
  their sample readers and writers now fail to compile, rather than silently
  misread, the day a carrier arrives. The other 22 modules still key on the
  width and are tracked separately.

  `SampleKind` lives at `libviprs::pixel::SampleKind`.

- `SampleKind` names the four sample kinds no `PixelFormat` carries yet:
  `I8`, `I16`, `I32` and `U32` (issue #798, towards #516 and #517). Two new
  accessors come with them, `is_signed()` and `range()`, and `max_value()` is
  now derived from `range()` so the two cannot drift.

  The point of naming them before the carriers exist is that the answers are
  the part that has to be *measured*, and measuring costs nothing now while
  the carriers cost a crate-wide refactor. `promote()` is the case in point.
  It is `vips__formatalike`, swept on vips 8.18.6 with
  `vips boolean <a> <b> out and`, whose format table maps every integer format
  to itself so the output format is the formatalike result rather than a
  promotion of it. Four of the 36 integer pairs are ones "the wider kind wins"
  gets wrong: `(U8, I8)` is two one-byte kinds promoting to a **two**-byte one,
  `(I8, U16)` and `(U16, I16)` promote to **four** bytes, and `(U32, I8)` takes
  its sign from the one-byte operand.

  `PixelFormat::with_kind()` now returns `None` for a kind no format carries,
  rather than falling through to `with_channels(channels, kind.bytes())`, which
  would answer `Rgb16` for three bands of `I16` and `FloatF32(3)` for three
  bands of `U32`. That silent retag is exactly what `with_kind()` exists to
  prevent, so it refuses instead. `with_kind()` therefore has two reasons to
  answer `None` and a caller that needs to tell them apart has to look at the
  kind.

  `src/arithmetic.rs` and `src/histogram.rs` handle the new kinds for real
  rather than leaving a hole. Two behaviours are worth knowing. The rounding,
  saturating write in `arithmetic` takes its floor from `range()` instead of a
  literal `0.0`, since zero is the right floor for only three of the six
  integer kinds; nothing moves on the carriers that exist. And `histogram`'s
  bin-index read *folds* rather than widens, matching the `VipsStatisticClass`
  input cast, measured: a `char` image of `[-128, -1, 0, 127]` histograms to
  `bin 0 = 3` and `bin 127 = 1`, and a `uint` image whose largest sample is
  70000 gives a 65536-wide histogram.

  No `PixelFormat` produces any of the four, so nothing in the crate's
  behaviour moves. What moves is that the decisions are made, measured and
  pinned, so the carrier work in #516 and #517 is the `PixelFormat` variant and
  the 22 modules of #748, and not this as well.

- JPEG XL load and lossless save, behind a new non-default **`jxl`** feature
  (issues #500, #619, #620, #622). Build with `--features jxl` and `decode_jxl`
  reads both container forms, the bare `FF 0A` codestream and the boxed ISOBMFF
  one, `.jxl` becomes a live row in the content sniffer, in `Raster::save`'s
  extension route and in `Raster::encode_to_buffer`'s format route, and
  `Raster::encode_jxl` and `Raster::save_jxl` write the lossless modular form.
  The `Raster::encode_jxl(lossless: bool)` typed-`Unsupported` stub is gone.

  Without the feature nothing about the surface moves: every one of those entry
  points still exists at the same signature and returns a typed refusal naming
  the feature. `decode_jxl` reports `JxlError::FeatureNotEnabled`, both encoders
  report `EncodeError::Unsupported { format: "jxl" }`, and `.jxl` leaves the
  extension route entirely, so `save("x.jxl")` reports an unsupported extension
  like any other format with no encoder behind it. Consumer code compiles
  against either build.

  Decode goes to `jxl-oxide`, which targets the same JPEG XL conformance suite
  libjxl does, so this is a parity port rather than an approximation, and the
  two paths land in different places. The **lossless modular** path is a true
  identity against vips 8.18.4 for all three carriers, 8-bit, 16-bit and float,
  so its pins carry no tolerance at all. The **VarDCT** path agrees to within
  one count per channel and is pinned with exactly that and no more. vips also
  reads back what libviprs writes, at the same band counts and the same
  interpretations: `oracle-captures/foreign-jxl/` records both directions.

  The carrier follows the file rather than a fixed choice, the way
  `jxlload.c:679-696` picks one, so a 16-bit file comes back `Rgb16` and a
  float one comes back `FloatF32(3)` tagged `scrgb` instead of being quantised
  on the way in. A greyscale file stays one band, which is where JPEG XL and
  WebP part company: `webpsave` promotes `b-w` to three bands because the
  format stores no greyscale and `jxlsave` does not, because it does.
  `icc-profile-data`, `exif-data`, `xmp-data` and `bits-per-sample` come across
  under the field names `jxlload` uses.

  Two behaviours are worth knowing before you wire it in. The EXIF box needs a
  fix-up, because JPEG XL stores the TIFF block behind a big-endian 4-byte
  offset and without the `Exif\0\0` prefix a JPEG APP1 segment carries; the
  loader skips the offset and puts the prefix back, which is what makes a JXL
  `exif-data` blob compare equal to the JPEG one for the same image. And when
  that box is malformed, libviprs drops the blob and keeps the image where vips
  fails the whole load (measured: `vipsheader` exits 1 and prints nothing).
  Refusing an otherwise-valid image over a metadata box is the wrong trade for
  a decoder reading untrusted bytes.

  Save is lossless and nothing else, and there is no `quality` or `distance` to
  pass. `zune-jpegxl` is a lossless modular encoder with no VarDCT path
  anywhere in it, so `jxl::SaveOptions` carries a `Compression` whose one
  variant is `Lossless`, for the reason #568 gave for WebP: an argument the
  encoder throws away inverts the contract now and changes behaviour silently
  in a patch release later. `Compression` is `#[non_exhaustive]`, so
  `Lossy { distance }` can join it as a minor bump.

  16-bit encodes, unlike WebP, because the format and the encoder both hold
  16-bit samples and there is no narrowing question to answer. Float is refused
  with a message naming the remedy. There is one floor vips does not have:
  `zune-jpegxl` rejects a single-pixel row or column outright, where
  `vips jxlsave` writes an 18-byte 1x1 file happily, so `MIN_DIMENSION` is 2 on
  each axis and the refusal says so.

  No metadata is written on save. The encoder emits a bare codestream with no
  box container, so there is nowhere for an ICC profile, an EXIF block or an
  XMP packet to go, and `save` and `save_stripped` write identical `.jxl`
  bytes. `vips jxlsave --keep none` writes the same bare form; `--keep all` has
  no encoder behind it here. Animated JPEG XL loads frame 0 and reports
  `n-pages`, which is what a default `vips jxlload` does; reading every frame
  is #621 and waits on the page model in #564.

  The feature gate is there because of what the codec costs, and the two
  numbers that matter disagree, which is why it is worth spelling both out.
  `Cargo.lock` grows by 17 entries (260 to 277, measured), but a consumer's
  *compiled* graph grows by 21: `tracing`, `tracing-core`, `once_cell` and
  `pin-project-lite` were already in the lock through the `tracing-subscriber`
  dev-dependency and were not in anybody's build. Counting the lock is what
  undercounts it. Measured on `cargo tree -p libviprs -e normal`, a default
  build stays at 115 crates and `--features jxl` takes it to 136, and a release
  binary reaching the whole codec surface goes from 2,381,616 to 4,781,648
  bytes, +100.8%.

  One of the 21 is `tracing`, which `jxl-oxide` and `jxl-bitstream` both depend
  on unconditionally. Unconditional JXL therefore put `tracing` in the default
  graph of a crate whose own `tracing = ["dep:tracing"]` feature is deliberately
  opt-in and whose `default` is empty, and `default-features = false` could not
  get it back out. Behind `jxl` the opt-in holds again:
  `cargo tree -e normal -i tracing` finds nothing in a default build.

  All 21 are pure Rust, none with a `links =` key or a C compile. `jxl-oxide`
  is floored at 0.12.6 because every release at or below 0.12.5 carries
  GHSA-66m8-c62j-h6v5, an unchecked `usize` multiply in `FrameBuffer::new` that
  hands out oversized slices from an undersized buffer.
  `fuzz/fuzz_targets/fuzz_jxl.rs` and a 26-seed corpus ship with it.
- `JxlError`, the JPEG XL loader's own error type, reached through a new
  `SourceError::Jxl` variant (issue #634). JPEG XL was the only one of the three
  codecs in this release with no typed error of its own, so its refusals came
  back as `SourceError::Decode` wrapping an `image::ImageError` with a
  hand-spelled `"JPEG XL"` format hint, and telling a CMYK refusal from a
  truncated file from an over-budget one meant matching on the message text.
  That is exactly what `ExrError`, `FitsError`, `GifError` and `RadianceError`
  exist to avoid, and `JxlError` is the same shape: `#[non_exhaustive]`, struct
  variants with named fields, and an `#[error(transparent)] Raster(RasterError)`
  tail.

  Nine variants. `FeatureNotEnabled` for a build without the `jxl` feature,
  `Decode` for a bitstream `jxl-oxide` refuses, `Truncated` for one that simply
  runs out (the two-phase feed makes those different answers, and the variant
  names which of the header and the first frame was still missing),
  `CmykNotSupported` for a file with a black ink channel,
  `UnsupportedChannelCount` and `ChannelCountMismatch` for the two defensive
  channel checks, and `Raster` for a frame that cannot be wrapped.

  The two allocation refusals stayed separate rather than collapsing into one,
  and that is the change with teeth. `AllocLimitExceeded` is the crate's own
  ceiling, priced from the declared header geometry before the decoder reserves
  a thing, and it reports the geometry, the bytes needed and the budget.
  `DecoderAllocLimitExceeded` is `jxl-oxide`'s `AllocTracker` refusing an
  internal buffer part-way through, where the size is the decoder's business and
  never reaches us. Both used to arrive as the same
  `image::ImageError::Limits(InsufficientMemory)`, so the test covering them
  passed whichever one fired. Measured now that they are distinguishable: a
  4x3 file under an 8-byte budget answers with the tracker, because even a
  header's working buffers are over 8 bytes, while a 512x512 one under 256 KiB
  answers with the pre-check. Both are pinned, one per test.

  `JxlError` and `SourceError::Jxl` are declared whether or not the feature is
  on, so a caller's `match` has the same arms in either build and none of them
  names a type that is not there. Without the feature `FeatureNotEnabled` is
  the only reachable variant, and with it it is the only unreachable one, which
  is what lets a caller tell "this build has no JPEG XL" from "these bytes are
  not JPEG XL" without reading a message. `decode_jxl` used to report the
  feature-off case as an `Unsupported` I/O error, the way `crate::svg` still
  does; that is the one behaviour change here and it only affects a build
  without `jxl`.

  The encoder is deliberately not on this enum. `Raster::encode_jxl` and
  `Raster::save_jxl` stay on the shared `EncodeError` spine, which is where
  `gif`, `radiance` and `fits` leave their save refusals too, so JPEG XL does
  not become the one codec with a third convention.
- OpenEXR load: `decode_exr`, plus the sniff route so `decode_bytes` and
  `decode_file` reach it from the magic bytes rather than the extension
  (issues #504, #614 and #615). An `.exr` decodes to `FloatF32(n)` holding the
  file's own scene-linear samples, one band per selected channel, tagged
  `ScRgb` for an R/G/B selection and `Multiband` otherwise.

  **There is no save half and none is coming, because libvips has never
  shipped an EXR writer.** `vips -l` registers `openexrload` and no saver at
  all, and `vips copy src.png out.exr` answers `"out.exr" is not a known file
  format`. Nothing is deferred here; there is nothing to be parity with. Both
  facts are captured rather than asserted, in
  `oracle-captures/foreign-exr/oracle.json`.

  The load side goes further than vips does, and that is deliberate rather
  than accidental. `openexr2vips.c` drives the OpenEXR **C RGBA wrapper**
  (`ImfCRgbaFile.h`), which hands back four `half` samples per pixel and
  nothing else, so vips flattens every EXR before it sees a float. The file's
  own TODO block says so: "more of OpenEXR's pixel formats", "more than just
  RGBA channels", "best redo with the C++ API now we support C++ operations".
  Three measured consequences, all of which libviprs avoids:

  * A **FLOAT** channel comes back from vips rounded to half. Measured on a
    file holding `7/3`, vips reports `2.333984375`; libviprs returns the
    stored `f32`.
  * A file with **no R/G/B/Y channels**, a depth pass for instance, loads in
    vips as four bands of `(0, 0, 0, 1)`: an entirely black image, with no
    error and no warning. libviprs selects channels by name and returns the
    depth.
  * **Band count follows the file**, so an R/G/B file is three bands and a
    luminance file is one, where vips is always four with a synthesised alpha.
    The selected names come back as `exr-channels` so a band is never a guess.

  Parity with vips is nonetheless **exact, with no tolerance anywhere**: project
  a libviprs decode through that RGBA-half funnel and it reproduces the
  `vips rawsave` payload byte for byte on all twenty fixtures, lossy B44 and
  DWA codings included. The fixtures are written by the OpenEXR reference
  implementation 3.4.15, so no capture is circular.

  Known ceilings, stated at the entry point and not only here. **UINT channels
  do not load**: they need the unsigned sample carrier from issue #517, and
  `ExrError::UnsupportedSampleType` names it. vips does not refuse them, it
  converts them to half, so an object ID above 65504 reads back there as
  infinity. **Multi-part files decode their first part only**, which is also
  all vips can reach; the real count comes back as `exr-parts`, deliberately
  not the shared `n-pages`, because vips attaches no page count to an EXR and
  an EXR part is a layer rather than a page a caller could ask `decode_exr`
  for. **Deep EXR does not load** in either. Chroma-subsampled channels do not
  load. And a `FloatF32(n)` raster is rejected by the pyramid engine, as a
  loaded `.hdr` already is, so cast to an integer format first if you need
  tiles.

  The decode allocation budget, `DecodeLimits::max_alloc_bytes`, is priced
  off the channels the header **declares** and not off the bands the
  selection keeps. An EXR body is compressed and the decoder builds one
  full-resolution buffer per declared channel before it decompresses
  anything, so an ordinary compositing render declaring sixty-four channels
  costs sixty-four buffers however few of them survive selection. Pricing off
  the selection would under-count that by `declared / selected`, with nothing
  bounding the ratio.

  This costs **ten net-new lock entries**: `exr` 1.74.2 with
  `default-features = false`, plus `bit_field`, `lebe`, `libm`, `paste`,
  `pulp`, `pulp-wasm-simd-flag`, `raw-cpuid`, `reborrow` and `zune-inflate`.
  BSD-3-Clause with MIT / Apache-2.0 / BSD-3 / Zlib transitives, no `links =`
  key and no C source anywhere in the tree, and `exr` itself is
  `#![forbid(unsafe_code)]`. `image` 0.25's `exr` feature is exactly
  `dep:exr`, so naming the crate directly costs nothing extra and buys the
  channel list, the per-channel sample type and the data window, none of which
  survive `image::DynamicImage`.
- FITS load and save, hand-rolled with no new dependency: `decode_fits`, the
  `FitsError` it fails with, and `Raster::encode_fits` / `Raster::save_fits`,
  matching `vips fitsload` and `vips fitssave` (issue #505). `.fits`, `.fit`
  and `.fts` all reach it, through `Raster::save`, through
  `Raster::encode_to_buffer`, and through the content sniff, which never looks
  at the file name.

  FITS is worth writing out by hand because the container is a sequence of
  2880-byte blocks of fixed-width 80-column ASCII cards followed by a plain
  big-endian sample array, and the part that actually has to be right is the
  behaviour on the *vips* side, which no FITS crate models. There are three
  pieces of that. The scan order is bottom-up, because vips wraps the codec in
  a vertical flip in both directions. Bands are planes rather than interleaved
  samples, so `NAXIS3` names the band count and each band occupies a whole
  plane. And the header a save writes is generated by cfitsio rather than by
  vips, so libviprs spells those cards column for column; a file `vips
  fitssave` writes and a file `Raster::encode_fits` writes from the same pixels
  are byte-identical, and that is checked both ways against the reference
  binary rather than reasoned about.

  Header cards come back as `fits-0`, `fits-1` and so on in file order, and go
  back out on save filtered the way vips filters them: the cards cfitsio
  regenerates are not written twice, and a keyword is written once unless FITS
  lets it repeat. A header unit that declares no data is walked past, so the
  common layout of a metadata-only primary unit in front of an image extension
  loads, and the records you get are the loaded unit's.

  **Three of the six BITPIX values load; the rest are refused by name.**
  BITPIX 8 gives `Gray8` and its multi-band siblings, BITPIX 16 in the
  standard's unsigned spelling (`BZERO = 32768`) gives `Gray16`, and BITPIX -32
  gives `FloatF32`, with `BSCALE` / `BZERO` applied. What is missing is a
  carrier rather than the parsing: signed 16-bit is issue #516, 32-bit integer
  is issue #517, and double is issue #518. Those come back as
  `FitsError::UnsupportedCarrier` naming the sample kind and the issue, because
  narrowing a 16-bit array into 8 bits would lose data silently, which is worse
  than failing. BITPIX 64 is refused by vips too. The sample-kind spine
  (issue #607) is what lifts the ceiling.

  Save has no such ceiling and is total over `PixelFormat`, because vips's own
  promotion table already sends every signed integer format to its unsigned
  twin and libviprs has only the unsigned ones.

  The parser is bounded, which matters more here than for a binary container
  because FITS states its geometry in ASCII and a few dozen bytes can claim a
  gigapixel image: a cap on header blocks per unit, a cap on units walked
  looking for an image, the `NAXIS <= 10` ceiling vips applies, and the
  geometry checked through `DecodeLimits` before anything is allocated. There
  is a seeded fuzz corpus and a `fuzz_fits` target driving the decoder directly.

  Pinned against `oracle-captures/foreign-fits/`, captured on vips 8.18.4 built
  with `cfitsio: true` against cfitsio 4.6.4.

- Canny edge detection: `Raster::canny` and `Raster::try_canny`, matching
  `vips_canny` (issues #511, #559 and #560). It takes `sigma` and `precision`
  and nothing else, because libvips's canny **stops after non-maximum
  suppression**: it blurs, takes a 2x2 `[-1 1; -1 1]` gradient, converts to
  `(G, theta)`, thins along the gradient direction, and that is the whole
  operation. There is no double-thresholding and no edge tracking by
  connectivity, which is why there are no hysteresis thresholds to pass. Expect
  the result to look thinner and greyer than a textbook Canny, because it is a
  suppressed gradient magnitude rather than a binary edge map.

  The output format is the surprising part, so it is worth stating before you
  wire it into a pipeline: `precision` reaches only the blur, and the gradient
  stage then picks its own arm from the format of the *blurred* image. On the
  float arm the blur has already promoted a uchar input by then, so canny
  answers a float raster whose values run past 500 and do not fit a byte. A
  uchar input comes back uchar only at integer precision or below sigma 0.2,
  where the blur short-circuits to a copy. Everything 16-bit or float comes
  back float at every precision. Size, band count, interpretation, resolution
  and the attached metadata always round-trip.

  One deliberate divergence from the `vips` CLI: `vips canny --sigma 0` does
  not fail. GObject refuses any value outside `0.01..1000`, silently leaves
  sigma at its 1.4 default and still exits 0, so the CLI quietly runs a
  different blur than the one asked for. `try_canny` honours what it is given,
  as `try_gaussblur` already does, so a sigma below 0.2 is a no-blur request.

  Pinned against `oracle-captures/convolution/canny/`, which captured 42 vips
  8.18.4 outputs on both libvips paths. Where the two disagree libviprs is the
  portable C one, as issue #558 settled, and the suite says so at sigma 0.8 and
  1.6 rather than only at the 1.4 default, which is one of the few sigmas where
  the two implementations happen to agree.

- Still-image WebP load and lossless save (issues #567 and #568). `decode_webp`
  reads every WebP this build can meet — lossy `VP8`, lossless `VP8L`, alpha,
  and the extended `VP8X` container — and lifts the `ICCP`, `EXIF` and `XMP `
  chunks onto the raster as `icc-profile-data`, `exif-data` and `xmp-data`, the
  same names the JPEG loader uses, so `Raster::icc_profile` finds a WebP
  profile without knowing where it came from. `Raster::encode_webp` and
  `Raster::save_webp` write the lossless form, and `.webp` is now a live row in
  both shared dispatchers: `Raster::save` by extension and
  `Raster::encode_to_buffer` by format name. `save_stripped` drops the metadata
  chunks, which is `webpsave --keep none`.

  The lossy decode is bit-exact against libwebp rather than merely close, and
  the lossless round trip is the identity, so `decode_webp(encode_webp(x))` is
  `x` for every 8-bit raster. Both directions of the differential are pinned in
  `oracle-captures/foreign-webp/`, including vips 8.18.4 reading four files
  libviprs wrote.

  Two things worth knowing before you use it. A one-band raster comes back as
  three bands, because WebP stores no greyscale at all and `vips webpsave` does
  the same. And an animated WebP loads **frame 0 only**, at one frame's size,
  with `n-pages` set to how many frames the original had — which is what a
  default `vips webpload` does too. Reading every frame is issue #569 and waits
  on the page model.

- Still-image GIF load and save (issues #570, #571). `gifload` was routed
  through the `image` crate's facade and `encode_gif` was a typed stub; both
  now go straight to the `gif` crate, because the facade cannot reach what
  either half needs. `image::codecs::gif::GifDecoder` hard-codes `Rgba8`
  where vips emits three bands for a GIF with no transparent index anywhere,
  and its `GifEncoder` has no interlace, no dither, and no palette control at
  all.

  Load produces frame 0 at the logical screen size, which is exactly what
  `vips gifload` does by default (`page = 0`, `n = 1`), tagged sRGB and
  carrying `n-pages`, `loop`, `bits-per-sample`, `palette`, and `interlaced`.
  Seven of the eight GIFs in the libvips reference suite decode
  byte-identically to vips, over 3.25 MB of pixels; the eighth is
  `truncated.gif`, where libviprs recovers sixteen more rows out of the
  broken tail before it gives up and the first 784 rows still match exactly.

  Three details are worth knowing because they are easy to get wrong and all
  three were settled against the binary rather than the spec. The canvas
  around frame 0 is transparent black, not the background colour the header
  reports. `loop` is not the NETSCAPE repeat count: no application extension
  means 1, a stored count of 0 means 0 (forever), and a stored count of `n`
  means `n + 1`. And a frame whose pixel data runs off the end of the file
  counts as declaring transparency, because the rows that never arrived stay
  uncomposited, so a truncated GIF loads with four bands where the intact one
  has three.

  Save writes a single-frame GIF89a and takes `interlace`, `dither` and
  `bitdepth`. `Raster::save`, `encode_to_buffer` and `encode_to_target` all
  route `.gif` to it, so the extension dispatch works alongside the direct
  `encode_gif` / `save_gif` pair.

  **Output is not byte-identical to `vips gifsave`, and it never will be.**
  LZW is exactly lossless and deterministic both ways, so the bitstream is
  not where the two disagree; palette quantisation is. vips quantises with
  libimagequant and libviprs with the median-cut quantiser that already backs
  `encode_png_palette`, and two algorithms pick two different palettes for
  the same image. What is matched instead is structural, and all of it is
  checked: the colour table is `2^bitdepth` entries with the same LZW minimum
  code size vips writes, a transparent index is reserved at 0 under exactly
  the same condition (measured over twelve bitdepth and colour-count pairs,
  so an opaque source with palette headroom reloads as four bands here too),
  alpha is thresholded at 128 with the sub-threshold pixel zeroed outright,
  and interlaced rows go out in GIF's four-pass order. Where the palette
  already fits, the round trip is exact.

  The quantiser gap is bounded rather than waved at. On a 48x32 gradient of
  1536 distinct colours vips scores `avg_abs_diff 3.895` and
  `max_abs_diff 22` against its own input, and libviprs scores `3.457` and
  `12`; on the reference `synth_rgb8` fixture vips scores `3.366` and `23`
  and libviprs `3.944` and `18`. Neither dominates.

  Encoding is byte-reproducible. It was not, before: the shared quantiser
  gathered distinct colours through a `HashMap` whose iteration order the
  default `RandomState` reseeds per process, so identical input produced
  differently ordered palettes and different bytes on every run. That
  affected `encode_png_palette` too, and is fixed for both.

  Animated GIF is not included. `decode_gif` loads frame 0 and attaches
  `n-pages` so a caller can see the rest is there; multi-page load and save
  arrive with the page model. For the same reason the array-valued fields
  `delay`, `background` and `gif-palette` are read but not attached, since
  `MetadataValue` has no array variant yet. `gifsave`'s `effort`, `reuse`,
  `interpalette-maxerror`, `interframe-maxerror` and `keep-duplicate-frames`
  are cgif-specific palette-reuse and frame-coalescing machinery with no
  pure-Rust equivalent and are not modelled.

- SVG rasterisation, behind a new non-default `svg` feature (issue #502).
  `decode_svg` was a typed stub reporting that librsvg was missing; it now
  renders through `resvg` and returns a 4-band 8-bit sRGB raster with
  unpremultiplied alpha, matching what vips gets out of librsvg and cairo.
  `dpi`, `scale` and `unlimited` are implemented and pinned against vips
  8.18.4: `total_scale = scale * dpi / 72`, output geometry rounds half up,
  and `Xres`/`Yres` become `dpi / 25.4` pixels per millimetre. `scale`
  deliberately does not move the resolution, and a physically-sized document
  takes `dpi` twice (once converting millimetres to user units, once through
  `total_scale`) because that is what vips measurably does.

  The feature is off by default because it costs 29 crates. All of them are
  pure Rust: no `-sys` crates and nothing that compiles C, so enabling it does
  not put a C toolchain in your build.

  `<image xlink:href>` never resolves. usvg's stock resolver reads local files
  and, with no `resources_dir` set, takes the href verbatim, so an untrusted
  document could read arbitrary files and probe for their existence. Both
  halves of the resolver are overridden to refuse every href, which means
  `<image>` elements do not render at all, from any source including `data:`
  URIs. That is a deliberate divergence from vips.

  Not implemented: `stylesheet`, `high_bitdepth` (resvg has no float surface
  to render scRGB into), and text fidelity. Text renders against the bundled
  Bitstream Vera face so it is deterministic, but vips shapes through pango
  against system fonts and the two do not match: measured, 12.8% of pixels
  differ on a short line of text and the advance width moves. SVG is also not
  added to the content-sniffing route table, because it has no fixed leading
  magic; `decode_svg` is the entry point.

- Radiance HDR (`.hdr`) load and save (issue #506): `decode_radiance` reads a
  Radiance file into a `FloatF32(3)` raster tagged `ScRgb`, and
  `Raster::encode_radiance` / `Raster::save_radiance` write one back out.
  `decode_file` and `decode_bytes` route `.hdr` there automatically from the
  magic, so an existing caller needs no change. This is the first raster
  format libviprs decodes itself rather than through the `image` facade.

  It is hand-rolled for a specific reason. `image` decodes RGBE as
  `mantissa * 2^(e-136)` where libvips uses the half-bit-centred
  `(mantissa + 0.5) * 2^(e-136)`, and that is not a rounding difference: the
  error is `0.5/mantissa`, so 0.44% at mantissa 161, 33% at mantissa 1, and
  100% at mantissa 0. A saturated red HDR pixel has green and blue mantissas
  of zero, so vips reports a small positive floor there and `image` reports a
  hard zero, which silently breaks any downstream divide, log, or tone map.
  The encode side is the matching half, `frexp(max) * 255.9999 / max` with a
  `1e-32` floor. Together the two are the identity on any RGBE quadruple whose
  largest mantissa is at least 128 and whose exponent byte is in `23..=255`,
  which is exactly the normalised form an encoder emits, so a `.hdr` written
  by vips or by libviprs round-trips byte for byte. Verified against the real
  vips 8.18.4 binary over the reference suite's two `sample.hdr` images,
  3,057,600 pixels, decode and encode both byte-identical.

  The carrier is float and never RGBE. vips models Radiance as a *coding*, a
  4-band uchar raster tagged `VIPS_CODING_RAD` that it unpacks to 3-band float
  scRGB the moment any operation touches it. libviprs has no coding concept
  and decodes straight to the float. The visible consequence is that
  `vipsheader` on a libviprs-loaded `.hdr` reports `bands 3 / float /
  coding none` where vips reports `bands 4 / uchar / coding rad`; the 4-band
  spelling was rejected on correctness rather than taste, because `resample`
  premultiplies on `has_alpha()` and `resize` forks its downscale kernel on
  it, so an RGBE raster tagged `Rgba8` would be premultiplied by its own
  exponent byte.

  One divergence from the vips binary is deliberate and documented at the
  entry point: `save_radiance` preserves high dynamic range, where a bare
  `vips radsave` converts to sRGB and clips (measured on `sample.hdr`, max
  7728 becomes 254.5). The equivalent vips invocation is `float2rad` *then*
  `radsave`, and that is the pair `save_radiance` matches.

  The `FORMAT=` header line is read past and ignored on load, so every
  `.hdr` is tagged `ScRgb` and `rad-format` always reads back as
  `32-bit_rle_rgbe`, `32-bit_rle_xyze` files included. That is a port of a
  libvips defect, not an oversight: `radiance.c:693-698` picks the colour
  tag from the parsed format, but the arm is unreachable, because
  `radiance.c:636` calls `formatval(line, read->format)` while
  `radiance.c:314` declares `formatval(char fmt[MAXFMTLEN], const char *s)`
  with `fmt` as the output buffer. The arguments are swapped, nothing is
  parsed, and the `COLRFMT` default survives. Honouring the line would put
  a third behaviour in the world, matching neither the source nor the
  binary, and the interpretation tag is consumed by `colourspace`, so it
  would move pixels rather than just the header. If upstream fixes
  `formatval`, libviprs should follow. The save side is unaffected and
  still writes `32-bit_rle_xyze` for an `Xyz` raster.

  One honest limitation, stated at `decode_radiance`: a `FloatF32(3)` raster
  is rejected by `resize` with `RasterError::FloatUnsupported`, so a loaded
  `.hdr` cannot enter the pyramid engine. The resampling and op surface handle
  float fine; only the tiled-pyramid path is closed.

- `Raster::join` and its `try_join` twin (issue #551): the port of libvips
  `vips_join`, the generic two-image spatial join. `a.join(&b,
  JoinDirection::Horizontal, expand, shim, background, align)` puts `b` to the
  right of `a` (or below it, with `JoinDirection::Vertical`), separated by
  `shim` pixels and lined up on the edge `align` names. libviprs already had
  `arrayjoin` for a whole grid and `insert` for an explicit offset, but
  nothing for the ordinary "put these two next to each other" case.

  `expand` is the flag worth reading twice, because it does not mean what its
  name suggests it might. With `expand` false, which is the libvips default,
  the result is cropped back to the smaller of the two images along the shared
  axis: joining a 3x2 and a 2x3 horizontally gives 5x2, not 5x3, and the
  bottom row of the taller image is gone. Pass `expand` true to keep every
  input pixel, and `background` then fills whatever neither image covers,
  including the shim gap.

  `align` is `Align::Low`, `Align::Centre`, or `Align::High`, and it parses
  from the libvips nicknames (`"low"`, `"centre"`, `"high"`, and `"center"`)
  through `FromStr`. `Centre` is computed the way libvips computes it, as two
  separate truncating integer divisions `in1 / 2 - in2 / 2`, which is not the
  same as `(in1 - in2) / 2`: for a 4-high image joined to a 3-high one the
  first form offsets by 1 and the second by 0. Matching the C exactly here
  means a libviprs join lands on the same pixel a vips join does.

  Band counts and depths unify exactly as `insert` does, since that is what
  libvips leans on too, so a one-band image joined to a three-band one gives
  three bands and an 8-bit joined to a 16-bit gives 16-bit. Failures from the
  delegated insert and crop arrive as the new
  `ConversionError::Extract(ExtractError)` variant, and a bad align nickname
  as `ConversionError::UnknownAlign`. `ConversionError`, `JoinDirection` and
  `Align` are all `#[non_exhaustive]`.

  Three things are refused up front rather than delegated. A float raster on
  either side is `ConversionError::FloatFormatUnsupported`, because the
  placement path underneath reads samples as `u8` or `u16` and panics on
  4-byte ones; that is not an exotic input, since every `colourspace` result
  for Lab, Lch, OkLab, OkLCh, XYZ, scRGB and Yxy is a float raster, so
  `im.colourspace(Lab).join(&other, ..)` would otherwise panic out of a
  fallible method. A `shim` above `1000000` is
  `ConversionError::ShimTooLarge`, matching the bound libvips declares on the
  property (`VIPS_ARG_INT(class, "shim", 5, ..., 0, 1000000, 0)`, so
  `vips join --shim 1000001` is refused before the operation runs). Widening
  the argument to `u32` had carried the lower bound into the type and dropped
  the upper one, and without the check `shim = 2147483644` on a 3x2 and a 2x3
  asks for a 6.44 GB canvas, each raster still under the per-raster
  allocation budget so the budget never fires. An offset outside `i32`, the
  range libvips places images in, is
  `ConversionError::PlacementOffsetOverflow`, and it reports the offset
  `(x, y)` that did not fit rather than a result size. Note that a `join`
  canvas too large for `u32` still arrives as
  `ConversionError::Extract(ExtractError::SizeOverflow)`, so a caller that
  wants every "too big" outcome matches both.

  A band-promoting join drops the first image's interpretation instead of
  copying it onto a result it no longer describes. `vips join` of a 1-band
  `b-w` with a 3-band `srgb` reports `3 bands, srgb`, and keeping `b-w` is
  not cosmetic: `space_bands(Bw) == 1`, so a later `colourspace(Lab)` reads
  two of the three bands as passthrough extras and hands back 5 bands instead
  of 3. Dropping the tag lets the getter infer one from the result format,
  the same re-stamp `composite2` already does for the same reason. A
  depth-only promotion keeps the tag, matching `vips join` of `b-w` uchar
  with `grey16`, which still reports `b-w`.

- `Raster::sobel`, `Raster::scharr` and `Raster::prewitt`, with their
  `try_*` twins (issues #537, #549, #550): the port of libvips `vips_sobel`,
  `vips_scharr` and `vips_prewitt`. They are one abstract op in libvips
  (`convolution/edge.c`) differing only in a 3x3 mask, they take no arguments
  at all, and each convolves with its mask and with the mask rotated 90
  degrees before combining the two gradients into an edge map.

  How the gradients combine depends on the input format, and the two rules are
  not approximations of each other. A uchar input takes the fast arm: the mask
  is stamped `scale = 2, offset = 128` so a signed response lands centred in
  the unsigned range, both convolutions run at integer precision, and the
  result is `|Gx| + |Gy|` clipped at 255. Every other format takes the
  accurate arm: two float convolutions with the raw mask, then
  `sqrt(Gx^2 + Gy^2)`, then a truncating cast down to 8 bits. On a corner
  where `Gx` and `Gy` are equal the abs sum is `2 * g` where the magnitude is
  `sqrt(2) * g`, so the same picture reads 58 through the uchar arm and 42
  through the float one.

  The output is uchar whatever went in, so a 16-bit or float source comes
  back narrowed four bytes per sample to one. Width, height, band count,
  interpretation, resolution and the attached metadata (EXIF blob, ICC
  profile, arbitrary attachments) all survive, matching what `vips sobel`
  hands through. Alpha is convolved as an ordinary band, exactly as libvips
  does it, so a fully opaque RGBA input comes back fully transparent except
  along its edges. Saturation on the uchar arm happens twice, once inside
  each convolution and once on the abs sum, which is what makes the
  recovered gradient span an asymmetric `-256..=254`.

  These three inherit the integer-convolution divergence described under
  **Changed** below, at a bound of 4.

- `Raster::matrixmultiply` and its `try_matrixmultiply` twin (issue #533): the
  port of libvips `vips_matrixmultiply`, the dense product of two matrix
  images. `left.matrixmultiply(&right)` needs `left.width() ==
  right.height()` and gives a `right.width()` x `left.height()` one-band float
  matrix stamped `Interpretation::Matrix`, accumulated in `f64` with no scale
  and no offset (libvips ignores the scale and offset members of both inputs,
  and libviprs matrices carry neither). Shapes that do not chain are the new
  `MatrixError::ShapeMismatch` variant rather than a panic, and either operand
  failing the `vips_check_matrix` gate is the existing
  `MatrixError::NotOneBand` / `MatrixError::TooLarge`. `MatrixError` is
  `#[non_exhaustive]`, so the added variant is not a breaking change.
  The output's width and height come from two independent operands, each
  capped only at 100000, so the product can be enormously larger than either
  input: a pair of 400 KB matrices shaped `1 x 100000` and `100000 x 1` asks
  for a 40 GB result. That size is checked before anything is allocated, so it
  comes back as `MatrixError::Raster(RasterError::ByteBudgetExceeded)` instead
  of committing the memory first (the abort class issues #280 and #433 removed
  elsewhere in the crate).

- `Raster::remainder` / `Raster::try_remainder`, the generic two-image
  remainder (issue #536). This is the image-image companion to the existing
  constant form `rem_const`, and it ports libvips `vips_remainder`: each
  sample of the result is `self` mod the matching sample of `other`. Output
  depth is the wider of the two input depths, matching the identity promotion
  table libvips applies after formatalike, so `uchar % uchar` stays 8-bit and
  `uchar % ushort` promotes to 16-bit.

  The kernel is C's truncating `%`, and it lives in one shared `remainder_vips`
  function that both `remainder` and `rem_const` run, so the image-image and
  constant forms cannot disagree for identical operands. libvips does not pick
  one definition, it dispatches on format: `IREMAINDER` truncates for the
  integer formats, `FREMAINDER` floors for `float` and `double`. Every carrier
  the crate has today is an unsigned integer one, so truncating is the branch
  that matches vips, on both forms, including the negative constant `rem_const`
  can be handed. The choice is invisible to the image-image form in any case,
  since the two definitions agree on every non-negative operand pair (checked
  exhaustively over all 4,294,836,225 pairs with `a` in `0..=65535` and `b` in
  `1..=65535`, zero disagreements). A float carrier will need the floored
  branch added, which is spelled out where the kernel is defined.

  Three deliberate divergences from libvips, all spelled out on the method's
  docs. A zero divisor gives `0` here where libvips gives `-1` (which reads
  back as `255` through a uchar carrier), since libviprs has no signed carrier
  and `x % 0 == 0` is already the crate-wide convention. There is no band
  broadcast and no size alignment: the two rasters must agree exactly on
  width, height, and band count, the same contract every other image-image
  operation in the arithmetic module has, rather than libvips's
  bandalike-then-sizealike. And float rasters are rejected on either side,
  since the operation rounds and saturates into an unsigned output, so there
  is no representable place for a fractional or negative sample; cast to an
  unsigned 8- or 16-bit format first.

- `ConvolutionError::NonFiniteMaskParameter { param, value }` rejects a `NaN`
  or infinite mask scale at the convolution boundary (issue #534). `conv`,
  `convsep`, `compass`, `gaussblur` and `sharpen` all reach the engine through
  that one check, so they all get it. The enum is `#[non_exhaustive]`, so the
  new variant is additive.

### Changed

- **`JpegSubsample::Auto` asks the pixels as well as the quality, so a coloured
  tile keeps its chroma** (issue #1134). `Auto` was libvips'
  `VIPS_FOREIGN_SUBSAMPLE_AUTO` and nothing else, 4:2:0 below quality 90 and
  4:4:4 at or above. The tile default is quality 85, so every tile this crate
  wrote was subsampled whatever colour was in it, and #1132's own table priced
  that on coloured line art: 22719 bytes at 35.01 dB became 15385 at 30.05, a
  4.96 dB drop, while the black-on-white drawing in the row above moved
  0.02 dB.

  `Auto` now keeps the quality rule and adds a content one. The encoder counts
  the 2x2 blocks 4:2:0 would average where a chroma sample sits more than eight
  levels from the four's mean, and keeps full chroma once more than one block
  in 256 does. A count rather than an average, because the damage is
  concentrated where the colour is: #1134 measured 13.969 mean absolute channel
  error on recoloured ink against 2.799 while its own ink-mask metric stayed at
  0.99997, which is the blindness it warned about.

  **This deviates from libvips below quality 90, deliberately.** Nothing at or
  above 90 moves and the content can only ever veto, never re-enable. `On` and
  `Off` are untouched, so a caller who wants the old unconditional behaviour
  asks for `On`.

  Bytes move only where the colour is. Measured end to end over
  `blueprint.pdf` at 150 dpi, 1479 tiles: the pyramid is byte-identical either
  side of the change, because the sheet is monochrome and every tile still
  takes 4:2:0. `docs/tile-codec-benchmarks.md` has the run and what the scan
  costs.

- **Tile JPEG is 4:2:0 with Huffman tables built from the tile, so every JPEG
  tile's bytes move** (issue #1132). `FsSink::encode_tile` called
  `encode_jpeg(raster, quality)` and nothing else, so a tile took the encoder's
  default: 4:4:4 chroma with the standard Annex K Huffman tables. Nobody chose
  either. `JpegSubsample` has been in `src/codec.rs` since the encode lane
  landed, `Raster::encode_jpeg_options` took one, and the body dropped it with
  a comment saying `image` 0.25 gave it nowhere to go.

  It gave it nowhere to go. `image`'s JPEG encoder fixes all three components
  at 1x1 sampling inside `new_with_quality` and borrows the Annex K tables as
  constants, and neither has a setter, so threading the mode through the tile
  path would have moved no bytes at all. The baseline encoder is this crate's
  own now (`src/encode_jpeg.rs`): RGB to YCbCr, box downsample, the AAN float
  DCT, libjpeg's quality curve over the Annex K quantization tables, and
  Huffman tables built from the image with libjpeg's `jpeg_gen_optimal_table`.
  That is the call the PNG lane already made twice, since
  `Raster::encode_png_interlaced` and `Raster::encode_png_palette` are
  hand-rolled on `flate2` because `image`'s PNG encoder exposes neither knob.
  No new dependency, and decoding is untouched.

  Measured here on 256x256 tiles at quality 85, against the same tile as
  shipped:

  | tile | as shipped | tables only | tables and 4:2:0 |
  |---|---|---|---|
  | blank white | 2419 B | 1052 B | 668 B |
  | black-on-white drawing | 17729 B at 38.88 dB | 14709 B | 14313 B at 38.86 dB |
  | coloured line art | 22719 B at 35.01 dB | 19803 B | 15385 B at 30.05 dB |
  | smooth photograph | 11826 B at 36.64 dB | 10882 B | 10125 B at 36.68 dB |

  The drawing rows are this crate's own domain and the subsampling is nearly
  free on them, because black ink on white paper has no chroma to throw away.
  Coloured line art is where 4:2:0 costs something real, and libvips at the
  same setting agrees within 0.04 dB, so that cost is the format's rather than
  this encoder's. Quality 90 and above stays 4:4:4, which is the escape hatch.

  Against `vips jpegsave` 8.18.6 at the same quality and subsampling, decoded
  through the same decoder: the blank tile is 668 B against 1823 B, or 840 B
  with `--optimize-coding`; the black-on-white drawing is 14313 B at 38.86 dB
  against 17205 B at 38.87 dB, or 14506 B at 38.87 dB optimized. Smaller at
  matched fidelity, and libjpeg reads every file this encoder writes.

  It is slower: 0.93 ms against `image`'s 0.50 ms for a 256x256 tile in
  release, because building the tables from the image means transforming it
  twice. The alternative is holding three bytes a pixel of coefficients, which
  is 300 MB on a 10000x10000 image, and this crate's whole shape is not holding
  the image twice.

  **This moves output bytes.** Every JPEG tile differs from one 0.4.0 wrote,
  `_shared/blank_<hash>.jpeg` dedupe filenames move with them because the stem
  is a digest of the payload, per-tile checksums in a freshly generated
  manifest differ from an old manifest's, and anything diffing a regenerated
  pyramid against a stored one sees every JPEG tile change. Nothing structural
  moves: the same tiles at the same paths with the same dimensions. `viprs
  verify` over an existing tree is unaffected, because it does not byte-compare
  an encoded tile against a fresh encode; it checks the tile is there and, with
  a manifest attached, that it still hashes to what the manifest recorded.

  `Raster::encode_jpeg_options` honours its `JpegSubsample` now, and
  `jpegsave_buffer`'s libvips `subsample_mode` string reaches the sampling
  factors through it, so both move output bytes for a caller who was passing a
  mode and getting 4:4:4 regardless.

- **The PMTiles benchmark export is schema 2, and it now measures the peak of
  the cold-open ramp instead of extrapolating it** (issue #1021). A cold open
  of a PMTiles archive costs what its root directory costs to decode, and the
  sweep's four cells sat at 93, 1373, 5469 and 6 root entries, so it bracketed
  the worst case without ever touching it and the published 277 us peak was a
  line fitted through three points. A fifth cell, 4096 by 6256 pixels at a 46
  pixel tile, plans 16369 tiles and comes out as a flat root of 16369 entries,
  fourteen under the largest root this writer emits. It is pinned by opening
  the archive and asking `root_entries()`, not by arithmetic over the planner,
  because arithmetic stops being the brink the day the planner changes.

  Two numbers in the issue's own reasoning are off by a step and both are
  corrected here. The writer's cutoff comparison is strict, so the largest flat
  root holds **16383** entries rather than 16384. And what it counts is
  run-length-encoded **entries**, not tiles: a pyramid whose neighbouring tiles
  share a payload collapses runs and has far fewer entries than tiles. A solid
  colour source makes the difference stark, 261 entries for the same 16369
  planned tiles, which is exactly what a cell pinned by arithmetic would have
  published as a brink measurement.

  `read_cold` is still exported unchanged so the history stays comparable, and
  it is now published alongside the six phases it is made of: the file open,
  the header read, the root's ranged read, the gzip inflate, the
  `deserialize_entries` passes, and the lookup. The phases are walked by hand
  through the same public API in the same order `Reader::try_new` uses, so
  nothing on the read path changed to be measured, and
  `the_cold_split_accounts_for_the_whole_combined_row` fails when the sum sits
  more than 25% from the combined row. `read_concurrent` became a curve at 1,
  2, 4 and 8 threads with the single-thread row as the control, because one
  thread count cannot separate contention from per-lookup cost.

  The envelope carries `provenance` now: commit, dirty flag, rustc, build
  profile, CPU model, core count, architecture, OS, container flag and load
  average, with a stderr warning for every condition that spoils a run. The
  figures this issue corrects were published with none of it, and their own
  prose said "amd64 container" on an Apple Silicon machine, which means an
  emulated run that no consumer of the JSON could have spotted. Rows gained
  `root_entries`, the x axis the ramp is actually a function of, which is
  `null` on every directory row because a tree has no root to decode.

  `docs/pmtiles-benchmarks.md` is re-measured against all of that, twice on a
  quiet Apple M5 and twice on a native x86_64 box, and every table now says
  which. The decode really is the ramp and its slope is almost the same on both
  machines, 12.65 ns an entry against 13.95, while the file open, the header
  read and the ranged read together come to under 1% of the open. The document
  also used to say PMTiles generation is within 1% of the directory backend at
  21851 small tiles; measured, the archive is about 10% faster than the tree on
  one machine and 44% slower on the other, so that sentence was one host's
  number written down as though it were the crate's and it is gone.

  `tests/pmtiles_lock_probe.rs` attributes the concurrent p99 tail rather than
  comparing runs, because the harness's replicate noise on p99 is bigger than
  any A/B could clear. It confirms the leaf-cache `Mutex` is the tail and
  disproves the reorder as its cause: on the cell that shows the tail the cache
  never holds more than six of its `MAX_CACHED_LEAVES` slots. The timing lives
  behind `--cfg pmtiles_lock_probe`, which nothing in this repository sets, and
  `Reader::lock_leaves` is written out twice so the shipped body is the body it
  always was.

- **The PMTiles reader's leaf cache holds sixty-four directories, not four**
  (issue #993). `MAX_CACHED_LEAVES` was sized for a clustered walk, where
  thousands of consecutive lookups land in one leaf, and it is the wrong size
  for random access. Measured on a 21851-tile archive with six leaves: 20000
  random lookups cost 1699 ms against 127 ms for the same 20000 walked in
  order, a thirteen-fold gap, and the directory backend beat the archive
  outright. An LRU of four over six uniformly random leaves misses about a
  third of the time and every miss pays a ranged read plus a decode of a
  4096-entry directory. At the new size the same measurement is 55 ms against
  38 ms.

  The count is **derived from the memory bound** rather than picked, which is
  the part worth keeping. `MAX_CACHED_LEAF_ENTRIES` caps the decoded entries
  the cache holds across every leaf at 262144, about 6 MiB, because a count of
  leaves was never a memory bound at all: one leaf may decode to as many
  entries as `MAX_DIRECTORY_BYTES` allows. The count is that budget divided by
  the 4096 entries this crate's writer puts in a leaf, with a `const _`
  assertion holding the two together. Picked by hand they disagreed: sixteen
  leaves is 65536 entries, a quarter of the budget, so the count always bound
  first and the budget never bound on anything this crate writes.

  Sizing it is a step and not a slope. The miss rate of an LRU of `k` over `N`
  uniformly random leaves is exactly `1 - k/N`, so at a cache of sixteen the
  move from sixteen leaves to seventeen is 0.38 us to 7.37 us a lookup, a
  nineteenfold jump for one more leaf. The cliff does not soften with size, it
  moves, and putting it where the memory bound already sits costs nothing.

  A leaf over the whole budget by itself is now handed back to the lookup and
  not cached. It used to be kept, on the argument that the lookup holds it
  anyway, which is true of the `Arc` and not of the cache slot, and the
  difference between the two is the advertised 6 MiB ceiling and a real one
  four times higher.

  What a miss costs is the varint decode and not the gzip, which is what an
  earlier version of this entry said. Measured on a realistic leaf, 9157 stored
  bytes inflating to 22647: `deserialize_entries` is 52 to 68 us, the inflate is
  32 to 35, and the whole miss is 84 to 103.

  Nothing about what a read returns changes with the size: the cache is off the
  correctness path, and a cold cache only changes how many reads happen. It was
  not off the correctness path before this release, though, which is the `Fixed`
  entry below.

- **A JPEG 2000 save writes the tile grid into `SIZ`**, so its bytes change
  even where the grid is one tile (issue #768). `jp2ksave` writes `XTsiz` and
  `YTsiz` from its tile options whether or not they cut the image up, and this
  crate wrote the image size there; measured, that was the only byte a
  single-tile file differed from vips by, and correcting it makes the whole
  file byte-identical. An image larger than the default 512 on either axis is
  now written tiled, which is what vips has always done with it.

- **The resamplers reproduce a constant signed field, which vips does not**
  (issue #909). A resampler applied to a constant image must answer the
  constant. Measured on `/opt/homebrew/bin/vips` 8.18.6 over a constant 64x1
  `char` field of -50: `reduceh --kernel nearest` answers **-51**, so does
  every other reduce kernel and `resize 0.5`; `affine --interpolate bicubic`
  answers **-52** while `--interpolate bilinear` answers -50; `shrinkh 2`
  answers **-49**. The same reduce on a `float` carrier answers -50, and on a
  `uchar` carrier at 200 answers 200.

  `--kernel nearest` is what settles it: a nearest-neighbour resample copies a
  sample and cannot turn -50 into -51. The shift lands on `short` and `int`
  too, is absent from the float and unsigned carriers, and two interpolators of
  the same op disagree by two on the same input while one of them is exact.
  That is a reference contradicting itself, and matching it is not parity, so
  libviprs answers the constant and `every_resampler_reproduces_a_constant_signed_field`
  pins it rather than leaving it to be rediscovered.

  Where the oracle is self-consistent libviprs matches it exactly: `shrink`'s
  `(sum + n/2) / n` truncation toward zero, `bandmean`'s round-half-away-from-zero,
  and the region shrink's `(tot + 2) >> 2`.

- **`Raster::ppm_load` prices against the decode budget instead of the raster
  construction one** (issue #910). It capped the declared geometry at
  `DEFAULT_MAX_ALLOC_BYTES`, **8 GiB**, where every route's default is
  `DecodeLimits::default().max_alloc_bytes`, **512 MiB**. Sixteen times apart,
  so a declared 4 GiB Netpbm was refused by every other container in the table
  and accepted here.

  It had *a* budget and not *the* budget, and that distinction is invisible from
  a refusal table: a row in `tests/decode_alloc_refusal_shape.rs` would have
  passed either way, which is worse than an absent row because it reads as
  coverage. Only a check that varies the **caller's** limit can see it, and
  that is the check that landed with it.

  The refusal is now `SourceError::AllocLimitExceeded` naming the caller's
  ceiling rather than `RasterError::ByteBudgetExceeded` naming a constant, so
  `is_alloc_limit` answers true for it and raising `DecodeLimits::max_alloc_bytes`
  is the remedy. A caller decoding a Netpbm between 512 MiB and 8 GiB now has to
  raise the limit explicitly, the same as for every other container.

- **`MetadataValue::DoubleArray(Vec<f64>)`**, the `VipsArrayDouble` half of
  the pair `IntArray` opened in #787, with `as_double_array`,
  `Raster::get_double_array`, the `From` impls, type code 6 and the `.v`
  trailer both ways (issue #852). GIF's `background` is the field it was
  filed for and is attached with it, which makes **every header field
  `gifload` attaches now attached** by this loader.

  It is a separate variant rather than a widening of `IntArray`. `background`
  holds three colour-table bytes widened to doubles, so its values are always
  integral and it would have fitted an int array numerically, but vips writes
  the two as different GTypes and a reader asking for one does not accept the
  other, so it would have been a field nobody reads.

  The trailer text is measured. I hand-wrote a `VipsArrayDouble` into a `.v`
  and had vips rewrite it: `0.5`, `-1.25` and `3.0000000000000004` come back
  unchanged, `71.0` goes out as `71` and `1e300` as `1.0000000000000001e+300`,
  which is `%.17g`. This writes Rust's shortest round-tripping form instead,
  because that is what `xml_field_of` already does for a scalar `Double` and
  one trailer should not carry two conventions. Every one of those spellings
  parses back to the same `f64` on both sides, so the difference is spelling
  and not value.

- **An unsigned 32-bit pixel carrier**, `PixelFormat::Uint32(NonZeroU16)`, the
  libvips `VIPS_FORMAT_UINT` one (issue #517). It is what the counting ops need:
  `hist_find`, `hist_cum`, `project` and the `hough_*` family all count pixels
  and libvips emits every one of them as `uint`, so a 300x300 image already
  overflows a 16-bit counter. Widening those counters onto it is issue #532 and
  lands separately.

  There is no named four-band spelling of it, so `Uint32(n)` is canonical at
  every band count and carries no alias, unlike `FloatF32(4)` and `RgbaF32`.
  Like the multiband and float variants it is a compute intermediate: the tile
  sinks and the 8/16-bit container encoders refuse it with a typed error naming
  it, rather than narrowing it behind the caller's back.

  **`PixelFormat::with_kind` is the only constructor that reaches it.**
  `with_channels(n, 4)` still answers the float carrier, because that is the
  answer every existing caller asked for, and a byte width does not name a
  carrier. That pair is the sharpest statement of issue #607 in the crate: two
  constructors, one width, two different answers, and a test pinning both.

  The ops that read samples one at a time carry it: `cast` both ways, `embed`,
  `gravity`, `insert`, `bandjoin`, `bandjoin_const`, `bandmean`, the `bandbool`
  family, `bandrank`, `extract_band`, `arrayjoin`, `ifthenelse`, `switch`,
  `msb`, `flatten`, `falsecolour`, `gamma`, `downscale_half`, `downscale_to`
  and `resize`. Every one of those answers were measured against
  `/opt/homebrew/bin/vips` 8.18.6 rather than reasoned about, because vips
  supports `uint` at all of them and preserves the value exactly: a 4x4 `uint`
  image at 90000 comes back at 90000 from `resize 0.5`, `shrink 2 2` and
  `bandmean`, `addalpha` appends 255, `embed --extend white` fills 4294967295,
  `msb` gives 0 and `falsecolour` gives (174, 0, 0).

  Two places where the answer is deliberately *not* vips's, both measured:

  - **Narrowing.** libvips takes a `uint` sample through a signed `int` on the
    way down, so on 8.18.6 a `uint` raster holding 2147483647 casts to `uchar`
    255 and one holding 2147483648 casts to **0**, with the boundary exactly at
    `INT_MAX`. `cast` clips at the target's ceiling instead, so both answer 255.
  - **`resize`.** libviprs reads the reduce mask as `double` where vips reads
    its 12-bit fixed-point copy, which is the divergence
    `reduce_preserves_a_constant_where_the_vips_short_mask_does_not` already
    pins on the narrower carriers. On a 4x4 `uint` ramp `vips resize 0.5`
    answers 102360 and libviprs answers 102359; the same image cast to FLOAT
    and resized by vips answers 102358.62, so the exact result rounds to
    libviprs's number.

  Two typed refusals replace panics out of `Result`-returning methods, the shape
  issue #694 landed: `BandError::UnsupportedSampleKind` and
  `ExtractError::UnsupportedSampleKind`, alongside
  `ConversionError::UnsupportedSampleKind`.

  **The third of those three is gone, removed by #931 inside this same
  release** (issue #950), because nothing could reach it once the carriers
  landed. The other two are live. Left standing rather than rewritten, for the
  same reason as the two entries above: the paragraph is the record of what
  this PR shipped, and the `### Breaking` list at the top of `Unreleased` is
  the record of what the release ships.

  They also fix a message that named
  the wrong carrier: the width-keyed `_` arms panicked saying "float rasters"
  over a raster that is not float. `smartcrop`'s entropy and attention
  strategies keep a stricter guard and refuse the 32-bit carrier, because both
  build a value-indexed table and `SampleKind::hist_bins` is `None` at 32 bits,
  the same answer it gives for float.

  `Uint32` rasters round-trip through the `.v` container once #841 lands (PR
  #858, which this stacks on): the `BandFmt` wire tag used to be written from a
  byte width, and a byte width does not name a carrier.

  **#841 landed**, so that sentence's future tense is about something this
  release already ships (issue #950). It is left standing because the
  conditional is what the PR could honestly say at the time, and the stack it
  names is how the two halves fit together.
- **A gate against a byte width standing in for a sample kind**, which is what
  issue #607 step (e) asks for: `tests/sample_kind_spine.rs` refuses a
  `bytes_per_channel()` comparison anywhere under `src/`. It is a scan rather
  than a lint because `#[non_exhaustive]` on `SampleKind` turns a *`match`*
  into a compile error and does nothing at all to a *comparison*, which is
  precisely the shape that keeps coming back: `jp2k.rs:3122` arrived after
  #748's census was taken.

  It parses rather than greps. A shell `grep` cannot tell code from prose, and
  the first thing it would have failed on is `pixel.rs`'s comment explaining
  why `canonical()` does **not** take the width shortcut, which is prose
  arguing *for* the rule. The scanner strips comments (tracking string
  literals, so a `//` inside one does not blind it) and it is proved on both
  directions before it is trusted: a comparison in code is found, the same
  text in each of the four comment forms is not.

  Two code sites are left and neither is in a file this lane owns, so they are
  named in a countdown with the lane that clears each. The assertion is set
  equality both ways, like `tests/ci_feature_coverage.rs`: a new site anywhere
  fails, and a listed site that has already been cleared **also** fails, so the
  list can only shrink and cannot rot into an allowlist. When it is empty,
  #607 closes.

- `JxlError::UnsupportedSampleKind`, for a header describing a sample kind the
  JPEG XL loader has no stream type for (issue #607). Unreachable while
  `PixelFormat` carries only `U8`, `U16` and `F32`, which are exactly the
  three arms the frame loop implements; it is there so the carriers of #516
  and #517 arrive as a typed refusal instead of through the arm that used to
  ask for `f32` samples and write float bit patterns into an integer raster.
- **The Miri job runs a named slice of the `--lib` target instead of the whole
  suite, and says so** (issue #675). It has never reported: three dispatched
  runs were killed at the 90 minute ceiling and one went 4h13m. Removing
  `-Zmiri-disable-isolation` and annotating every filesystem-touching test
  moved that wall rather than removing it, and what was behind it is the clock.

  Measured on wall time, ten cores, nightly-2026-08-20, isolation on:
  `arithmetic::proptests::no_try_method_panics_on_a_float_raster` is 256
  property cases at 10.2s each (33s, 53s and 94s at 2, 4 and 8 cases, linear),
  so about 44 minutes for one test out of 1940. Skipping every property test
  does not rescue it either, because `arithmetic::tests` spent 725s on 67 tests
  and then over twenty minutes inside one more without finishing, and seventeen
  of the sixty-two lib modules do not finish inside a 120 second bound. The
  slice that replaces it is about ten minutes for 436 tests, with 116 ignored;
  two runs on the same tree came out 584s and 635s.

  A module is in if Miri can run it to completion inside 120 seconds, which is
  mechanical rather than a judgement about which code deserves interpreting.
  The workflow lists the modules it runs and the reason each excluded one is
  excluded, and `tests/miri_invocation_parity.rs` now holds that prose against
  the command in both directions and against the `Makefile` mirror.

  **The job's own description of its coverage was wrong and is corrected.** It
  claimed to check "a dozen image decoders"; the decoders' tests mostly open
  fixture files, so they carry `#[cfg_attr(miri, ignore)]` and Miri skips them.
  `exr` runs 1 test of 22, `nifti` 3 of 26, `encode_tiff` 6 of 31. What
  survives is `webp` (32), `mat` (27), `radiance` (21), `analyze` (19) and
  `avif` (9). A gate that describes a tree it does not check is worse than no
  gate.

  Three things Miri cannot do here, each measured rather than assumed: anything
  that decodes a JPEG reaches `zune-jpeg`'s NEON IDCT and two intrinsics Miri
  does not implement (aarch64 only, so the hosted x86_64 runner is probably
  fine, and those modules stay out of both invocations so a local green and a
  hosted green keep meaning the same thing); seven modules read the real clock,
  which isolation refuses; and with `--features avif` the interpreter cannot get
  past `rav1d`'s picture allocator, which gates its memory pool on
  `ptr::fn_addr_eq`.

  Worth knowing before anyone quotes a duration from this job: libtest's
  `--report-time` under isolation reports Miri's virtual clock, not wall time.
  The slice printed "finished in 1514.54s" for a run that took 584s and
  "1502.30s" for one that took 635s.

- **`histogram.rs` reads a bin index and a histogram's own count through two
  functions now, and only one of them folds at 65535** (issue #888). `read_flat`
  became `read_bin`, and `read_value` is the new one.

  Folding a 32-bit sample into the 16-bit table is what libvips does when it
  casts a 32-bit input down before counting it, measured in #803, and it is
  right as a **bin index**. It is wrong as a **count**: a count of 90000 is a
  count of 90000. `hist_cum`, `hist_norm`, `hist_match`, `hist_ismonotonic`,
  `hist_entropy`, `hist_plot` and `maplut`'s LUT entry all read counts through
  the folding one.

  Nothing changes today, because nothing in the crate can yet produce a count
  above 65535. It goes in ahead of the widened counters of issue #532, because
  widening them onto a folding read would have clamped every count straight back
  to 65535 with every format assertion still passing.

  Of the 30 call sites, 19 keep the fold and 11 lose it. Three functions read
  both a few lines apart, `maplut`, `hist_find_indexed` and `hist_entropy`, and
  they carry their own mutation rows.
- `connection::encode_to_target`'s doc no longer keeps its own copy of the
  format list, and a check refuses to let one come back (issue #881). It named
  `"jpeg"`, `"jpg"`, `"png"`, `"v"` and `"vips"`, which was the whole dispatch
  when it was written and five of seventeen spellings by the time anybody
  measured it, so a caller reading it concluded WebP was unsupported years
  after it was wired.

  `Raster::encode_to_buffer` sits on the same dispatch and its doc **was**
  current, because two lanes updated it. Nothing connected the two, so they
  drifted one lane at a time, and that is why #770, #809 and #880 could each go
  unnoticed as long as they did.

  The extension route has had a guard since the `.jxl` arm landed while the
  refusal message still read "png, jpg/jpeg, gif, webp, and v/vips". This is
  its twin: the check reads the dispatch's arm heads and the surviving doc list
  out of the module's own source and requires the two sets to be equal, so an
  arm added without the doc moving and a doc naming something with no arm
  behind it are both red. It then requires `encode_to_target` to name none, so
  the property being held is "there is one list" and not "the two copies
  agree".

- The crate has one fallible-plane helper instead of three private copies of
  it: `raster::try_plane`, its `_len` and `_filled` forms, and a single
  `cfg(test)` probe over all of them that a check addresses **by site label**
  rather than by position along a path (issue #696).

  `arithmetic.rs`, `convolution.rs` and `colour.rs` had each grown their own
  version of "reserve `len` elements fallibly and report
  `RasterError::AllocationFailed`", with three signatures and three separate
  test ceilings. `convolution.rs`'s had no ceiling at all when it was written,
  so that module's fallible paths could not be driven the way `colour.rs`'s
  were; `colour.rs`'s refused the *Nth* over-ceiling request on the thread, so a
  dozen checks that read as naming a buffer were really naming a position, told
  apart only by the byte sizes on the path happening to be unique. Three of the
  colour fixtures carry an extra band for no other reason, one pair of buffers
  could not be separated at all, and a check on either side of the boundary
  could only ever see the sites inside its own module.

  What lands here: `convolution.rs` and `colour.rs` on the shared helper, with
  `raster::alloc_op_output` and `Raster::try_f32_samples` reserving through it
  too, so an op output and a sample widening are on the same funnel as the
  intermediates. Every site now carries a label like
  `colour.import.lab_staging`, and `with_plane_cap_at` starves that one buffer
  and nothing else. Two checks that could not be written before are: the
  export fallback's PCS plane and its device buffer are the same 768 bytes on
  an RGB profile, and under the ordinal the first of them could be reverted to
  an infallible `Vec::with_capacity` with the suite green, because the other
  took the refusal and reported the same number.

  The ceiling also stopped answering before the reservation. It used to return
  early, which left `try_reserve_exact` and an infallible `reserve_exact`
  indistinguishable to every check that drove it, and is how fourteen of #689's
  guards came to pass with the fallibility they guarded reverted; it now
  poisons the request instead, so the same revert turns those checks red.

  `raster.rs` gains a cross-module funnel check that pins, per entry point and
  per module, exactly how many planes a path reserves. `try_sharpen` is the row
  it exists for: one call crosses all three modules, and its six reservations
  are the same six image-sized allocations
  `tests/convolution_image_sized_allocations.rs` charges to it from the
  allocator, so between the two nothing image-sized on that path is outside the
  fallible helper.

  One thing the mutation pass turned up while the funnel was being written, and
  it is fixed here rather than filed: `try_plane_filled` fills to a length
  computed from the geometry and its doc has said since it was
  `alloc_colour_plane_filled` that this is a contract and not `capacity()`,
  because `Vec::try_reserve_exact` may hand back more room than asked for. On
  this allocator at these sizes it never does, so `out.resize(out.capacity(),
  fill)` passed all eighty-one allocation checks in the crate. The probe now has
  an over-reserve knob that makes the allocator's licence happen on purpose, and
  the substitution goes red.

  No public API moves and no behaviour changes: everything here is
  `pub(crate)` or `cfg(test)`, and the error payloads each site reports are the
  ones it reported before.

- `arithmetic.rs`'s `try_scratch` is on the shared funnel too, which is the
  third and last of the copies above and what closes issue #696. Its
  `SCRATCH_ALLOC_CAP` ceiling and `with_scratch_alloc_cap` hook are gone, and
  the module's five scratch reservations carry labels:
  `arithmetic.project.col_sums` and `.row_sums`, `arithmetic.stdif.integral`
  and `.integral_squares`, and `arithmetic.hough_circle.accumulator`.
  `raster::try_plane_len_filled` is the form they reserve through, for a buffer
  sized in elements rather than at a rate per pixel.

  Three things the labels bought that the module's own ceiling could not. Each
  half of both pairs can now be starved on its own: `col_sums` and `row_sums`
  are the same size on a square raster and are reserved back to back, as are
  the two integral images, so a ceiling refusing the *Nth* over-ceiling request
  on the thread refused the first either way and never reached the second.
  `try_hough_circle`'s vote accumulator, which is the largest buffer the module
  holds and the only one a caller sizes directly through the radius range, had
  no test ceiling at all and now has one. And the three ops' reservation counts
  are pinned per entry point at exact equality, with the total asserted to be
  the sum of the parts, so a site added to one of them is red rather than
  absorbed.

  The labels are also checked against each other: no leaf site label may be a
  proper prefix of another, because the probe matches a cap site with
  `starts_with` so a counting window can name a whole module. Two leaf labels in
  a prefix relation inherit that and a ceiling naming one silently refuses both,
  which is the ordinal reasoning the labels exist to remove arriving through a
  different door. The first pair written here,
  `arithmetic.stdif.integral` and `arithmetic.stdif.integral_squares`, was
  exactly that, and the check naming the first of the two integral images stayed
  green under a mutation that routed it around the funnel altogether.

  No public API moves and no behaviour changes here either.

- `src/resample.rs` records a fourth deliberate quantisation divergence from
  stock libvips and pins it from both sides (issue #777). `vips_reduce_make_mask`
  keeps a `short` fixed-point copy of every mask, truncated toward zero and
  **not renormalised**, and the reduce generators read it on both integer
  carriers. This module keeps the `f64` masks. Nothing about the behaviour
  moves; what lands is the measurement, three tests, and the argument in the
  module header, so the gap can neither grow nor quietly vanish.

  The short version of why: a constant image survives `reduce` here and does
  not survive it in libvips. Over a 32x32 constant 65535 `ushort`, six of
  fifteen kernel-by-shrink cells come back short on 8.18.6, `lanczos3` at
  shrink 4 by 128 of 65535. Against the convolution evaluated in compensated
  arithmetic at the same table offset, this module's mean absolute error is
  0.2558 of a level on the 16-bit carrier and libvips' is 10.1088, one-directional
  at a signed mean of -5.81, and libvips is the closer of the two on 0 of 43889
  interior samples.

- No test in the tree reaches the filesystem without `#[cfg_attr(miri, ignore)]`
  any more, and `UNANNOTATED_FS_EXCEPTIONS` is empty (issue #756).

  The four that were left are in `src/resample.rs`, which had four pull requests
  open against it while #739's sweep ran and so was the one module the sweep
  could not touch. Those merged, so these are annotated and their four rows in
  `tests/miri_fs_test_inventory.txt` flip to `annotated`. The file now records
  272 `annotated fs-detected` and 14 `annotated not-detected` tests, and nothing
  else.

  Emptying the list cost one further edit and no change to any assertion, which
  is the difference between an exception list and the floor it replaced. The
  floor, `assert!(unannotated_fs > 0)`, would have gone red here and demanded
  rewriting. What did go red, on purpose, is
  `merge_gate_states_the_backlog_as_a_bound_it_still_meets`: it has a separate
  arm for zero, because at zero the bound holds and `merge-gate.yml`'s sentence
  about a named handful of unannotated tests becomes false with nothing to catch
  it. That sentence is rewritten, once, and the failure named it.

- The Miri filesystem detector follows a call into a test helper, one file deep
  and to a fixed point, and 73 more tests over nine files carry
  `#[cfg_attr(miri, ignore)]` because of it (issue #781). 39 of those were the
  population when the change was written; the other 34 are `src/nifti.rs`,
  `tests/uhdr_ported_surface.rs` and `tests/page_model.rs`, which reached `main`
  while it was in flight and were caught by the new detector on the merge rather
  than by a re-read.

  `tests/page_model.rs` is the one worth naming, because its own module doc had
  written the gap down and deferred it: "three tests here reach the filesystem
  to read `src/`, and none carries `#[cfg_attr(miri, ignore)]` ... it belongs in
  that lane's sweep rather than here". It is one test, not three. The other two
  it counted go through `encode_vips` and `decode_bytes`, which are in memory,
  and through string literals declared inline. The detector was right about
  those and the note was not; it now says what was measured.

  It read one function body and stopped, which the guard's module docs listed as
  a known blind spot without ever measuring it. Measured: on the tree where
  every inventory row was annotated,
  `cargo +nightly-2026-08-20 miri test --test exr_ported_surface` still died in
  one second on `channel_names_and_compression_are_readable_downstream`, which
  calls `sample()` six lines above it, whose body is `std::fs::read(path)`. The
  same shape killed `tests/n_pages_meaning.rs`.

  `process_spawning_fns` had already solved this for `std::process`, so it
  becomes `reaching_fns`, parameterised on the marker list and on a scope
  predicate. The filesystem arm passes a predicate that accepts only test
  scaffolding: every function in an integration test, and only the
  `#[cfg(test)]` modules of a `src/` file. That restriction is the interesting
  part and it is measured rather than argued: with every function in scope, the
  way the process arm has it, the follower finds 85 unannotated tests over
  eleven files; with only scaffolding in scope it finds 39 over six. The
  difference is almost all one arm, `src/colour.rs` reading an ICC profile off
  disk inside the library, which would have marked all 23 colour tests that
  reach the loader whether or not any of them passes it a path.

  The `annotated not-detected` class halves as a result, from 22 rows to 13:
  those were annotations the detector could not have asked for, and nine of them
  it can now. What is left is the library boundary and the helper in another
  file.

- The filesystem half of the Miri convention is enforced rather than recorded:
  134 tests across 28 files carry `#[cfg_attr(miri, ignore)]` that did not, and
  `tests/miri_ignore_convention.rs` now refuses any filesystem-touching test
  that is neither annotated nor named in a four-entry exception list (issues
  #712, #739).

  #711 took `-Zmiri-disable-isolation` off the job. Under isolation a
  filesystem call is an unsupported operation and Miri ends the whole session
  on the first one rather than failing that test, so the 138 rows
  `tests/miri_fs_test_inventory.txt` carried as `unannotated fs-detected` ceased
  to be recorded debt and became 138 ways to take the gate down. Measured on
  `bd4bb1d`, `cargo +nightly-2026-08-20 miri test --test workspace_layout` died
  on `fuzz_crate_is_a_member_of_the_root_workspace` having run nothing.

  The guard's own floor had to go with it. It ended with
  `assert!(unannotated_fs > 0)` and a message saying that if the count ever
  reached zero the ledger had stopped being a ledger, which is a floor that
  goes red on the change that clears the debt. It is now a refusal with an
  exception list, checked in both directions: a filesystem test that is neither
  annotated nor named fails, and a named entry that is no longer an unannotated
  filesystem test fails too, so the list cannot rot into decoration. It carries
  four names, all in `src/resample.rs`, which had four pull requests open
  against it while the sweep ran; issue #756 carries them.

  This does not make the `miri` job report, and the reason is worth writing
  down because it is the half of #675 nobody had measured. `cargo miri test`
  runs the `--lib` target first and libtest runs it in sorted order, so the
  first two tests of the whole invocation are
  `arithmetic::proptests::every_try_method_in_the_module_is_in_the_sweep` and
  `arithmetic::proptests::no_try_method_panics_on_a_float_raster`. Neither
  touches the filesystem, so no annotation sweep can reach them, and the second
  is the proptest already measured at over twenty minutes without finishing.
  The unannotated filesystem tests were never the first wall of the whole-suite
  run, they were the first wall of every target after it.

- The doc gate denies `rustdoc::private_intra_doc_links`, and the 33 public doc
  comments that pointed at `pub(crate)` items no longer do (issue #697). That
  lint is warn-by-default and neither invocation denied it, so a public doc
  comment could link to a private helper, rustdoc would silently drop the link
  and render it as inert bracketed text on docs.rs, and both `make doc` and the
  CI docs job stayed green while publishing a dead pointer.

  At `9b1ade6` that had happened 33 times across 13 files: `sink.rs` 7,
  `source.rs` 6, `resume.rs` 5, two each in `colour.rs`, `dedupe.rs`,
  `encode_tiff.rs`, `engine.rs` and `gif.rs`, one each in `composite.rs`,
  `manifest.rs`, `pdf.rs`, `raster.rs` and `streaming_mapreduce.rs`. Every
  target is a private helper, a crate-internal constant or a `pub(crate)`
  cache, and none of them is worth making public just to satisfy a link, so
  each site inlines the sentence the public reader needed and keeps the
  identifier in plain backticks for anyone reading the source. `cargo doc
  --no-deps --all-features` goes from 47 warnings to 13, the remaining 13 all
  being `rustdoc::redundant_explicit_links` (issue #795).

  `tests/doc_link_gate.rs` holds the `Makefile` recipe and the `ci.yml` docs
  job to the same deny set and the same `cargo doc` arguments, so tightening
  one file alone fails there rather than quietly un-mirroring the local gate,
  and it holds the docs job's own `name:` to naming every lint it denies.

- The doc gate denies `rustdoc::redundant_explicit_links` too, and the 13 links
  that carried a redundant explicit target no longer do (issue #795). Each was
  written `[`Foo`](crate::path::Foo)` where the label alone already resolves to
  the same destination, in `engine_builder.rs` (4), `engine.rs` (2), `jxl.rs`
  (2) and one each in `draw.rs`, `sink.rs`, `sink_object_store.rs`,
  `stream_verify.rs` and `verify.rs`.

  Nothing rendered wrong, so this is not a rendering fix. It is that 13 standing
  warnings is a floor which hides the fourteenth, and a warning stream nobody
  reads is not a gate: that is exactly how the 33 private links above
  accumulated unnoticed. `cargo doc --no-deps --all-features` is now **silent**,
  so anything it prints is new.


- `spcor` and `fastcor` stopped widening the whole image and stopped
  materialising their results twice. Both read the image as a sliding window of
  the template's rows, which is the same access pattern the convolution
  traversal has, so both now share its row window; and both filled a whole
  `Vec<f64>` in output order only to hand it to a builder that walked it once,
  so both write into the output raster directly instead. At 4000x4000 `Rgb8`
  with a 32x32 template, `spcor` peaks at 238 MiB rather than 967 MiB, 5.2 times
  the input rather than 21, and `fastcor` reads the same. No output byte moves
  (issue #791).

  What is left whole is the **template**, which both read in full at every
  output sample. That one is bounded by the operand a caller passes rather than
  by the image.

- `compass` stopped keeping a widened copy of every result. It convolves
  `times` times and combines the absolute results, and it used to widen each of
  those results to `f64` first and hold all `times` widenings live at once, to
  read each sample once. That made it the most expensive operation in the crate:
  at 4000x4000 `Rgb8` with a 3x3 box mask and `Combine::Max`, the libvips
  default `times = 2` peaked at 1.61 GiB over a 48 MB input, 36 times what it
  was handed, and `times = 4` at 2.42 GiB (issue #790).

  Each result is folded into the accumulator off its own bytes now, and the
  integer branch builds its output raster from an iterator rather than from a
  whole `Vec<i64>` of clipped samples. `times = 2` peaks at 556 MiB and
  `times = 4` at 647 MiB, so 12x and 14x, and no output byte moves.

  Holding every result is inherent to `vips_compass` and is what is left:
  `times * bands` bytes a pixel, bounded by the `1..=1000` range the operation
  already enforced on `times`.

- Convolution stopped widening the whole image. `conv`, `convsep`, `gaussblur`,
  `compass`, `sobel`, `scharr`, `prewitt` and canny's gradient stage all run one
  shared traversal, and that traversal used to decode the entire source to `f64`
  before it started: eight bytes a sample where a uchar carries one, which made
  it the largest allocation in the crate. It keeps a rolling window of the rows
  the mask actually reaches instead, `min(h, mask height)` of them, each source
  row widened exactly once on the way past (issue #575).

  Measured on a 4000x4000 `Rgb8` input, release, peak resident set:

  | operation | before | after |
  |---|---|---|
  | `conv`, 3x3 box, integer | 464 MiB, 10.1x the input | 98 MiB, 2.1x |
  | `conv`, 3x3 box, float, `Rgb16` | 693 MiB, 7.6x | 327 MiB, 3.6x |
  | `sobel` | 464 MiB, 10.1x | 98 MiB, 2.1x |
  | `gaussblur`, sigma 3, integer | 510 MiB | 145 MiB |

  Not one output byte moves. The window holds the same values in the same
  order and the accumulation is untouched, so every pinned oracle capture and
  every FNV hash in the module reads exactly what it read before.

  The allocation counts moved with it: a `conv` at integer precision now makes
  **one** image-sized allocation, its own output, and `canny` makes eight rather
  than eleven. `tests/convolution_image_sized_allocations.rs` (renamed from
  `sharpen_canny_image_sized_allocations.rs`, since the budgets are no longer
  only those two) pins all sixteen rows at two image sizes.

  `Raster::try_compass` is the one operation that did not move, because its
  combine reads all `times` results at the same sample and so has no row window
  to keep. It has a row in the budget file saying so, at 159 bytes a pixel over
  a three-byte-a-pixel input, and an issue of its own.

- The page split no longer survives an operation that changes the raster's
  height, and is no longer imported from a second input by a multi-input op
  (issue #564). Both are deliberate divergences from libvips and both have a
  measured counter-example on 8.18.6:

  - `vips resize` on a four-page 4x12 roll writes a 2x6 result still claiming
    `page-height: 3`, and `gifsave` then writes that as a **two**-frame
    animation whose frames are two half-height frames stacked, silently.
    `Raster::carry_meta_from` drops the split on a height change instead, so
    the same pipeline yields a still image: the safe half of the two wrong
    answers, and the caller can see it in `pages_loaded`.
  - `vips join plain.v paged.v out.v horizontal`, where only the **second**
    input is a four-page roll, produces an 8x12 output carrying
    `page-height: 3`, `n-pages: 4` and the roll's delay array, so an unpaged
    image silently becomes a four-frame animation.
    `Raster::merge_fields_from` is the one name the field union does not
    import.

  Nothing in the crate attaches `page-height` yet, so this changes no current
  behaviour; it is the contract the animated GIF, WebP and JPEG XL lanes are
  written against.

- The `miri` job in `.github/workflows/merge-gate.yml` no longer runs with
  `-Zmiri-disable-isolation`, and `make miri` is now a local mirror of it that
  actually runs (issues #675, #707). Neither change makes the job pass. What
  they change is that it fails in a couple of minutes with something to act on,
  instead of running to the 90 minute ceiling and reporting `cancelled`.

  The flag was added with the claim that it was not a coverage loss, on the
  reasoning that only *unannotated* filesystem tests stop aborting the run so
  the job covers strictly more. That was never measured and it is false:
  letting those tests execute under the interpreter is what pushed the run past
  the ceiling, so the job covered nothing at all. Three consecutive dispatched
  runs died at 90 minutes, and the run before the ceiling existed went 4h13m.

  `make miri` could not run at all before this. It was missing `-A deprecated`,
  so it died on the denied `AtomicU64::fetch_update` rename under nightly
  (#643), and it invoked the floating `+nightly`, which on the machine this was
  written on resolves to 1.96.0-nightly, below the crate's 1.97 MSRV, so cargo
  refused to build before Miri was reached. It now takes a `MIRI_TOOLCHAIN`
  that defaults to a dated nightly, and checks whatever it resolves to against
  the MSRV read out of `Cargo.toml`, so a toolchain that cannot work says so in
  one line instead of printing the MSRV refusal once per target.

  `RUSTFLAGS` gains `--cfg sha2_backend="soft"`, which pins sha2's portable
  backend. Under Miri, `cpufeatures` compiles to `cpufeatures-0.3.1/src/miri.rs`
  and chooses nothing at runtime: the detection macro becomes
  `cfg!(all(target_feature = ...))` and the probe a constant `false`, so sha2's
  backend is fixed at compile time by the target's baseline features. Per
  `rustc --print cfg`, `aarch64-apple-darwin` carries `target_feature="sha2"`
  and `x86_64-unknown-linux-gnu` carries none of `sha`, `ssse3` or `sse4.1`. So
  the pin is what keeps the run off sha2's NEON path locally, where it reaches
  `vld1q_u32(&K32[0])` and aborts about 30 seconds in on a Stacked Borrows
  violation, a 16 byte load through a `&u32` whose retag covers four; and on
  the hosted x86_64 runner it changes nothing, because the portable backend was
  already what got compiled. That shape is on file against Miri itself as
  rust-lang/miri#3900, closed as not planned. `-Zmiri-tree-borrows` clears it
  too, measured, and would be a defensible answer; the backend pin is simply
  the smaller of the two changes.

  What the job did after this change was abort on the first filesystem test
  that had no `#[cfg_attr(miri, ignore)]`, of which
  `tests/miri_fs_test_inventory.txt` recorded 138. Annotating them is #712 and
  #739, below. Whether the suite then fits inside `timeout-minutes: 90` was
  open, and one measurement said not to assume it would: the single proptest
  `arithmetic::proptests::no_try_method_panics_on_a_float_raster` ran over
  twenty minutes under the interpreter without finishing, and it touches no
  filesystem, so no annotation sweep will ever reach it. That is the one that
  turned out to decide the answer.

  Three claims in that workflow file were false when I got here and are gone.
  It said Miri "cannot run on the dev machine", which was true of the reason
  given and stopped being true of the conclusion. It said the tree carries 48
  annotations across seven modules, where the inventory recorded 53 across
  eight. And it said dropping the isolation flag was a coverage win. It now
  quotes no count at all: `tests/miri_invocation_parity.rs` holds it to a bound
  and sends the reader to the inventory for the number, because quoting the
  live figure made an unrelated workflow file a mandatory edit for every pull
  request that adds a filesystem test.

  `tests/miri_invocation_parity.rs` also holds the two invocations to the same
  command and the same `MIRIFLAGS`/`RUSTFLAGS`, merged across every scope they
  can arrive from: the workflow, job and step `env:` blocks on one side, and
  file-level make variables on the other. It compares the command rather than
  the compiler, which it cannot: the hosted job resolves
  `dtolnay/rust-toolchain@nightly` on the day and the local mirror pins a date,
  so a local green is evidence about the crate rather than a prediction of the
  hosted run.

- Every edit that adds a format to `src/source.rs` is checked by `cargo build`
  now, where two of the six used to fail silently (issue #633). It is still
  more than one edit, and worth being exact about which: the variant itself,
  its arm in `SniffedFormat::next`, the two lengths on `SniffedFormat::ALL`,
  and its row in `SniffedFormat::route`. What changed is that leaving any of
  them out stops the build. The two that used to be silent, the magic in
  `sniff` and the memory profile in `decodes_from_memory`, are not edits any
  more at all, because both are read off the row.

  Every container has a single row in a route table: the magic signatures
  `sniff` matches on, and the decoder the bytes go to. `sniff` walks
  `SniffedFormat::ALL` and reads the signatures off the rows,
  `decodes_from_memory` and `image_format` are derived from the row's decoder,
  and the chain of `if sniffed == Some(..)` arms at the top of
  `decode_bytes_with_limits` is gone, because the arm is the row.

  I reproduced the problem before fixing it rather than taking the issue's word
  for it. On `a356c50` I added an eleventh container the way a format lane
  would, wiring every site the compiler insists on and every list the tests
  count, and leaving out the two that are silent: the magic in `sniff` and the
  memory profile in `decodes_from_memory`. It compiled, and all 1794 tests
  passed, over a container nothing could ever detect and that would have been
  streamed to an `image` decoder it does not have. The same eleventh variant on
  this branch fails `cargo build` with two errors naming `SniffedFormat::next`
  and `SniffedFormat::route`, and the `ALL` length assert fires once those are
  filled...

  That it is `cargo build` and not `cargo test` is part of the change.
  `SniffedFormat::ALL` and `next` were `#[cfg(test)]`, so the library itself
  compiled happily with a variant nothing could reach. `sniff` walks `ALL` now,
  so the enum is load-bearing in an ordinary build.

  The magics are data rather than a hand-written chain, which is what lets
  `sniff` be driven from the table at all. Three shapes cover everything
  libviprs routes, because a signature is not always a leading prefix: WebP's
  `RIFF????WEBP` is split either side of a file-specific chunk length, and
  Radiance's `#?RADIANCE` is a whole first line rather than a prefix of one.
  Measured on vips 8.18.6, `#?RADIANCE\n` loads through `radload` while the
  near-misses `#?RGBE\n` and `#?RADIANCEX\n` both fall past it to `magickload`.
  That is `vips__rad_israd` (`radiance.c:568-577`) comparing the whole line,
  and it is what the `Line` shape encodes.

  Two tests carry the new guarantees. One builds the shortest head every
  signature accepts and runs it back through `sniff`, so a row with no magic, a
  magic `sniff` cannot match, a magic longer than the 16 bytes a file entry
  point ever reads, and a magic some earlier row shadows all fail. The other
  writes those same heads to disk and compares `decode_file` against
  `decode_bytes` for all ten containers, which is what pins the memory profile:
  a native codec whose row said "stream me" answers one way from a buffer and a
  different way from a path, and only the second answer is wrong. The old
  route-table test kept two hand-written lists of variants and both are gone,
  since a list kept by hand beside a table is the shape this is retiring.

  A third test names, per variant and by hand, which kind of decoder its row
  has to carry. That one is redundant with the table on purpose, because one
  row being wrong is a different failure from one row being missing: a missing
  row stops the build, a wrong row is consistent with itself. Swapping WebP's
  row for the streaming `image` facade bypasses `crate::webp` and everything
  issue #567 put there, and every other test in `src/source.rs` stays green.
  The suite as a whole does catch it, in `webp::tests`, and I checked it
  catches the same swap on every other row too, so nothing was going to merge
  silently... but the red landed three modules from the edit that caused it.
  Now it lands beside the table. The `match` inside is exhaustive, so a new
  container has to be named there or the crate does not compile.

  `Magic::matches` grew three `debug_assert!`s for the shapes that would
  otherwise be self-consistent and wrong: an empty `Prefix` matches every
  buffer and would shadow every row declared after it, and a `Split` whose
  prefix runs into its own tag builds the very probe that then matches it. The
  public doc on `decode_file_with_limits` names the containers held whole
  again, too, rather than pointing a caller sizing `max_alloc_bytes` at a
  routing table that is `pub(crate)` and renders nowhere, and the same new test
  pins that list so the prose cannot drift.

  Nothing about detection or decoding moves. Same signatures, same decoders,
  same answers. The only ordering change is that FITS is tried before OpenEXR
  now because that is their declaration order, and their signatures share no
  bytes. One live doc drift went with it: `image_format`'s doc named five of
  the seven containers libviprs decodes itself, never having been updated when
  FITS and OpenEXR landed. It names none of them now, because the row says.

  `crate::imageio::is_vips_bytes` is gone and `VIPS_MAGIC_LE` / `VIPS_MAGIC_BE`
  are `pub(crate)` in its place, so the `.v` signature is owned by the module
  that owns the container, the way `exr::MAGIC`, `fits::MAGIC` and
  `radiance::MAGIC` already were. Everything here is crate-internal, so no
  public API moves.

- `n-pages` has one documented meaning, and `Raster::get_n_pages` now ports the
  whole of the libvips sanity check that guards it (issue #635). The panel that
  filed the issue counted four meanings behind the one accessor. Re-measured
  after #626 moved the OpenEXR multi-part count out to `exr-parts`, there is one
  meaning left and four loaders honouring it: `n-pages` is how many pages the
  original **file** holds, where a page is something a zero-based `page`
  argument can select. GIF counts frames, TIFF counts IFDs, WebP and JPEG XL
  count frames in the original, and every one of them agrees with the vips
  loader it ports, on the value and on whether the field is attached at all.
  `vipsheader -a` on 8.18.6 reports `n-pages: 1` for a still GIF and a one-page
  TIFF and nothing at all for a still WebP or a single-frame JPEG XL, which is
  exactly what libviprs does. So the answer is one shared key rather than
  per-format ones, and a count that no page index can reach keeps getting its
  own name the way `exr-parts` did.

  What actually changes for a caller is the accessor. `vips_image_get_n_pages`
  (`iofuncs/header.c:917-928`) reports a single page unless the stored field is
  an int strictly between 1 and 10000; libviprs only had half of that, accepting
  anything positive and additionally parsing a string-typed field. Measured
  against the C on 8.18.6, a stored `9999` reads back as `9999` while `10000`,
  `65536` and `2000000000` all read back as `1`, and a `gchararray` `"3"` reads
  back as `1` because `vips_image_get_int` does not coerce one. `get_n_pages`
  now matches on all of those. The ceiling is reachable rather than theoretical:
  `DecodeLimits::max_pages` defaults to 100000, so a TIFF with 12000 IFDs
  decodes fine here and used to report 12000 where vips reports 1, and the same
  goes for a GIF or an animation with that many frames. Nothing is lost, only
  moved: the field itself is never rewritten, so `get_field("n-pages")` still
  hands back the real number and `tiff_page_count` still walks the chain. The
  string arm has no producer in the crate at all, since every loader stores an
  int and the `.v` trailer round trip preserves the `gint` type.

  The PDF readers still attach no `n-pages`, and that is now written down with
  its reason rather than left as a silence: vips's `pdfload` does attach one
  (measured: 3 for a three-page document), but its `page` is zero-based where
  this crate's PDF page numbers are deliberately one-based, so a caller sweeping
  `0..get_n_pages()` would be off by one. `PdfInfo::page_count` is the count for
  a PDF.

  Two doc blocks in `encode_tiff` that promised the count travels back on the
  raster and reads out of `get_n_pages` are corrected rather than left to
  describe the old behaviour. They now point at `tiff_page_count` as the
  uncapped page count for a TIFF and say where the accessor caps, and the
  matching promises in the WebP and JPEG XL loader docs say the same. A `0..n`
  sweep is still safe on a long chain, because the capped answer is 1 rather
  than something longer than the file.

  `get_n_pages` and `get_int` also stopped deep-copying to read a number.
  Both resolved through `get_field`, which hands back an **owned**
  `MetadataValue` cloned out of the field list, and any name can hold a
  `Blob`: `try_set_field` stores whatever type it is given outside the
  built-ins, and the `.v` trailer restores arbitrary named fields with
  arbitrary types out of an untrusted file. Measured in release with 64 MiB
  under the key, `get_n_pages` cost 1.296 ms and a 64 MiB alloc-and-free per
  call, against 2 ns now; with an ordinary `Int` under it the same call went
  from 18 ns to 2 ns. Both accessors borrow the stored value now, and a
  counting global allocator in `tests/n_pages_meaning.rs` asserts zero
  allocations across each call so a regression fails on the mechanism rather
  than on a timing threshold.

- `SaveError::UnsupportedExtension`'s message names the extensions the build
  in front of you can actually write, instead of a fixed list (issue #500).
  It used to end "libviprs encodes png, jpg/jpeg, gif, webp, and v/vips",
  which stopped being true the moment `.jxl` became a live save arm:
  `save("x.avif")` told you JPEG XL was unsupported at the moment it became
  supported. The tail is now computed from the same set the extension route
  dispatches on, so `jxl` appears exactly when the `jxl` feature is on, and a
  test parses the list back out of a rendered message and saves under every
  name in it, so a future arm that forgets the message fails rather than
  drifting. Anything matching on the exact string will need to stop; the
  variant and its `extension` field are unchanged.

- The edge detectors answer both gradients in one traversal instead of two,
  and combine them without materialising either (issue #562). `sobel`,
  `scharr` and `prewitt` used to run the convolution engine twice over the
  same source: each pass widened every sample to `f64` on its own, walked
  every window on its own, and wrote a full-image intermediate raster, and a
  third pass then combined the two. Every output sample's two responses come
  off the same nine source values, so it collapses into one pass with two
  accumulators. Not one output byte moves; the same 24 hard-coded digests and
  the same vips captures pin it.

  Measured on aarch64 at `opt-level = 3`, best of 21 runs against the same
  fixtures built by the same code, alternating the two binaries so they share
  the machine's noise:

  | fixture | before | after | |
  |---|---|---|---|
  | 2048x2048 `Gray8` | 59.3 ms | 23.0 ms | 2.6x |
  | 4096x4096 `Gray8` | 249 ms | 96.7 ms | 2.6x |
  | 1024x1024 `Rgb8` | 43.6 ms | 16.7 ms | 2.6x |
  | 1024x1024 `FloatF32(1)` | 16.6 ms | 2.5 ms | 6.6x |
  | 512x512 `FloatF32(3)` | 11.8 ms | 1.9 ms | 6.3x |

  Peak resident size on a 4096x4096 `sobel` goes from 326 MB to 166 MB on
  `Gray8` and from 806 MB to 278 MB on `FloatF32(1)`.

  A plain `conv` gets most of it too, 2.5x on 8-bit and 4.7x on float, because
  the same rework took the edge clamp out of the inner loop. The clamped
  source index is now a pair of small lookup tables built once, which is
  `vips_embed(..., VIPS_EXTEND_COPY)` written as indices instead of as pixels,
  and the interior of each row is a contiguous run the compiler can vectorise.
  Zero taps are skipped as well, which is the #574 fix paying for itself:
  sobel's mask is six taps, not nine.

- **The integer-convolution parity contract is now stated on
  `Precision::Integer`, and the divergence against a stock libvips is
  unbounded rather than "at most 2" or "at most 4"** (issue #558). No
  convolution arithmetic changed here. What changed is that the claim is
  written down honestly and is checkable, because two earlier statements of
  it in this changelog and in the module docs were wrong.

  libviprs ports `vips_convi_gen`, the portable C integer-convolution loop.
  libvips's own documentation names that loop as the specification and flags
  the alternative as a deviation from it: "`@mask` is converted to an integer
  mask with `rint()` of each element ... For `UCHAR` images, `vips_convi` uses
  a fast vector path based on half-float arithmetic. **This can produce
  slightly different results.** Disable the vector path with
  `--vips-novector` or `VIPS_NOVECTOR`" (`convi.c:1276-1284`). It is also what
  libvips falls back to whenever `vips_convi_intize` declines a mask, which it
  does on ordinary input, so it is the floor rather than one of two options.
  `VIPS_NOVECTOR=1 vips` reproduces libviprs byte for byte.

  The first correction is the **mechanism**. The old wording said the two
  paths differ in how they round the final divide, so that "an
  integer-precision convolution of an unsigned image whose window sum is
  negative and even reads one lower from libviprs". That is not the dominant
  effect and the rule does not hold. `vips_convi_intize` rebuilds the mask
  over a power-of-two denominator, so the vector path **convolves with
  different coefficients**: a 3x3 box blur of scale 9 is applied as
  `57/512 = 0.111328`, not `1/9`. On a window summing to 1147 the C path gives
  `(1147 + 4) / 9 = 127`, flooring also gives 127, and the vector path gives
  `(57 * 1147 + 256) >> 9 = 128`. Changing how libviprs rounds would move zero
  bytes for `gaussblur`, for `conv` with a non-negative mask, and for
  `canny`'s first stage.

  The second correction is the **bound**, and it is the one that matters if
  you are writing a comparison. `vips_convi_intize`'s accuracy check
  (`convi.c:1096-1113`) is not a bound on the two paths at all: it compares
  the requantised mask against exact real arithmetic, at one grey level, on a
  flat field, so it constrains DC gain and says nothing about per-pixel error.
  Of 400 random 3x3 masks, 301 were accepted onto the vector path and 179 of
  those diverge by more than 2. One accepted mask,
  `[45 -17 -25 / -33 -15 -34 / 55 53 -26]` at scale 3, has been measured
  **128 of 255** apart over a near-binary noise field, and 73 and 2 over two
  other inputs, so even that is a fixture's number and not a bound. Use
  `VIPS_NOVECTOR=1` rather than a tolerance.

  Three regimes exist, not two, and nothing on this API surface tells you
  which one a mask is in: the vector path can run and disagree; it can run and
  agree (scale 1, or any exact requantisation, including every power-of-two
  scale); or libvips can decline the mask and run the C path itself. Sigma
  1.4, the `gaussblur` default, is lucky only for the *separable* gaussmat,
  whose scale is 64. The 2D gaussmat at the same sigma has scale 216 and is
  not, which is why a suite pinned only at the default sees none of this.

  This is a property of the **library**, not of the `vips` command line.
  pyvips, sharp, ruby-vips and anything linking a distro libvips all hit the
  identical gap, and `VIPS_NOVECTOR` is read once at library init, so the
  escape hatch works for a CLI comparison and not for a caller who already
  holds an `Image`.

  It reaches `conv` and `convsep` at integer precision, `compass`,
  `gaussblur`, and the uchar arm of `sobel` / `scharr` / `prewitt`. On the
  edge detectors the gap is **quadrupled, not doubled**: the uchar arm
  recovers each response as `2 * (p - 128)`, which doubles a one-unit gap, and
  `Gx` and `Gy` can both be off at once. Measured on an 8x3 `Gray8` image,
  `prewitt` at pixel (4,0) reads 106 from libviprs and from
  `VIPS_NOVECTOR=1 vips`, and 110 from the same binary with the vector path
  live. The float arm has no such gap and is bit-exact either way.

  `sharpen` is **not** in that list any more, and dropping it is a third
  correction. It convolves the `L` of `LabS`, which is 16-bit, and the vector
  path is gated on `BandFmt == VIPS_FORMAT_UCHAR` (`convi.c:1151`), so both
  libvips builds take the C path, and `VIPS_INFO=1` says so. Any `sharpen`
  deviation is a separate libviprs bug, tracked as issue #581.

- The edge detectors' float arm now closes through `Raster::try_cast` instead
  of a private `cast_uchar_truncating` helper (issues #558, #561). #561 made
  `try_cast` truncate float samples toward zero, which is exactly what the
  helper existed to work around, so the helper was a second copy of
  `vips_cast`'s rule with nothing left to add, and its doc comment still
  claimed libviprs rounded, which stopped being true the moment #561 landed.
  libvips builds that arm out of a `vips_cast` call on the whole magnitude
  image (`edge.c:174`), so going through `try_cast` also matches the shape of
  the original. `sobel`, `scharr` and `prewitt` produce identical bytes; the
  pinned impulse, vertical-step and truncation fixtures all still pass. The
  one visible consequence is a new
  `ConvolutionError::Conversion(ConversionError)` variant, which only the
  allocation inside `try_cast` can reach in practice. `ConvolutionError` is
  `#[non_exhaustive]`, so matching code is unaffected.

- GIF and WebP files now decode. The `image` dependency is built with its
  `gif` and `webp` features on (issue #563), where before it carried only
  `jpeg`, `png`, and `tiff`, so `decode_file` and `decode_bytes` read those
  two containers instead of reporting an undecodable format. The `hdr` feature
  is still off and stays off: the crate decodes RGBE as `mantissa * 2^(e-136)`
  where vips uses the half-bit-centred `(mantissa + 0.5) * 2^(e-136)`, which
  is a 100% error at mantissa 0, so it was never usable for parity, and
  leaving it off is also what keeps the unchecked RLE multiply in its Radiance
  decoder unreachable.

- The panicking matrix operations no longer double the operation name in their
  panic message (issue #339's class, found while reviewing #533). Every
  `MatrixError` variant except the transparent `Raster` tail already opens with
  the operation that failed, so the wrapper's own `"<op>: "` prefix produced
  `matrixinvert: matrixinvert: non-square matrix (3x2)`. The prefix is now
  applied only to the `Raster` tail, whose message names no operation. Code
  matching on the typed errors is unaffected; only the panic text changes.

- The manifest asks `pdfium-render` for `thread_safe` rather than `sync`
  (issue #981). `sync` was an upstream alias (`sync = ["thread_safe"]`) that
  upstream deleted in 0.9.0 and only the libviprs fork still carries as a
  synonym, so when the requirement moved from `0.8` to `0.9` the feature name
  was left behind. Every git-resolved build kept working through the fork's
  synonym; `cargo publish`, which resolves against crates.io and drops the git
  source, was the only thing that saw it, and it had been failing at dependency
  resolution ever since. The feature set is identical either way, so nothing
  about the build or the thread-safety fix moves. `.github/workflows/publish.yml`
  now also refuses a real upload while the declared `pdfium-render` floor is
  below 0.9.4, because registry 0.9.0 through 0.9.3 ship no thread-safe
  bindings at all and a published crate cannot carry the fork.

- **`make ci` runs the real CI job list, and the containerised runner stops
  reading a tree no runner can have** (issue #982). Two things landed together
  because neither is worth much without the other.

  `make ci` was `ci: fmt clippy test doc miri loom`, six hand-written targets
  standing in for the eight jobs the two workflows run, and nothing compared
  the two lists. They had drifted in six places at once: `MSRV (1.97)`,
  `Integration Tests (libviprs-tests)` and `pdfium-render source audit (#149)`
  were not run at all, `make test` ran one of the `Test` job's nine cells,
  `make clippy` skipped the `cargo build --features s3` cell, and `make loom`
  ran one of the `Loom` job's two invocations. Measured on this machine, the
  three missing jobs cost 78 seconds cold and about 2 seconds warm between
  them, so nothing about the gap was a cost decision. `make ci` now hands both
  workflow files to `tools/local-ci.py`, which reads the job list out of them,
  and `tests/local_gate_is_the_job_list.rs` refuses a recipe that goes back to
  spelling commands out.

  The runner used to hand its container the working tree with
  `-v {REPO}:/src/libviprs`. A Docker Desktop bind mount off an APFS host is
  case-insensitive and carries untracked files, so it saw a tree no runner
  could: that is the generating condition behind #977 and #979, where `main`
  stayed red for about 55 hours while every local run said PASS. It now mounts
  the repository's git directory read only and checks the tree out inside the
  container instead, which costs about a second on a gigabyte-scale history
  because `--shared` copies no objects. What gets checked out is the working
  tree's tracked content, via `git stash create`, so uncommitted edits still
  count and untracked files still do not, and the run lists what it left out
  before it starts. `--worktree` puts the bind mount back for iterating and
  says in its output that it is not the gate.

  Falsified both ways before it landed: a fixture committed as
  `probe_lower.bin` and read as `PROBE_LOWER.bin`, and a fixture that was never
  committed at all, both of which the bind-mounted run resolved and reported
  PASS on, and both of which the git-provisioned run fails.

  Two other honesty fixes came with it. A skipped job now makes the run exit
  non-zero unless `--allow-skips` says otherwise, where before the integration
  job could report SKIP and the run still print "All jobs passed". And a job
  carrying a job-level `if:`, which today is only `merge-gate.yml`'s Miri, is
  reported HELD and not run, because guessing at the condition and calling it
  green is the "skipped reads as passing" trap that workflow's own comment
  warns about; `make miri` covers it here and the guard holds the `ci` recipe
  to running it.

  Two smaller things the output now says, both found by running it. The
  integration job is the one job whose second revision the hosted run picks for
  itself, from `libviprs-tests`' origin, so a sibling checkout behind its own
  `origin/main` now says by how much rather than failing to compile on a
  signature that moved months ago. And a full Docker disk is named as such,
  because it arrives as a linker bus error and a git "cannot create directory";
  the README says up front that the whole job list keeps an artifact set per
  feature permutation per toolchain on the cargo volume.

- **A PMTiles `finish` stops fsyncing the scratch files nothing reads back,
  copies payloads through `pread` and stops rebuilding every leaf per
  doubling** (issues #1141, #1142). `finish` used to sync five times: closing
  the staged payloads and the index log, the spilled entry list, once per merge
  fold and once per leaf-size attempt, before the one that matters. Three of
  those went. `.ent`, `.mrg0`/`.mrg1` and `.leaf` are created and consumed
  inside a single `finish_inner`, read back through a handle it opened itself
  in the same call, so a deferred write error on them surfaces as a short read
  the copy already refuses.

  The two on the staged payloads and the index log stay, and the reason is not
  durability. They are the only place a deferred write error on either file can
  surface at all: `BufWriter::into_inner` promises the bytes reached the kernel
  and nothing more, Rust discards what `close()` returns, and `write_archive`
  reads the staged payloads straight back, so without them a writeback failure
  can come back as stale or zeroed blocks with no error and publish an archive
  full of the wrong tile bytes. The `sync_all` before the rename stays too, so
  a `finish` syncs three times rather than five.

  The payload copy used to `seek` a `BufReader` and read, and `BufReader`
  discards its buffer on a seek by documented contract, so every payload cost
  an `lseek`, a readahead thrown away and a fresh read. It runs on positioned
  reads now, one `pread` per 64 KiB, so one syscall for any tile under that.
  The leaf loop used to start at the configured leaf size and double until the
  root fit, re-gzipping every leaf on every attempt; it now jumps by the
  largest power of two no bigger than how far over budget the root came out,
  with a doubling as the floor, and lands on the same width a doubling loop
  reaches.

  None of this changes a byte of any archive. The go-pmtiles goldens are still
  byte-identical and the directory compression level is still
  `flate2::Compression::best()`, which I measured at a full 16383-entry root
  over four realistic root shapes before leaving it alone.

### Fixed

- **A PMTiles run asked to resume rebuilt the whole pyramid and reported
  success** (issue #1150). `PmTilesSink` cannot resume, and said so in two
  places that the ordinary caller reached neither of:
  `PmTilesSinkBuilder::resume_mode` needs the mode on the *sink's* builder,
  while `EngineBuilder::with_resume` puts it on the *engine*, and
  `TileSink::seed_completed_tile` needs a resume to have skipped a coordinate,
  which needs a checkpoint, which needs the checkpoint root this sink
  deliberately does not have. So `PmTilesSink::try_new` plus
  `with_resume(ResumePolicy::resume())` resolved no checkpoint, got an empty
  completed set, skipped nothing, re-rendered every tile and returned `Ok`.
  Somebody resuming a multi-hour job paid for the whole job again and got an
  answer that looked like a resume with nothing left to do. `viprs pyramid
  --resume` over a `.pmtiles` output was exactly that caller.

  The engine asks `TileSink::check_resume_mode` before the run now, so the
  refusal reaches every caller of every sink without anyone having to repeat
  the mode. `Overwrite` and `Verify` are unaffected, on this sink and on every
  other.

- **`--render --format jpeg` refused the only pixels the renderer makes**
  (issue #1133). `render_page_pdfium` returns an `Rgba8` raster from both the
  full-page and the strip path, and `image`'s JPEG encoder has no RGBA colour
  type, so `viprs pyramid drawing.pdf out --render --format jpeg` died with
  `encoding tile to "jpeg" failed: ... does not support the color type Rgba8`
  before it wrote a tile. `--format png` and `--format webp` tiled the same
  input because both encode RGBA, which left the one lossy format this crate
  ships as the one that could not tile a rendered vector PDF.

  The alpha is flattened onto the engine's `background_rgb` now, through
  `Raster::try_flatten`, this crate's port of `vips_flatten`. That is what vips
  does with the same input: `vips_foreign_save` flattens against its
  `background` property for every format whose `saveable` set excludes alpha,
  and white is the default a sink with no engine behind it uses. JPEG has no
  alpha channel and never will, so the alternative was a typed refusal naming a
  constraint that no flag, quality or colour space can satisfy.

  `PackfileSink` and `ObjectStoreSink` capture the engine's configuration now,
  for this one field. Without it a run with `--background` would have honoured
  the colour in the padding around an edge tile and ignored it in the pixels of
  that same tile.

  `Raster::encode_jpeg` and the `.jpg` / `.jpeg` route through `Raster::save`
  flatten too, onto white, so an `Rgba8` raster saves as JPEG instead of
  erroring.

- **The JPEG encoder dropped the last symbol of every scan that did not end on
  a byte boundary** (found while closing issue #1132). The bit writer's pad ORs
  its value in at the field its width describes, and it was handed `0x7F`
  whatever width it needed, so the leftover ones landed above that field and
  overwrote the bits already there. The last one or two blocks of a tile then
  decoded as noise: 106 codes of error on a tile whose next-worst pixel was 13.

  libjpeg says `Corrupt JPEG data: premature end of data segment` about those
  files and `image`'s decoder says nothing at all, which is why this was found
  against `vips` and not by a round trip. The bit writer masks its input now,
  and `the_pad_cannot_overwrite_the_last_symbol` in `src/encode_jpeg.rs` pins
  the shape. It never reached a release: the encoder it is in arrives in this
  one.

- **A warm PMTiles reader answered what a cold one refused** (issue #993). The
  leaf cache matched on a leaf's offset and nothing else, while what a leaf
  decodes to is a function of `(offset, length)`, because `read_directory`
  reads a range. Nothing in the format says a leaf pointer's offset is unique
  across the root, so an archive may carry two pointers at one offset with two
  lengths, and on such an archive the same coordinate came back as
  `Err(TrailingDirectoryBytes)` from a fresh reader and as a tile from a reader
  that had followed the other pointer first.

  That is a reader whose answer depends on the order the lookups arrived in,
  on bytes somebody else wrote, which is the property the PMTiles fuzzing and
  the differential oracle from #991 rest on. The cache is keyed on the whole
  range now. `a_warm_leaf_cache_answers_a_lookup_the_way_a_cold_one_does` in
  `tests/pmtiles_reader.rs` builds exactly that archive and asserts the two
  agree.

  It predates the cache resize in this release and is not caused by it,
  although raising the cache widens the window in which two pointers are both
  resident.

- **An `include_bytes!` path that nothing committed now fails a test rather
  than a Linux runner** (issue #979). #977 fixed the missing MAT fixture and
  added `tests/case_only_path_collisions.rs`, and that guard would not have
  caught the bug it came from: when `main` was broken there was no collision in
  the index at all, just a name nothing had committed.

  No gate that builds could catch it either, including the containerised one.
  `include_bytes!` resolves through the filesystem, so on a case-insensitive
  host the source asks for `magic_MATLAB_50.mat` and gets `magic_matlab_50.mat`,
  and `tools/local-ci.py` hands the tree to its Linux container as a bind mount,
  which stays case-insensitive off such a host. Pointing a `mat_fixture!` at a
  name no committed file has still gives a clean `cargo build --lib --tests` on
  this machine, which is the measurement that says why this is a test about the
  index and not about the tree.

  `tests/fixture_paths_are_committed.rs` resolves every `include_bytes!` in
  `src/` and `tests/`, 269 of them, and asserts each is in `git ls-files` under
  exactly the spelling the source uses. It reads the two macro `concat!` prefix
  forms, `jp2k`'s `fixtures![...]` list and `analyze`'s nested
  `decoded!("stem")`, and it reconciles what it resolved against every
  `include_bytes!` token left in the masked source, so a form it was never
  taught fails the test naming the file and byte rather than being skipped. That
  is the failure `tests/unsafe_inventory.rs` hit in #943, where a masking bug
  lost 2650 lines of `src/jp2k.rs` while looking green.

- **The crate compiles on a case-sensitive filesystem again** (issue #977).
  `main` had not built on Linux since #645. `src/mat.rs` and `src/source.rs`
  both `include_bytes!` a fixture named
  `oracle-captures/foreign-mat/fixtures/magic_MATLAB_50.mat`, and that file was
  never committed, so Check & Lint, Test, MSRV and the merge gate's Loom job
  were all red on one compile error.

  `foreign-mat`'s `capture.py` built two of its three near-miss fixture names by
  slugging a label, and `"matlab 5.0"` and `"MATLAB_5.0"` slug to names that
  differ only in case. On the capture host they are one path, so the third write
  reopened the second one's file and truncated it: two fixtures reached the tree
  where the loop writes three, and the survivor carried the underscore bytes
  under the lowercase name. `include_bytes!` resolved the missing name through
  the same case-insensitive lookup, which is why the host that made the mistake
  is the one place it could not be seen.

  The two fixtures are `magic_lowercase_50.mat` and `magic_underscore_50.mat`
  now, `capture.py` writes the name out per case instead of deriving it, and the
  lowercase fixture exists for the first time. That also gives
  `source::tests`' sniff table a real lowercase row: `MAT_LOWERCASE` and
  `MAT_UNDERSCORE` have held identical bytes until now, and `src/mat.rs`
  asserted the same file twice.

  The recorded verdicts did not move and none of them needed to. Each
  `header(p)` runs inside the loop body, before the next iteration overwrites
  anything, so every measurement in `oracle.json` was taken against the right
  bytes; only what got persisted was wrong. The paths quoted back in the two
  recorded `vipsheader` messages follow the rename, because those strings are
  vips echoing the path it was handed.

  Committing the missing name as it stood was not an option: it would have given
  the repo its first pair of tracked paths differing only in case, and no macOS
  or Windows checkout can materialise both.
  `tests/case_only_path_collisions.rs` now fails on any such pair. It reads the
  index rather than walking the tree, because on a case-insensitive filesystem
  the walk cannot see the collision at all: only one of the two files is there.

- The JPEG 2000 decode sizes its output buffer from the price the allocation
  check already validated, instead of rebuilding half of it (issue #951).
  `check_image_alloc` returns `width * height * bands * element_bytes` as a
  widened `u64` and the decode discarded it, then called `buffer_len(width,
  height, bands)`, which validates `width * height * bands` and narrows *that*,
  and multiplied the result by `element_bytes` in `usize` at the allocation.
  Nothing checked the second multiply, so the two halves of one product were
  validated against two different ceilings.

  Reachable on a 32-bit target only, and only with `max_alloc_bytes` at the
  `u64::MAX` spelling the crate documents for "no limit": a 1-gigapixel
  four-band 16-bit image has 4e9 samples, which fits a 32-bit `usize`, and 8e9
  bytes, which does not. That is a panic with overflow checks on and an
  undersized buffer plus an out-of-bounds index in the `store` loop without
  them.

  The arithmetic is a helper taking the address space as an argument rather
  than a `#[cfg(target_pointer_width = "32")]` block, so the arm that matters
  runs on every host rather than on none of them.

- **The four lists a new user reads first are true now, and checked**
  (issue #950). `src/lib.rs` is the docs.rs front page and its feature list
  named five of the twelve features this crate declares. The four it missed
  that matter are `avif`, `svg`, `jxl` and `jp2k`, every one of them gating
  headline codec capability, so the page a new user lands on said the crate
  cannot do things it does. `README.md` had the same gap in a different shape,
  plus three more: it said the crate decodes "JPEG, PNG, TIFF via the `image`
  crate" when the sniffer has seventeen containers and most of them are
  decoders written here; it listed 21 of 61 public modules and none of the
  format or operation ones; it gave `pixel` four carriers when `PixelFormat`
  has fourteen and the ones it left out are this release's headline break; and
  it described the pre-#844 clippy gate, default plus `pdfium`, when the
  Makefile lints nine features.

  Every one of those is prose enumerating something the code enumerates too,
  with nothing connecting the two, which is the shape #881 fixed for
  `encode_to_target`'s format list. `tests/crate_doc_matches_the_crate.rs`
  connects them: nine set-equality checks, each against a list cargo or the
  compiler already maintains, each with a positive control so a parser that has
  stopped finding anything fails rather than agreeing.

- **Every doc example under `src/` compiles now** (issue #950). Nine carried
  ```` ```ignore ````, so nine snippets the modules recommend were never
  compiled by anything, and one of them could not have compiled under any
  circumstances: the `resume` module's own "Intended use" built a
  `#[non_exhaustive]` struct with a struct literal, which is E0639 outside the
  defining crate, and it was the first thing a reader of that module saw.
  [`JobMetadata::new`] existed the whole time and the example ignored it.

  The fix is handing the examples back to the compiler rather than writing a
  scanner for that one mistake, because rustdoc finds the ones nobody thought
  to scan for. All nine run, including the three in feature-gated modules,
  which CI reaches through `cargo test --features packfile` and
  `--features object-store-sink`, and the check is that no `ignore` fence is
  left under `src/` at all.

- **`SourceError::PageOutOfRange`'s `format` field names all three containers**
  (issue #950). It said `("webp", "jxl")`, which was right until #845 folded
  `GifError::BadPageNumber` into this variant and gave `resolve_page_range` a
  third caller, so the field describing what a caller will see named two of the
  three things a caller can see. The call sites are read out of the tree and
  held against the doc now.

- **`MIGRATION.md` no longer describes an API that does not exist**
  (issue #950). It said `FsSink::new_with_format` "still compiles as a
  deprecated alias"; it exists nowhere in the tree, was already gone by v0.4.0,
  and the crate carries **zero** `#[deprecated]` attributes, so nothing in it
  is a deprecated alias of anything. It also put the MSRV at 1.85 against a
  `rust-version` of 1.97, which is the number a reader acts on. Both files that
  state an MSRV are held to the manifest's now. The missing 0.4.0 and
  current-release migration guides are issue #961; they derive from this
  `Unreleased` block, so they wait on #636.

- **The `ZeroTimes` sentence in this file was wrong, and the class has a
  checker now** (issue #947). The `TimesOutOfRange` entry under `### Breaking`
  closed with ~~"`ZeroTimes` has never been in a release"~~.
  `ConvolutionError::ZeroTimes` shipped in `v0.4.0`, at
  `v0.4.0:src/convolution.rs:182`, introduced 2026-07-11 in `2b9f9caf`, nine
  days before the tag. That is the sentence a 0.4.0 caller matching the variant
  reads to decide whether the removal reaches them, and it told them it could
  not.

  Same class as `merge-gate.yml` claiming the crate had no `unsafe` of its own
  when it had ten (#897): a load-bearing factual claim in prose with nothing
  verifying it. "Has this identifier ever been in a release" is decidable, so
  `tests/changelog_release_claims.rs` answers both phrasings of it against
  `git tag`. The Test job's checkout takes `fetch-depth: 0`, because the
  default shallow checkout brings down no tags and a tagless clone would
  satisfy every "never released" claim by finding nothing.

  It reads the two phrasings that produced the bug rather than trying to parse
  English, so a third wording is not covered and a quotation has to be struck
  through to stay out of its way. The tag in a `shipped in` claim may be
  backticked or bare, which is not cosmetic: requiring the backticks left a
  true claim in this entry outside the check, and a mutation row proved a
  false one would have been skipped the same way. That is the honest limit, and it is still the
  difference between a claim nothing checks and a claim that is either true or
  red: the quotation two paragraphs up went red on the first run and is struck
  for exactly that reason.

  Three more entries said things this release itself overtook, and all three
  are annotated in place rather than rewritten, following the #501 and #920
  entries: the #632 paragraph deferring the `AllocLimitExceeded` collapse #686
  landed here, the GIF entry naming `GifError::BadPageNumber` after #845 folded
  it away, and `ConversionError::UnsupportedSampleKind` presented as landing
  when #931 removed it.

- **The WebP animation scan bounds its own chunk walk** (issue #941).
  `scan_animation` stepped the RIFF chain with `at + 8 + size` and
  `at += 8 + size + (size & 1)`, where `size` is a `u32` straight off the wire
  and can be `0xFFFFFFFF` whatever the file's real length. Where `usize` is 32
  bits that overflows: a panic with overflow checks on, and a walk to a
  wrapped offset with them off. `read_animation` runs on every WebP
  `decode_bytes` sees, unconditionally, before `WebPDecoder::new` and before
  any limit or validation, so about twenty bytes beginning `RIFF????WEBP`
  reached it on the default decode path, still or animated.

  This is issue #862's panic, on a walk PR #922 added (commit `c577b0d`), in
  the file that already carried the checked step. #862's guard stayed green
  throughout, and the reason is worth more than the fix. Its sharpest cell
  read `next_chunk(12, u32::MAX as usize).is_none() == (usize::BITS == 32)`,
  which on a 64-bit host asserts `false == false`: it passes with every check
  deleted, so nobody running the suite on a 64-bit machine could ever watch it
  fail. The step takes its address ceiling as a parameter now and does the
  arithmetic in `u64`, so a cell passes `u32::MAX` and asks exactly what a
  32-bit target asks, on any target.

  Measured on a real 32-bit target rather than modelled. I lifted
  `scan_animation` and its helpers verbatim out of both trees, compiled each
  for `wasm32-unknown-unknown` where `usize` is 32 bits, and ran them under
  node:

  | tree | overflow checks | well-formed `VP8X` | the 20 bytes |
  |---|---|---|---|
  | before | on | `Some` | `RuntimeError: unreachable` |
  | before | off | `Some` | `None`, off a wrapped offset |
  | after | on | `Some` | `None` |

  The well-formed file is the control saying the walk ran at all, and
  `pointer_bits()` reports 32 in every wasm row against 64 natively, so the
  target is the variable.

  Every walk of a chunk chain in `src/webp.rs` steps through the one helper
  now, and a census of the crate finds no other production site where a length
  wider than 16 bits read off a buffer feeds unguarded offset arithmetic. The
  census takes #941's two sites in the old file as its positive control and
  aborts unless it finds both, so its zero is a zero rather than a scanner
  that stopped working.
- The image-origin test in `src/jp2k.rs` has its doc block back, and a check
  keeps it there (issue #926). The block had drifted onto the *band ceiling*
  test's own block, so that test's rendered doc opened with a paragraph about
  image origins and the origin test had none. This is the second drift of the
  same block: #869 filed the first and #891 moved it, but the re-measurement
  behind closing #869 asked only whether it had left the function it landed
  on, not whether it had reached its own.

  Nothing went red on the current state. `cargo fmt -- --check` is clean,
  `make clippy` is silent across all nine linted features, and `cargo doc`
  with all three rustdoc lints denied has nothing to say, because rustdoc has
  no opinion about a private test item's missing doc and every link still
  resolves.

  Two checks rather than one, because they catch different things. The first
  reads the file, finds every `fn` whose attribute stack contains `#[test]`,
  and requires a doc line immediately above it. The second asks whether the
  block is on the test it *describes*, which the first cannot see: a block
  above the wrong test satisfies "every test has a doc" perfectly. Position
  drifted here and content did not, so the content identifies the owner, and
  every doc block in that file names the fixtures its test drives. The reach
  is one hop through a `const` the body names, because the reversible-fixtures
  test documents three fixtures it touches only through `EXACT`.

  Both carry a count assertion, because an offender list that is empty from a
  parse that matched nothing looks exactly like a clean file.
- **The signed carriers go through the ops that were refusing them** (issue
  #909). #516 landed `Int8`, `Int16` and `Int32` and left seventeen op entry
  points refusing them with a typed error, because their sample helpers
  returned a `u32` that cannot hold a negative. vips runs every one of those
  ops on a `char` raster, so the refusal was a parity regression held open on
  purpose rather than an implementation, and the tests that asserted it said so
  in their own docs. `bandjoin`, `bandjoin_const`, `bandmean`, `bandrank`,
  `bandand` / `bandor` / `bandeor`, `addalpha`, `gamma`, `falsecolour`, `msb`,
  `arrayjoin`, `join`, `embed`, `gravity`, `insert` and `smartcrop` all carry
  them now. Float is the one refusal left, and it is the one the crate has
  documented all along.

  Measured on `/opt/homebrew/bin/vips` 8.18.6, and the answers are not the ones
  a widening alone would give:

  | call on a `char` input | vips, and now this |
  |---|---|
  | `bandmean` of `(-100, -101)` | **-101**, half away from zero |
  | `addalpha` under `b-w` | **127**, the 255 ink clipped into the carrier |
  | `embed --extend white` | **-1**, the all-bits-set byte read signed |
  | `embed --extend background -200` | **-128**, clipped at the floor too |
  | `msb` of `[-1, 0, 1, 127]` | **[127, 128, 129, 255]** UCHAR |
  | `gamma` of `[-100, 100]` | **[0, 71]**, the positive ceiling is `mx` |
  | `falsecolour` of -100 | the **bottom** LUT entry, (12, 0, 25) |
  | `shrink 2 2` of a `-100, -101 / -100, -101` block | **-99** |

  `bandmean` rounds half **away from zero** and `shrink` truncates **toward**
  it, on the same numbers. Both are matched.

- **A float raster goes through `embed`, `gravity`, `insert`, `join`,
  `arrayjoin` and `bandmean`** (issue #945). This is #909 one carrier family
  further on, and the same argument: vips runs every one of those ops on a
  `float` raster and answers FLOAT, so the refusal was a parity regression
  rather than an implementation. #694 had turned the panics underneath them
  into typed errors, which was an improvement, and what it did not ask was
  which posture the refusal is.

  Measured on `/opt/homebrew/bin/vips` 8.18.6 over a 3x1 `float` raster
  holding `[1.5, -0.25, 3.75]`:

  | call | vips, and now this |
  |---|---|
  | `embed 1 0 5 1 --extend black` | `[0, 1.5, -0.25, 3.75, 0]` |
  | `embed --extend white` | `[255, ..., 255]`, the ink as a number |
  | `embed --extend background -0.5` | `[-0.5, ...]`, **not** truncated |
  | `insert` at `x = 1` | `[1.5, 10.5, -2.75]` |
  | `join horizontal` | the six samples side by side |
  | `arrayjoin --across 1` | the same six as a 3x2 grid |
  | `bandmean` of `[1, 2] / [2, 3] / [100, 101]` | `[1.5, 2.5, 100.5]` |
  | the same numbers as `uchar` | `[2, 3, 101]` |

  The background is carried whole on a float carrier and still truncated on an
  integer one, and `bandmean` does not round on the float path. Its
  accumulator is the **sample's own width**, which is measurable: three bands
  holding `[16777216, 1, 1]` answer **5592405.5**, where an `f64` accumulator
  answers 5592406.

  The refusals left are the ops that index a table by the sample value
  (`gamma`, `falsecolour`, `msb`, `smartcrop`'s two analysing strategies) and
  the band ops that take a constant or a bitwise operator. A float sample does
  neither, so those stay. `Raster::linear` was already the float twin of
  `vips linear` and is unchanged.

- **Six claims about vips were false or invisible where a reader looks**
  (issue #952). None was a behaviour bug, which is why nothing was looking at
  any of them.

  `hist_ismonotonic`'s divergence is on the public method now, with the
  measured table: vips answers TRUE for the strictly decreasing `uint`
  histogram `[70000, 65000]` and this answers `false`. The numbers were
  measured when the op was written and they lived in a test's doc block, which
  rustdoc never renders.

  `src/extract.rs` carried a refuted account of the #692 white-ink mechanism.
  It said vips premultiplies into float before painting the affine border, so
  the memset never happens; #692's own closing measurement showed
  `vips_affine_build` embeds before it premultiplies on every path, and what
  moves the ink is the non-cancelling clipped-alpha round trip. #745 corrected
  the resample side and left this one pointing at an issue that had closed.

  `add_const` stops calling itself `vips linear` with `a = 1`. It is not:
  measured over `uchar [200, 100]`, `+ 5` answers `Gray16 [205, 105]` where
  vips answers `FLOAT [205, 105]`, `+ 0.5` answers `[201, 101]` where vips
  answers `200.5`, and `sub_const(300)` answers `Gray8 [0, 0]` where vips
  answers `FLOAT [-100, -200]`. The integer dialect is deliberate;
  `Raster::linear` is the twin, and the doc points at it.

  The `.hdr` save refusal says what vips does with the same image, the way the
  `.ppm` one does: `vips radsave` accepts a `uchar` `srgb` image and writes a
  working `.hdr`.

  The PNG and tile-encoder integer refusals carry the oracle rather than only
  the argument from the `image` crate. Measured over a 2x1 raster, `vips
  pngsave` on a `uint` `[3000000000, 100]` answers `[0, 100]` under a `b-w`
  tag and `[0, 0]` under a `multiband` one, `vips cast` to `uchar` answers
  `[0, 100]`, and `vips dzsave` writes 0 in the full-resolution tile and 255
  in the overview. No route answers the data, which makes refusing more
  faithful than merely necessary.

  `oracle-captures/ORACLE_PIN.json` gains a `frozen` state and a required
  note on every off-pin area. Six areas recorded 8.18.4 with a state that
  reads "not yet moved" and meant "will not move", because 8.18.4 cannot be
  installed from the current tap and #650 is closed. I re-measured three of
  them to write their notes: `foreign-fits` differs only in the version string
  and 57 absolute paths, `foreign-gif` only in the version string, and
  `foreign-jxl` loses two whole records on a bare re-run, because they read
  `.jxl` files `Raster::encode_jxl` has to write first.

- **Three ops answered zero or garbage on a signed carrier rather than
  refusing**, so they were silent rather than loud (issue #909). `shrink`
  accumulated its integer mean in a `u64`, and a negative `f64` cast to `u64`
  saturates, so a `char` block whose vips answer is -99 came out **0**. The
  `resize` box kernels accumulated in `u64` and `u128` the same way.
  `affine`'s bicubic dispatch asked `bytes_per_channel == 1`, so `Int8` took
  the `uchar` fixed-point table whose taps clamp into `0..=max`, and an 8x1
  `char` ramp of four -128s and four 127s came out `[0, 0, 127, 127]` where
  vips answers `[-128, -128, 127, 127]`.

- **`ifthenelse` and `switch` read their condition numerically** instead of
  testing its stored bytes for non-zero (issue #927). vips casts the condition
  to `uchar` first, and `vips_cast` clips at both ends and truncates toward
  zero, so a negative sample is false and a fraction below one is false.
  Measured on 8.18.6 with the branches 10 and 20, `ifthenelse` on a `char`
  condition `[-50, 0, 1, -1, 127]` answers `[20, 20, 10, 20, 10]` and this
  answered `[10, 20, 10, 10, 10]`; on a `float` condition
  `[0, 0.5, 1, -0.5, 300.7]` it answers `[20, 20, 10, 20, 10]` and this
  answered `[20, 10, 10, 10, 10]`. The float half predates the carriers.

- Animated WebP frames are composited by this loader rather than by
  `image-webp`, and come back byte-exact with vips (issues #837, #917). Every
  blended page used to be a grey level low, which is #837, and translucent
  pixels were out by up to 26 levels, which is #917.

  **Both issues named the wrong reference implementation, mine included.**
  They were written against libwebp's `anim_decode.c`, and vips does not call
  it: `webp2vips.c` pulls each frame with `WebPDemuxGetFrame` and `WebPDecode`
  and composites them itself. Three implementations, three answers:

  | | `dst_factor_a` | rounding |
  |---|---|---|
  | vips | `(dst_a * (255 - src_a) + 127) >> 8` | `+ (1 << 12)` before the shift |
  | libwebp | `(dst_a * (256 - src_a)) >> 8` | none |
  | `image-webp` | `div_by_255(dst_a * (255 - src_a))` | none |

  The rounding term is the whole of #837: with an opaque source the factor is
  0 and the product is one short of `s << 24`, so vips carries it back and the
  other two truncate. libwebp reaches the same answer by skipping the blend
  for opaque pixels, which is what #837 saw, but that is a second route rather
  than the reason.

  vips's model is also simpler than libwebp's, and porting libwebp's first
  made the adversarial header-lie fixture *worse*: clear the previous frame's
  rectangle if it disposed to background, then paste this frame, blending only
  when it is not the first and its own header asks for it. No key frames, no
  per-pixel opacity test, no partial blend ranges.

  `image-webp` exposes no per-frame decode, so the frames are recovered by
  clearing every `ANMF` blend bit, which turns its `composite_frame` into a
  verbatim copy of each frame's rectangle. That is done through a reader that
  patches the bytes on the way past, so nothing is copied. The patch claims
  nothing about the pixels, which is what separates it from the rewrite #863
  withdrew: that one read `alpha_is_used` as proof of opacity, where this
  decides what to do with a frame from the frame's own decoded alpha.

  `webp::DECODER_PLANES_ANIMATED` goes 3 to 5 for the two planes this needs,
  measured from both sides: `tests/webp_decode_working_set.rs` fails at four,
  with the peak 8,644 bytes over the price on a 512x512 fixture.

- An animated WebP's band count follows the rule vips applies rather than the
  `VP8X` alpha flag alone (issue #885). `webp2vips.c:413` starts from the flag
  and `:464-471` turns alpha on when **any** frame carries alpha of its own or
  is smaller than the canvas, the second because a frame that does not cover
  the canvas leaves the area around it transparent. libwebp's demuxer computes
  the per-frame half from an `ALPH` chunk or the `VP8L` header's
  `alpha_is_used` bit (`demux.c:204,245`).

  `image-webp` reads the flag and nothing else, so a file with a sub-canvas
  frame came back three-band and the transparent area came back as opaque
  black. That is lost data rather than a wrong label: measured on vips 8.18.6,
  the same file reports four bands and an alpha of 0 outside the frame.

  The fix hands the decoder the file with the flag set, so the RGBA canvas it
  already keeps internally comes back whole. That is sound where the blend-flag
  rewrite #863 withdrew was not, and the difference matters: the alpha flag is
  an output-format switch inside `image-webp`, deciding only whether the fourth
  channel is dropped on the way out, so moving it cannot change a decoded
  value. The blend flag decided arithmetic, from a header field libwebp never
  consults. The copy is priced through `DecodeLimits` and is made only for a
  file the rule moves, which is no file `vips webpsave` writes.

- **`decode_avif` no longer writes the payload through a read-only pointer**
  (issue #912). `decode_av1` filled the buffer `dav1d_data_create` hands back,
  which is the documented dav1d sequence and correct against dav1d's C. Against
  `rav1d` it is not: `From<Rav1dData> for Dav1dData` builds that pointer out of
  a shared reference, so the tag it carries permits reads and nothing else, and
  Miri reports the copy as undefined behaviour under **both** aliasing models,
  `attempting a write access ... only grants SharedReadOnly permission` under
  Stacked Borrows and `write access ... is forbidden ... state Frozen` under
  `-Zmiri-tree-borrows`. Two models rather than one is what separates a model
  being conservative from a pointer genuinely not being writable.

  It now lends dav1d a buffer this crate allocated, through `dav1d_data_wrap`
  and a free callback. The payload is copied exactly once either way, so
  nothing about decode cost or behaviour moves: the eighteen `avif::tests` pass
  unchanged. The free callback releases the buffer through the pointer it was
  allocated under rather than the one dav1d hands back, because
  `dav1d_data_wrap` rebuilds that one through `slice::from_raw_parts` and it
  arrives read-only too.

  Reachable from any AVIF file that decodes, so from untrusted bytes.

  Miri is the only thing that can see this, and the Miri job cannot run the
  AVIF feature (issue #675 has the measurement), so
  `the_av1_input_buffer_is_lent_to_dav1d_rather_than_taken_from_it` holds the
  shape of the call sequence in an ordinary test run instead. It reads the
  FFI region with the comments stripped, because the sentence explaining why
  `dav1d_data_create` is not used names it.
- **The one-level bound in `src/webp.rs`'s docs is the opaque bound, and
  says so now.** Issue #917 measured a second divergence in the same
  `image-webp` blend, on the `dst_factor_a` term, reaching 26 levels on
  translucent pixels, where issue #837 is about the opaque half at exactly
  one. Three places here said "a blended frame decodes one grey level low"
  without the qualifier, which reads as a bound on the whole function rather
  than on half of it.

  No fixture reached the translucent half, because `vips webpsave` writes
  blending **off** on every frame of a transparent animation, so the files
  that would show it are the ones vips does not produce. That was worth
  saying in the docs rather than leaving as a silence.

  **Both halves are since fixed**, in the entry above: the loader composites
  animations itself now and is byte-exact with vips, and the fixture the
  translucent half needed is built with `cwebp` and `webpmux` rather than
  with `vips webpsave`. The qualifier this entry added is what made the
  second half visible enough to go looking for, so it is left standing
  rather than folded away.


- **Two `src/draw.rs` sites #867 converted had no test holding them** (issue
  #915). Both are the shape #607 exists to prevent and both were silent: the
  `draw_smudge` saturation ceiling, which reads `SampleKind::max_value` and
  could be replaced by a flat `255.0` with the whole suite staying green, and
  the `Mask::apply` sample-kind guard, which could be deleted entirely with
  the same result.

  The mask one is the sharper miss, because a test for it already existed and
  was **vacuous**: `draw_mask_requires_single_band_8bit_mask` built its masks
  with `Raster::zeroed`, and an all-zero mask blends zero weight, so "refused"
  and "accepted with weight 0" both leave a black target. Both masks are
  saturated now, and the `Gray16` case is the one the kind test is really for:
  without the guard its samples are walked as bytes, at half the stride, with
  the low byte of each 16-bit value used as the weight.

  The smudge test needed a fixture that separates the two constants, so it
  smudges a uniform `Gray16` field of 40000: a 255 ceiling flattens it and the
  kind's own ceiling does not.

  Neither was a defect. The code on `main` is right in both places; what was
  missing was anything that would notice if a later edit undid it.

- Two GIFs that decode in vips and did not decode here now decode, because the
  loader hands the decoder the same file in the shape it will read (issues
  #851, #879). Both were filed as "upstream refuses it first, nothing here
  helps", and both were wrong: the `gif` crate is stricter than the format
  where libnsgif is looser, so it *refuses* rather than disagreeing, and what
  can be fixed is which bytes it is given.

  **A file declaring no global colour table** decodes through libnsgif's own
  two-entry black-and-white substitute. Measured on vips 8.18.6: index 0 is
  `0 0 0`, index 1 is `255 255 255`, `gif-palette` is `-16777216 -1` and
  `bits-per-sample` is 1. The stored background index is ignored with it, so a
  restore-to-background disposal paints entry 0 even when the descriptor names
  index 1, whose entry is white. `Decoder::next_frame_info` used to error with
  "no color table available for current frame" and `Decoder` has no way to be
  given a palette, so the table is spliced into the logical screen descriptor
  instead.

  **A control extension whose last sub-block is not four bytes** no longer
  truncates the file. `read_control_extension` refuses it and the error ends
  the header scan, so every frame from there on disappeared; vips reports two
  pages for the same file. The chain is rewritten into the single four-byte
  sub-block libnsgif's own fixed-offset read produces, which is the same four
  bytes in the one shape the crate accepts.

  The copy is priced through `DecodeLimits` as a second whole-file buffer, and
  it is made only for a file that needs one: an ordinary GIF is handed to the
  decoder untouched, which is asserted rather than assumed.

- **`maplut` refuses a lookup table longer than 65536 elements**, the bound
  libvips enforces (issue #894). `vips maplut` with a 70000-element table answers
  "histograms must have not have more than 65536 elements" and exits non-zero,
  measured on `/opt/homebrew/bin/vips` 8.18.6; libviprs accepted it.

  Found while building #888's mutation table, as the explanation for a mutation
  that would not redden. `maplut` reads an index and a LUT entry a line apart,
  and pointing the index read at the non-folding reader changes nothing, because
  the site already clamps with `.min(n_lut - 1)` and for any `n_lut <= 65536`
  that clamp subsumes the fold at 65535 entirely. That argument only holds while
  the table is bounded, and nothing bounded it: with a 70000-element table and a
  sample of 68000, the folding read picks entry 65535 and the non-folding one
  picks entry 68000. The missing bound was doing double duty as an accidental
  correctness argument.

- **`msb` accepted a float raster and shifted its bit pattern** (issue #860).
  `vips msb` answers "msb: image must be integer" and exits non-zero, measured on
  `/opt/homebrew/bin/vips` 8.18.6; libviprs answered `Ok(Gray8)` with the `f32`'s
  exponent and sign in the output byte. Reachable the ordinary way, since every
  `colourspace` result for Lab, Lch, OkLab, OkLCh, XYZ, scRGB and Yxy is float,
  so `im.colourspace(Lab).msb(None)` landed there. It is
  `ConversionError::FloatUnsupported` now, and the integer carriers are
  untouched.

- **`addalpha` and `flatten` took their alpha ceiling from the byte width where
  libvips takes it from the interpretation** (issues #859, #861). The two rules
  agree on `uchar` and on a 16-bit raster tagged `grey16` / `rgb16`, which is
  why nothing here caught it, and they part company everywhere else.

  Measured on `/opt/homebrew/bin/vips` 8.18.6 with alpha 128: a `ushort` raster
  tagged `b-w` holding 65535 flattens to **32896**, which is
  `65535 * 128 / 255`, and the width rule answered 128. `addalpha` on that same
  raster appends **255**, and the width rule appended 65535. `Multi16(n)` is
  tagged `Multiband`, so any two-band 16-bit intermediate hit both. Both now
  read `interpretation_max_alpha`, the source `white_ink` already reads (issue
  #667), and the `Gray16` and `Rgb16` answers do not move because those rasters
  are tagged `Grey16` / `Rgb16`. A background is scaled by the same denominator,
  so it moved with it: `--background 10` on the `uchar` row gives 105 in both.

  `flatten` also read its samples with the storage reader, so a float raster had
  its `f32` bits reinterpreted as a `u32` and blended as an integer. It is one
  numeric loop through `read_sample_f64` / `write_sample_f64` now, and
  `vips flatten` on a float raster holding (200.5, 128) answers **100.643**,
  which is what this answers. That path is reachable the ordinary way, since
  every `colourspace` result for Lab, Lch, OkLab, OkLCh, XYZ, scRGB and Yxy is
  float.

  And it **truncates** where it used to round half up, which is the `vips_cast`
  on the way out of the op. On the `uchar` carrier with alpha 128, band 0 of 201
  gives `201 * 128 / 255` = 100.894 and vips answers 100; 51 gives 25.6 and vips
  answers 25.

  `pixel::write_sample_f64` lands with it: the write counterpart of
  `read_sample_f64`, dispatching on `SampleKind` with `vips_cast` edge
  semantics (clip into the kind's range, truncate toward zero, `NaN` to zero).
  Reading through the kind and writing through a byte width only moves the
  misread to the other end of the loop (issue #607).
- **`draw` and `raster` stop asking for a byte width too** (issues #748,
  #607). `draw`'s `channel_at` / `set_channel_at` took a `bpc: usize` and
  panicked on the `_` arm, so the refusal covered float and would have covered
  the signed and 32-bit carriers only by accident; they take a `SampleKind`
  and are total now. Its mask test was `bytes_per_channel() != 1`, which would
  have accepted an `i8` mask as `u8`, and its `draw_smudge` ceiling was
  `if bpc == 1 { 255 } else { 65535 }`, a sixteenth of a four-byte integer
  kind's range. `raster`'s `try_new_from_memory` mapped a vips format
  **nickname** through a byte width, which is #841's shape one layer over:
  vips has `char`, `short`, `uint` and `int` nicknames as well, and a width
  cannot tell `uint` from `float`. It names the kind now, so wiring a new
  nickname in is one line.

  The `!=` spelling in `draw` is worth naming: it is a width comparison that a
  grep for `bytes_per_channel() ==` does not see. The new gate found it.

- **The last five width-keyed sample sites are keyed on `SampleKind`**, which
  finishes the sweep issue #748 opened (issues #748, #607). `colour.rs`,
  `convolution.rs` and `jxl.rs` each carried a
  `match bytes_per_channel() { 1, 2, _ }` whose trailing arm reads four bytes
  as an `f32` whatever they are, so a `u32` sample of `1` arrives as
  `1.4e-45`. All three dispatch on the sample kind now, with no wildcard arm,
  so a kind added to `SampleKind` is a compile error rather than a silent
  misread.

  **Three more of the same shape that a count of `match` heads could not
  see**, all in modules already being converted for the visible ones:

  - `convolution`'s `RowWindow` kept the byte width in a `usize` field and
    picked its widening arm from it. It is the traversal's hot path, so it is
    the site a four-byte integer carrier would have hit hardest, and it is not
    a `match` on an accessor, so nothing counted it.
  - `convolution`'s `depth_max` answered 65535 for **every** width that was
    not one, so a four-byte integer kind would have saturated at a sixteenth
    of its range. It reads `SampleKind::max_value` now.
  - `colour`'s `read_device_normalised` divided by 255 or by 65535 or clipped
    to `0..255`, chosen by width. It divides by the kind's own ceiling now, so
    `max_value()`'s `None` is what selects the float arm.

  `colour.rs`'s private `SpaceDepth` enum is **gone**, which is issue #607
  step (a)'s second half. It was a hand-rolled duplicate of three of
  `SampleKind`'s seven variants and had already lost the four kinds the
  carriers of #516 and #517 add; two enums answering "what are these bytes"
  is exactly what #607 is about.

  `jxl`'s frame loop and its interpretation tag are both total on the kind
  now. The loop used to ask `jxl-oxide` for `f32` samples for any width that
  was not one or two, and the tag handed `scrgb` to every four-byte kind,
  which is linear light and is not what a `uint` raster is. Kinds with no
  stream take a new `JxlError::UnsupportedSampleKind` rather than a nearest
  guess, matching `MosaicError::UnsupportedSampleKind`.

  Measured over the whole sweep, on the same scan the previous pass used:
  width-keyed `match` heads went **12 -> 7 -> 2** and files carrying a width
  spelling went **29 -> 22 -> 18**. Both remaining heads are outside this
  work: `fits.rs:409` is already width-total, and `jp2k.rs:1721` arrived
  after the census.
- **A 20-byte WebP file could panic the chunk walk on a 32-bit target**
  (issue #862). `opaque_blended_frame_offsets` steps over a RIFF chunk by
  `size + (size & 1)`, and only the outer addition was checked. `size` comes
  straight off the wire as a `u32`, and on a 32-bit target `u32::MAX as
  usize` *is* `usize::MAX`, so a chunk declaring the largest size its
  four-byte field can hold overflows on the pad before the outer addition
  ever looks: a panic with overflow checks on, and a wrapped zero with them
  off, which is a walk that never advances. The comment directly above it
  claimed the walk "stops rather than wrapping on a size a hostile file
  inflated", which is exactly what it did not do.

  It is reachable from untrusted bytes because the walk runs *before*
  `WebPDecoder::new`, so nothing has validated the file first. The step is
  now a free function with both additions checked, and the same expression
  is gone from the two test helpers that had copied it.

  The case cannot be built out of bytes on a 64-bit host, where the same
  file gives an offset far past the buffer and the walk ends on the next
  bounds check, so the guard is a unit test on the step itself rather than a
  fixture, with one assertion written as an equality against `usize::BITS`
  so it says something true on both targets.
- **The `.v` `BandFmt` wire tag comes from the sample kind, not from a byte
  width** (issue #841). `encode_vips` derived that header word through
  `match bpc { 1 => 0, 2 => 2, _ => 6 }`, so every four-byte sample kind that
  is not `f32` was written into the file tagged **float**. It is the one site
  of #748's list where a wrong answer is not confined to a single op: it lands
  on disk and is read back wrong on every later run, and `fuzz_decode` routes
  `.v` magic at `decode_vips_bytes`, so the read half of the same word is
  reached from untrusted bytes. `get_field("format")` carried the same
  three-arm match and answered `"float"` for the same inputs, so the reported
  field and the wire tag were wrong together and agreed with each other.

  All seven `SampleKind` values map to their real `VipsBandFormat` codes now,
  rather than the fallthrough being patched, so the carriers of issues #516
  and #517 get correct `.v` behaviour without touching this file again. The
  table is measured on `/opt/homebrew/bin/vips` 8.18.6 (`vips black base.v 4 3
  --bands 1`, then `vips cast base.v out.v <format>` for each of the ten
  formats, reading the `i32` at header offset 20 back out of each file):
  `uchar` 0, `char` 1, `ushort` 2, `short` 3, `uint` 4, `int` 5, `float` 6,
  `complex` 7, `double` 8, `dpcomplex` 9. `uint`, `int` and `float` all carry
  `Bbits` 32, which is why a width cannot decide this word.

  **`.v` stays wire-compatible.** The three codes libviprs has always written
  keep their values, so every `.v` this crate has written still decodes to the
  format it was written with, and re-encoding writes the same two header words
  back. That is pinned against the byte-for-byte 64-byte headers vips 8.18.6
  wrote for `uchar`, `ushort` and `float`.

  The reader also stops merging two refusals. A code that is not a sample kind
  libviprs knows at all, and a real vips format this build has no carrier for,
  answer differently now: the second names the format, so a `uint` file reads
  as "no carrier yet" rather than as corruption.

- A GIF graphic control extension spread over more than one sub-block, or
  carrying a size byte that does not say 4, is read the way libnsgif reads it
  (issue #878). libnsgif never looks at the chain: it takes the four bytes
  straight after the size byte behind a bare length check. The `gif` crate
  takes the **last** sub-block instead, because it clears its extension buffer
  on every one, and `ControlWalk` used to require the whole chain to total
  four, which is neither rule.

  Measured on vips 8.18.6, on a 2x1 fixture whose frame 0 carries the chain:
  `04 quad(4) 04 quad(0) 00` rewinds the canvas, so the **first** quad is what
  counts, and `01 AA 04 quad(3) 00` comes back as restore-to-background with a
  delay of 3076 centiseconds, which is `0xAA` read as the packed byte and the
  two bytes after it read little-endian. libviprs kept the canvas on the first
  and rewound on the second.

  The walk now reads the extension twice on purpose: libnsgif's four bytes are
  the answer, and the crate's last sub-block is what the desynchronisation
  cross-check compares against, because that check is only ever asking whether
  the two walks are on the same frame. A neighbouring case stays divergent and
  is tracked as #879: when the last sub-block is not four bytes the crate
  refuses the extension outright, which ends the header scan, so the frame
  never reaches this module.

- A GIF frame carrying no graphic control extension gets a delay of **100 ms**
  rather than 0 (issue #866). libnsgif initialises a frame's delay to 10
  centiseconds when it allocates the frame and only an extension overwrites
  it, so the default reaches the `delay` array. Measured on vips 8.18.6: a
  still with no extension reports `delay: 100`, one whose extension holds an
  explicit zero reports `delay: 0`, and a four-frame file with extensions on
  frames 0 and 2 only reports `30 100 50 100`. The rule is per frame, and the
  explicit zero is what makes it about the absent extension rather than a
  floor on small delays.

  `gif` 0.14.2 cannot tell the two apart: `next_frame_info` takes the frame
  state fresh for every frame, so `Frame::delay` is 0 for both, and the
  neighbouring fields do not separate them either. So this rides on the same
  wire walk #827 added for the raw disposal code, which now reports
  `WireControl::Absent` for a frame with no extension instead of standing in a
  default one. The cross-check that guards the walk had to learn the
  difference as well: the decoder's stand-in for a missing extension is
  `Frame::default()`, whose disposal is `Keep`, not the `Any` a raw code of 0
  maps to.

- **Three kinds of `colr` box no longer stop a JPEG 2000 decoding** (issues
  #771, #848, #849). `decode_jp2k` refused a JP2 whose enumerated colour space
  openjpeg does not recognise, refused e-YCC, and refused CIELab on one
  component while converting its samples on three. `vips jp2kload` reads all of
  them and, on the ones that are not YCC, leaves the samples exactly alone.

  None of it was a property of the codestream, which decodes perfectly well:
  `hayro-jpeg2000` resolves the `colr` box itself and refuses what it cannot
  map. So the enum is rewritten to sRGB before the file reaches the decoder, and
  `crate::jp2k` keeps every decision the box makes, the interpretation (#767)
  and the inverse YCC.

  **Only the boxes the decoder gets wrong are rewritten.** CMYK, sRGB,
  greyscale and sYCC over three components go through untouched, each pinned by
  a committed fixture, so no file that decoded before this hands the decoder
  different bytes or comes back with a different digest.

  The inverse-YCC condition moves with it, from "bare codestream and subsampled
  chroma" to openjpeg's actual rule: sYCC or e-YCC by enum, or the `SIZ`
  heuristic where no enum is recognised. Measured on the pinned 8.18.6 by
  rewriting nothing but `chroma_sub_on.jp2`'s `colr` box, a `METH = 1` sRGB box
  gives `29 248 110` and no transform where a `METH = 2` profile box gives
  `4 1 241` and the transform, because a profile leaves the colour space where
  `SIZ` put it. The old condition got that third case wrong and nothing had
  filed it.

- GIF disposal code **4** rewinds the canvas the way libnsgif does, instead of
  keeping it (issue #827). GIF89a reserves codes 4 to 7; libnsgif remaps 4 onto
  restore-to-previous and leaves 5, 6 and 7 as "keep". Measured on vips 8.18.6
  over all eight codes on one two-frame file, page 1 comes back three different
  ways: `green red` for 0, 1, 5, 6 and 7, `green blue` for 2, and `green black`
  for 3 and 4. libviprs gave `green red` for 4.

  The code never reached this module: `gif` 0.14.2's `DisposalMethod::from_u8`
  knows only 0 to 3 and folds everything else onto `Any`, so 4 arrived
  indistinguishable from 0. `ControlWalk` now walks the block chain a second
  time and reads each frame's graphic control extension off the wire. It
  decodes no pixels and allocates nothing, so there is no new buffer to price
  against `DecodeLimits`, and it is not trusted blind: the extension carries
  the delay, the transparent index and the disposal side by side, the decoder
  kept the first two intact and the third in collapsed form, so all three are
  compared before the fourth is believed. A frame where the two walks disagree
  keeps the decoder's answer, which is what every frame got before.

- `background_rgb` falls back to colour table **entry 0** for an index the
  table cannot serve, where it used to answer black, and its doc no longer
  claims vips answers black either (issue #850). Measured on vips 8.18.6 with
  a palette whose entry 0 is `(9, 8, 7)`: a stored index of 200 reports
  `background: 9 8 7` and disposes the canvas to it, where index 3 on the same
  table reports `0 0 255`. The fixture that pinned this before used a palette
  whose entry 0 was black, so "black" and "entry 0" could not be told apart,
  and the doc and the test agreed with each other while neither agreed with
  vips.

  **No pixel moves today.** `gif` 0.14.2 clears `Decoder::bg_color()` to
  `None` when the stored index is past the global palette, so the loader
  already reached entry 0 through `index.unwrap_or(0)`, for the wrong reason.
  That normalisation lives in a dependency and nothing in this module recorded
  that the answer leaned on it; now the fallback is explicit and the reliance
  is written down beside it.

- **A JPEG 2000's `colr` box decides its interpretation, not its band count**
  (issue #767). `jp2kload` reads the box's enumerated colour space and maps
  openjpeg's five recognised values onto a tag; `decode_jp2k` was taking
  `hayro-jpeg2000`'s resolved colour space instead, which agrees on every
  ordinary file and disagrees wherever the enum and the component count
  contradict each other.

  The two rows that make it a rule, measured on the pinned 8.18.6 by retagging
  `oracle-captures/foreign-jp2k/fixtures/rgb_lossless.jp2`'s `colr` box in
  place: a **one**-component file tagged CMYK is `cmyk`, and a
  **three**-component file tagged greyscale is `b-w`. Both used to come back
  `srgb` here. The element width picks between the flavours, so the same enum
  gives `b-w` / `srgb` on an 8-bit file and `grey16` / `rgb16` on a 16-bit one.

  Anything openjpeg does not recognise falls back to the band-count guess,
  which is where every file was before, and that arm is measured rather than
  assumed: `EnumCS 14` (CIELab) behaves exactly like the undefined `99` across
  all three shapes of the sweep, and two independent unrecognised values
  agreeing is what makes it a fallback rather than a special case.

  One combination is broken in vips and is deliberately not reproduced. A
  one-component file tagged sRGB, sYCC or e-YCC has its header expanded to 3
  bands by openjpeg while the tile decode still yields 1, so `vipsheader`
  reports `3 bands, srgb` and any pixel read fails with "decoded image does not
  match container". libviprs keeps the one real band and takes vips's tag,
  which is the half of its answer that is not broken; `Interpretation` is
  advisory metadata here and the pipeline does not validate it against the band
  count, exactly as in libvips.

  Three enums are still refused by the decoder where vips reads the file, all
  of them `hayro-jpeg2000` deciding more than it should and none of them
  reachable from this crate: e-YCC (#848), CIELab (#849, which moves the pixels
  as well) and anything unrecognised (#771). The sweep in the tests carries
  them as refusal cells and **fails if one starts decoding**, so an upstream
  fix announces itself.

- **A JPEG 2000 whose image starts away from the grid origin now says so**
  (issue #766). `decode_jp2k` attached no `xoffset` / `yoffset` at all, so a
  codestream declaring `XOsiz = 5, YOsiz = 7` came back looking as though it sat
  at the origin. It now stamps `-XOsiz` / `-YOsiz`, which is both what
  `vipsheader` reports for the same file and what `extract_area` stamps in this
  crate for a crop at the same place (#721).

  The size stays this crate's, and that is now measured rather than argued.
  vips reports 27x17 for `origin57.j2k` where this reports 32x24
  (`Xsiz - XOsiz` by `Ysiz - YOsiz`, what the standard calls the image), and
  hashing the two settles which is which: our 32x24 cut to 27x17 **at (0, 0)**
  reproduces the capture's `decoded_raster.sha256` byte for byte, so `jp2kload`
  decodes 768 samples and hands back 459. Dropping 40% of the picture is neither
  inside the carrier's noise nor two-directional, which is the test #732 and
  #733 settled on for when to adopt vips and when not to.

  Nothing `jp2ksave` writes reaches any of this: it always starts at the grid
  origin, and every other fixture in `oracle-captures/foreign-jp2k/` reports
  `0 / 0` on both sides.

- **Six tests reached the filesystem with no `#[cfg_attr(miri, ignore)]`, and
  `merge-gate.yml` said none did** (issue #765). Any one of them ends the whole
  Miri session on its first syscall, because #711 turned isolation on and Miri
  aborts the run rather than failing the test.

  The scanner in `tests/miri_ignore_convention.rs` could not have asked for
  those annotations. It refuses to follow a call into the library on purpose,
  since a production function that *can* open a path is not evidence that this
  caller hands it one, and the measurement behind that choice is 46 spurious
  marks if it does. So the six read as pure: three in `src/analyze.rs`, whose
  two-file entry point resolves the `.img` from the `.hdr`'s path and therefore
  has no buffer form to test, and three in `src/colour.rs` and `src/pdf.rs` that
  hand an entry point a path which does not exist and assert on the error. Those
  last three look like tests that never reach disk, and the `open` still
  happens: Miri refuses the syscall before the kernel can answer `NotFound`.

  Found by measuring rather than by reading. I ran every test binary single
  threaded under a `DYLD_INSERT_LIBRARIES` interposer on `open`, `openat`,
  `opendir`, `stat`, `lstat`, `access`, `mkdir`, `unlink`, `rename`, `symlink`,
  `link`, `rmdir`, `readlink` and `chmod`, printing each path between libtest's
  own `test NAME ...` and `ok` so every syscall lands on the test that made it.
  2143 tests ran, 264 touched the filesystem, and six were in neither the
  inventory nor the annotated set.

  The same measurement retires the rest of #765's claim. It was filed when 21 of
  `src/exr.rs`'s 22 tests and all of `src/nifti.rs` reached fixtures through a
  `fixture()` helper the detector could not follow; #781 closed that, and the
  interposer confirms it, since not one `exr` or `nifti` test comes back
  untracked.

- **A `#[cfg(test)]` helper that is not inside a `#[cfg(test)] mod` was outside
  the filesystem follower's call graph entirely** (issue #833). The scope
  predicate matched the attribute only when it sat on a `mod`, so a free `fn`
  under it was filtered out and a test calling it read as pure however plainly
  the helper called `std::fs::read`. Thirteen such helpers exist in `src/`
  today, in eight files; none touches the filesystem, so widening the predicate
  to any `#[cfg(test)]` item moved no count and no inventory row, and that is
  luck rather than design.

- **The Miri guard annotated one of its own tests for a filesystem access it
  never makes** (issue #832). `the_filesystem_detector_follows_a_test_helper_but_not_the_library`
  carried `// reads the repository source tree`, copied off the four siblings
  that call `scan_repo()`; it calls `scan_source` on two inline `&str` fixtures
  and made zero filesystem syscalls under the interposer, against thousands for
  each of those siblings. That is one test the Miri gate can now actually run,
  and one ledger row that had stopped meaning anything.

- The morphology walkers dispatch on `SampleKind` instead of on the byte width
  (issue #831, part of #748 and #607 step (b)). `sample_u32` and its write side
  stepped **two bytes per sample for every width that is not one**, which is the
  right stride for `u16` and half the right stride for any four-byte kind, so a
  32-bit carrier would have walked the wrong pixels rather than merely read the
  wrong type.

  The half-stride walk was not reachable today and would not have been reachable
  under a `U32` carrier either: `try_rank`, `try_countlines` and
  `try_label_regions` all refuse `bytes_per_channel() == 4` first. The kinds a
  width test cannot see are the signed ones, and those pass every one of those
  guards: a one-byte signed raster would have been read as unsigned, and in the
  rank window every negative sample sorts above every positive one. `morph`'s
  own 8-bit guard had the same shape one width down. All four are keyed on the
  kind now, through one `unsigned_8_or_16` predicate that is total over the
  enum, and the two sample helpers match the kind with no wildcard arm.

  Nothing moves for the three kinds a `PixelFormat` carries today. The float
  refusal for `rank`, `countlines` and `label_regions` had no test before this,
  which is why breaking the guard stayed green; it has one now.

- Six modules read and write samples through the sample kind instead of the
  byte width (issue #840, part of #748 and #607 step (b)). `composite`,
  `create`, `freqfilt`, `mosaicing`, `raster_ops` and `textio` each carried
  their own copy of the same three-arm `match`, whose trailing arm reads four
  bytes as an `f32` whatever those bytes are, so a `u32` sample of `1` came
  back as `1.4e-45`. Six copies of one function is the reason a new carrier
  would be a six-place edit; they go through one `read_sample_f64` now, whose
  match has no wildcard arm.

  Three of the sites do more than read. `composite` takes its output depth from
  `SampleKind::promote` rather than the wider of the two byte widths, and its
  write-back clamp from `SampleKind::range` rather than a literal ceiling per
  width, so a signed carrier would saturate at its own floor instead of at
  zero. `mosaicing`'s merge dispatches the feathered blend on the kind, and the
  four kinds with no `BlendSample` implementation get the new typed
  `MosaicError::UnsupportedSampleKind` instead of being blended as float.
  `mosaicing` also wrote `bytes_per_channel()` into the `VMJ1`
  `mosaic-join-tree` header and read it back through the width-keyed
  constructor, which is the `.v` `BandFmt` shape one layer in; that byte is a
  sample-kind code now, keeping `1`, `2` and `4` for the three kinds that exist
  so every blob already written still parses.

  Nothing moves for the three kinds a `PixelFormat` carries today, and the
  mutation sweep that says so found three gaps on the way: breaking the 16-bit
  write in `new_from_image`, dropping the stride in `elem_f64`, and blending a
  `Gray16` merge as `u8` all left the whole suite green, because every merge
  fixture in the module was 8-bit or float. All three have a test now.

- `hist_find` sizes a 16-bit histogram from the data instead of from the depth,
  and `hist_equal` follows it (issues #803, #823). Measured on vips 8.18.6,
  `vips hist_find` of a `ushort` `[4096, 4096, 9]` gives width **4097** where
  libviprs gave 65536: 65536 is the ceiling of the rule, not the rule. `uchar`
  really is a fixed 256 even when the data maxes out at 3, and that half is
  unchanged.

  It follows the band selection too, which is the case a whole-image test
  cannot separate: on a 16-bit image whose band 0 maxes at 10 and band 1 at
  5000, `hist_find` is 5001 wide over both bands, `hist_find_band(0)` is 11 and
  `hist_find_band(1)` is 5001. `hist_find_indexed` is sized the same way from
  its index image.

  `hist_equal` fuses `maplut(hist_norm(hist_cum(hist_find)))` into one pass and
  was taking its table width from the depth, so it stopped being that
  composition the moment `hist_find` moved. The visible consequence is at the
  constant image: measured, a constant `uchar` band equalises to `255` and a
  constant `ushort` band equalises to **itself**, because a table one value wide
  normalises that value's single cumulative entry back to it. The doc said "a
  constant band maps to the depth maximum" without the qualifier.

  `bins_for` stays as it was, and the two functions now answer different
  questions on purpose: `hist_find_ndim` uses it as the value **range** it
  scales samples by, and that range is the depth's rather than the data's,
  measured (a `ushort` `[0, 5, 10]` and a `uchar` `[0, 5, 10]` both put all
  three samples in bin 0 at 10 bins).

  **Migration.** A caller reading `hist_find`'s width, or indexing bins beyond
  its own data's maximum, gets a narrower image for 16-bit input. `maplut`
  already clips an out-of-range index to the last LUT entry, as libvips does,
  so the equalisation chain absorbs the narrowing on its own.

- `hist_plot` plots one row too many for every histogram that is not 8-bit
  (issue #802). Measured on vips 8.18.6, `vips hist_plot` of a `ushort`
  `[2, 0, 3]` gives a **3x3** image where libviprs gave 3x4: the height is the
  largest count, floored at one, not `max + 1`. The 8-bit fixed height of 256
  was right and is unchanged.

  The doc said the old number matched libvips, and nothing checked that.
  `hist_plot_bar_geometry` pinned libviprs's own answer instead, so the claim
  and the test agreed with each other and with the code, and with nothing else.
  Both now compare against a measured sweep: `[0, 1]`, `[1, 1]` and `[0, 0, 0]`
  plot 1 row, `[3, 9]` plots 9 (not 6, so the floor is a literal zero rather
  than the smallest count), and `[65535, 0]` plots 65535.

  **Migration.** A caller reading the plot's height, or indexing rows from the
  top, gets one row fewer for a 16-bit histogram. Bars still grow from the
  bottom.

- **`uhdr::uhdr_to_scrgb` scales the gain map through `crate::resample`**
  instead of a private linear interpolator (issue #760). `uhdr2scRGB` scales
  the gain map with `vips_resize(..., VIPS_KERNEL_LINEAR)`, and `vips_resize`
  is not a bilinear point sample: below 1.0 it runs `reduce`, which averages
  every input sample an output covers. #508's copy interpolated between two
  neighbours at any scale, which is right at scale 1 and scale 2 (the only
  ones the oracle capture pins, and both still bit-exact) and wrong anywhere
  else. Measured against `vips resize` 8.18.6 on a 12x9 gain map scaled onto a
  4x3 base: the copy missed **12 of 12** levels, the worst by 87 of 255; the
  shared resampler misses none.

  A gain map larger than its base is reachable, because `from_container` reads
  whatever a file holds even though nothing writes one.

  New `UhdrError::Resample` for a ratio the resize refuses, and
  `UhdrError::BadInput` when the resize lands on a size other than the base's,
  which would otherwise have been a short read.

  This also corrects the attribution in #508's own measurement: the residual
  between a container expanded here and by `vips uhdr2scRGB` is the two JPEG
  decoders, not the resampler. Hand this module the halves vips decoded and
  the two agree to `f32` ulp. See the `crate::uhdr` module docs for the table.

- **Every operation in `crate::resample` carries the input's metadata onto its
  output** (issue #789). `resize`, `shrink`, `shrinkh`, `shrinkv`, `reduce`,
  `reduceh`, `reducev`, `affine`, `similarity`, `rotate`, `mapim` and
  `thumbnail_image` all built their result with a bare `Raster::new` and
  carried nothing: no interpretation, no resolution, no orientation, no ICC
  profile and no field a caller attached. vips carries all of them, measured on
  8.18.6 across two image shapes and fifteen ops.

  The resolution is carried **verbatim** rather than rescaled with the factor,
  which is what vips does and what #690 already measured for `zoom` and
  `subsample`.

  It is not only tags. #664 made the premultiply bracket read the
  interpretation on a float carrier, because scRGB's alpha maximum is 1.0 where
  sRGB's is 255, so while the tag was being dropped `resize(0.5).resize(0.5)`
  read a different alpha ceiling on the second call from the first. An 8x8
  `RgbaF32` chequerboard resized to half, twice, differed in 33 of 256 output
  bytes on the tag alone, with both outputs coming back untagged.

  `crate::resample`'s two thumbnail paths lose the `copy().interpretation(...)`
  restamps they carried to work around this, which also removes two
  image-sized clones from the linear and ICC thumbnail pipelines.

- **Refusing a window past a still's only page is a divergence, not parity,
  and the docs say so now** (issue #893). `src/webp.rs` described the
  refusal as what vips does. It is not: vips validates `page` and `n` only
  when the file is animated, so `vips copy 'still.webp[page=5]'` succeeds
  and hands back the one image, and so do `[n=2]`, `[page=1,n=2]` and even
  `[n=0]`. All five measured with `vips copy` rather than `vipsheader`, so
  the pixel phase really runs.

  The behaviour is unchanged and deliberate: a caller who asked for page 5
  and got page 0 has no way to tell, which is the same silent-wrong-answer
  shape the delay subsetting avoids. All three animated loaders agree on it
  and `tests/animation_dialect.rs` holds them to it. Only the sentence
  claiming vips agreed was wrong, in both `src/webp.rs` and `src/jxl.rs`.

- **The WebP decode budget covers what `image-webp` allocates, not only what
  libviprs fills** (issue #892). `max_alloc_bytes` is a ceiling on peak
  memory and it was out by a factor: the decoder keeps a full-size RGBA
  canvas and a full-size per-frame buffer of its own, and `set_memory_limit`
  bounds neither, because it is consulted only on metadata chunks. Measured
  with a counting global allocator on 512x512 fixtures, peak live bytes
  against the amount priced:

  | file | load | ratio | slack, in RGBA planes of one frame |
  |---|---|---|---|
  | lossless animation | one page | 3.67x | 2.00 |
  | lossless animation | every page | 2.36x | 2.05 |
  | lossy animation | one page | 3.33x | 1.75 |
  | lossy animation | every page | 2.42x | 2.13 |
  | lossless still | | 2.39x | 1.04 |
  | lossy still | | 1.68x | 0.51 |

  The price now carries three RGBA planes of one frame for an animation and
  two for a still, both upper bounds with a plane of headroom, because the
  measurements are asymptotic and the fixed overheads dominate below about
  512x512. `webp::DECODER_PLANES_ANIMATED` and `DECODER_PLANES_STILL` are
  the two numbers, public so the guard can restate them.

  **This refuses files it used to accept**, at the same `max_alloc_bytes`,
  which is the point: the old ceiling did not bound the decode. The WebP row
  in `tests/decode_alloc_refusal_shape.rs` moves from 48 to 176 and that
  shared guard grows a `decoder_planes` column, since "the reported geometry
  is the one the price came from" is no longer the whole rule for a decoder
  that lives in another crate.

  `tests/webp_decode_working_set.rs` holds the model from both sides on a
  committed 512x512 fixture: the peak must not exceed the price, and the
  price must not exceed twice the peak.

- **Three reasons a JPEG XL frame has no duration stopped being one**
  (issue #889). `frame_millis` returned an `Option` and the loader read
  `None` as "this is a page of a multipage document", which also swallowed
  a keyframe the decoder could not describe and a `tps_numerator` of zero.
  The second fabricated a `0 ms` delay; the third turned **every** frame
  into `None`, so a malformed animation read back with no `delay`, no
  `loop` and no `gif-delay` at all and nothing said the file was broken.

  It now returns a `Result<Option<..>>` with three answers, and there are
  two new `JxlError` variants, `BadAnimationRate` and `FrameHeaderMissing`,
  on an enum that is already `#[non_exhaustive]`. Both are defensive: the
  bitstream encodes `tps_numerator` as `U32(100, 1000, 1 + u(10), 1 + u(30))`
  whose smallest value in any arm is 1, and `num_loaded_keyframes` bounds
  the index `frame_header` is asked for, so neither is reachable from a file
  I could build. That is a read of the format's spec rather than a
  measurement, and the reason to fix it anyway is that the collapse was
  silent in the direction that matters.

  One fabrication is left and is documented at the line: a sentinel frame
  inside a file that is otherwise an animation still reads as `0 ms`.
  libjxl writes the sentinel on every frame or on none, and vips maps it to
  `-1`, which an unsigned delay has no spelling for.

- **Every per-frame field follows the loaded window, and the docs now say
  so** (issue #890). The deliberate `delay` subsetting takes `gif-delay`
  with it, because `gif-delay` is the first delay in centiseconds, and only
  the `delay` array was written down. Measured across five windows on both
  loaders, using `vipsheader -f` rather than `-a`, which does not list the
  compat fields at all:

  | load | vips `gif-delay` | here |
  |---|---|---|
  | default | 4 | 4 |
  | `page=1` | 4 | 7 |
  | `page=1,n=2` | 4 | 7 |
  | `page=2,n=2` | 4 | 20 |
  | `page=3` | 4 | 1 |

  The `page=2,n=2` row is the one that makes the rule legible rather than
  anecdotal: 20 is 200 ms, which is neither the file's first delay nor the
  window's second. Both `src/webp.rs` and `src/jxl.rs` carry the table now.

  The same section also fixes an argument rather than code. `ANIM4_DELAY`'s
  doc claimed 45 ms proves `gif-delay` rounds half to even, and it does
  not: `rint(4.5)` is 4 under half-to-even **and** under truncation, so that
  window only rules out half-up. It takes two windows, and the second is
  `page=1`, where 67 ms gives 7 and truncation would give 6. The rule is
  round-half-to-even and the code was right; the sentence under it was not.

- **A WebP frame marked dispose-to-background is disposed** (issue #884).
  `image-webp` 0.2.4 clears a disposed frame's rectangle only when a
  background colour has been set, and it has none unless a caller sets one,
  so the disposal step was skipped and the previous frame's pixels stayed on
  the canvas under the next one. Measured on an `img2webp` fixture whose
  frame 0 covers the canvas in red and disposes to background: vips reads
  the area outside frame 1's square as the cleared canvas and libviprs read
  it as red.

  libviprs now asks for transparent black, which is what libwebp clears to.
  It **ignores** the colour the `ANIM` chunk declares: the fixture declares
  `0xFFFFFFFF` and a copy patched to opaque green reads back the same, both
  measured, so the declared colour is a hint for a display environment
  rather than something a decoder paints.

  Nothing in `oracle-captures/foreign-webp` could have caught this, because
  `vips webpsave` has no disposal knob and writes `dispose: none` on every
  frame. The fixture is `img2webp`'s output with the vips read recorded
  beside it.

- **The `ANMF` blend-flag rewrite is withdrawn, and animated WebP frames
  the file asks to have blended decode one grey level low again** (issue
  #863). The rewrite proved a frame opaque from its `VP8L` `alpha_is_used`
  header bit, and libwebp never reads that bit: `BlendPixelRowNonPremult`
  tests each pixel's own alpha. So a header claiming an opacity the pixels
  do not have made libviprs copy where vips blends. Measured on a crafted
  file, `ANIM4_RGBA` with blending switched on and `alpha_is_used` cleared:
  139 of 192 bytes differ and the worst delta is **228**, which is not a
  rounding error, it is a different picture.

  Trading a bounded upstream error for an unbounded one this crate owns is
  the wrong way round, and there is no sound way to prove a frame opaque
  from a header, so the workaround is gone rather than narrowed. What comes
  back is `image-webp` 0.2.4's own arithmetic: every non-zero channel of a
  blended page one level low, zero unchanged. `vips webpsave` writes
  blending on for every frame after the first of an **opaque** animation and
  off for every frame of a **transparent** one, so an opaque animation loses
  a level on pages 1 and up and a transparent one is byte-exact, both
  measured and both pinned. `as_image_webp_blends` in the tests is that rule
  written down, so the day it is fixed upstream is a red test rather than a
  surprise.

  This supersedes the entry below, which described the rewrite as the fix
  for #837. #837 is reopened: the underlying defect is real and belongs
  upstream.

- **Animated WebP frames after the first no longer decode one grey level
  low.** `image-webp` 0.2.4 runs its approximate alpha blend on fully opaque
  pixels, where libwebp explicitly does not (`demux/anim_decode.c`,
  `BlendPixelRowNonPremult`, which tests `src_alpha != 0xff` before blending).
  With `src_a = 255` the approximation is `(s * 255 * ((1 << 24) / 255)) >> 24`,
  which is `s - 1` for every `s` from 1 to 255, so every opaque channel of a
  blended frame came back one low. `vips webpsave` writes frame 0 with
  blending off and every later frame with it on, so a four-page roll read back
  `74 20 38` where `vips rawsave 'x.webp[n=-1]'` read `75 21 39`, on every
  page but the first.

  libviprs now switches blending off on the frames that provably carry no
  transparency before handing the bytes to the decoder: a `VP8 ` frame is
  lossy and has no alpha channel, and a `VP8L` frame declares one in its
  `alpha_is_used` header bit. Blending a fully opaque frame is the identity,
  so clearing the bit cannot change the image and it routes the decoder onto
  its exact copy path. The input is cloned only when there is a frame to
  rewrite.

  What is left is a frame that declares alpha *and* asks to be blended, where
  the opaque pixels inside it are still one low. `vips webpsave` does not
  write that combination (a transparent roll comes out with blending off on
  every frame, measured), so no oracle fixture reaches it, and it is written
  down at `disable_blending_on_opaque_frames` rather than hidden.

- `EncodeError::Unsupported`'s own documentation no longer names four formats
  this crate encodes (issue #758). The variant's doc listed UHDR, FITS,
  JPEG-XL and JP2K as "genuinely-external formats that have no mature pure-Rust
  encoder", which made the variant's *contract* wrong rather than merely stale:
  `crate::uhdr` has written an Ultra HDR container since #508 with no new
  dependency at all, `crate::fits` hand-rolls FITS, and `crate::jxl` and
  `crate::jp2k` carry real pure-Rust codecs behind their features. The type's
  own doc block carried the same list.

  A new guard, `the_unsupported_doc_lists_name_no_format_this_build_encodes`,
  extracts both lists from the source and probes each named format by calling
  its encoder, so "this build encodes it" is measured rather than declared and
  the lists cannot drift again.

- **Every `capture.py` under `oracle-captures/` now checks `ORACLE_PIN.json`
  before it writes anything. Two of the fourteen did** (issue #796), both of
  them the convolution scripts `oracle_pin.py` was factored out of. The pin
  file said "capture.py refuses to run against a binary that disagrees with
  it", `oracle_pin.py` opened "The oracle pin every capture.py under
  oracle-captures/ checks", and `tests/oracle_capture_pins.rs` said "each
  area's". All three were true for `convolution`.

  #650 left a two-sided guard: the capture script stops a bad capture being
  taken, and the Rust test stops one being kept. Only the second side existed
  for the twelve `foreign-*` areas, so re-running any of them on a machine
  whose vips had moved wrote a whole capture with the new version stamped
  through it and told nobody, which is the exact failure #650 was filed for.
  All six areas still marked `pre_pin`, the ones most likely to be re-run,
  were in the unguarded twelve.

  `every_capture_script_checks_the_oracle_pin` is what stops it coming back.
  It reads the scripts through `include_str!` and matches at column zero,
  because `oracle_pin.py`'s docstring shows callers the exact lines to write
  and a substring scan would read that example as an adoption. No committed
  capture changes: re-running `foreign-avif` with the check in reproduced its
  `oracle.json`, `commands.sh` and all thirteen fixtures byte for byte.

- **The AVIF oracle recorded a sha256 for an `rgb8.avif` that was not the file
  in the tree** (issue #779). Two records in
  `oracle-captures/foreign-avif/capture.py` wrote different images to
  `fixtures/rgb8.avif`: the bit-depth carrier saved the 16-bit ramp narrowed to
  8 bits, and the lossless-identity record then saved the 8-bit ramp over the
  top of it. The later write won, so the carrier's row went on recording
  `d5a55b1a…` / 323 bytes for a file that was `c1f34aad…` / 355 bytes, and its
  `read_back` and `source_16bit` arrays described an artefact nobody could
  open.

  The narrowed image is now `fixtures/rgb8_narrowed.avif` and it is committed.
  Re-running the capture against the pinned vips 8.18.6 reproduced
  `d5a55b1a…` / 323 bytes exactly, so the carrier row was measured against the
  narrowed image all along and only lost the file; the identity row was
  measured against the committed `rgb8.avif` and was right. Of 1890 leaves in
  that `oracle.json`, the re-run moved two, both the 8-bit row's file name, and
  left all twelve existing fixtures byte-identical. `capture.py` now refuses to
  write any name under `fixtures/` twice, so the next collision stops the
  capture instead of quietly losing an artefact.

  The half that matters is the guard, because nothing was looking.
  `tests/oracle_capture_pins.rs` now hashes every committed file a capture
  names and compares it to what was recorded, across every area: 95 rows, of
  which exactly one disagreed. A second test reads the same defect off the JSON
  alone, so a collision under `outputs/` or on a path outside the repository is
  caught too, with no file to compare against. A green suite used to mean "the
  recorded vips versions line up"; it now also means the pins describe the
  tree.

- `SourceError::is_alloc_limit`'s documentation no longer lists WebP among the
  containers whose allocation refusal is spent inside the `image` crate (issue
  #782). It has not been one since #686: WebP is decoded by libviprs, prices its
  own frame, and reports `SourceError::AllocLimitExceeded` with the declared
  geometry attached. The predicate itself was right the whole time, so nothing a
  caller wrote against it breaks; the bullet list beside it sent anyone matching
  by shape to the wrong arm.

  The list is pinned to the tables in `tests/decode_alloc_refusal_shape.rs` now.
  Nothing held it before, because those tables pin their own size and what their
  rows report, and neither of those sees a format moving out of one and leaving
  its description behind.

- **`profile`'s docs claimed its 16-bit saturating output matched "the libvips
  `ushort` output". libvips emits `VIPS_FORMAT_INT`** (issue #759), measured on
  8.18.6 for every one of the eight input formats. The word matters more than
  it looks: `INT` is the *signed* 32-bit carrier, so `profile` is a payoff of
  the signed carriers (issue #516), not of the uint one (issue #517).

  Two neighbouring claims were under-specified in the same direction and are
  corrected with the measured tables. `project` promotes to `UINT` for the
  unsigned inputs, `INT` for the signed ones and `DOUBLE` for the float ones,
  so it needs both carrier families rather than just uint. The histogram
  module's "libvips stores counts in 32-bit unsigned samples" swept in
  `hist_find_indexed`, which emits `DOUBLE` for every input format and either
  `combine` mode, and `hist_cum`, which follows its input across all four.

  No value or format changes here: the saturation at `65535` stays until a
  wider carrier lands. What changes is that the claims now have checks under
  them. `profile` and `project` had no assertion on their output format
  anywhere in the crate and `profile` had no saturation test at all, which is
  how the wrong sentence survived. Six counter ops get a format pin and two
  get a ceiling pin carrying the measured vips answer beside the libviprs one.

- The native `.v` reader applies `DecodeLimits::max_alloc_bytes` to the pixel
  body it copies out of the file, priced from the declared header geometry
  through the same `DecodeLimits::check_image_alloc` every other self-priced
  decoder uses (issue #710). It applied `max_coord` and `max_pixels` and then
  nothing else, so a 36-byte raster decoded clean under a 35-byte ceiling and
  `.v` was the one container out of ten where setting the budget bought a
  caller nothing.

  **`.v` was never a decompression-bomb vector**, and that is worth saying
  because the obvious reading is wrong. The reader refuses a header promising
  more pixel data than the file physically holds, so the allocation was already
  bounded by the input length, and no crafted small file ever got past it. What
  was missing was the contract, in two visible ways. `Raster::new`'s 8 GiB
  construction budget was the only ceiling in force, fifteen times the 512 MiB
  decode default. And the two decode entry points disagreed about the same run
  of bytes: `decode_file_with_limits` spends the budget on the bounded
  whole-file read, `decode_bytes_with_limits` has no file to spend it on.
  Measured before the change:

  ```text
  bytes 4x4 budget=47 (price 48) -> Ok((4, 4))
  file  4x4 budget=47 (price 48) -> Err(AllocLimitExceeded {
      what: "image file body", needed_bytes: 112, max_alloc_bytes: 47 })
  ```

  **What changes for a caller.** Only `decode_bytes_with_limits` and
  `decode_bytes`, and only on a `.v` whose pixel body is over the budget. The
  file entry points cannot change: a `.v` file is always its 64-byte header
  plus the body plus any trailer, so a budget under the body's price is under
  the file's length too and the whole-file read refuses first. On the in-memory
  path a `.v` body over `max_alloc_bytes` now comes back as
  `SourceError::AllocLimitExceeded { what: ".v pixel buffer", .. }` with the
  declared geometry attached, where it used to decode. At the 512 MiB default
  that is a `.v` over half a gigabyte handed to the crate as bytes.

- `affine`, `mapim` and any `resize` above 1.0 with a bicubic upsize kernel are
  now byte-identical to `vips affine --interpolate bicubic` on a `uchar` raster
  with no alpha band (issue #704). `vips_interpolate_bicubic_interpolate` sends
  that carrier to `bicubic_unsigned_int_tab`, which reads
  `vips_bicubic_matrixi` (the Catmull-Rom coefficients truncated to 12-bit
  fixed point) and accumulates as integers a row at a time, closing each row
  and the column combine with `unsigned_fixed_round`. This module evaluated the coefficients in
  `f64` at the grid offset #668 put them on, which is the last systematic
  divergence on that path.

  **This is deliberately less accurate, and that is the trade.** Against
  Catmull-Rom evaluated at the true sub-pixel offset in exact rational
  arithmetic, over 17814 interior samples of random `uchar` images, the mean
  absolute error goes from 0.4371 LSB to 0.4798 and the worst case stays at
  1 LSB. Some samples move the other way: vips is the closer of the two on
  1355 of those 17814. The error both spellings already share from #668's
  1/64 offset grid is 0.44 LSB, ten times the difference this makes.

  What it buys is a gate that can see a regression. The bicubic allowance in
  `affine_interpolators_match_libvips_oracle` goes from 30 bytes at delta 1 to
  **zero**, joining `nohalo` and `lbb`, so a future 1-LSB drift on this path
  goes red instead of landing inside a tolerance. That is the failure #668
  itself documented: a false comment plus a tolerance wide enough to absorb it
  is how a 2.3-magnitude divergence survived.

  It is one carrier, not "the integer carriers". `USHORT` and `SHORT` take
  `bicubic_unsigned_int32_tab`, which reads the `double` table, and an alpha
  band routes through a premultiply into FLOAT first, so neither ever sees the
  fixed point. Three tests pin those carriers so the new path cannot spread.

- `affine`, `mapim` and `resize` are now byte-identical to
  `vips affine --interpolate bicubic` on a **float** raster too, and on any
  raster with an alpha band (issue #705). `bicubic_float<T>` sums each of the
  four rows through `cubic_float<T>` and combines them through `cubic_float<T>`
  again, and that helper returns `T`. Its arithmetic is `double` either way, so
  with `T = float` all five sums are computed in `f64` and narrowed to `f32` on
  the way out. This module accumulated in `f64` and narrowed once at the store.

  The issue asked for the accumulation *order*, and that turned out to be a red
  herring worth exactly zero bits: flat 16-term `f64` and row-then-column `f64`
  are bit-identical, 0 of 1764 samples apart on a random 24x24, and both miss
  the binary by the same 1.5259e-05 in the same 356 samples. Adding the per-row
  narrowing takes that to 0 of 1764.

  An alpha band comes along because `vips_affine_build` premultiplies into a
  FLOAT image before it resamples, so an `Rgba16` raster takes the narrowing as
  well. That is worth about 3 samples in 480 on real data, always on a rounding
  boundary, and an `Rgba8` raster cannot see it at all because an 8-bit quantum
  swallows an `f32` ulp whole.

  Nothing else moves: the 16- and 32-bit integer carriers reach
  `bicubic_float<double>`, which narrows nothing, and `BILINEAR_FLOAT`, `lbb`
  and `nohalo` are one expression with a single narrowing at the store and were
  already bit-exact.

- Two more places where libvips quantises more coarsely than this module are
  now measured, pinned and **kept** (issues #732 and #733), and the rule that
  decided them, and that decided #704 the other way, is written into the module
  docs. Against the exact answer in rational arithmetic, on real `affine`
  output:

  | | this module | libvips | libvips closer |
  |---|---|---|---|
  | #704 bicubic coefficients, `uchar` | 0.4371 LSB | 0.4798 LSB | 1355 of 17814 |
  | #732 bicubic store, `ushort` | 0.0000 LSB | 0.4680 LSB | 0 of 1017 |
  | #733 bilinear weights, `uchar` | 0.0000 LSB | 0.0252 LSB | 0 of 1113 |
  | #733 bilinear weights, `ushort` | 0.0000 LSB | 6.2848 LSB | 0 of 1113 |

  #704 was a coin toss taken for parity. These two are not: this module is
  exact and libvips is not, on every sample. `bicubic_unsigned_int32_tab`
  truncates its `double` store, a one-directional bias of -0.499 LSB that
  darkens every resampled `ushort` image by half a level, and `BILINEAR_INT`
  builds its four weights as 12-bit fixed point, worth up to 26 of 65535.

  The pins are on a linear ramp, which both bilinear and Catmull-Rom reproduce
  exactly, so the right answer is closed form and the tests do not have to
  reimplement an interpolator to know it. Both directions are asserted, so the
  divergence can neither grow nor quietly vanish.

- `affine` and `mapim` convert the caller's `background` to the carrier once
  before they resample, the way `vips_affine_build` runs `vips__vector_to_ink`
  once before it embeds (issue #736). `vips_cast` clips and then truncates
  toward zero on an integer carrier and narrows on a float one, so every tap
  past the edge and every output pixel outside the transformed input is already
  a carrier value in vips; this module carried the raw `f64` into both.

  It was worth up to **75 of 255** on a byte carrier: `--background 400.9` is
  ink 255 in vips and 400.9 in a `f64` convolution, and the difference survives
  wherever the ink is weighted against real pixels. Measured over a 6x6
  constant with five interpolators and three carriers, the whole table is now 0
  differences except the two cells that belong to other issues (#732, #733) and
  two float samples in a degenerate constant-ramp fixture that land exactly on
  an `f32` rounding midpoint.

  Callers passing an in-range integral background see no change. A fractional
  one now truncates rather than rounding, and an out-of-range one clips, which
  is what vips does and what the docs claimed the module already did.

- The `resample` module docs said `Extend::White` diverges on an alpha raster
  because `vips_affine` "premultiplies into a float image before it paints that
  border", so `FILL_LINE(float, ...)` runs and the byte `memset` never does.
  That is not what happens (issue #692). `vips_affine_build` embeds **before**
  it premultiplies, so the ink is memset into the raster's own domain either
  way. What moves the value is that the premultiply pair does not cancel on that
  pixel: `vips_premultiply` takes a clipped alpha into its multiplier and
  `vips_unpremultiply` takes the raw one into its reciprocal, so a border pixel
  whose every band holds the same ink `E` comes back as `clip(E, 0, max_alpha)`.

  **The divergence stays**, and that is now a decision with numbers behind it
  rather than a to-do. The border follows whichever ceiling the premultiply
  bracket uses, and this module's is the depth's on an unsigned carrier
  (issue #664), so the two answers differ only where a tag's ceiling sits below
  its carrier's depth: three cells out of eleven measured, all of them a 16-bit
  raster wearing an 8-bit tag. Adopting vips' ceiling to close them costs the
  whole image, not the border: `vips affine` on a constant-25000 `ushort` RGBA
  tagged `srgb` returns **255 for every interior sample**, tagged `scrgb` it
  returns 1, and with alpha 65535 a colour of 25000 comes back as 97. Clipping
  only the border fill instead would fix the pure-ink pixel and leave every
  blended one wrong, because the two premultiplied spaces are scaled
  differently.

  Both halves are pinned now: the agreeing cells so the divergence is bounded
  to those three rather than assumed, and the interior round-trip so the price
  of the other reading is a number.

- `affine_interpolators_match_libvips_oracle` explained its 1-byte `bilinear`
  allowance as "a single `.5` rounding tie". It is not: `SWITCH_INTERPOLATE`
  sends `uchar` and `ushort` rasters to `BILINEAR_INT`, whose four weights are
  12-bit fixed point as well. Modelling that reproduces the binary exactly and
  modelling a tie does not. The comment now says so and issue #733 carries the
  measurement.

- `try_embed`, `try_gravity`, `try_insert` and `smartcrop`'s `Entropy` and
  `Attention` strategies return a new `ExtractError::FloatUnsupported` on a
  float raster instead of **panicking** out of a `Result` signature
  (issue #694). The enum is `#[non_exhaustive]`, so the variant is additive
  and this is not a breaking change.

  #667 made the panic easy to walk into rather than creating it. It put the
  float column of the white-ink table on the public `Extend::White` rustdoc, so
  a caller holding a float raster from an EXR, FITS or `.v` decode reads that
  the ink is `1.0` for `ScRgb`, calls `try_embed`, and gets a process-visible
  panic out of a signature that promised an `Err`. That doc now says the float
  column belongs to the resamplers.

  The issue names two entry points. It is four, plus two of `smartcrop`'s six
  strategies, and the split is not per operation, it is whether the operation
  copies whole pixels byte-wise or reads individual samples. `extract_area`,
  `crop`, `replicate`, `zoom`, `subsample` and `smartcrop`'s four pure-geometry
  strategies (`Centre`, `Low`, `High`, `All`) take a float raster unchanged and
  always did, so the guard is deliberately not at the `try_smartcrop` entry
  point: putting it there would break four working strategies to fix two.

  `insert` checks **both** inputs. The result takes the wider of the two
  depths, so a float `sub` under an unsigned `main` reaches the same sample
  copy. I found that by mutating the second check away and watching the tests
  stay green.

- `Raster::extract` carries its input's metadata, and so do the pyramid
  downscale and the padded-tile path, so every tile of an engine run keeps the
  interpretation, the resolution, the orientation and the attached fields
  (issue #740). `Raster::extract` is the crate's physical crop: `src/engine.rs`
  and `src/streaming.rs` call it per tile and per strip, and
  `Raster::extract_area` is built on it and was the only one of the two that
  carried, since #690.

  It is not cosmetic, and it is only visible on the float carriers. #664 makes
  the premultiply bracket take its alpha ceiling from the interpretation on
  float and from the storage depth on unsigned, so a float raster that lost its
  tag brackets against 255 rather than 1.0. A 32x32 `RgbaF32` tagged `ScRgb`,
  cropped 16x16 through each method and then `resize(0.5)`, differs in **98 of
  1024 bytes**, and an explicitly `Srgb`-retagged copy of the same pixels
  differs by exactly the same 98, so the loss is precisely equivalent to a
  retag. The same fixture as `Rgba8` differs in **0 of 256**, which is the trap:
  measuring this on the obvious 8-bit carrier reports no effect.

  Three more sites had to carry for the engine to keep it end to end:
  `resize::downscale_half` and `downscale_to`, which build every pyramid level
  below the first, and the three padded-tile constructions in
  `engine::extract_tile`, which build a tile from a fresh background buffer.
  Without those, only the top two levels of a pyramid carried anything. vips
  agrees: `shrink`, `reduce` and `resize` all hand the whole block on, and none
  of them rescales the resolution with the pixel grid.

  **A correction to the issue.** It says a pyramid of a *float* scRGB source
  through the region entry point would not match a whole-image one. That is not
  reachable: the engine refuses a float source outright with
  `RasterError::FloatUnsupported { op: "downscale_half" }`, so the pixel
  divergence above is a public-API consequence and not a pyramid one. What the
  pyramid lost was the metadata, on every tile.

  The origin offset is **carried** here, not stamped. `extract_area` still
  stamps `(-left, -top)` to match `vips_extract_area` (#690), and `extract` is
  not that operation: it is the physical crop, vips has no method it
  corresponds to, and a pyramid tile is not a crop of a larger image in the
  sense `Xoffset` means. Stamping there would have put a non-zero origin into
  every tile header on an analogy rather than a measurement.

  The cost is one bounded copy of the attached fields per crop, per downscale
  and per padded tile, which for an ICC profile is a real allocation that was
  not there before. Measured across four image sizes, it is **O(tiles), not
  O(pixels)**: 3.22 profile copies per tile at 32x32 falling to 2.04 at
  256x256, while the pixel count grows 64x. At a realistic 256px tile a
  1024x1024 run makes 78 copies of a 3144-byte profile, about 4% of the bytes of
  a single tile buffer.

- `Raster::try_join`'s float guard and its documentation say what they are for
  (issue #730). The comment claimed the placement path underneath panics on
  4-byte samples, which stopped being true when #694 moved that guard into
  `try_insert`. The guard stays, because without it a float input surfaces as
  `ConversionError::Extract(ExtractError::FloatUnsupported { op: "insert" })`,
  naming an operation the caller did not call; with it they get
  `ConversionError::FloatUnsupported { op: "join" }`. It runs before the
  delegation, so `try_insert`'s refusal is unreachable from `join`.

  `try_join`'s rustdoc lists the variants delegated from `try_insert`, including
  ones that are not reachable, because "a `#[non_exhaustive]` match should expect
  them". `ExtractError::FloatUnsupported` was missing from that list by the
  module's own rule, and is now in it.

  `try_arrayjoin`'s guard is **not** the same animal, and its comment used to say
  it was: `arrayjoin` blits its cells with `read_flat` / `write_flat` itself
  rather than delegating, so nothing underneath it would catch a float and
  removing that guard restores a panic rather than changing an error type.

- An attached ICC profile is dropped when the interpretation is retagged to a
  space it cannot describe, matching vips (issue #720). `try_colourspace(Bw)`
  used to hand back a one-band grey raster with a three-channel RGB profile
  still attached, and the next `icc_transform` read that profile as if it
  described the samples.

  Measured against the pinned vips 8.18.6 on three **real** profiles, sRGB
  (3144 bytes), Generic Gray (2020) and Generic CMYK (55280), against every
  interpretation. The rule is the band count the new tag implies versus the
  profile's own colour space: `b-w` and `grey16` imply one, `cmyk` four, and
  everything else three. Swapping the profile swaps which targets lose it,
  which is what makes it a rule rather than a list of unlucky interpretations.

  It reads the **tag** and not the image. `vips bandmean` and
  `vips extract_band 0` both take a three-band `scrgb` raster to one band,
  leave the tag alone, and keep the three-channel profile, so an
  implementation comparing the profile against `format().channels()` would be
  wrong.

  Setting the interpretation through `Raster::set_field` still keeps the
  profile, and that split is vips's rather than a gap:
  `vipsedit --interpretation b-w` keeps it and `vips copy --interpretation b-w`
  drops it. A header write describes what the file already holds, so
  revalidating there would drop a profile the file legitimately carries; the
  decoders assign the tag directly for the same reason.

  A profile this build cannot read is kept: the colour space lives at bytes
  16..20 of the ICC header, and a blob too short to hold one, or carrying a
  signature this build does not know, has no verdict. Dropping an attachment
  because the parser could not reach one is worse than keeping one that may
  not apply, and it is the same call `imageio` makes for `.v` trailer values it
  cannot interpret (#565).

  `invfft`, `invfft_real` and `freqmult` still drop the profile through an
  explicit call rather than through the general rule, and that is now written
  down with its reason: libviprs tags them `None` where vips tags them `B_W`,
  so the rule looks at `Multiband` (three channels) and keeps what vips drops.

- The operations that reposition an image stamp the origin offset instead of
  carrying the input's, matching vips (issue #721). `fliphor`, `flipver`,
  `rot`, `wrap`, `autorot`, `conv`, `convsep`, `compass`, `gaussblur`, `sobel`,
  `scharr`, `prewitt` and `canny` all reported the input's `xoffset` / `yoffset`
  where vips reports a value derived from the transform. `Raster::xoffset` and
  `Raster::yoffset` are public and both go into the `.v` header, so a pipeline
  that flipped and saved recorded an origin saying the image was where it had
  been before the flip.

  #706 found the first instance of this split in the other direction, where
  `extract_area` and `crop` stamp `(-left, -top)` and the six other extract ops
  carry.

  Measured against the pinned vips 8.18.6 at three image shapes per operation,
  and for the convolving ones at nine mask shapes as well:

  | op | rule |
  |---|---|
  | `fliphor` | `(width, 0)` |
  | `flipver` | `(0, height)` |
  | `rot` D90 / D180 / D270 | `(out width, 0)` / `(width, height)` / `(0, out height)` |
  | `wrap` | `(w - w/2, h - h/2)` |
  | `conv` | `(-(mask width / 2), -(mask height / 2))` |
  | `convsep`, `compass`, `gaussblur` | the same rule, inherited |
  | `sobel`, `scharr`, `prewitt` | `(-1, -1)` from the 3x3 gradient mask |
  | `canny` | `(-1, -1)` from the 2x2 gradient mask, at every sigma |
  | `autorot` | whichever transform it finishes on |

  None of them reads the input's offsets: the same sweep from a source at
  `0 / 0` gives byte-identical numbers, and `rot45` at all seven angles, `grid`,
  `cast`, `gamma`, `join`, `arrayjoin`, `fwfft`, `colourspace`, `composite2`,
  `spcor`, `fastcor` and every op in `src/bands.rs` still hand the input's
  offsets straight back through the same `.v` writer. That last list is the
  positive control, and it is a test rather than a remark.

  **`convsep` is the cell that says what the rule is.** A 3-wide, 1-tall mask
  stamps `0 / -1`, not the `-1 / 0` the mask itself implies, because `convsep`
  finishes on the mask's 90-degree rotation. So there is one rule, `conv`'s, and
  `convsep`, `compass` and `gaussblur` inherit it by composition rather than
  each carrying a copy. `canny` is the counterexample that keeps that honest:
  its offset follows its 2x2 gradient and not its blur, so at sigma 3 it reports
  `-1 / -1` where `gaussblur` alone reports `0 / -5`.

  **`autorot` at orientation 4 is the one cell composition gets wrong.**
  `vips_autorot` reaches it as a 180-degree rotation followed by a horizontal
  flip and stamps the flip's `(width, 0)`; libviprs does the same pixels in one
  vertical flip, whose own rule is `(0, height)`. The offset is corrected there
  rather than paying for a second pass over the image to make the composition
  match.

- Every operation in `src/bands.rs` carries the input's metadata onto its
  result: `bandjoin`, `bandjoin_const`, `bandjoin_vec`, `bandfold`,
  `bandunfold`, `bandmean`, `bandrank`, `bandand`, `bandor`, `bandeor`,
  `extract_band` and `extract_bands` all used to finish on a bare
  `Raster::new` and hand back `RasterMeta::default()` with an empty field map
  (issue #727). That is the last module in the crate with the defect, after
  #717 and #719.

  Measured against the pinned vips 8.18.6 from an 8x8 `rgb` source carrying
  `xres 5`, `yres 7`, `xoffset 11`, `yoffset 13`, `orientation 6`, an attached
  string and a real 3144-byte sRGB ICC profile. All twelve calls report the
  whole lot back.

  Two cells needed measuring rather than assuming. `bandfold` and `bandunfold`
  reshape the pixel grid and do **not** rescale the resolution: 8x8 3-band
  folds to 1x8 24-band and still reports `xres 5 yres 7`, and unfolds to 24x8
  1-band reporting the same, which is the shape `zoom` and `subsample` had in
  #690. And nothing in this module stamps the origin offset, so all twelve
  report `11 / 13` straight through, unlike `flip`, `rot`, `wrap` and the
  convolving ops (#721).

  `bandjoin` and `bandrank` take more than one input and follow the union rule
  #718 established: the header block comes from the first input alone and the
  attached fields are the union of every input, the first winning a name they
  share. `bandjoin` is measured both ways round, and reversing the arguments
  flips the header block and the shared name while the ICC profile still
  crosses from whichever input has one. `bandrank` is measured over three
  sources, so the union is not a two-way merge in disguise.

- `conv`, `convsep`, `compass`, `gaussblur`, `spcor` and `fastcor` carry the
  input's metadata onto their results, where all six used to hand back a raster
  built from `RasterMeta::default()` and an empty field map (issue #719). They
  lost the interpretation, the resolution, the offsets and the orientation as
  well as every attachment, which is a step worse than the sites #717 fixed.
  `try_sobel` named the six in a comment and nothing tracked it.

  Measured against the pinned vips 8.18.6 from an 8x8 `rgb` source carrying
  `xres 5`, `yres 7`, `orientation 6`, an attached string and a real 3144-byte
  sRGB ICC profile: `conv` at 3x3 and 5x5, `convsep` at 1x3, `compass` at 3x3
  and `gaussblur` at sigma 1 and 3 all report the tag, the resolution, the
  orientation, the string and the 3144 bytes back. `spcor` and `fastcor` want a
  one-band input, so those two were measured on a `b-w` source carrying a real
  2020-byte grey profile and hand all of it on as well. The profile has to match
  the tag there, because a three-channel profile under a `b-w` tag is removed by
  a rule about the retag rather than about these ops (issue #720).

  `sharpen` is **not** one of the six and does not change here. It blurs through
  `convsep` on a LabS intermediate, so it looks like it should inherit this, but
  its output metadata comes from the `colourspace` on the way back, which issue
  #717 already carries. I had that the wrong way round until the mutation sweep
  said so, and there is a test that says which change it belongs to.

  The origin offsets are **not** fixed by this. `conv`, `convsep`, `compass` and
  `gaussblur` stamp a mask-relative origin (`-1 / -1` for a 3x3, `-2 / -2` for a
  5x5, `0 / -1` for a separable 1x3) that does not depend on the input's at all,
  and now that they carry, they carry the input's instead of stamping. That is
  issue #721, it is the same shape `flip`, `rot` and `wrap` have, and the test
  deliberately asserts nothing about the offsets so it does not pin behaviour
  this change leaves wrong.

- Every operation that builds a fresh raster carries its input's metadata onto
  it, not just the header block: the interpretation, the resolution, the
  offsets and the orientation as before, and now the ICC profile, the EXIF blob
  and every attached field with them (issue #717). `cast`, `gamma`,
  `falsecolour`, `addalpha`, `arrayjoin`, `join`, `fliphor`, `flipver`, `rot`,
  `rot45`, `grid`, `wrap`, `fwfft`, `invfft`, `invfft_real` and `freqmult` all
  used to copy `RasterMeta` and leave the field map behind, so a profile that
  survived a load went missing the moment you cast the depth.

  There were eighteen open-coded carries in `src/`, eleven of which wrote only
  the first of the two lines. They now go through one `Raster::carry_meta_from`,
  and #690's private `carry_extract_meta` folds into it. The name takes
  `&mut self` (`out.carry_meta_from(src)`) because it reads in the direction the
  data moves and works on a result a helper already built, where a returning
  form puts the construction inside the carry's own argument list.

  Measured against the pinned vips 8.18.6 across nineteen operations, from an
  8x8 `rgb` source carrying `xres 5`, `yres 7`, `xoffset 11`, `yoffset 13`,
  `orientation 6`, a `VipsRefString` and a real 3144-byte sRGB ICC profile. The
  tag is `rgb` rather than `scrgb` on purpose: `vips gamma` on an `scrgb` or
  `rgb16` source hands back `srgb` because it retags off the output's sample
  format, and pinning the carry against a source that trips an unrelated retag
  rule would measure the wrong thing.

  Two cells are not a wholesale carry.

  `invfft`, `invfft --real` and `freqmult` **drop the ICC profile** and keep
  every other attachment. It is the profile specifically rather than blobs in
  general: a second plain 48-byte `VipsBlob` attached alongside survives all
  three. The cause is the retag those three do, not the transform:
  `vips copy in.v out.v --interpretation b-w` removes the same profile, and
  sweeping every interpretation shows the rule is a band-count match against
  the profile's own colour space (a 3-channel profile is removed by `b-w`,
  `grey16` and `cmyk` and kept by the rest; a 1-channel one is kept by `b-w`
  and `grey16` and removed by `srgb` and `cmyk`). The general rule is issue
  #720; these three measured cells are handled where they happen.

  `new_from_image` carries the header block **without** the fields, which is
  what its doc already claimed and is now measured rather than asserted. There
  is no CLI for `vips_image_new_from_image`, so I called it against the same
  8.18.6 through `ctypes` on `libvips.42.dylib`. It also drops the
  **orientation**, which libviprs was carrying: vips holds orientation as an
  attached field, libviprs holds it in `RasterMeta`, so it used to ride along
  with the header block and a constant image arrived claiming the source's
  rotation.

- `Raster::try_insert` carries the metadata, where it used to hand back a
  raster with none of it, and `join` and `arrayjoin` take the same rule (issue
  #718). It was written down as a known gap in `src/extract.rs`'s module doc
  and in this file, and tracked by nothing.

  Two rules, both measured on vips 8.18.6 from two sources chosen to disagree
  on every field. The header block comes from `main` alone: an scRGB `sub`
  under an sRGB `main` reports sRGB, and the resolution, the offsets and the
  orientation are all `main`'s. The attached fields are the **union** of both,
  with `main` winning a name they share, so a profile only `sub` carries still
  reaches the output. I ran it in both directions rather than reading one cell.

  `vips join`, `vips arrayjoin` and `vips bandjoin` follow the same rule, so
  `join` and `arrayjoin` merge here too and `out.fields = self.fields.clone()`
  would have been wrong for both. `bandjoin` lives in `src/bands.rs` and is not
  in this change.

  The merge is a new `MetadataFields::merge_under` in `imageio`. Values this
  build cannot interpret merge on the same terms, so a `.v` trailer field an
  older build wrote still travels through an insert.

- Every operation in `src/extract.rs` carries its input's metadata through to
  its result: `extract_area`, `crop`, `embed`, `gravity`, `replicate`, `zoom`,
  `subsample` and `smartcrop` all keep the interpretation, the resolution, the
  orientation and every attached field, where each of them used to hand back a
  raster rebuilt from a default header block and an empty field map (issue
  #690). An ICC profile, an EXIF blob and the colour tag survived a load and
  then went missing the moment you cropped.

  It turned load-bearing with #667, which makes `Extend::White` ink from the
  interpretation. `embed(.., White)` painted the right ink and then handed back
  a raster that no longer said what it was, so embedding that result a second
  time inked it differently: an scRGB source came back 1, and its own output
  came back 255.

  The origin offset is the one field the operations disagree on, so it is not a
  verbatim carry. `vips_extract_area` writes `Xoffset = -left` and
  `Yoffset = -top` and throws the source's away, while the placement and tiling
  ops leave the source's alone, and `smartcrop` inherits the crop rule by being
  `extract_area` underneath. Measured on the pinned vips 8.18.6 by sweeping
  `left` over 0/1/3/4 against `top` over 0/2/5, and `embed`'s `x` over 0/2/-2
  against `y` over 0/3/-3, rather than by reading one cell.

  `zoom` and `subsample` do **not** rescale the resolution with the pixel grid,
  which is the part worth measuring rather than assuming: `zoom` by 2x3 on
  `xres=5 yres=7` reports 5 and 7 back, not 10 and 21.

  `Raster::try_insert` still drops the metadata and is deliberately not in this
  change. Its rule is a two-input one and a different shape: the header block
  comes from `main` alone while the attached fields are the union of both with
  `main` winning a shared name, and carrying that union needs a merge on
  `MetadataFields`, which lives in `imageio`. Issue #718 does that.

- `Raster::try_sharpen` and `Raster::try_canny`'s float arm no longer abort the
  process when an allocation fails, and there is a new
  `Raster::try_f32_samples` for the widening they sit on (issue #627).

  `Raster::f32_samples` is built on `.collect()`, and a `.collect()` sized from
  an exact-size iterator allocates through `handle_alloc_error`, which ends the
  process rather than returning. Nothing catches that, so both entry points
  carried an unavoidable process exit however their signatures read. #575 had
  taken the other nine convolution entry points abort-free and these two could
  not follow, because the abort was not in `convolution.rs` at all.

  `try_f32_samples` returns `Result<Vec<f32>, RasterError>`, reserving with
  `try_reserve_exact` and reporting `RasterError::AllocationFailed`. Reach for
  it wherever an allocation failure should arrive as a value. `f32_samples`
  keeps its signature and its meaning, so no existing call has to change:
  `None` still means only "not a float format". It now delegates to the
  fallible form and **panics** rather than aborting if the widening fails,
  which at least unwinds and can be caught.

  `try_sharpen` also stopped cloning: the widened samples are written back in
  place, and the LabS raster is moved into the result instead of copied, so two
  image-sized allocations are gone rather than made fallible. Its three
  remaining scratch planes go through the fallible reservation the rest of the
  module uses. With #672 and #685 having done the same for the LabS round
  trip's own buffers, no image-sized allocation on either entry point's path
  is infallible any more. What is left is smaller than an image and stays out
  of scope: the `fields.clone()` that carries an input's attachments onto each
  result, an embedded ICC profile among them, and the mask, table and per-row
  buffers the mask generator and the convolution scan build.

- The six decoders that price a frame buffer from declared geometry (GIF,
  Radiance, FITS, OpenEXR, JPEG XL and the TIFF page reader) do it with one
  shared, saturating `width * height * bands * sample_bytes` and hand the answer
  to one shared comparison, instead of five near-copies of the same arithmetic
  that did not agree on what to do when the product overflows (issue #632). #612
  shipped that comparison as `DecodeLimits::check_alloc` in the same batch that
  added the FITS, OpenEXR and JPEG XL loaders, and none of the three used it,
  because all three were written in parallel against a `main` that did not have
  it yet. WebP still does neither half and is deliberately left alone: it prices
  off the decoder's own `output_buffer_size()` rather than a declared-geometry
  product and reports `SourceError::Decode` carrying an `image` `LimitError`, so
  nothing in the shared pair fits it.

  The one that actually diverged is JPEG XL. It saturated the first three
  multiplicands in `usize` and only then widened, so on a 32-bit target the
  sample count pins at `u32::MAX` before the sample size is applied, and no
  frame can be priced above `u32::MAX * sample_bytes`, about 16 GiB, however
  large the header says it is. Reaching that wants `max_pixels` above 2^32 and
  `max_alloc_bytes` above ~8.6 GB, both far past their defaults, on a target
  with a 4 GiB address space, so no such decode was ever going to succeed: what
  differed is which typed refusal came back, the budget's or the allocator's. On
  a 64-bit build `usize` is `u64` and all five spellings agree to the byte, so
  nothing moves for anyone on x86_64 or aarch64... it was a latent divergence
  rather than a live one, and it is the exact hazard `Raster::buffer_len`
  already documents and guards with `checked_mul` two functions further up.

  GIF and Radiance were the other two shapes, both a plain `*` with no
  saturation at all. Neither can overflow today, but only because a GIF states
  its logical screen in `u16` and `parse_resolution` bounds a `.hdr` axis below
  `DEFAULT_MAX_COORD` before `DecodeLimits` is consulted. Neither guarantee is
  written anywhere near the expression that leans on it, and the three codecs
  that copied the shape do not have one: their axes are `u32` and both ceilings
  above them are caller-settable, which is what turned a safe idiom into an
  unsafe one on the way across.

  The typed per-format variants stay. `FitsError::AllocLimitExceeded`,
  `ExrError::AllocLimitExceeded`, `JxlError::AllocLimitExceeded`,
  `GifError::AllocLimitExceeded` and `RadianceError::AllocLimitExceeded` are all
  still what a caller sees, because collapsing them onto
  `SourceError::AllocLimitExceeded` is a breaking change to five public enums;
  #632 deferred it and issue #686 carries it for 0.5.0.

  **#686 landed inside this same release, so those five variants are gone**
  and the `### Breaking` entry near the top of `Unreleased` is what a caller
  sees today (issue #950). The paragraph is left standing as what #632 shipped
  rather than rewritten, the way the #501 entry does the same thing: the
  sentence deferring the collapse is why the migration note further up exists,
  and deleting it would leave that note looking unprompted.

  They are built from the
  budget's answer rather than retagged off its error, through the new
  `DecodeLimits::exceeds_alloc_budget`: `check_alloc`'s `what` label is only
  ever observable through a decoder that propagates the `SourceError` whole,
  which is the file-body read and the TIFF page reader, so the five formats that
  rebuild the message were constructing a label nobody could see.

  A saturated price is now refused whatever the budget says. `check_alloc` was a
  plain `needed > max_alloc_bytes`, which is false when both sides are
  `u64::MAX`, and `with_max_alloc_bytes(u64::MAX)` is the idiomatic spelling of
  "no limit" against a public unclamped field. So the one value saturation
  produces was the one value that budget waved through, and OpenEXR would then
  have sized its buffer from a plain `usize` product of the same untrusted
  geometry. `u64::MAX` is a sentinel meaning "this did not fit a `u64`", not a
  price, and the comparison treats it as one. The arm costs exactly one
  accepted value, and that value is 16 EiB.

  GIF, OpenEXR and Radiance also size their output buffers through
  `raster::buffer_len` rather than a bare `usize` multiply. Clearing the budget
  says the byte count fits a `u64`, which on a 32-bit target is not the same as
  fitting the address space: a caller who raises `max_alloc_bytes` past 4 GiB
  clears the check and then wraps the product two lines lower, in release. Same
  defect as the price, one line down, and it now answers
  `RasterError::SizeOverflow` on both widths. JPEG XL's sample count moves the
  same way, which also retires a comment claiming the pre-check made a `usize`
  chain safe; it only does so while `max_alloc_bytes <= usize::MAX`, and nothing
  enforces that.

  Two of the existing budget tests could not fail for the reason they claimed.
  The TIFF one decoded a 64x64 **gray8** page, where the band count and the
  sample depth are both 1, so it priced the same whether or not the check saw
  them, and that check is the only one of the three ceilings that can see them
  at all. The JPEG XL one had the same hole on the sample size, with a 512x512
  `Rgb8` frame. Both now carry a second case on a wider carrier (a 64x64 RGBA
  16-bit TIFF page at 32768 bytes, a 256x256 `Rgb16` JPEG XL frame at 393216)
  where dropping either multiplicand changes the answer. Every format also
  pins the budget at exactly the byte its geometry costs and one byte below it,
  which is what fixes the comparison at `>` rather than `>=`, and the overflow
  boundary itself is pinned once on the shared price rather than three times in
  three dialects. The sentinel gets its own boundary test, offering a saturated
  price to a `u64::MAX` budget and pinning both the refusal and the one value
  below it that is still accepted.

- `try_premultiply` and `try_unpremultiply` handle float rasters instead of
  panicking on them (issue #631). They used to fall into `depth_max`'s "the
  arithmetic operations do not support float rasters yet" panic from inside
  the fallible form, which is the one thing a `try_` method is not allowed to
  do, and the panicking twins then panicked with a reason that had nothing to
  do with their own contract.

  The panic was always reachable, but this release made it easy: OpenEXR and
  FITS both hand back float pixel data straight out of a file, so loading an
  EXR and calling a premultiply helper now hits it on ordinary input rather
  than on a raster you built on purpose.

  I implemented the float carriers rather than refusing them with a typed
  error, because there was nothing left to guess at. libvips defines both ops
  on float and this build runs them, `unpremultiply_factor` already carried
  the dead-zone and alpha-clip rules from #611, and the resize path has been
  doing the same arithmetic internally since #604. All of it checks against
  the binary, so I pinned it there rather than inventing a refusal.

  Three things about the float arm are worth knowing. Its `max_alpha` comes
  from the raster's `Interpretation` and not from the sample depth, the way
  `vips_interpretation_max_alpha` supplies it, so an scRGB raster (what an RGB
  OpenEXR load is tagged) divides by `1.0` where an untagged one divides by
  `255` and an `Rgb16`-tagged one by `65535`. Get that wrong and an EXR's 0..1
  samples premultiply to roughly black. The arithmetic runs in `f32` rather
  than `f64`, because the C macros land the multiplier in a `float` before the
  colour multiply, so the result rounds twice: `(100, 100, 100, 0.5)` comes
  out `0.19607845` through the float intermediate and `0.19607843` without it.
  And NaN and the infinities propagate the way `VIPS_CLIP`'s plain ternaries
  make them, so a NaN alpha gives a NaN pixel instead of being quietly
  rewritten.

  Both ops keep the input format, so an unsigned raster still comes back
  unsigned, rounded and saturated, and the arithmetic on that path is
  untouched. vips itself always writes `FLOAT` output here, and that
  divergence is unchanged and now written down on both methods.

  One thing on the unsigned path *did* change, and it is worth stating rather
  than filing under "nothing": both ops now copy the input's interpretation
  onto the output. An `Rgba16` explicitly tagged `Srgb` used to come back
  resolving to `Rgb16`, because the result was left untagged and a 4-band
  16-bit buffer resolves to the genuine 16-bit space. It comes back `Srgb`
  now. That is the correct answer and it is what vips does: measured on
  8.18.6, `vips premultiply` and `vips unpremultiply` both hand a `1x1 ushort,
  4 bands, srgb` input straight back as `srgb`, and a `multiband` one as
  `multiband`, because `vips_premultiply` copies the header. The tag matters
  downstream, since `composite2` keys its 0..255 against 0..65535 scale on the
  resolved interpretation, so this is a behaviour change rather than
  bookkeeping.

- `try_colourspace` no longer aborts the process when it cannot allocate its
  output, so both ends of the LabS round trip `try_sharpen` opens and closes
  report the failure instead of taking the process down with them (issue #672).
  There is a new `ColourError::Raster` variant carrying the `RasterError` that
  says why.

  Every colour result is one image-sized `Vec<u8>`, and every one of them was a
  plain `vec![0u8; ..]`. An over-capacity request there reaches
  `handle_alloc_error`, which ends the process instead of returning, and no `?`
  catches an abort. So `try_colourspace` handed back a `Result` that did not
  cover the failure a caller most reasonably assumes it covers, and
  `try_sharpen` inherited that however its own signature read: it converts to
  LabS on the way in and back on the way out, so both ends of it were the same
  abort. #627 is the same problem one module over, in the `raster.rs` widening,
  and it descoped this round trip on purpose, because the abort was not in
  `convolution.rs` or `raster.rs` at all.

  Both image-sized sites now reserve through `Vec::try_reserve_exact` and
  report `RasterError::AllocationFailed`: the conversion buffer the
  `try_colourspace` loop writes samples into, and the quantisation buffer the
  colour-difference and ICC arms finish through. `ColourError` is
  `#[non_exhaustive]`, so the new variant is additive and a downstream match
  with the wildcard arm the attribute asks for keeps compiling. The panicking
  twins, `colourspace`, `de76`, `icc_import` and the rest, keep panicking on
  it, which is what they do with every other `ColourError` and which at least
  unwinds where the abort did not.

  The wrap that follows the allocation moved to the op-output constructor at
  the same time, so a legal widening conversion is no longer rejected for
  exceeding the 8 GiB construction budget. `Srgb -> Lab` turns 8-bit bands into
  `f32`, a 4x, and an input at the budget ceiling produced an output over it;
  `Raster::new` refused that and the `.expect` around it turned the refusal
  into a panic out of a `try_` form. An op output derives from an input that
  was budget-checked at its own construction, which is the whole reason
  `Raster::from_op_output` exists (issue #279).

  The remaining infallible allocations in `colour.rs` are the `Vec<f64>` sample
  staging on the colour-difference path and the ICC fallback buffers. None of
  them is on the `try_colourspace` route, and each needs its own way to be
  driven honestly, so they went to issue #685 rather than being converted here
  on the assumption that they are reachable. They are converted in this same
  release, in the entry below.

  **This does not make `try_sharpen` abort-free**, and the claim is deliberately
  narrower than that. Its own body still widens through `Raster::f32_samples`
  and still keeps five image-sized `vec![]` and `clone` scratch buffers of its
  own, so an allocation failure in any of those ends the process before it can
  be reported. That set is issue #627's, PR #669 is open against it, and
  `try_sharpen`'s `# Errors` now names the five sites so a caller reading the
  API docs gets the same answer. What changed here is only the two `colour.rs`
  allocations the round trip reaches, which is all #672 was ever about.

- The fourteen image-sized buffers the colour-difference and ICC paths allocate
  are now reserved fallibly, so `try_de76`, `try_de00`, `try_de00_sharma`,
  `try_de_cmc`, `try_icc_import_with`, `try_icc_export_with` and
  `try_icc_transform` report a host that cannot serve one of them as
  `ColourError::Raster` instead of aborting the process (issue #685). No new
  public error variant: this reports through the one #672 added.

  **This does not make the ICC paths abort-free**, and the claim is deliberately
  the fourteen sites rather than the call. On a LUT profile both directions hand
  the pixels to a moxcms transform, and three katana stages inside it size
  intermediates from the image and allocate them with a plain `vec![]`
  (`conversions/katana/md3x3.rs`, `md4x3.rs` and `md_nx3.rs` in 0.8.1), so that
  route still reaches `handle_alloc_error`. moxcms is a required dependency with
  `any_to_any` on, and `any_to_any` is exactly what turns the katana engine on,
  so this is the default build and not a corner. The fallible spelling already
  exists upstream, a `try_vec!` over `try_reserve_exact` returning
  `CmsError::OutOfMemory`, and those three stages just do not use it; issue #693
  tracks the fix there. The matrix-shaper and grey-TRC routes evaluate in this
  crate and never reach any of it, and the module docs now carry the same
  boundary so the API and the CHANGELOG say one thing.

  #678 made `try_colourspace`'s output fallible and deliberately converted only
  the sites on that route. Fourteen image-sized allocations were left over
  everywhere else in `colour.rs`, spelled `Vec::with_capacity`, `vec![0.0; ..]`,
  `collect()` and `clone()`, and every one of them reaches `handle_alloc_error`
  on a request the host cannot serve, which no `?` catches. The largest is the
  colour-difference plane at an `f64` a sample, so a dE asked for more memory
  than either of the two Lab conversions ahead of it and asked for it
  infallibly... the `try_` form's `Result` covered the small allocations and not
  the big one. The ICC paths carry four or five each: the normalised device
  plane, the `Vec<[f64; 3]>` Lab staging on both directions, the `f64` sample
  buffer, the copy `try_icc_export_with` takes of an already-Lab input, and the
  two moxcms buffers each LUT-profile fallback fills.

  All fourteen now reserve through `Vec::try_reserve_exact` and report
  `RasterError::AllocationFailed`, via one `alloc_colour_plane` helper that
  prices a plane the way `Raster::new` prices a buffer, so a geometry whose
  element count does not fit a `usize` comes back as `SizeOverflow` on a 32-bit
  target instead of a wrapped product. The copy goes through
  `Raster::try_clone`, which exists for exactly this. The panicking twins keep
  panicking, as they do on every other `ColourError`.

  Reserving once and pushing is only abort-free while the reserve and the fill
  agree, and the four ICC conversions are the ones where they could drift: they
  size a plane from a `(width, height)` and fill it from a slice they were
  handed, which are two independent inputs. Each of the four now opens with a
  `debug_assert_eq!` tying the slice back to the geometry, because a `push` past
  the reservation grows through the infallible path on the largest buffers in
  the module and every allocation test would still pass, since those starve the
  reserve rather than filling it.

  Testing this is the whole difficulty and it is worth writing down, because a
  byte ceiling cannot reach any of it. Both dE operands convert to Lab first,
  and after #678 those conversions are themselves fallible, so any ceiling low
  enough to starve the difference plane returns from the first
  `try_colourspace` and the check goes green having never run the line it
  names. #678 hit the same wall on `try_sharpen` and answered it with a counter
  on the existing hook: wave the first `n` over-ceiling requests through, then
  refuse. That counter is what these tests use, so `spare` is the index of the
  site along the path and the byte count in the resulting error says which
  buffer it was. The fixtures carry an extra band on purpose, so that every
  site on a path has a size no neighbour can produce and an assertion cannot
  be satisfied by the wrong allocation.

  One pair cannot be separated that way. The export fallback's PCS buffer and
  its device buffer are both three-and-one-ink f32 over the same pixels, and
  the only device space the suite can build a profile for is RGB, so both are
  the same size. They are covered jointly by a check that counts the refusals
  the function offers up instead of sizing them, which is what notices if
  either site quietly goes back to an infallible `Vec::with_capacity`.

  The ceiling has a blind spot of its own, and it took the review to find it: it
  answers *before* `try_reserve_exact` runs, so every one of those site checks
  stays green with the reservation put back to an infallible `reserve_exact` and
  the copy back to `Clone::clone`. The whole change undone, 1562 lib tests
  passing. They pin the routing, which is worth having, and say nothing about
  the helper being fallible. Two checks say that directly now.
  `colour_plane_allocation_reports_failure_rather_than_aborting` asks
  `alloc_colour_plane` for a 512 PiB plane with no ceiling in play, so the
  refusal is the real allocator's and the infallible spelling aborts on it. The
  export's copy of an already-Lab input cannot be reached that way at any size a
  test can build, so `raster.rs` keeps a `cfg(test)` counter on
  `Raster::try_clone` and the export check counts the delegation instead of
  starving it.

  On the zeroing cost #672's entry records: twelve of the fourteen dodge it
  entirely, because they reserve and then push or copy and never touch a byte
  they do not write. The two moxcms buffers do pay it. `vec![0.0f32; n]` hits
  std's zero specialisation and lowers to `alloc_zeroed`, and reserve plus
  `resize` is a `malloc` and a full `memset`, so those two acquire the same
  34%-at-4-GiB regression `alloc_colour_output` documents, and the fill is dead
  in both, since the transform writes every element. Same follow-up (#460),
  same reason: std has no fallible zeroed `Vec` today.

- The ICC LUT routes hand the CMS bounded slices instead of the whole plane, so
  the buffer moxcms allocates for itself no longer follows the image size
  (issue #693). `try_icc_import_with`, `try_icc_export_with` and
  `try_icc_transform` drive `xf.transform` in 16384-pixel chunks, which caps a
  single moxcms intermediate at 192 KiB on any geometry and any device space.
  Measured on the 256-square LUT fixture the CMS asked for 786432 bytes before
  and 196608 after; on the 512-square one, 3145728 before and the same 196608
  after.

  **This still does not make the LUT routes abort-free**, and the difference
  matters. moxcms sizes the katana engine's intermediates from the slice it is
  handed and allocates them with a plain `vec![0f32; n]`
  (`conversions/katana/md3x3.rs:176`, `md4x3.rs:164`, `md_nx3.rs:160` and
  `md_pipeline.rs:90` in 0.8.1), so a request the host cannot serve still
  reaches `handle_alloc_error` and still ends the process. Nothing in this crate
  can change that: the fallible spelling is upstream's to adopt, a `try_vec!`
  over `try_reserve_exact` returning `CmsError::OutOfMemory` that
  `katana/rgb_xyz.rs:56` already uses and the `md*` stages do not. What changed
  is that the request is now a fixed 192 KiB rather than an attacker-chosen
  fraction of the address space, so an image big enough to exhaust the host
  fails at one of this crate's own fallible reservations, which report
  `ColourError::Raster`, rather than at moxcms's infallible one.

  `tests/icc_lut_alloc.rs` keeps that distinction on the record rather than
  letting the docs quietly widen past it. It drives the routes at two
  geometries under a `GlobalAlloc` that logs and can refuse, insists the largest
  *zeroed* request is the same number at both sizes and under the 512 KiB the
  module promises, then refuses that request too and asserts the child dies on
  SIGABRT with a `handle_alloc_error` message naming a size inside the bound.
  Zeroed is what separates the two kinds of allocation: every buffer this crate
  reserves arrives as a plain `alloc` through `try_reserve_exact`, and the four
  katana sites are `vec![0f32; n]`, which std lowers to `alloc_zeroed`. So the
  ceiling cannot answer ahead of the call it is aimed at, which is the trap the
  #685 tests fell into.

  Splitting the plane changes no sample. Every stage moxcms runs reads only the
  pixel it is writing (`conversions/katana/stages.rs:73`), and
  `chunking_the_cms_transform_reproduces_the_whole_plane_result` asserts the
  chunked buffer is bit-identical to one whole-plane call over a fused LUT
  profile, a katana LUT profile and a four-channel source layout, on a geometry
  that ends on a short chunk. The oracle captures are unchanged.

  `transform_in_chunks` refuses two sides that disagree on pixel count instead
  of asserting it. `zip` stops at the shorter one, so a mismatch would transform
  a prefix, leave the rest of the destination holding whatever it was reserved
  with, and return `Ok(())`. Both callers derive both planes from one
  `(width, height)` so it cannot happen today, which is why a `debug_assert!`
  was the wrong tool: nothing would ever exercise it, and the release build
  would have neither the assert nor an error.

  16384 is a cache choice, and the constant's doc now says which retunes are
  free and which are not. Anything from 43 to 43690 pixels is green; below that
  the intermediate stops clearing the test's zeroed logging floor, and above it
  the intermediate passes the 512 KiB bound this module advertises. Both ends
  are one named number, and a chunk outside the window now fails saying so
  rather than sending the reader upstream to bump a moxcms pin.

- `cargo +nightly miri test` gets past `tests/dependency_policy.rs` (issue #714).
  It used to die there on the first test that shells out, with `unsupported
  operation: can't call foreign function `fork``, and Miri ends the whole session
  on one unsupported operation rather than failing that one test. So the gate
  reported "Miri failed" having run none of the code it exists to check.

  Ten tests over three files now carry `#[cfg_attr(miri, ignore)]`: the five in
  `tests/dependency_policy.rs`, the three in `tests/pdfium_source_audit.rs` and
  two of the three in `tests/workspace_layout.rs`. None of them calls into
  libviprs at all, so nothing is lost by keeping them out of Miri.

  This is not #707, which is a Stacked Borrows violation in `sha2`'s aarch64
  NEON backend and so never executes on the hosted `ubuntu-latest` job. Miri
  supports process spawning on no target and under no flag, and
  `-Zmiri-disable-isolation` does nothing about it, so this one was taking the
  hosted gate down as well.

  `tests/miri_ignore_convention.rs` enforces it from here, and enforces it
  differently from the filesystem convention it was built for. The filesystem
  rows were a ledger: an `unannotated fs-detected` test was allowed to stand,
  because `-Zmiri-disable-isolation` made its call come back rather than abort.
  A spawning test is a flat refusal, because there is no configuration in which
  it runs.

  #711 removed that flag after this was written, so the filesystem class aborts
  now too and the asymmetry has narrowed. It has not gone. This class is
  enforceable today because its population is 17 and all 17 are annotated; the
  filesystem population is 138 tests over 29 files, 8 of them `src/` modules,
  and that is issue #739 rather than something to fold in here. Measured on
  `800c699` with nothing applied, `cargo miri test --test workspace_layout`
  aborts on its first test, so the suite has not reached a second target since
  #711 landed.

  The detector had to learn to follow a call to see any of them, since not one
  of the ten spells `Command::new` in its own body: they call `cells()`, which
  calls `graphs()`, which spawns cargo. It now parses every `fn` in a file,
  marks the ones that reach `std::process`, and repeats to a fixed point,
  matching a callee by name on identifier boundaries rather than as `name(`,
  because `graphs()` reaches cargo through `CELLS.iter().map(resolve)` where the
  callee never sits beside a paren.

  That parse reads a `;` as the end of a bodyless declaration, which is right
  for a trait method and wrong for `fn fingerprint() -> [u8; 32]`. Measured
  across `src/` and `tests/`, the naive test dropped 133 function headers where
  a bracket-aware one drops 17, so **116 real functions were invisible to the
  call graph**. None of them spawns, so nothing was missed in fact, but the
  failure was silent and in the under-approximating direction, which is the one
  that costs the gate rather than an annotation.

  The count of spawning tests is pinned at 17, which is the positive control the
  rest of it needs: every other assertion here says a set is empty, and a
  detector that has stopped finding anything satisfies all of them. It earned
  its place twice over. It caught a miscount the first time it ran, and under
  the `name(` matching the count goes to 14 while every other check stays green.

  Four shapes still reach `std::process` unseen, none of them in the tree: an
  aliased `use ... as Cmd`, a spawn inside a `macro_rules!` body, a closure held
  in a `static`, and a helper in another file, since the scan is per file. The
  module docs list them and a test pins all three of the single-file ones as
  misses, so one being fixed shows up as a failure rather than as documentation
  quietly going stale.

- `try_recomb`, `try_stdif`, `try_bitand`, `try_bitor` and `try_bitxor` return
  `ArithmeticError::FloatUnsupported` on a float raster instead of panicking
  (issue #631). They reached the same `depth_max` panic the alpha pair did, on
  the same input: an OpenEXR or FITS load is a float raster, so
  `decode_file("x.exr")?.try_recomb(&m)` took the process down. If you were
  matching on the error you get one now; if you were relying on the panic, you
  were relying on a bug.

  These five refuse rather than compute, where the alpha pair computes, and
  the reason is that vips gives no float answer to port for four of them. I
  measured all three families on 8.18.6 rather than assuming: `vips_boolean`
  casts a float operand to `int` before the bitwise op and never operates on
  float at all (`(100.5, 100.5, 100.5, 0.5)` AND itself comes back as an
  `int` image of `100 100 100 0`), and `vips stdif` refuses anything that is
  not `uchar`, `ushort` included. `recomb` is the exception: vips does compute
  it on float and keeps it float, so libviprs is deliberately narrower there,
  because this port writes into the input depth and a float carrier has no
  unsigned spelling of that. It is written up on the method.

  What closes this properly is not the five fixes but the test behind them: a
  property test now calls every `try_*` method in `arithmetic.rs` on an
  `RgbaF32` raster and fails if any of them unwinds, with a companion check
  that reads the module's own source and fails if a `try_` method exists that
  the sweep does not call. A sixth one cannot arrive quietly.

- `decode_file` bounds the whole-file read it does for the formats that are
  decoded from memory, so `DecodeLimits::max_alloc_bytes` is now in the path
  of that read instead of being consulted after it (issue #629). `.v`, JPEG,
  GIF, WebP, JPEG XL, Radiance, FITS and OpenEXR all need the bytes
  addressable end to end rather than streamed, and the read that got them was
  a plain `std::fs::read`. That sizes its buffer from the file and then grows
  infallibly, so `max_coord`, `max_pixels` and `max_alloc_bytes` were every
  one of them consulted after the whole file was already resident, and on a
  constrained host the failure was a process abort rather than a returned
  error.

  So the read had no ceiling at all, and a file could name any size it liked.
  A 3 GiB FITS declaring a 4x3 image decoded successfully at 3.01 GiB
  resident under the default 512 MiB ceiling; the same file is now refused at
  6 MiB resident with `AllocLimitExceeded { needed_bytes: 3221225472,
  max_alloc_bytes: 536870912 }`. That is the whole of what changed: the worst
  case went from unbounded to `max_alloc_bytes`, and the failure went from an
  abort on a constrained host to a returned error everywhere.

  The read now stats first and refuses anything longer than
  `max_alloc_bytes`, then caps the read as well, so a source that yields more
  bytes than its `stat` declared is refused rather than silently truncated
  and handed to the decoder as a whole file. It is the same
  `read_file_bounded` the TIFF page readers have used since #612, lifted into
  `source` so both call sites share one implementation rather than drifting
  apart.

  **What this does not do is make a cheap file cheap to decode.** The ceiling
  is a byte count, not a ratio between what a file costs to store and what it
  costs to decode, so anything under it is untouched. Measured on APFS, where
  a file grown with `set_len` leaves the tail as a hole, so it declares 400
  MiB and occupies 8 KiB: it decodes to a 4x3 image at 406 MiB resident, and
  that number is the same before and after this change. At exactly the
  ceiling it is 518 MiB resident from the same 8 KiB on disk. If you serve
  untrusted files, `max_alloc_bytes` is now the number that bounds what one
  decode can cost you, and the default 512 MiB is a lot to hand a file you
  did not write.

  **This can refuse a file that used to decode.** A file longer than
  `max_alloc_bytes` in one of the formats above is now
  `SourceError::AllocLimitExceeded { what: "image file body", .. }`, which
  is the same variant the declared-geometry checks already raised, so
  nothing has to tell "too big by header" from "too big by file length".
  Raise the ceiling with `DecodeLimits::with_max_alloc_bytes` if you
  legitimately load files bigger than that. The ceiling is inclusive, so a
  file of exactly `max_alloc_bytes` still decodes. The streaming decoders are
  untouched: they never read the whole file, so bounding them by its length
  would refuse work that costs nothing.

- `MemoryTracker::alloc` saturates at `u64::MAX` instead of overflowing (the
  `alloc` half of issue #114, which fixed the same thing on `dealloc`). It read
  `self.current.fetch_add(bytes, Relaxed) + bytes`, and that `+ bytes` panics
  with "attempt to add with overflow" in debug builds and under Miri once the
  counter is high enough, which is not a thing an observability counter should
  do to a run. Saturating the local sum alone would have been worse than the
  bug: `fetch_add` wraps the stored counter, so `current` would come back small
  while `peak` ratcheted to `u64::MAX` permanently, which is exactly the
  corruption #114 removed from the other side. The counter now clamps through
  the same saturating `fetch_update` `dealloc` uses, so the two ends match and
  `current` and `peak` stay consistent. In-tree call sites never get near the
  ceiling, but the type is `pub` with a `Clone`-able `Arc` inside, so a caller
  can put it there.
- A fallible convolution reports an allocation failure instead of aborting the
  process (issue #575). `samples_f64` widens every sample to `f64` before the
  traversal, eight bytes where the source carries one or two, and it did that
  with a plain `.collect()`: on failure that reaches `handle_alloc_error` and
  kills the process outright. Every `try_` entry point in the module sits on
  top of it, so none of them could report the failure and no caller could
  catch it. A `Result` that does not cover allocation is worse than no
  `Result`, because callers reasonably assume it does, and the rest of the
  crate had already settled the question the other way: `Raster` reserves with
  `try_reserve_exact` and returns `RasterError::AllocationFailed`, documented
  as never an abort.

  The widening now reserves fallibly and surfaces
  `ConvolutionError::Raster(RasterError::AllocationFailed { .. })`, and so do
  the other image-sized intermediates in the same functions: the combine
  buffers in `compass` and the output planes in `spcor` and `fastcor`, whose
  `# Errors` sections already promised the variant, the polar buffers in
  `canny`, and the whole-image copy `gaussblur` hands back for a `sigma` under
  0.2. That last one was a bare `self.clone()`, an image-sized allocation on
  the one branch of the operation that touches no other allocator, so it was
  the whole of what kept `try_gaussblur` abortable, and `canny` inherited it
  because `canny_gradient` blurs through `try_gaussblur` before it does
  anything else. It goes through the new crate-internal `Raster::try_clone`,
  which reserves with `try_reserve_exact` and carries the interpretation, the
  resolution and the attached fields exactly as `Clone` does.

  `try_conv`, `try_convsep`, `try_compass`, `try_gaussblur`, `try_spcor`,
  `try_fastcor`, `try_sobel`, `try_scharr` and `try_prewitt` are abort-free end
  to end as a result, and `try_canny` is on its uchar arm.

  Two things are deliberately not on that list, so the claim is not read wider
  than it goes. `try_canny`'s float arm and `try_sharpen` both widen through
  `Raster::f32_samples`, which still collects infallibly, and `try_sharpen`
  keeps five image-sized `vec![]` and `clone` scratch buffers of its own on top
  of that. Neither is one allocation away from the list, and pretending
  otherwise would be the same failure as a `try_` API that aborts, so both stay
  off it until the widening itself goes. `try_sharpen`'s `# Errors` says so in
  as many words, so the exclusion is where a caller reading the API docs will
  find it. The LabS round trip it makes through `colour.rs` was a third reason
  when this landed; that half is fixed in this same release under issue #672,
  and the `# Errors` block was rewritten there rather than left pointing at a
  claim that had stopped being true.

  It matters more than it reads: measured on a 4000x4000 `Rgb8` at integer
  precision, the widened buffer is 384 MB of a 486 MB peak for 48 MB of input,
  so it is by some distance the request most likely to be the one that fails.
  Removing the widening rather than making it fallible is the streaming work
  in #575's third item, which stays open.

- A `.v` file written by a newer libviprs no longer loses every metadata field
  when it is read by an older one (issue #565). The trailer was read as one
  `serde_json::from_slice` onto a struct holding a plain externally tagged
  `MetadataValue`, and serde errors on a variant it has never heard of, so the
  first field a future version added would fail the whole parse. The `if let
  Ok(..)` around it then swallowed the failure, and the image came back with
  no ICC profile, no EXIF blob and an orientation of 1, with nothing said. It
  is a data-loss break that `cargo semver-checks` cannot see, because it lives
  in the file format rather than in the API, and it was blocking the animated
  formats: a per-frame delay array is a new `MetadataValue` variant, so adding
  one would have started corrupting metadata for everyone on the current
  release.

  The trailer is now read entry by entry. An entry this build cannot represent
  is carried opaquely rather than dropped, so it survives being written back
  out and an old build that opens a new file and re-saves it does not strip
  what it could not read. Those fields stay out of `get_field` and
  `get_fields`, because this build can say the field was there but not what it
  means; setting or removing a field of the same name supersedes the carried
  one, so stripping still strips. Unknown trailer keys are ignored and missing
  ones default, so the shape can grow too, and the bytes written are unchanged,
  which is what keeps every already-released reader working.

  A trailer that opens with `{` and is not valid JSON is now reported as a
  corrupt `.v` rather than ignored. That is the one case left where metadata is
  genuinely unrecoverable, and it is narrow enough that no libviprs or libvips
  writer can produce it: libvips writes XML in the same slot, and a trailer
  that never claimed to be libviprs JSON is still read as absent, exactly as
  before.

- The TIFF page readers honour `DecodeLimits` instead of bypassing it (issue
  #540). `decode_tiff_page` and `tiff_page_count` took no limits at all and
  handed the decoded result straight to `Raster::new`, whose
  `DEFAULT_MAX_ALLOC_BYTES` is 8 GiB, sixteen times looser than the 512 MiB
  `DecodeLimits::max_alloc_bytes` the rest of the crate publishes and honours.
  `src/source.rs` publishes a table of which decoder enforces which field, and
  these two were not in it.

  Four things on that path were sized by the file, not the one the issue
  describes, because #566 added two more while sourcing `n-pages`:

  * The whole-file `std::fs::read`, unbounded. It is now capped at
    `max_alloc_bytes`, checked against the declared length before the read and
    against what actually arrived after it, so a file that grows in between
    cannot slip past.
  * `normalize_multiband_photometric`, which clones the entire buffer when the
    vips multiband relabel applies, doubling the peak footprint. The page
    readers own their buffer, so they now patch it in place and never pay for
    the copy.
  * The IFD walk, which ran to the end of the chain with no ceiling on every
    single page decode. `DecodeLimits` grows a `max_pages` field, default
    `100_000`, and the walk stops there with `SourceError::PageLimitExceeded`
    rather than counting on to find out how far past it the file goes. The
    default is the ceiling libvips puts on both the page index and the page
    count on every multi-page loader it has: measured against 8.18.4,
    `vips tiffload x.tif o.v --page 100001` and `--n 100001` are both refused
    before the loader runs.
  * The pixel buffer, which now goes through `check_coord`, then
    `check_pixels`, then an explicit
    `width * height * bands * bytes_per_sample` budget, all on the declared
    geometry and all before anything is reserved. That last one is the only
    check that can see the band count and the sample depth, so it is the one
    that catches a frame `max_pixels` waves through.

  `decode_tiff_page_with_limits`, `tiff_page_count_with_limits` and
  `Raster::tiff_load_with_limits` take the ceilings explicitly; the existing
  three delegate to `DecodeLimits::default()`. `DecodeLimits` is
  `#[non_exhaustive]` with `with_*` builder setters, so `max_pages` is
  additive, and `SourceError` is `#[non_exhaustive]`, so the two new variants
  (`AllocLimitExceeded` and `PageLimitExceeded`) are too. A file that was
  already decoding keeps decoding: the new ceilings are all far above anything
  a real TIFF carries, and the `tiff` crate's own 256 MiB decode buffer
  default is only ever tightened by `max_alloc_bytes`, never loosened.

  One thing the issue asserts that no longer holds, recorded so nobody chases
  it: it argued this was "the template" the other format modules would copy,
  and they did not. `gif.rs`'s `decode_gif` and `webp.rs`'s `decode_webp` both
  take a `DecodeLimits` and apply `check_coord`, `check_pixels` and
  `max_alloc_bytes` already. A cyclic IFD chain is not an unbounded loop
  either: `tiff` 0.10.3 runs union-find over the IFD edges and returns
  `CycleInOffsets` on a back edge. The ceiling is for the chain that is merely
  very long, which nothing below it bounds.

- A zero mask coefficient no longer poisons a non-finite sample (issue #574).
  libvips squeezes zero taps out of a mask before it convolves, in both cores
  (`convolution/convf.c:314-321` and `convolution/convi.c:1189-1197`), and
  this port iterated every tap instead. `0.0 * inf` is `NaN`, so a structural
  zero sitting over an infinity poisoned the whole response, survived the
  square and the root, and clipped to 0. On a 5x5 float image that is all zero
  except for an infinity at its centre, `sobel` read `0` at four cells of the
  impulse ring where vips reads `255`, and `scharr` and `prewitt` did the same
  thing for the same reason: all three masks have structural zeros. The taps
  are now compacted after the scale division, exactly where vips does it, so
  the answers match.

  It reaches further than the edge detectors, because the same engine serves
  `conv`, `convsep`, `compass` and `gaussblur`. Any mask with a zero
  coefficient over a non-finite sample had the property, and a `.v` file can
  carry `inf` or `NaN`. Finite input is untouched: dropping `+ 0.0 * x` can
  only change the sign of a zero, and a signed zero does not survive `a * a`.

  An all-zero mask keeps one tap rather than none, which is not the same as
  skipping everything. Both C cores force the tap count back up to 1 at mask
  index 0 when the whole mask squeezed away, so an all-zero mask still answers
  `NaN` over an infinity, but only at the single output pixel whose window
  top-left is the infinity. Measured on vips 8.18.4 and pinned.

- The edge detectors no longer build float or unsigned intermediates through
  the byte-budgeted `Raster::new`, so `sobel()`, `scharr()` and `prewitt()`
  cannot panic on a legal input any more (issue #575). A 16-bit source above
  about 4 GiB implied a float intermediate over the 8 GiB
  `DEFAULT_MAX_ALLOC_BYTES` ceiling, and the panicking twins turned that
  rejection into a process-ending `expect` on an input the crate accepts. The
  convolution buffers now go through `alloc_op_output` and
  `Raster::from_op_output`, the fallible budget-free pair `arithmetic.rs`
  already uses and that issue #279 exists to provide. The edge detectors go
  further and never build the intermediates at all. The `try_reserve` and
  per-row streaming halves of #575 are untouched and stay open.

- `Raster::try_arrayjoin` no longer panics on a float input (issue #551). Its
  sample copy is unsigned-only and panicked on 4-byte samples, so a fallible
  method aborted the process on ordinary input: `space_depth` maps Lab, Lch,
  OkLab, OkLCh, XYZ, scRGB and Yxy all to F32, which makes every `colourspace`
  result for those spaces a float raster. It is now
  `ConversionError::FloatFormatUnsupported { op: "arrayjoin" }`, the same
  guard `join` got, and the panicking `arrayjoin` twin still panics through
  the usual `expect` path. Real vips handles float on both operations, so this
  is a libviprs limitation reported honestly rather than parity, and it goes
  away when the unsigned-only sample helpers grow a float arm.

- `Raster::arrayjoin` now rejects a `shim` above `1000000` with
  `ConversionError::ShimTooLarge` (issue #551), the same bound `join` got.
  Both operations declare the property as `VIPS_ARG_INT(class, "shim", 5, ...,
  0, 1000000, 0)`, and the binary refuses `vips arrayjoin --shim 1000001` with
  the identical GObject CRITICAL, so the two now agree with each other and
  with vips. `--shim 1000000` still builds the grid vips builds.

- `Raster::arrayjoin` no longer tags a band-promoted grid with the first
  image's interpretation (issue #551). `bandalike` promotes a one-band input
  up to the widest band count in the list, so a grid built from a 1-band
  `b-w` and a 3-band `srgb` has 3 bands while the copied tag still says
  `b-w`. `vips arrayjoin` reports `srgb` for that pair. The mis-tag is not
  cosmetic, since `space_bands(Bw) == 1`: a later colourspace conversion
  reads bands 1 and 2 of the grid as passthrough extras rather than colour,
  and returns a different band count with different numbers in it. The tag is
  now cleared whenever the grid's band count differs from the first image's,
  which lets the getter infer one from the result format. A depth-only
  promotion still keeps the tag, matching `vips arrayjoin` of `b-w` uchar
  with `grey16`. Nothing changes for a grid whose inputs all already share a
  band count, which is the common case.

- `decode_file` and `decode_bytes` now identify a format the same way, so the
  same bytes decode to the same raster whichever entry point you call
  (issue #563). They disagreed: the file path read a four-byte head, handled
  `.v` and JPEG itself, and handed everything else to `ImageReader::open`,
  which resolves the format from the **path extension** and never reads the
  file, while the in-memory path resolved it from the **content**. A
  PNG-encoded file named `photo.jpg` therefore failed through `decode_file`
  and succeeded through `decode_bytes`, and a file with no extension at all
  failed through `decode_file` with "the image format could not be
  determined" while decoding perfectly from a buffer. Both entry points now
  share one magic-byte sniff and one route table, and the extension is not
  consulted anywhere in the decode path. libvips has always behaved this way:
  `vips_foreign_find_load` asks each loader's `is_a` in priority order and
  does not trust the filename.

  The sniff head also grew from 4 bytes to 16. Four is not enough to identify
  the containers the format work needs next: WebP's magic is `RIFF????WEBP`,
  which is 12 bytes with a four-byte file-specific length in the middle, and
  Radiance's is the 10-byte `#?RADIANCE`. Sixteen is what `image`'s own
  content guess reads, so the sniff never sees less of a file than the
  fallback does. `.v` and JPEG still decode from a whole in-memory buffer,
  because their decoders parse the container themselves, and every other
  format still streams, so no format's memory profile changed.

- A `.v` written by real vips and tagged `OkLab` or `OkLch` now reads back with
  that tag instead of falling through to format inference and reporting
  `Multiband` (issue #535). See the **Breaking (`.v` container)** entry under
  _Breaking_ for what moved on disk and what an upgrader has to do.

- A convolution at `Precision::Integer` over a float image with a negative mask
  scale wrote `-0.0` where vips 8.18.4 writes `+0.0` (issue #534). The integer
  path divides by the intized scale and then adds the mask offset summand, and
  C promotes the `int 0` and rewrites the sign along with it; libviprs was
  skipping the add entirely, so a sum of zero over a negative scale kept its
  sign bit and reached `data()` as `-0.0`. It does not take a negative scale
  from the caller to hit: `vips__image_intize`'s brightness nudge turns an
  ordinary positive scale negative, so `Kernel { data: vec![vec![1.0, 1.0]],
  scale: 0.4 }` is enough. libviprs' own float-precision arm already wrote
  `+0.0` for the same input, so the two arms now agree with each other as well
  as with vips.
- A `NaN` mask scale used to panic with an integer divide by zero on the
  `Precision::Integer` path over an unsigned image (issue #534). The
  `scale == 0.0` guard let it past, and `rint(NaN) as i64` is `0`, so the
  rounded scale the arithmetic divides by was zero after all. An infinite scale
  got past the same guard and produced an all-zero image with no diagnostic.
  Both are now the typed `ConvolutionError::NonFiniteMaskParameter`, on both
  precisions.

- `colourspace` between `OkLab` and `OkLch`, and between `Lab` and `Lch`, now
  takes the direct route libvips gives those pairs instead of detouring through
  the XYZ hub (issue #552). libvips joins each cartesian space to its polar
  form with a single transform and nothing else in the pipeline
  (`colour/colourspace.c:244,276,478,494`), so routing them through XYZ added a
  cube-root round trip real vips never runs. On both pairs the two halves of
  that round trip fail to invert each other, so a neutral colour picked up a
  chroma out of nowhere and the hue read off that chroma was meaningless.

  On the Oklab pair the culprit is the matrix: the published inverse is only an
  8-decimal approximation (it carries the `1.00000001` and `1.00000005` quirk
  digits), so the round trip pushed a neutral colour's `a` and `b` off zero by
  about 2e-9, and OkLab `[0.5, 0, 0]` came back as OkLCh
  `[0.5, 1.9e-9, 94.489]` where vips 8.18.4 returns `[0.5, 0, 0]`.

  On the Lab pair the culprit is the shadow branch, and it is the bigger of the
  two: `XYZ2Lab` switches to its linear segment at 0.008856 while `Lab2XYZ`
  switches at `L < 8`, and those rounded decimal constants are not mutual
  inverses. Dark neutrals came out about 3e5 times further off than the Oklab
  ones in raw units, so `Lab [5, 0, 0]` converted to LCh
  `(4.99996, 5.571e-4, 338.199)` where vips returns `5 0 0`. Above about
  `L = 10` the residue rounds away, which is why the defect only ever showed in
  the shadows and why a mid-grey fixture says nothing about it. Both pairs
  convert in place now, so the hue is exact and `OkLab -> OkLch -> OkLab` gives
  back the value it started with.

- Hue no longer comes out as 180 degrees for a colour whose `a` is `-0.0`
  (issue #552). Anything that reads a hue off Lab-like coordinates was
  affected: `colourspace` into `Lch` and `OkLch`, plus the hue term inside
  `de00` and `de_cmc`, which read the same ladder. (`Cmc` reaches its hue
  through the XYZ hub, and the hub cannot produce a `-0.0` there.) libvips'
  `vips_col_ab2h` (`colour/Lab2LCh.c:61-89`) tests `a == 0` and answers
  0 / 90 / 270 from an explicit branch, and in C that test is true for `-0.0`
  as well; libviprs was
  taking `atan2` at its word instead, and `atan2(±0.0, -0.0)` is `±PI`. Against
  the binary, OkLab `[0.5, -0.0, 0.0]` is OkLCh `0.5 0 0` in vips 8.18.4 and
  was `[0.5, 0.0, 180.0]` here. The branch is now transcribed from the C, so
  the whole `a` axis answers the way vips does whichever zero it is handed.

- The `foreign-radiance` and `foreign-uhdr` oracle captures are JSON a standard
  parser will read (issue #674). Both carried bare `NaN` and `Infinity`
  literals, which RFC 8259 has no spelling for, so `serde_json`, `jq` and
  `JSON.parse` rejected the whole file rather than the one record that needed
  them: one `Infinity` in the radiance `encode_setcolr` sweep, and six `NaN`
  across the two degenerate-metadata arms of `uhdr2scRGB`.

  Nothing was failing over it, because Python writes these files and Python
  read them back. `json.dump` emits the bare literals by default and
  `json.load` takes them again as a documented non-standard extension, so a
  capture round-trips perfectly on the machine that produced it and breaks for
  a consumer in any other language... which is the moment someone ports a
  radiance or uhdr differential test to Rust, and starts by suspecting their
  own code rather than the fixture.

  Both files now quote the token `json.dump` would have written bare: `"NaN"`,
  `"Infinity"` and `"-Infinity"`, with every finite value staying an ordinary
  JSON number. That convention is introduced here rather than inherited.
  `foreign-nifti` is the only other capture that records a non-finite float and
  it carries both spellings at once: `"Infinity"` and `"NaN"` from its
  `probe.c`, and `"inf"`, `"-inf"` and `"nan"` from a `str(v)` in its
  `capture.py`. Bringing that file onto one spelling means re-capturing it, so
  it belongs with the #650 / #673 repin rather than here, and
  `tests/oracle_capture_json.rs` says which spelling it would have to move to.
  I picked quoting over `null` because those two records exist precisely to say
  which non-finite value libvips produced, and `null` folds all three onto one
  answer. Each `capture.py` sanitises on the way out and then dumps with
  `allow_nan=False`, so a value the sanitiser misses stops the capture rather
  than writing a file nobody outside Python can parse.

  I rewrote the two files in place instead of re-running the captures, because
  a re-run would have moved each area's recorded vips version too (issue #650)
  and the repair is worth exactly three lines. I drove the committed writer
  functions over the parsed documents to produce them, so what landed is
  byte-for-byte what a fresh capture emits and the diff is the added quotes and
  nothing else.

  `tests/oracle_capture_json.rs` is what keeps it shut. It walks the whole
  capture tree and parses every `oracle.json` with `serde_json`, reporting all
  the offenders rather than the first, so the next capture that reaches for a
  bare literal goes red in CI instead of waiting for someone to try to read it.
  Two more tests sit next to it: one checks the three tokens are pairwise
  distinct and each comes back as itself rather than as one of the others,
  which is the property `null` would lose, and one asserts `serde_json` really
  does refuse the bare literals, so the guard cannot quietly become a check
  that passes for the wrong reason. A fourth reads the two repaired files back
  and checks the values really are a `+inf` and a `NaN` in the rows that are
  supposed to carry them, which is the only one of the four that tests what the
  Python writer actually emitted.

- `resize`, `reduce` and the bicubic interpolator round the sub-pixel offset
  onto libvips' coefficient-table grid, so they stop diverging from the binary
  at non-dyadic scales (issue #668). Output moves wherever the offset used to
  miss that grid, which is every scale that is not a power of two, so committed
  reference images of a fractional resize will need regenerating. The dyadic
  scales are untouched by construction.

  **The full list of operations whose output can move**, because `table_offset`
  sits in two places and reaches further than the three named above.
  `Raster::reduce` and `Raster::resize` go through the reduce mask, and so does
  `Raster::shrink` on its residual reduce and `Raster::thumbnail` /
  `thumbnail_buffer`, which do their heavy shrink through `resize`. The
  interpolator half reaches `affine`, `mapim`, `rotate_with` and
  `similarity_with`, at an explicit `Interpolator::Bicubic` in each case. The
  bare `rotate` and `similarity` default to bilinear and are genuinely
  untouched, as are `nohalo` and `lbb`, because none of the three reads a table
  in libvips either. Anyone with pinned `mapim` or `thumbnail` output needs this
  list as much as anyone with a pinned `resize`.

  libvips never evaluates a resampling kernel at the true offset. `vips_reduceh`
  and `vips_reducev` index a 65-entry table of masks, and
  `vips_interpolate_bicubic_interpolate` indexes a 65-entry table of Catmull-Rom
  coefficients, both built at `(float) x / VIPS_TRANSFORM_SCALE` with
  `VIPS_TRANSFORM_SCALE` = 64, and both spelling the index the same way
  (`reduceh.cpp:270-276`, `bicubic.cpp:496-503`). We computed the mask at the
  exact offset and called that the same convolution without the quantisation
  error. It is not: it is the mask for a different sub-pixel position.

  Dyadic scales hide it because their offsets land on the grid. A reduce by 2
  has offset 0 at every output position and one by 2.5 alternates 48/64 and
  16/64, so the lookup and the exact evaluation agree and always did. A reduce
  by 4/3 has offsets in thirds and 0.6667 * 64 is 42.67, which does not.

  Measured on vips 8.18.6 over a 64x64 float raster with three bands and no
  alpha, so no premultiply bracket is involved anywhere. `vips shrinkh` and
  `vips shrinkv` already agreed exactly at factors 2, 3, 4, 5 and 7, so the box
  shrink and the split point that picks it were never the problem. `vips resize`
  went from 6144 of 6912 samples wrong at 0.75 (max 1.54), 1728 of 1728 at 0.37
  (max 0.46), 936 of 1083 at 0.3 (max 0.21) and 25259 of 27648 at 1.5 (max 2.27)
  to bit-exact at every downscale and within one f32 ulp at every upscale.

  Rounding has to floor where the C truncates. `(int)(X * 128)` rounds toward
  zero and `& 127` reads two's complement, so on a negative coordinate that pair
  lands one bucket above `floor`. vips never meets the case, because
  `vips_affine_gen` hands the interpolator a coordinate in the embedded space
  shifted by `window_offset` (`affine.c:361-362`); we interpolate in the input's
  own coordinates, which go negative on the first output column of any
  enlargement past 2x.

  Bilinear, nohalo and lbb keep the exact offset, because none of them reads a
  table in libvips either.

- Untracked the two compiled Python files under `oracle-captures/`,
  `foreign-analyze/__pycache__/capture.cpython-314.pyc` and the matching
  `foreign-mat` one (issue #681). They are build artefacts of the capture
  scripts next to them, tied to CPython 3.14, and nothing reads them.

  The ordering is the part worth writing down. #673 adds an
  `oracle-captures/.gitignore` that ignores `__pycache__/`, and an ignore rule
  does nothing at all to a path that is already in the index. So that file
  landing on its own would have left both of these exactly where they were and
  stopped `git status` mentioning them, which is worse than either half by
  itself. `git rm --cached` is what actually moves them, and it keeps the
  working copies, so nobody loses a cache they were using.

  `tests/oracle_capture_pins.rs` now asks git what it tracks under
  `oracle-captures/` and fails on anything ending in `.pyc` or `.pyo` or
  sitting under a `__pycache__/`. It has to ask git rather than walk the
  directory, because the question is about the index and the filesystem cannot
  answer it either way round: `git rm --cached` leaves the file on disk, and a
  fresh clone does not have it whether or not anyone ran that command, so a
  walk would go green in CI for a reason unrelated to the fix. The listing is
  the thing that can come back empty and take the guard with it, so the test
  anchors on capture scripts it knows are tracked before it reads anything into
  an absence.

- Every `json.dump` and `json.dumps` in `oracle-captures/` now passes
  `allow_nan=False`, so a capture that measures a non-finite value stops at the
  write instead of putting a bare `NaN`, `Infinity` or `-Infinity` into a file
  no strict parser will read (issue #682). Two of the twenty call sites already
  had it, both from #674. The other eighteen are across twelve scripts.

  Nothing was broken. Every committed capture parses strictly today, which is
  what #674 fixed. The problem is where the failure lands: `json.dump` writes
  the bare literal by default and Python's own `json.load` reads it straight
  back, so a capture round-trips perfectly on the machine that took it and only
  falls over for a reader in another language, months later, in a file nobody
  suspects. The flag moves that to the moment somebody runs `python3
  capture.py`, which costs a re-run and no investigation.

  It is eighteen call sites and not twelve because `foreign-avif` and
  `foreign-jp2k` hand-roll an encoder that keeps a leaf array on one line, and a
  leaf is exactly where a float lives. Guarding only their top-level dump would
  have left every pixel row unguarded. The rule is blanket for the same reason,
  down to the two calls that only serialise a dict key: an exemption needs a
  rule for who qualifies, and any such rule is something to argue past later.

  No `oracle.json` changed. I drove each area's committed writer over its own
  parsed capture with the flag on, including the two hand-rolled encoders, and
  all fourteen come back byte for byte identical, so nothing in the tree was
  passing a non-finite float to begin with.

  `tests/oracle_capture_json.rs` holds it shut. It blanks Python comments and
  the insides of string literals first, then finds each `json.dump(` in what is
  left and reads that call's own bracketed argument list, so prose cannot answer
  for code and a file with one guarded call out of four still fails, with the
  line number of the one that is missing it. F-string fields count as code,
  because `foreign-jp2k` keeps one of its four dumps inside one. A companion
  test feeds the scanner a source whose only `allow_nan=False` is in a docstring
  and a comment and fails if that reads as guarded.

## [0.4.0] — 2026-07-20

### Breaking

- Tile-lifecycle `EngineEvent` variants carry optional worker attribution
  (issue #67). `TileCompleted`, `TileFailed`, `TileSkippedOnResume`, and
  `RetryAttempted` each gain `worker_id: Option<WorkerId>` and
  `timestamp: Option<SystemTime>`. The in-tree engines set `worker_id: None`
  and stamp `timestamp: Some(_)` on the coordinating thread at emit time; an
  out-of-tree executor layer fills `worker_id` to route events back to the
  worker that produced them. Construction moves to the stamping helpers
  `EngineEvent::tile_completed`, `::tile_failed`, `::tile_skipped_on_resume`,
  and `::retry_attempted`. Code that pattern-matched these variants must add
  `..` (e.g. `TileCompleted { coord, .. }`); code that constructed them by
  struct literal must supply the new fields or use the helpers. `EngineEvent`
  is `#[non_exhaustive]`, so `matches!(e, EngineEvent::TileCompleted { .. })`
  filters are unaffected.

### Added

- Extensible raster drawing framework in the new `draw` module (issue #55).
  A `DrawOp` trait (`fn apply(&self, &mut Raster)`) is the seam: new shapes and
  paint effects plug in as `impl DrawOp` without touching the core `Raster`.
  Ships `Circle` and `Rectangle` ops (outline + filled), the inherent
  convenience methods `Raster::draw`, `draw_circle`, `draw_circle_filled`,
  `draw_rect`, `draw_rect_filled`, and `put_pixel` (clipping, format-agnostic
  pixel write). All drawing clips to the raster bounds. (Ink-width validation
  was added later; see the **Breaking (drawing)** entry under _Changed_ — the
  draw ops now reject a wrong-width ink rather than broadcasting it.)
- Pixel utilities on `Raster` (issue #55): `getpoint(x, y) -> Vec<f64>` reads a
  pixel as one `f64` per band (native byte order for 16-bit), and
  `add(&other) -> Raster` combines two rasters pixel-by-pixel, promoting 8-bit
  results to 16-bit so sums do not wrap (16-bit sums saturate at `65535`).
- `WorkExecutor` trait, `StripWorkUnit`, `WorkContext`, and `LocalWorkExecutor`
  in `streaming_mapreduce` (re-exported at the crate root): a plug-in seam at
  the MapReduce MAP-phase strip dispatch, so an out-of-tree executor (process
  pool, distributed worker layer) can substitute for the built-in in-process
  rendering (issue #67). Installed via `EngineBuilder::with_executor(...)`;
  the default `LocalWorkExecutor` is byte-identical to the previous engine.
- `EngineKind::MapReduceHotCache`: a local-only MapReduce variant that holds
  every produced tile in RAM and drains the caller's sink in one batched pass
  at the end of the run, in canonical `(level, row, col)` order, followed by
  a single `finish()` (issue #67). Byte-identical output to the streaming and
  MapReduce engines; explicit opt-in only, never selected by
  `EngineKind::Auto`.
- Worker attribution on `EngineEvent` (issue #67): new `WorkerId` newtype and
  new event variants `StripDispatched`, `StripExecutorDone` (emitted by the
  MapReduce engines on the coordinating thread, in canonical dispatch order,
  stamped with the installed executor's self-reported
  `WorkExecutor::worker_id`, `None` for `LocalWorkExecutor`), plus
  `WorkerJoined`, `WorkerLeft`, and `MemorySnapshot` as vocabulary for
  out-of-tree executor layers (never emitted by the in-tree engines).
  `WorkExecutor::worker_id` has a `None` default, so existing executor
  implementations are unaffected.
- `EngineBuilder::with_observers(Vec<Arc<dyn EngineObserver>>)` and the
  `FanOutObserver` composition behind it (issue #67): every event (and the
  `on_extensions` hatch) fans out to each registered observer in order.
  `with_observer` stays as the single-observer shorthand.
- Image generators ported from libvips (create batch of the ported-tests
  operation surface, libviprs-tests issue #55), in the new `create`
  module, all as associated constructors on `Raster` with `try_*`
  fallible forms and the new `CreateError`: the basic patterns `black` /
  `black_bands`, `xyz`, `eye`, `zone`, and `sines`; the seeded noise
  generators `gaussnoise`, `perlin`, and `worley` (bit-exact
  reproductions of the libvips FNV pixel-hash RNG, with `*_seeded` forms;
  the default seed is pinned to 0 so unseeded output is deterministic)
  and `fractsurf` (noise shaped by a fractal power spectrum through an
  internal 2D DFT, the `vips_freqmult` pipeline); the LUT and matrix
  constructors `buildlut`, `tonelut`, and `from_matrix`; the full
  frequency-mask family `mask_ideal` / `mask_ideal_ring` /
  `mask_ideal_band`, `mask_gaussian` / `mask_gaussian_ring` /
  `mask_gaussian_band`, `mask_butterworth` / `mask_butterworth_ring` /
  `mask_butterworth_band`, and `mask_fractal`, reproducing the
  `create/mask.c` semantics exactly (FFT layout with an `optical`
  quadrant swap, the DC component forced to 1.0 unless `nodc`, uchar
  truncation); signed distance fields `sdf` (circle, box, rounded-box,
  line) with the new `SdfParams`; and real text rendering `text` on the
  pure-Rust `ab_glyph` rasteriser with the bundled Bitstream Vera Sans
  face (`fonts/`), honouring dpi, word/char/word-char/none wrapping, and
  the width x height auto-fit search. `tests/create_ported_surface.rs`
  pins the ported call surface from the external-crate position.
- The arithmetic reductions (`avg`, `deviate`, `min` / `max`,
  `minpos` / `maxpos`) and relational maps now read `f32` rasters, so
  they work on the float images the create generators emit; the
  spellings `Raster::max_value` / `Raster::min_value` the ported suites
  use are provided as aliases. Mutating arithmetic ops still reject
  float inputs loudly.
- Colour-space and ICC operations ported from libvips (next batch of the
  ported-tests operation surface, libviprs-tests issue #55), in the new
  `colour` module: `Raster::colourspace` (with the typed
  `try_colourspace` form and the new `ColourError`) routing through D65
  XYZ across the libvips route table (Lab, XYZ, LCh, CMC, LabS, scRGB,
  HSV, sRGB, Yxy, Oklab, OkLCh, mono `b-w`/`grey16`, `rgb16`, and the
  no-lcms CMYK approximation), accepting either an `Interpretation` or a
  libvips space nickname (`"srgb"`, `"scrgb"`, ...; `Interpretation` now
  implements `FromStr`); the colour-difference metrics `Raster::de76`,
  `Raster::de00` (CIEDE2000), and `Raster::de_cmc` (the published
  CMC(l:c) 1:1 formula); the `Raster::constant` fixture constructor; and
  real ICC transforms on the pure-Rust moxcms CMS in `Raster::icc_import`
  / `icc_import_with` (with the new `Intent` and `Pcs` enums),
  `Raster::icc_export` / `icc_export_with` (8- or 16-bit device output),
  and `Raster::icc_transform`. Matrix-shaper RGB and grey-TRC profiles
  evaluate exactly from the parsed TRC curves and colorant matrix; LUT
  profiles (CMYK and other table-based classes) run through the moxcms
  LUT engine. Import keeps the source profile attached so a following
  export round-trips through it, and export attaches the profile it
  used, both mirroring libvips.
- Image IO, metadata fields, and library-level free functions ported
  from libvips (seventh batch of the ported-tests operation surface,
  libviprs-tests issue #55), in the new `imageio` module:
  `Raster::save` / `Raster::save_stripped` (extension-dispatched encode
  to PNG, JPEG, or the native `.v` container, with `save_stripped`
  writing pixels only), `Raster::encode_vips`, the named metadata field
  system (`get_field` / `set_field` / `try_set_field` / `get_fields` /
  `get_typeof` / `set_typeof` over the new `MetadataValue` enum, with
  the built-in header fields reading through to the raster header),
  `Raster::set_icc_profile` / `Raster::icc_profile`, and the free
  functions `tokenize` and `parse_thumbnail_geometry` (returning the new
  `ThumbnailGeometry`). JPEG save embeds the `icc-profile-data` and raw
  `exif-data` blobs as APP2/APP1 segments and the decoder captures them
  back; `.v` files round-trip the full header (both byte orders) plus
  every attached field, and reject unsupported band formats (float `.v`
  arrives with the float-format batch) and header geometry past the
  configured coordinate ceiling. `decode_file` now also records the source
  path in the `filename` field. Structured EXIF tag encoding (`exif-ifd*-*`
  into the JPEG APP1 TIFF directory) and PNG iCCP embedding are
  deferred to the foreign-format batch.
- `DecodeLimits` gains a `max_coord` field (with the `with_max_coord`
  builder setter) carrying the libvips `VIPS_MAX_COORD` single-axis
  dimension ceiling (10,000,000 px per axis default) as per-decode state.
  It is enforced on untrusted header geometry — before any pixel
  allocation — by **every** decoder: the native `.v` reader and the
  `image`-crate raster path (PNG/JPEG/TIFF) alike, returning the new
  typed `SourceError::CoordLimitExceeded` on an over-ceiling axis.
  `DecodeLimits` remains `#[non_exhaustive]`, so the field is additive.
- Porter-Duff and PDF blend-mode compositing ported from libvips, in
  the new `composite` module: `Raster::composite` /
  `Raster::composite2` with the typed `try_composite2` form
  (`CompositeError`) and the `CompositeMode` enum covering the full
  libvips `VipsBlendMode` set (Clear through Exclusion) plus the four
  PDF non-separable modes (Hue, Saturation, Colour, Luminosity) the
  ported conversion suite exercises. Inputs blend premultiplied in
  `f64` on the libvips `max_alpha` scale (255 unless both inputs are
  16-bit) and write back at the deeper input's depth, so every mode is
  exact to the output quantisation with no float `PixelFormat`
  required.
- Band operations ported from libvips (first batch of the ported-tests
  operation surface, libviprs-tests issue #55), in the new `bands` module:
  `bandjoin`, `bandjoin_const`, `bandjoin_vec`, `bandfold`, `bandunfold`,
  `bandmean`, `bandrank`, `bandand`, `bandor`, `bandeor`, `extract_band`,
  and `extract_bands` as inherent `Raster` methods. Each op also has a
  fallible `try_*` form returning the new typed `BandError` (re-exported at
  the crate root); the plain forms panic on invalid input, matching the
  ported-test call surface. `extract_band`/`extract_bands` accept negative
  indices (from the end), mixed-depth joins promote numerically to 16-bit,
  and constants clamp to the format range with round-to-nearest.
- `PixelFormat` gains `Multi8(n)` / `Multi16(n)` variants so band
  operations can represent results with band counts other than 1, 3, or 4
  (for example 2 bands from `extract_bands`, or width-many bands from
  `bandfold`), plus the canonicalizing constructor
  `PixelFormat::with_channels`. The enum was already `#[non_exhaustive]`,
  so external matches are unaffected; multiband rasters are compute
  intermediates and the tile-encoding sinks reject them with a typed
  `SinkError`. Manifest serialization round-trips the new variants as
  `"multi8:N"` / `"multi16:N"` while the six named formats keep their
  historical tags.

### Changed

- Image-image `Raster::sub` / `try_sub` now promotes to a `Float32` raster
  instead of routing through the integer round-and-saturate writer, so
  negative differences are preserved instead of saturating to `0`
  (e.g. `10 - 200` now reads back `-190`, not `0`). This matches the
  `vips_subtract` promotion table, which outputs signed `short` for `uchar`
  input — carried here as float so the signed result survives. Because the
  output floats, `try_sub` no longer returns
  `ArithmeticError::FloatUnsupported` for float inputs; a cast-then-subtract
  chain over float intermediates now works. The constant / per-band
  `sub_const` / `sub_vec` forms are unchanged — they still saturate at `0`,
  matching `vips_linear`'s requested-format (integer) output (libviprs#282).
- The cargo feature that gates the `sink_object_store` module
  (`ObjectStoreSink`) has been **renamed** from `s3` to `object-store-sink`
  (libviprs#345). The new name reflects that the module is a generic
  object-store sink driven by a user-injected `ObjectStore` backend — it pulls
  in no extra crates and ships no built-in S3 transport — rather than a
  ready-to-use S3 client. `s3` is kept as a deprecated alias
  (`s3 = ["object-store-sink"]`) so consumers pinned to the old feature name
  keep building; see the _Deprecated_ entry below. The README feature/module
  tables and the crate-root "Feature flags" rustdoc now present
  `object-store-sink` as the canonical name.
- The averaging resamplers `Raster::reduce` / `reduceh` / `reducev`,
  `shrink` / `shrinkh` / `shrinkv`, and `resize` now premultiply alpha
  around the whole operation for images with an alpha band: the source is
  premultiplied once into a float working buffer, every separable box /
  kernel / affine pass runs in that premultiplied space, and the result is
  un-premultiplied once at the end (the `vips_resize` bracket). This
  coverage-weights the colour so the meaningless RGB of transparent pixels
  can no longer bleed into opaque neighbours (the dark fringe at
  transparency boundaries), and it fixes a mixed downscale-one-axis /
  upscale-other-axis `resize` that previously fed straight-alpha colour to
  the affine enlargement. Bracketing once into float (instead of once per
  axis into a same-bit-depth integer intermediate) also removes the
  low-alpha colour banding a per-axis integer round-trip introduced. The
  single-tap Nearest kernel is unchanged — it stays an exact pick with no
  premultiply. This is a deliberate divergence from the bare `vips_reduce*`
  / `vips_shrink*` namesakes, which do not premultiply (only `vips_resize`
  does); it matches a premultiplied vips pipeline
  (`premultiply | reduce/shrink | unpremultiply`).
- The `max_coord` single-axis coordinate ceiling (libvips `VIPS_MAX_COORD`)
  is now per-decode state on `DecodeLimits::max_coord` instead of a mutable
  process-global, and it is enforced uniformly by **every** decoder. The
  `image`-crate raster path (PNG/JPEG/TIFF) previously honoured only
  `max_width` / `max_height` / `max_alloc_bytes` and silently ignored the
  coordinate ceiling; it now rejects an over-ceiling declared dimension
  with the typed `SourceError::CoordLimitExceeded`, on the header geometry
  before the frame is allocated, matching the native `.v` reader
  (libviprs#349). **Security note:** the former process-global
  (`set_max_coord` / `VIPS_MAX_COORD`) is now inert — a deployment that
  relied on it to *tighten* the ceiling below the 10,000,000-px default
  now decodes at that default on every non-`_with_limits` entry point with
  no runtime signal. Reinstate a tighter bound by passing a `DecodeLimits`
  with the desired `max_coord` to a `*_with_limits` decode call.
- The total `max_pixels` ceiling is now enforced on the raster path
  (PNG/JPEG/TIFF) against the declared header geometry *before* the output
  frame is allocated — matching the native `.v` reader — in addition to the
  existing post-decode re-verification in raster construction. Previously an
  over-`max_pixels` raster was only rejected after the frame was materialised.

### Deprecated

- The `s3` cargo feature is deprecated in favour of `object-store-sink`
  (libviprs#345). It survives only as an alias (`s3 = ["object-store-sink"]`)
  that enables the same `sink_object_store` module, so a consumer pinned to the
  old feature name keeps building unchanged. It carries no `since` version
  because the rename and deprecation happen within the same post-0.4.0
  unreleased cycle — no released version ever gated the module under a name
  other than `s3`, and the alias is scheduled for removal in a future release.
- **Breaking (drawing): a wrong-width ink is now rejected instead of broadcast.**
  The `draw` module entry points validate that `ink` is exactly one whole pixel
  wide for the target raster (issues #294/#346). Earlier the ops cycled a
  too-short ink to fill the pixel, so a single-value ink such as `&[128]`
  broadcast to a uniform shade on a multi-band raster (and a 3-byte RGB ink
  silently painted an `Rgba8` alpha band from the red byte). That silent cycle
  is a channel-corruption route, so a mismatched ink now fails up front: the
  panicking `Raster::draw_*` forms and the generic `Raster::draw(&op)` path
  panic, and the `try_draw_*` forms (plus the inherently fallible `draw_flood` /
  `draw_flood_blob`) return `Err(DrawError::InkLengthMismatch)`. The raw
  `Raster::put_pixel` escape hatch is unchanged and remains the deliberate
  opt-in for the shorter-ink cycling broadcast.

### Removed

- The inert process-global coordinate-ceiling shims `get_max_coord`,
  `set_max_coord`, and `init_from_env`, the backing `MAX_COORD` static, and
  their crate-root re-exports (libviprs#462). They were deprecated on
  arrival and consulted by no decoder; the single-axis ceiling lives solely
  on the per-decode `DecodeLimits::max_coord` field, enforced by every
  decoder — build it with `DecodeLimits::with_max_coord`. No `since` version
  applied because no released version ever exposed them as live API. The
  `DEFAULT_MAX_COORD` constant is retained as the `DecodeLimits::max_coord`
  default.

### Fixed

- A Resume/Overwrite run now takes the advisory run lock on the *union* of the
  directories it mutates — the resolved checkpoint root **and** the sink's own
  output dir — instead of only one. Locking a single directory left the other
  exposed: guarding just the checkpoint root reopened the issue #126 output-wipe
  hazard, guarding just the sink dir reopened the issue #276 checkpoint-flush
  race. The locks are taken in a deterministic order so contending jobs cannot
  each grab one directory and deadlock; acquisition stays non-blocking. The two
  entries are de-duplicated by *canonical* path, so an explicit `checkpoint_root`
  that names the same physical directory as the sink through a different spelling
  (`out` vs `./out`, relative vs absolute, `a/../out`, a symlink alias) collapses
  to a single lock rather than making the run acquire the one `.libviprs-job.lock`
  twice and refuse *itself* with `ResumeError::Locked`. That error's wording is
  generalised from "checkpoint root is locked" to "run directory is locked",
  since it can now name either guarded directory.
- `downscale_to` and the 2x box halver `downscale_half` (via
  `downscale_half_alpha`) now round the alpha-weighted colour and averaged
  alpha half-up, matching their own no-alpha branches, so a fully-opaque
  RGBA image downscales bit-identically to its RGB twin — and identically
  through both paths — instead of carrying the systematic -0.5 LSB
  truncation bias the alpha path previously introduced. Both alpha-weighted
  regions are also scanned with integer `u64` accumulators that stay exact
  where the former `f64` colour accumulator would drop low bits on extreme
  16-bit downscales.
- `composite2` mixed bit-depth blends now key the 0..65535 vs 0..255
  read/write scale on each input's *resolved* interpretation
  (`Raster::interpretation`, gated on the actual 2-byte storage depth),
  matching libvips' per-input `max_band` from `vips_interpretation_max_alpha`
  after `formatalike`. A genuine 16-bit layer (e.g. a decoded 16-bit PNG,
  untagged through `Raster::new`) is honoured on the 65535 scale so it blends
  against an 8-bit layer at a true ratio instead of 257:1 and its alpha is not
  capped at 255; a genuine-16 result is stamped `Rgb16` / `Grey16` so a
  re-composite reads it on the same scale (issues #443–#449). To keep the
  crate's promoted-container idiom working across the module boundary, the
  constant arithmetic ops (`add_const` / `mul_const` / `pow_const` /
  `add_vec`, and the widening binary path) now stamp their widened 16-bit
  output with the source interpretation, so an 8-bit input promoted into a
  16-bit container resolves to a non-genuine-16 space and a fully-opaque
  promoted overlay stays visible over an 8-bit base instead of collapsing to
  ~0.4%. The genuine-16 write-back scale and interpretation stamp are gated to
  integer output containers, so a genuine-16 input composited against a float
  raster no longer inflates the float output ~257x or mis-tags it as USHORT.
- A `Resume` refused on a plan-hash mismatch now returns
  `EngineError::PlanHashMismatch` before anything touches the output
  directory: the plan-hash gate runs ahead of the advisory run-lock
  acquisition, so a refused resume no longer materialises
  `.libviprs-job.lock` (or any other file) as a side effect.
- `RunLock` removes its `.libviprs-job.lock` file when the guard drops, so a
  finished run leaves no bookkeeping behind in the output tree and a
  crash+resume run now produces a pyramid byte-identical to a clean single
  run. The unlink happens while the exclusive lock is still held, and
  `RunLock::acquire` revalidates after locking that the path still names the
  inode it locked (retrying against the fresh file otherwise), which keeps
  the removal safe against concurrent acquirers.

## [0.3.1] — 2026-04-25

Documentation-only patch: the README and crate-root rustdoc shipped on
crates.io with 0.3.0 still showed the removed `generate_pyramid` /
`EngineConfig` entry points. 0.3.1 reships the same code with the README,
`src/lib.rs` rustdoc, `CHANGELOG.md`, and `MIGRATION.md` aligned with the
0.3.0 `EngineBuilder` API.

### Changed

- `README.md` — usage example uses `EngineBuilder` and 2-arg `FsSink::new`
  + `.with_format(...)`; modules and features tables extended for 0.3.0.
- `src/lib.rs` crate-root rustdoc — workflow step 3 references
  `EngineBuilder` / `EngineKind` / `EngineObserver`; cargo features
  documented (`pdfium`, `pdfium-static`, `s3`, `tracing`, `packfile`).

## [0.3.0] — 2026-04-25

The headline change in 0.3.0 is `EngineBuilder`: the five free-function entry
points (`generate_pyramid`, `generate_pyramid_observed`,
`generate_pyramid_streaming`, `generate_pyramid_mapreduce`,
`generate_pyramid_mapreduce_auto`) and `generate_pyramid_resumable` are gone,
replaced by a single typed builder that routes to the monolithic, streaming,
or map-reduce engines. `FsSink` also moved to a 2-arg constructor plus a
`with_format` builder.

See [MIGRATION.md](./MIGRATION.md) for before/after snippets for the most
common 0.2.0 call sites.

### Added

- `EngineBuilder` and `EngineKind` (`Auto`, `Monolithic`, `Streaming`,
  `MapReduce`) — single typed entry point that routes to every engine.
- `EngineSource` enum and `IntoEngineSource` trait so `EngineBuilder::new`
  accepts either `&Raster` or any `T: StripSource` directly.
- `extensions` module and `EngineBuilder::with_extension::<T>(value)` typed
  extension bag.
- `EngineError::IncompatibleSource` for engines that cannot accept the source
  kind they were handed (e.g. `Monolithic` with a strip source).
- `ResumePolicy` (factories `overwrite()`, `resume()`, `verify()`, plus
  `with_checkpoint_every` / `with_checkpoint_root`) wired through the builder
  via `with_resume(...)`. Honored by every engine — Monolithic, Streaming, and
  MapReduce.
- `RetryPolicy::fail_fast()` and `RetryPolicy::with_max(n)` convenience
  constructors; `FailurePolicy` and `RetryPolicy` are first-class on the
  builder via `with_retry(...)` / `with_failure_policy(...)`.
- `DedupeStrategy` exposed on the builder via `with_dedupe(...)` and on
  `FsSink` via `.with_dedupe(...)`.
- Full lifecycle `EngineEvent` variants: `SourceLoadStarted`, `SourceLoaded`,
  `PlanCreated`, `LevelStarted`, `LevelCompleted`, `StripRendered`,
  `BatchStarted`, `BatchCompleted`, `Finished`, `PipelineComplete` (alongside
  the existing `TileCompleted`).
- `EngineObserver` is threaded through every engine via
  `EngineBuilder::with_observer(...)` and `with_observer_arc(...)`.
- `PackfileSink::builder(path)` + `PackfileSinkBuilder` fluent form
  (`.plan(...).format(...).tile_format(...).build()`); `SinkError::MissingField`
  variant surfaced when a required field is omitted.
- `FsSink::with_format(TileFormat)` builder method.
- `stream_verify` module — verify pyramid output against the source.
- `pixel::PixelFormat` is now public and re-exported at the crate root (used by
  `EngineEvent::SourceLoaded`).
- Blanket `impl TileSink for &T` so `&FsSink` and friends work where a
  `TileSink` is required.
- `pdfium-static` cargo feature (pulls in `pdfium` plus
  `pdfium-render/static`) for statically linking libpdfium.

### Changed (breaking)

- `FsSink::new` is now 2-arg: `FsSink::new(dir, plan)`. Format is set via
  `.with_format(TileFormat)`; default remains `TileFormat::Png`.
- `EngineBuilder::with_config(EngineConfig)` is the supported way to override
  the full `EngineConfig`; the old per-call `&EngineConfig` argument is no
  longer accepted by free functions because the free functions no longer
  exist.

### Removed (breaking)

- Free functions `generate_pyramid`, `generate_pyramid_observed`,
  `generate_pyramid_streaming`, `generate_pyramid_mapreduce`,
  `generate_pyramid_mapreduce_auto` — use `EngineBuilder` with the
  appropriate `EngineKind`.
- `generate_pyramid_resumable` — absorbed into
  `EngineBuilder::with_resume(ResumePolicy::resume())`. The internal helper
  is now `pub(crate)`.
- `FsSink::new_with_format(...)` — kept as a deprecated alias of
  `FsSink::new(...).with_format(...)`; will be removed in a future release.

### Fixed

- `pdf_info` honors `/Rotate` when computing page dimensions.
- `PdfiumStripSource` now renders the full page once, then slices strips,
  fixing inconsistencies at strip boundaries on rotated pages.
- `RetryPolicy` backoff rounds nanoseconds to avoid floating-point truncation.
- Phase-3 filesystem tests are gated under Miri via
  `#[cfg_attr(miri, ignore)]`.

### Internal

- Build patches `pdfium-render` against the `libviprs/pdfium-render` fork.
- Version bumped to 0.3.0.

## [0.2.0] — 2025

Phase-3 hardening: manifest v1, sinks, resume, retry, dedupe, tracing.

[0.9.0]: https://github.com/libviprs/libviprs/releases/tag/v0.9.0
[0.8.0]: https://github.com/libviprs/libviprs/releases/tag/v0.8.0
[0.7.0]: https://github.com/libviprs/libviprs/releases/tag/v0.7.0
[0.6.1]: https://github.com/libviprs/libviprs/releases/tag/v0.6.1
[0.6.0]: https://github.com/libviprs/libviprs/releases/tag/v0.6.0
[0.5.1]: https://github.com/libviprs/libviprs/releases/tag/v0.5.1
[0.5.0]: https://github.com/libviprs/libviprs/releases/tag/v0.5.0
[0.4.0]: https://github.com/libviprs/libviprs/releases/tag/v0.4.0
[0.3.1]: https://github.com/libviprs/libviprs/releases/tag/v0.3.1
[0.3.0]: https://github.com/libviprs/libviprs/releases/tag/v0.3.0
[0.2.0]: https://github.com/libviprs/libviprs/releases/tag/v0.2.0
