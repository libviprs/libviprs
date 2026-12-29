# Migrating from libviprs 0.2.0 to 0.3.0

0.3.0 collapses every pyramid entry point into a single `EngineBuilder` and
flips `FsSink::new` to a 2-arg constructor plus a `with_format` builder. This
guide covers the call sites you are most likely to update.

**This file also covers 0.4.0 to 0.5.0, further down.** That section covers the
new `PyramidStorage` type and the PMTiles archive behind it, the two extra
comparisons an archive verify makes, plus five specific renames and removals: the signed and 32-bit `PixelFormat` carriers, the collapsed
allocation refusals, `GifError::BadPageNumber`,
`ConvolutionError::TimesOutOfRange`, and `ConversionError::UnsupportedSampleKind`.
The rest of that release, the colour and rounding changes that move output
bytes without touching a signature, the options-struct and `.v` container
group, and the raster-interpretation group, is the `### Breaking` section of
the `Unreleased` block in [CHANGELOG.md](CHANGELOG.md), which opens with a
preamble naming the issue behind every entry.

## Id maps written by 0.8.0 do not carry over (issue #1834)

The scheme 1 (DWG and DXF) and scheme 2 (PDF) stable keys changed after 0.8.0, and the scheme numbers in the identity header did not, so PVec accepts an id map from 0.8.0 and then matches none of its keys: every id of the previous revision retires and every entity is allocated a new one. The conversion report's identity block says so (`retired` equals the old count, `carried` is 0). I dropped the bridge on purpose: carrying ids across needs a PVec call that matches by one key and writes another, 0.8.0's identity is opt-in and was a few hours old, and nothing persisted outside `.pvec.idmap` files depends on the old bytes. Start a new lineage from the first revision you convert with this version, and keep the id maps from now on.

What changed in a key: scheme 1 carries a 16-bit generator, a cell byte per path step (a MINSERT cell adds its row and column), at most 64 steps (the tail folds into a digest) and a digest for the class and layer of a handle-less entity. Scheme 2 hashes the paint parameters, the clip chain (with the form's bounding box), the optional content group name and a part number besides the curve.

Source breaks: `InstanceStep` has a new public field `cell`, `PdfPathEntity` has `oc_groups`, `ConversionReport` has `identity`, `entity_key` takes a `u16` generator and `pdf_entity_key` takes `paint`, `part` and `twin` where it took `duplicate`. Add `cell: None`, `oc_groups: Vec::new()` and `identity: None` to struct literals.

## `FsSink`

The third format argument is gone. Set the format via the builder; default is
`TileFormat::Png`.

```rust
// 0.2.0
let sink = FsSink::new("out", plan.clone(), TileFormat::Png);

// 0.3.0
let sink = FsSink::new("out", plan.clone()).with_format(TileFormat::Png);
```

There is no `FsSink::new_with_format`. This file said it "still compiles as a
deprecated alias" for three releases; it was already gone by v0.4.0 and the
crate carries **zero** `#[deprecated]` attributes, so nothing here is a
deprecated alias of anything (issue #950). The 3-arg call is a compile error
and the builder above is the only form.

## Free `generate_pyramid_*` functions → `EngineBuilder`

All five free functions plus `generate_pyramid_resumable` are removed. Replace
each call with `EngineBuilder::new(source, plan, sink)` and pick the engine
via `with_engine(EngineKind::...)` (omit it for `Auto`).

### Monolithic (in-memory)

```rust
// 0.2.0
let result = generate_pyramid(&raster, &plan, &sink, &config)?;

// 0.3.0
let result = EngineBuilder::new(&raster, plan, sink)
    .with_config(config)
    .run()?;
```

### Observed monolithic

```rust
// 0.2.0
let result = generate_pyramid_observed(&raster, &plan, &sink, &config, &observer)?;

// 0.3.0
let result = EngineBuilder::new(&raster, plan, sink)
    .with_config(config)
    .with_observer(observer)
    .run()?;
```

### Streaming

```rust
// 0.2.0
let result = generate_pyramid_streaming(&strip_src, &plan, &sink, &cfg, &observer)?;

// 0.3.0
let result = EngineBuilder::new(strip_src, plan, sink)
    .with_engine(EngineKind::Streaming)
    .with_memory_budget(cfg.memory_budget_bytes)
    .with_budget_policy(cfg.budget_policy)
    .with_observer(observer)
    .run()?;
```

### MapReduce (and the `_auto` variant)

```rust
// 0.2.0
let result = generate_pyramid_mapreduce(&strip_src, &plan, &sink, &cfg, &observer)?;
// or
let result = generate_pyramid_mapreduce_auto(&strip_src, &plan, &sink, &cfg, &observer)?;

// 0.3.0
let result = EngineBuilder::new(strip_src, plan, sink)
    .with_engine(EngineKind::MapReduce)
    .with_observer(observer)
    .run()?;
```

`EngineKind::Auto` (the default) picks Monolithic, Streaming, or MapReduce
based on the source kind and memory budget.

### Resumable

`generate_pyramid_resumable` is absorbed into `EngineBuilder` and works for
every engine, not just the monolithic path.

```rust
// 0.2.0
let result = generate_pyramid_resumable(
    &raster, &plan, &sink, &config, &observer, checkpoint_root,
)?;

// 0.3.0
let result = EngineBuilder::new(&raster, plan, sink)
    .with_config(config)
    .with_observer(observer)
    .with_resume(
        ResumePolicy::resume()
            .with_checkpoint_root(checkpoint_root)
            .with_checkpoint_every(64),
    )
    .run()?;
```

`ResumePolicy::overwrite()`, `::resume()`, and `::verify()` anchor the mode;
`with_checkpoint_every` and `with_checkpoint_root` tune persistence.
`Default` is `Overwrite`.

## Observers / events

`EngineEvent` now covers the full pipeline lifecycle:

- `SourceLoadStarted { source_description }`
- `SourceLoaded { width, height, format: PixelFormat, size_bytes }`
- `PlanCreated { levels, total_tiles, canvas_width, canvas_height }`
- `LevelStarted { level, width, height, tile_count }`
- `TileCompleted { coord }`
- `LevelCompleted { level, tiles_produced }`
- `StripRendered { strip_index, total_strips }` (Streaming)
- `BatchStarted { batch_index, strips_in_batch, total_batches }` (MapReduce)
- `BatchCompleted { batch_index, tiles_produced }` (MapReduce)
- `Finished { total_tiles, levels }`
- `PipelineComplete`

`EngineBuilder::with_observer(impl EngineObserver + 'static)` and
`with_observer_arc(Arc<dyn EngineObserver>)` feed every engine — Monolithic,
Streaming, and MapReduce — so a single observer implementation works against
all of them. `PixelFormat` is now public and re-exported at the crate root.

## Cargo features

| Feature | Default | Purpose |
|---|---|---|
| `pdfium` | off | Vector PDF rendering, `PdfiumStripSource`, `render_page_pdfium*` |
| `pdfium-static` | off | New in 0.3.0 — pulls in `pdfium` plus `pdfium-render/static` for static linking of libpdfium |
| `s3` | off | Gates `ObjectStoreSink` against a user-injected `ObjectStore` |
| `tracing` | off | Structured spans/events |
| `packfile` | off | `PackfileSink` (write tiles into a tar/zip), now with `PackfileSinkBuilder` |

`default = []`, so no features are enabled by default. MSRV is 1.99, edition
2024. That number is `rust-version` in `Cargo.toml` and
`tests/crate_doc_matches_the_crate.rs` holds both files to it; this line named a
floor three minor versions under the manifest's for as long as nothing checked
it (issue #950).

The table above is the feature set as of 0.3.0 and is deliberately left at
that. `README.md` and the crate root carry the current one, both checked
against `[features]`.

# Migrating from libviprs 0.4.0 to 0.5.0

0.5.0 is the largest breaking release this crate has shipped, grouped into
five stories plus a handful of independent items in the `Unreleased` block's
own preamble in [CHANGELOG.md](CHANGELOG.md). This section covers the storage
default flip, the new `TileFormat::Webp` variant, and five specific renames and
removals. For the rest, colour and
rounding changes that
move output bytes without touching a signature, the options-struct and `.v`
container group, and the group where the raster's tag decides instead of its
storage depth, read the preamble and follow its issue numbers into
`### Breaking`.

Three of the five renames below, the folded allocation refusals,
`GifError::BadPageNumber`, and `ConversionError::UnsupportedSampleKind`, name
things that were introduced and removed inside this same release and so
never shipped: GIF, FITS, OpenEXR and Radiance decoding, and JPEG XL and WebP
multi-page loading, did not exist in 0.4.0 at all, and neither did the code
paths their interim error shapes lived on. If you are upgrading from 0.4.0
there is nothing to migrate for those three; they are here because
CHANGELOG.md's `### Breaking` section names them, and a reader working out
whether a removal reaches them deserves to be told "nothing shipped" rather
than silence. The other two, `PixelFormat`'s new carriers and
`ConvolutionError::ZeroTimes`, are real: both existed in 0.4.0 in a form this
release changes.

## PMTiles storage, and where the default actually flips

For a Rust caller this section is additive and you can read it for the new
type rather than for a migration. Nothing here moves what your code writes.
It comes out of [EPIC F](https://github.com/libviprs/libviprs/issues/986),
which put PMTiles v3 in the crate.

Before 0.5.0 a pyramid was always a tree of loose files under `{z}/{x}/{y}`,
because `FsSink` was the only thing that could write one. From 0.5.0 there is a
second shape, and it is the one `PyramidStorage::default()` names: every tile,
the directories that index them and the pyramid's metadata in a single
`.pmtiles` file. At one pyramid it is a convenience. At 100k pyramids of 20k
tiles it is the difference between one file each and about 2 billion files in
total.

The behaviour that actually flips is the `viprs` command line, where
`viprs pyramid input.tif` writes an archive instead of a tree. That is
[libviprs-cli#54](https://github.com/libviprs/libviprs-cli/issues/54), a
different repository on a release of its own. The library stays sink-explicit,
which is what EPIC F's compatibility section asks of it.

### Nothing you wrote stops compiling

`EngineBuilder::new(source, plan, sink)` still writes the sink you hand it and
nothing else. No signature moved, `FsSink` did not move, `Layout` did not move,
and `EngineBuilder` grew no required argument. Your third argument already
names a sink, because it always had to:

```rust
// 0.4.0, and 0.5.0, byte for byte the same tree.
let sink = FsSink::new("output_tiles", plan.clone()).with_format(TileFormat::Png);
let result = EngineBuilder::new(&raster, plan, sink).run()?;
```

One command over your own tree tells you how exposed you are:

```sh
grep -rn 'EngineBuilder::new' src/
```

Every hit names its sink, so **if you are a Rust caller this particular change
costs you nothing** and you can skip to the next section. The release has other
breaks and they are below; this is not one of them. A default is
what a caller gets when they do not choose, and until 0.5.0 there was no way
not to choose.

### Where the choice lives now

`PyramidStorage` is the one place the decision is made, so nothing downstream
has to reinvent it:

```rust
use libviprs::{FsSink, Layout, PyramidStorage};

// The default, which is the part that is new.
assert_eq!(PyramidStorage::default(), PyramidStorage::PmTiles);

// The old behaviour, restored by naming it.
let storage = PyramidStorage::Directory;
let out = storage.output_path("output_tiles");   // `output_tiles`, unchanged
let sink = FsSink::new(&out, plan.clone());
```

For the archive, build a `PmTilesSink` over
`PyramidStorage::PmTiles.output_path(base)` and hand that to `EngineBuilder`
instead. Reading one back is the `pmtiles` module.

The `viprs` command-line flip is
[libviprs-cli#54](https://github.com/libviprs/libviprs-cli/issues/54) and has
its own notes; this file is the library.

### Path and extension rules

| You ask for | `PmTiles` writes | `Directory` writes |
|---|---|---|
| `city` | `city.pmtiles` | `city/` |
| `city.pmtiles` | `city.pmtiles` | `city.pmtiles/` |
| `city.PMTILES` | `city.PMTILES` | `city.PMTILES/` |
| `tiles.v2` | `tiles.v2.pmtiles` | `tiles.v2/` |

The extension is appended, never substituted. `PathBuf::set_extension` replaces
everything after the last dot, so it would turn `tiles.v2` into
`tiles.pmtiles` and drop the `v2`. A base that already ends in `.pmtiles` comes
back untouched, matched without case, because `city.PMTILES` and
`city.PMTILES.pmtiles` are two names for one file on macOS and Windows. If you
want `city.tif` to become `city.pmtiles`, hand it the stem rather than the
whole name.

`output_path` is path arithmetic. It reads nothing, creates nothing and checks
nothing; the sink is what touches the filesystem.

Writing one is atomic. The archive is staged into `<path>.tmp` and its
siblings, flushed with `sync_all` and renamed into place, so nothing exists at
`<path>` until the run finishes and an interrupted run never leaves a short
file wearing the name a complete one would. Two runs aimed at one archive would
share those staging names, so the second sink is refused when it is built.

### Two things an archive will not do

- **A layout that is not addressed by `(z, x, y)`.** An archive keys a tile
  on one `u64` derived from `(z, x, y)`, so `Layout::Xyz` and `Layout::Google`
  both fit and `Layout::DeepZoom`, `Layout::Zoomify` and `Layout::Iiif` do
  not: their level index is a tier rather than a zoom. Those three stay on the
  directory tree. `PyramidStorage::accepts_layout` answers which is which, and
  there is no coordinate migration in either direction: an XYZ tree and an
  archive of the same pyramid hold the same tiles at the same addresses.
- **`TileFormat::Raw`.** The spec has a tile type for PNG and one for JPEG and
  none for raw pixel bytes. Raw tiles keep working; they keep working in a
  directory.

### If you were already reading the tree yourself

A directory of tiles is a stable public artifact and it is not going anywhere,
so code that globs `{z}/{x}/{y}.png` off an `FsSink` run keeps working as long
as it keeps asking for `PyramidStorage::Directory`. What will break is code
that assumed the directory was the *only* thing a run could produce, and the
fix for that is to name the storage rather than to infer it from the path.

## The PMTiles writer deduplicates within a window now

The writer stored every distinct payload exactly once however far apart two
identical tiles arrived. From 0.5.0 it remembers a fixed number of them, so
**two identical payloads further apart than the window are stored twice**. This
comes out of [EPIC M](https://github.com/libviprs/libviprs/issues/1135), which
made the writer's memory independent of the payload count.

Most callers can skip the rest of this section. A photograph has no duplicate
tiles to miss, and a pyramid of mostly blank tiles has a handful of payloads
that recur constantly, so they never leave the window. What the window costs is
a pyramid with more distinct payloads than it holds *and* duplicates that
repeat at long range.

### One rename

```rust
// 0.4.0
let n = writer.distinct_payload_count();

// 0.5.0
let n = writer.staged_payload_count();
```

Same number in every case the window catches every duplicate, and the new name
is the honest one: it counts payloads staged, and two identical payloads the
window forgot between are two of them.

### Getting exact deduplication back

Size the window past the number of distinct payloads you expect. It costs 65
bytes a payload, across the window itself and the repeat table beside it:

```rust
use libviprs::pmtiles::writer::{Writer, WriterOptions};
use libviprs::pmtiles::TileType;

// The default, 8 MiB, which tracks 129,056 payloads.
let options = WriterOptions::default().with_tile_type(TileType::Png);

// Exact for a pyramid of up to about two million distinct payloads.
let options = options.with_dedupe_memory_bytes(2_000_000 * 65);
```

`with_dedupe_memory_bytes(0)` does not turn the window off. It buys the
smallest one there is, a single set of 8 payloads, because a writer with no
window would store every duplicate twice and nobody wants that as a setting.

### If you depend on a byte-identical archive

Two different insertion orders of the same tiles produced byte-identical
archives, and that still holds **whenever the window holds every distinct
payload**. Once it evicts, whether two identical payloads share a blob depends
on how far apart they arrived, so the archive is no longer a pure function of
the tile set alone.

If you compare archive bytes across runs, or publish a checksum, or otherwise
need a reproducible build, size the window as above and the property comes
back. Nothing else about the layout moved: the data region is still written in
tile id order, `clustered` is still `true`, and a reader sees no difference.

## `TileFormat` gains a `Webp` variant, so exhaustive matches stop compiling

This one is a real break for a 0.4.0 caller and it is the easiest to fix
(issue #1123). `TileFormat` is not `#[non_exhaustive]`, so a `match` on it
outside the crate has to cover every variant, and there is now a fourth:

```rust
match format {
    TileFormat::Png => ...,
    TileFormat::Jpeg { quality } => ...,
    TileFormat::Raw => ...,
    TileFormat::Webp => ...,   // add this arm
}
```

That is the entire migration. Nothing existing changed meaning, nothing moved,
and a build that does not match on `TileFormat` is untouched.

The variant was added this way on purpose rather than behind
`#[non_exhaustive]`. Adding the attribute first would have forced every
downstream match to grow a catch-all, and a catch-all is exactly what let five
sites *inside* this crate keep compiling while quietly doing the wrong thing
with a format they had never heard of. The compile errors are the feature.

**`Webp` carries no quality.** The encoder behind it
(`Raster::encode_webp`) is lossless and has no quality knob to point a number
at, so `Webp { quality }` would be an argument thrown away, and a semver time
bomb the day a lossy encoder lands. If you want a knob, the place it will
appear is `webp::Compression`, which is `#[non_exhaustive]` for that reason.

Reading side, one behaviour changes without a signature moving:
`PmTilesPyramidReader::describe()` used to answer `format: None` for a WebP
archive and now answers `Some(TileFormat::Webp)`, because the archive's tile
type determines the variant completely. JPEG is still `None` for a foreign
archive, since its quality lives only in the `vnd.libviprs` namespace.

The same method also gained a way to fail. If an archive's metadata cannot be
parsed **and** it carries a `vnd.libviprs` key, `describe()` now returns
`PyramidReadError::MetadataFromANewerLibviprs` naming the libviprs version that
wrote it, instead of quietly answering all-`None`. An archive with no
`vnd.libviprs` key still describes itself exactly as before, so nothing a
foreign go-pmtiles file does changes.

## An archive verify checks the source size and the overlap

Nothing stops compiling here. What changes is which archives
`ResumeMode::Verify` accepts, and it is strictly fewer (issue #1130).

A `pyramid_verify` run now compares two more things from the archive's
`vnd.libviprs` metadata against the plan in front of it: the source raster's
pixel dimensions, and the overlap the run was planned with. Both were in the
file all along and both were dropped on the way out.

They are worth the break because nothing else in that verify can see them. A
pyramid's level range is its longest side rounded up to a power of two, and
each level's grid is that level's size divided by the tile size and rounded up,
so a 4000x4000 source and a 4096x4096 one at tile 256 plan thirteen identical
levels, identical grids, and exactly the same 349 coordinates. Every check
passed on an archive generated from a different picture. Overlap does not touch
the grid at all, so two plans that disagree about it are byte-identical in
`levels` and have no tile's pixels in common.

**If your archives were written by this crate's `PmTilesSink`, nothing to do.**
The sink has always recorded both, from `plan.image_width` / `plan.image_height`
and `plan.overlap`, so a verify against the plan that wrote the archive passes
exactly as before.

**If an archive carries no `vnd.libviprs.source` object, the verify now
refuses it.** That is an archive assembled from tiles rather than generated
from a raster, and the refusal names what is missing:

```text
Verify: the pyramid does not record the source size it was generated from,
so there is nothing to check this plan against
```

The reasoning is the same one that already applied to the tile size: a pyramid
that will not say how it was made cannot be checked against a plan, and
"cannot be checked" is a refusal rather than a pass.

**There is no workaround, and an earlier draft of this section offered one that
cannot be followed.** It said to verify against a plan built from what the
archive records. The archives this refuses are exactly the ones that record
nothing, so there is nothing to build a plan from. Two routes that do work:
regenerate the archive with this version, which writes the namespace; or check
it structurally instead of against a plan, with
`PmTilesPyramidReader::structural_summary`, which walks the archive's own
consistency and asks nothing about a plan.

## `bytes_read` is 0 for a PMTiles verify of a local archive

Not a break in the API and visible in the numbers, so it is here rather than in
the changelog alone. A verify that takes each tile's stored length out of the
index did not read the payloads, so it reports none. Reporting the summed
lengths would be the same dishonesty the change exists to remove: a run saying
it read an archive it did not read.

Read `EngineResult::tile_evidence` to tell the two apart.
`TileEvidence::LengthsFromTheIndex` is the length path and comes with
`bytes_read: 0`; `TileEvidence::PayloadsRead` means every byte came off the
storage and `bytes_read` is their total. A verify over a remote archive is
always the second.

## `PyramidReader::self_check` is deprecated

Only for implementors of the trait, and it still compiles.

`pyramid_verify` asks `PyramidReader::structural_summary` directly now, so
nothing calls `self_check` and an override of it is dead code that the compiler
is happy with. If you put a structural walk there, move it to
`structural_summary`, which answers the same check and the addressed count from
one walk.

Do not make `structural_summary` delegate back to `self_check` to keep an
override alive. `self_check`'s default already calls `structural_summary`, so
the pair recurses until the stack runs out.

One thing this does **not** fix, worth knowing because it looks like it
should. `tile_coord_to_zxy` ignores `layout`, so an `Xyz` archive and a
`Google` archive of one source are byte-identical apart from a string in the
metadata. The layout check compares that annotation, not the tiles.

## JPEG tiles are 4:2:0 now, and their bytes move

Nothing stops compiling. This is a change in what comes out.

A JPEG tile used to be 4:4:4 with the standard Annex K Huffman tables, because
the tile path handed the encoder a quality and nothing else (issue #1132). It
is 4:2:0 with tables built from the tile now on the content that can take it,
and `JpegSubsample::Auto` is what makes that choice.

`Auto` asks two questions (issue #1134). **Quality first**, which is libvips'
`subsample_mode=auto`: at quality 90 or above there is no subsampling at all,
so asking for 90 gets you full chroma whatever the picture is. **Then the
content**, which libvips does not do: below quality 90 the encoder counts the
2x2 blocks where subsampling would move a chroma sample by more than eight
levels, and keeps full chroma once more than one block in 256 is like that. So
a drawing subsamples and a coloured sheet does not, without anyone choosing per
file.

On a 256x256 tile at the default quality of 85, measured here: a blank tile
falls from 2419 to 668 bytes, a black-on-white drawing from 17729 to 14313 at
the same 38.9 dB, and a photograph from 11826 to 10125 at the same 36.7 dB.
Coloured line art was the one case that paid for the subsampling rather than
only banking it, 35.01 dB down to 30.05, and it is the case the content check
now keeps at 4:4:4 on its own.

Over a whole 1479-tile vector CAD sheet the content check changes nothing: the
pyramid is byte-identical either side of it, because black ink on white paper
has no chroma to keep. `docs/tile-codec-benchmarks.md` has that run.

What it means for you:

- **Every JPEG tile differs from one an older libviprs wrote.** If you diff
  regenerated output against stored output, every JPEG tile is a difference.
- **`_shared/blank_<hash>.jpeg` filenames move**, because the stem is a digest
  of the deduplicated payload and the payload changed.
- **A regenerated manifest's per-tile checksums differ** from an old
  manifest's, for the same reason.
- **`viprs verify` over an existing tree is unaffected.** It does not
  byte-compare an encoded tile against a fresh encode, so a tree an older
  version wrote still verifies against its own manifest.
- **`Raster::encode_jpeg_options` and `jpegsave_buffer` honour the subsample
  mode** they have always accepted. A caller passing `JpegSubsample::Off` was
  getting 4:4:4 by accident and still gets it; a caller passing `On` was
  getting 4:4:4 and now gets what it asked for. **Neither consults the
  content**, so `On` is how you ask for unconditional 4:2:0 and it stays
  unconditional.
- **Encoding is about 1.9x slower per tile**, because the tables are built from
  the tile and that means transforming it twice. Decoding is untouched.

## `PixelFormat` gains signed and 32-bit carriers

`PixelFormat` was already `#[non_exhaustive]`, so an exhaustive match on it
was already a compile error before this release; that is not what moves.
Four carriers join it: `Int8`, `Int16`, `Int32` and `Uint32` (all
`NonZeroU16`-banded, the same shape as `Multi8` / `Multi16` / `FloatF32`),
covering libvips's signed and 32-bit integer carriers (issues #516, #517,
#532, #759, #887, #905, #931).

What actually breaks is a byte-width or colour-type assumption. Before this
release `bytes_per_channel() == 4` meant "this is a float format"; now
`Uint32` and `Int32` are 4 bytes too, and neither is a float. Before this
release `bytes_per_channel() == 1` meant "unsigned 8-bit"; `Int8` is 1 byte
and signed. Code that inferred a sample's type from its width needs
`PixelFormat::kind` instead, which answers a `pixel::SampleKind` (`U8`,
`U16`, `U32`, `I8`, `I16`, `I32`, `F32`) through a match with no wildcard arm,
so a future carrier fails to compile here rather than silently reading as the
wrong type:

```rust
// 0.4.0, silently wrong once Int8 / Int16 / Int32 / Uint32 exist
let is_float = format.bytes_per_channel() == 4;

// 0.5.0
let is_float = format.kind() == SampleKind::F32; // or format.is_float()
```

A handful of ops that count or sum pixels change their output format as a
direct consequence: `profile` and `project` now emit `Int32`, and the
histogram and `hough_*` family now emit `Uint32` instead of saturating a
16-bit one. Each is its own `### Breaking` entry in CHANGELOG.md, because the
interesting part is the value each now carries rather than the format name.
`Jp2kError::SignedComponent` is also gone: it existed only because
`PixelFormat` had no signed carrier to decode a signed JPEG 2000 component
into (issue #905).

## `SourceError::AllocLimitExceeded` is the one allocation-refusal shape, and it is new

Native GIF, FITS, OpenEXR and Radiance decoding did not exist in 0.4.0, so
the five per-format refusals CHANGELOG.md's `### Breaking` section describes
folding, `GifError::AllocLimitExceeded`, `FitsError::AllocLimitExceeded`,
`ExrError::AllocLimitExceeded`, `RadianceError::AllocLimitExceeded` and
`JxlError::AllocLimitExceeded`, were an interim shape #632 introduced and
#686 folded away before any of them reached a release. Upgrading from 0.4.0
means matching the final shape directly, with nothing to migrate from:

```rust
Err(SourceError::AllocLimitExceeded {
    geometry: Some(DeclaredGeometry { width, height, .. }),
    needed_bytes,
    ..
}) => ...
```

Both the enum and `DeclaredGeometry` are `#[non_exhaustive]`, so a
destructuring match needs `..` in both places. Simpler still, call
`err.is_alloc_limit()` instead of matching by hand: it answers `true` for
this variant, for `JxlError::DecoderAllocLimitExceeded` (a separate ceiling,
because it is `jxl-oxide`'s own tracker refusing a buffer it does not report
a size for), and for the refusal that JPEG, PNG, single-image TIFF and WebP
report through `image`'s own limiter as `SourceError::Decode`. All three
shapes are an allocation refusal; only two of them are something you can
destructure.

## `SourceError::PageOutOfRange` is the one page-refusal shape, and it is new too

GIF's animated load, and WebP's and JPEG XL's own multi-page support, are all
new since 0.4.0, so this refusal never had a 0.4.0 shape to preserve either.
GIF's own page-window check went through one interim spelling first,
`GifError::BadPageNumber` (its field for how many frames the file held was
called `frames`), before #845 folded it into the same
`SourceError::PageOutOfRange` the WebP and JPEG XL loaders use. Upgrading
from 0.4.0 means matching the final shape directly:

```rust
Err(SourceError::PageOutOfRange { format, page, pages, .. }) => ...
```

`format` is `"gif"`, `"webp"` or `"jxl"`, whichever loader is in play; the
field is called `pages` on this shared variant.

## `ConvolutionError::ZeroTimes` is `TimesOutOfRange`, and this one shipped

`ConvolutionError::TimesOutOfRange { times, min, max }` replaces
`ConvolutionError::ZeroTimes` and refuses both ends of `compass`'s `times`
range instead of only zero (issue #947); `min` is `1` and `max` is `1000`,
matching what `vips compass` itself accepts.

This is the one rename on this page where the old spelling really did ship:
`ConvolutionError::ZeroTimes` shipped in `v0.4.0`. A 0.4.0 caller matching it
by name has to move to `TimesOutOfRange`. `ConvolutionError` is
`#[non_exhaustive]`, so a wildcard arm already compiles today and simply
stops seeing the old variant once you upgrade.

## `ConversionError::UnsupportedSampleKind` never shipped

It was added and removed inside this same release (issue #931), and nothing
in the crate ever constructed it.
`ConversionError::UnsupportedSampleKind` has never been in a release.
If your code matches it, delete the arm; there is nothing to replace it
with, and `ConversionError` being `#[non_exhaustive]` means the match still
compiles either way.

This is unrelated to `BandError::UnsupportedSampleKind`,
`ExtractError::UnsupportedSampleKind`, `JxlError::UnsupportedSampleKind` and
`MosaicError::UnsupportedSampleKind`, which live on different enums and are
not going anywhere.

# Migrating from libviprs 0.5 to 0.6.0

## A rendered PDF page is the size libvips gives

A PDF page rendered at a DPI used to come out 0 to 2 px smaller than the page
at that DPI, and by how much depended on the page size (issue #1199). Now the
raster is `rint(points * (dpi / 72.0))` per axis, which is what libvips
`pdfload[dpi=N]` gives, and the page is stretched into a bitmap of exactly
that size. At 300 dpi:

| Page | 0.5.x | now |
| --- | --- | --- |
| Letter | 2549x3299 | 2550x3300 |
| Tabloid | 3299x5098 | 3300x5100 |
| ARCH D | 7199x10799 | 7200x10800 |
| A3 | 3507x4959 | 3508x4961 |
| A1 | 7015x9932 | 7016x9933 |

You only need to do something if you have output on disk at the old sizes (a
pyramid or an archive planned from a 0.5.x raster) and you will add to it or
re-render part of it. Everything that reads a finished tree or archive keeps
working, because those describe their own size.

To keep rendering the old sizes, pass the policy:

```rust
use libviprs::{PageSizing, PdfiumStripSource, render_page_pdfium_with};

// Before: render_page_pdfium(path, 1, 300)
let raster = render_page_pdfium_with(path, 1, 300, PageSizing::LegacyTruncated)?;

// Before: PdfiumStripSource::new_streaming(path, 1, 300)
let source = PdfiumStripSource::builder(path, 1, 300)
    .mode(libviprs::PdfiumRenderMode::Streaming)
    .sizing(PageSizing::LegacyTruncated)
    .build()?;
```

`render_page_pdfium_budgeted_with` and `extract_page_image_dpi_with` take the
same argument. `PageSizing::LegacyTruncated.pixel_dims(w_pts, h_pts, dpi)`
gives the size 0.5.x rendered, so a planner that needs the old numbers can
ask for them. One difference carries over from 0.5.x: a cached
`PdfiumStripSource` reported the raster it rendered, and a streaming one
reported the truncated size before pdfium's aspect-fit, which can be a pixel
larger. `LegacyTruncated` keeps both.

If you planned the pyramid yourself in `f64` (iasbuilt/server did), the
`Exact` size is what you were computing, give or take the rounding, so the
mismatch error `plan describes 3300x5100 but source is 3299x5098` goes away
without any change on your side. `PageSizing::Exact.pixel_dims` is the
function to plan with.

`PageSizing` is `#[non_exhaustive]`, so a `match` on it needs a wildcard arm.

## `pdf_info` reports the CropBox, not the MediaBox

Fixed in 0.6.1 (issue #1209). `pdf_info` used to report the MediaBox of
every page. pdfium and libvips render a page into its CropBox clipped to the
MediaBox, so for a page with a CropBox the info size was bigger than the
raster the render gave, and `pdf info --dpi`, `plan` and any buffer sized from
`PdfPageInfo` were off by the margin. Now `width_pts` and `height_pts` are the
size of the box that is rendered (CropBox within MediaBox, both inherited
through the page tree, then `/Rotate`), so
`PageSizing::Exact.pixel_dims(width_pts, height_pts, dpi)` is the render's
size. A page without a CropBox reports what it did before.

You only need to do something if you relied on `pdf_info` returning the full
MediaBox of a cropped page. `/UserUnit` is still not applied, since the render
ignores it. The MediaBox itself is no longer lost when it sits on the `/Pages`
node: that case used to report 0x0.

# Migrating from libviprs 0.6 to 0.7.0

0.7.0 was cut once on 2026-11-25 and tagged as v0.7.0 on 2026-12-04, but it was never published to crates.io (the newest release there is 0.6.1), so the breaking changes that landed after that cut go out in the same release. The types these sections change (`Annotation`, `PvecConversionOutput`, the PDF page reader's records and `WriteConfig`) are all new since 0.6.1, so code written against the 0.6.1 crate does not hit any of them; the notes are for code that built against `main` by git revision in between. What a 0.6.1 build does pick up is `dwg-acadrust` as a default feature, and `default-features = false` turns it off again.

## `Annotation::Fill` gains `pattern_lines`, so struct literals and exhaustive patterns stop compiling

This one is for a crate that implements `DwgProvider::annotation` or matches `Annotation::Fill` (issue #1670). `Annotation` is `#[non_exhaustive]` but its variants are not, on purpose, for the reason `TileFormat` gives above: the compile error is the feature. A struct literal now needs the new field, and a pattern that names every field needs it or `..`:

```rust
Annotation::Fill {
    rings,
    elevation,
    normal,
    pattern,
    rgba,
    unread_loops,
    pattern_lines: Vec::new(), // add this; a pattern fill puts its `PatternLine`s here
}
```

`pattern_lines` is empty for a solid fill and for a provider that does not read a hatch's pattern; a plot then draws a pattern hatch as nothing, as before. `PvecConversionOutput` also gains `hatch_patterns`, which only matters to code that builds one with a struct literal. `PdfPlot` gained builder options and the new face of its text, none of which changes a call that compiled.

## `Annotation::Text` gains `oblique`, so struct literals and exhaustive patterns stop compiling

Same shape as the `pattern_lines` change above, for a crate that implements `DwgProvider::annotation` or matches `Annotation::Text` (issue #1790). A struct literal needs the new field, and a pattern that names every field needs it or `..`:

```rust
Annotation::Text {
    position,
    height,
    rotation,
    content,
    normal,
    width_factor,
    oblique: 0.0, // add this; a TEXT or ATTDEF puts its oblique angle here, in radians
    anchor,
    fit,
    block_width,
    line_spacing,
}
```

`oblique` is 0.0 for upright text and for MTEXT. A plot clamps it to 85 degrees either way, as AutoCAD does, and only an SHX run uses it; the embedded TrueType face draws upright as before.

## The PDF page reader's records gain fields

This one is for a crate that builds or destructures what `pvec::pdf_vector` and `pvec::pdf_text` hand back (issue #1742). These types aren't `#[non_exhaustive]`, so a struct literal, or a pattern without `..`, has to name the new fields:

- `PdfPathEntity::pattern_unread` (`false` for a fill whose pattern is read, or that has none)
- `PdfTextRun::paint_order` and `PdfImagePlacement::paint_order` (one counter over runs and pictures)
- `PdfFormClip::first_paint_order` and `end_paint_order` (the runs and pictures inside the form's box)

## `WriteConfig` gains `producer_version`, so struct literals stop compiling

This one is for a crate that writes PVEC through `pvec::writer::write_geometry` and builds its `WriteConfig` with a struct literal (issue #1805). `WriteConfig` is not `#[non_exhaustive]`, so the literal needs the new field:

```rust
WriteConfig {
    unit,
    leaves,
    producer_version: None, // add this; None records this crate's version, as before
}
```

The field is `#[doc(hidden)]`. It is there so the determinism gate can write a fixed version and survive a version bump, and `None` is the only value a caller needs.

# Migrating from libviprs 0.7 to 0.8.0

0.8.0 is the first release on crates.io after 0.6.1, so a caller coming from the registry reads the 0.6 to 0.7.0 notes above as well as these. Everything below landed after the 0.7.0 tag.

## `PdfTextRun`, `PdfImagePlacement`, `PvecConversionOutput` and `PdfConversionOutput` gain fields

`PdfTextRun` and `PdfImagePlacement` gain `text_clipped` (issue #1844), and `PvecConversionOutput` and `PdfConversionOutput` gain `id_map` (issue #1842). None of the four is `#[non_exhaustive]`, so a struct literal of one outside this crate needs the new field (`text_clipped: false`, `id_map: None`), and a pattern that names every field needs it or `..`. The two output types are only ever returned, so most callers only read them.

## The ACadSharp provider is a crate of its own

0.8.0 drops the `dwg-acadsharp` feature and the `cad::acadsharp` module (issue #1826). The provider
did not change: it moved to `libviprs-dwg-acadsharp`, a crate in this repository
(`crates/libviprs-dwg-acadsharp`) that is never published, because `acadsharp-rs` is a git
dependency with a native archive behind it and crates.io takes neither.

Depend on it by git, and take libviprs from the same git revision (or point
`[patch.crates-io] libviprs` at it). The companion names libviprs by path inside the repository,
so a libviprs from crates.io next to it is a second copy of the crate, and its `AcadSharpDecoder`
would implement the other copy's `CadDecoder`. Then swap the paths:

```rust
// 0.7.0, with --features dwg-acadsharp
use libviprs::cad::acadsharp::{AcadSharpDecoder, ProviderLimits};
let decoder = decoder_for(ProviderKind::AcadSharp, true)?;

// 0.8.0, with libviprs-dwg-acadsharp as a dependency
use libviprs_dwg_acadsharp::{AcadSharpDecoder, ProviderLimits};
let decoder: Box<dyn CadDecoder> =
    Box::new(AcadSharpDecoder::new()?.with_limits(ProviderLimits::hardened()));
```

`ProviderKind::AcadSharp` is gone, so `decoder_for` and `default_decoder` only build acadrust.
Everything that takes a `CadDecoder` or a `CadDrawing` takes the ACadSharp one as before.

## `PmTilesError::UnsupportedTileFormat` names the format as text (issue #1853)

The `format` field is a `&'static str` now (`"raw"`), where it was a `sink::TileFormat`. The PMTiles error type no
longer reaches into the sink layer.

```rust
// 0.7.x
Err(PmTilesError::UnsupportedTileFormat { format: TileFormat::Raw }) => {}

// 0.8.0
Err(PmTilesError::UnsupportedTileFormat { format: "raw" }) => {}
```

## The PMTiles constructors lose the `try_` prefix, and the validator shares the reader's directory limit (issue #1853)

Nothing infallible sits next to these, so the prefix said nothing. Renamed, same signatures:

- `Reader::try_open`, `Reader::try_new` to `Reader::open`, `Reader::new`
- `Writer::try_new` to `Writer::new`
- `FileRangeReader::try_open`, `FileRangeReader::try_from_file` to `FileRangeReader::open`, `FileRangeReader::from_file`
- `Header::try_decode` to `Header::decode`
- `TileType::try_from_tile_format` to `TileType::from_tile_format`
- `Metadata::try_from_json` to `Metadata::from_json`

`ValidationLimits::default().max_directory_bytes` is `reader::MAX_DIRECTORY_BYTES` (4 MiB), where it was 16 MiB, so the
validator no longer passes a directory the reader refuses. Set it back with `with_max_directory_bytes` if you need the old ceiling.

`Writer::add_tile(z, x, y, bytes)` hashes the payload itself. The old five-argument form, where you hand in the digest you already computed, is now `Writer::add_tile_with_hash(z, x, y, bytes, digest)`. A call that passed `content_hash(bytes)` can drop the last argument.
