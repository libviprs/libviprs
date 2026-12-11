# Vector providers: the ACadSharp dependency, and building without it

The vector path (DWG to a streamable PMTiles archive) has one seam where a drawing
format enters: the `CadDecoder` trait. Everything after it, the tiler, the MVT
encoder, the PMTiles writer and the whole of `libviprs::vector::convert`, works on
`cad::Primitive` values and never sees a parser. A provider is whatever sits on the
other side of that trait.

> **ACadSharp is experimental.** acadrust is libviprs' default DWG provider (the `dwg-acadrust`
> feature, on by default). The ACadSharp provider described here is kept, opt-in and not removed,
> and it is the only path that needs a native library. The core's `default_decoder` returns the
> acadrust `CadDecoder` (libviprs/libviprs#1485); `viprs vector` follows once its `--provider` flag
> lands (libviprs/libviprs-cli#140).

The default provider for the tile path is acadrust (`cad::acadrust`, feature `dwg-acadrust`), pure Rust, with nothing
to install. The rest of this note is about the experimental ACadSharp provider, reached through the `acadsharp-rs` crate.
Since #1826 it is not part of libviprs at all: it is `libviprs-dwg-acadsharp`, an unpublished crate in this
workspace (`crates/libviprs-dwg-acadsharp`), and it is the only thing in the workspace that needs a native binary.

## What the ACadSharp provider depends on

```text
libviprs-dwg-acadsharp  -->  acadsharp-rs  -->  NativeAOT archive
(a cad::CadDecoder)           (safe decoder)     (ACadSharp, from libviprs-dep)
```

* `acadsharp-rs` is a git dependency pinned by revision in `Cargo.toml`, because it
  is not on crates.io yet. Only `libviprs-dwg-acadsharp` names it, and that crate is
  `publish = false`, so the libviprs on crates.io never mentions it. It is only fetched
  and compiled when you build that crate (`cargo build -p libviprs-dwg-acadsharp`).
* The decoder itself is ACadSharp compiled with NativeAOT by `libviprs-dep`, shipped
  as a release archive (`acadsharp-linux-x64.tgz`, and a macOS arm64 one). Nothing
  needs .NET at run time: `acadsharp-rs`'s build script links the archive.
* That build script finds the archive through `ACADSHARP_NATIVE_DIR` (a directory
  holding `lib/` and `metadata/LINKINFO.json`) or the cache under
  `$CARGO_HOME/acadsharp-native/`. It downloads nothing. With no archive the crate
  still builds, and the decoder reports that it is unlinked when you call
  `AcadSharpDecoder::new()`. That is a `CadError::Provider`, not a missing type.
* The reader is not a sandbox. A drawing you did not make should be opened with
  `ProviderLimits::hardened()` (the `--hardened` flag on the CLI) and run in a
  process with its own memory and wall-clock ceiling. See
  `docs/vector-performance-report.md` for what that was measured to hold.

Supported DWG versions are AC1014 through AC1032 (R14 to 2018). That is seven
version stamps, listed in `SUPPORTED_DWG_VERSIONS` (`crates/libviprs-dwg-acadsharp/src/lib.rs`): AC1014,
AC1015, AC1018, AC1021, AC1024, AC1027 and AC1032, and the probe accepts exactly
those. That the reader decodes all of them is checked outside this repository, in
`libviprs/acadsharp-rs-tests`, which keeps one drawing per version
(`fixtures/dwg/sample_AC1014.dwg` to `sample_AC1032.dwg`) and the records each one
must produce (`fixtures/expected/SUMMARY.md`). A stamp outside the list, or a drawing
the native reader refuses anyway, is not opened.

## Building without it

The ACadSharp provider is never in a libviprs build. A plain `cargo build` has the pure-Rust
acadrust reader (the default `dwg-acadrust` feature, behind `pvec::DwgProvider` and the
tile-path `CadDecoder`) and no native dependency. `--no-default-features` drops acadrust too, for a build with no DWG
reader at all, and everything that does not read a DWG still works:

```text
cargo build                              # acadrust: the PVec provider and the tile-path CadDecoder
cargo build -p libviprs-dwg-acadsharp    # the experimental ACadSharp CadDecoder, a crate of its own
cargo build --no-default-features        # no DWG reader at all
```

`vector::convert::default_decoder` returns the acadrust decoder (`cad::acadrust::AcadrustDecoder`)
whenever `dwg-acadrust` is on, which it is by default, and needs no native library. ACadSharp is
not a `ProviderKind` any more (#1826): build `libviprs_dwg_acadsharp::AcadSharpDecoder` and hand it
to `convert` like any `CadDecoder`. acadrust draws lines, polylines, arcs, circles, ellipses, splines
and text, hatch loops as polygons (filled when the hatch is solid) and 2D SOLID as a filled
polygon, MTEXT at its attachment point, leader lines, multileader and tolerance text and block
attributes, expands INSERTs and draws DIMENSIONs from their blocks, and reports every other
entity class it does not flatten (points, mlines and the rest) as an
`UNSUPPORTED_ENTITY` diagnostic instead of dropping it quietly.

Without `dwg-acadrust`:

* `vector::convert::default_decoder` returns `ConvertError::ProviderNotBuilt`, whose
  message names the `dwg-acadrust` feature to rebuild with.
* `inspect` and `check` (archive info and validation) are unaffected, because they
  read a PMTiles file and not a drawing.
* `convert` and `report` take any `CadDrawing`, so a decoder you wrote yourself, or
  the provider of some future native-Rust reader, converts exactly the same way.

In the command line, `viprs vector info` and `viprs vector validate` work in every
build. `views`, `build` and `report` open a DWG, so a build without the feature
exits 1 with the same message instead of a generic "unsupported format".

## Running an uploaded drawing: the worker is the sandbox

This is the one thing to read before you put `viprs vector build` (or `build_archive_from_view`)
behind an upload form. The library cannot stop a native call that does not return, and a static
library is packaging, not a sandbox, so the limits that always hold are the process's.

1. Open the drawing with `ProviderLimits::hardened()` (`--hardened` on the CLI). It bounds input
   size, entities, string length, points per record, block depth and output bytes, and
   `tests/vector_1391_limits.rs` shows each of those bites.
2. Run each conversion in a child process, never in the service process.
3. Give the child a memory ceiling. `ulimit -v` works, and a container or cgroup limit
   (`docker run --memory=256m`) is stronger, because the child is then OOM-killed (exit 137)
   instead of failing an allocation.
4. Give the child a wall-clock limit and kill it from the parent when it passes. Set
   `TilerConfig::deadline` as well, so a run that is still handing over primitives stops by itself
   with exit code 3 before the supervisor has to.
5. A killed process cannot clean up. It leaves `<dest>.tmp.data` and `<dest>.tmp.idx` beside the
   destination and never the destination itself, because the archive is renamed into place only
   when whole. After you reap the child, sweep those two names.

`docs/vector-performance-report.md` has the measurements behind each step, and
`tests/vector_1036_worker.rs` is a worker that does all of it.

## Writing another provider

Implement `CadDecoder` (probe and open) and `CadDrawing` (views and decode). The
contract, including what a decoder owes the `DecodeReport`, is in the `libviprs::cad`
module documentation, and that page's example is a complete decoder built from a
loop. A provider crate that depends on libviprs and hands its own decoder to
`vector::convert::convert` needs nothing else from this crate.
