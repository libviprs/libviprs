# DWG providers behind `pvec::DwgProvider`

The analytic path (Epic N) reads a drawing through one seam, `pvec::DwgProvider`. Nothing past that
seam names a reader.

## The default is acadrust, and nothing defaults to acadsharp-rs

* **acadrust** is the default provider and the only one Epic N builds on (`pvec::dwg_acadrust::AcadrustProvider`,
  feature `dwg-acadrust`). It is pure Rust, needs no native library and is the provider every test and
  every report names first. The decision is on the closed #1239.
* The tile path reads acadrust by default too: `cad::acadrust::AcadrustDecoder` is a `cad::CadDecoder` over
  `AcadrustProvider`, and `vector::convert::default_decoder` returns it.
* **acadsharp-rs** is opt-in, experimental and documented as such. It is the ACadSharp decoder behind
  `cad::CadDecoder` (the tile path), and since #1826 it lives in `libviprs-dwg-acadsharp`, an unpublished crate
  of this workspace (`crates/libviprs-dwg-acadsharp`), so it is off by default in the plainest sense: libviprs has
  no feature and no dependency that reaches it. A caller builds its `AcadSharpDecoder` and uses it as any
  `CadDecoder`. It owns a native library, so a build of libviprs never fetches or links it. It is not a `pvec::DwgProvider` today: a second `DwgProvider` over it
  waits on libviprs-dep#161 and a released wire version 3.
* Cargo's default feature set includes `dwg-acadrust` and nothing else, so `cargo build` has the
  acadrust reader and never fetches or links acadsharp-rs, which is experimental. No `src/pvec`
  code mentions acadsharp-rs.

`tests/pvec_1079_provider_default.rs` enforces all three: the default feature closure holds acadrust and never
acadsharp-rs, libviprs names `acadsharp-rs` in no dependency and no feature, and no
non-comment line of `src/pvec` names it. The same test checks that this page keeps saying so, and that its
own checks fail when `Cargo.toml` is mutated to default to acadsharp-rs or to default to nothing.

## Switching or adding a provider

A provider implements `DwgProvider` and nothing else. It is held to acadrust's answers with the harness in
[provider-differential.md](provider-differential.md), which is generic over `DwgProvider`, so a second
provider is one more `Matrix::run` and needs no trait of its own.

libviprs has no LibreDWG dependency of any kind: no Cargo feature, build script, CI row, script or test builds
or runs it. The `DwgProvider` seam stays pluggable, so an out-of-tree crate can implement it and be held to
acadrust's answers by the same harness. Anything LibreDWG produced for a test, such as the exported PDFs of
[pvec-dwg-pdf-differential.md](pvec-dwg-pdf-differential.md), is committed as a static file with its
provenance (the exporter, versions, options and the sha256 of the source tarball in `exporter.txt`), and the
tests only read it. `tests/pvec_1079_provider_default.rs` checks the build side of that.
