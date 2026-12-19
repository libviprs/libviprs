# PVec conversion benchmarks

This is the procedure and the numbers for what a DWG to PVec conversion costs. It follows the
convention of `docs/pmtiles-benchmarks.md`: `#[ignore]`d harness tests run with `--ignored
--nocapture`, no `criterion`, no `benches/`, a counting allocator for the tracked figures and
`VmHWM` for the process peak. The six drawing classes every figure is measured on are pinned in
`tests/fixtures/pvec_bench_corpus.json` (#1429), and the committed baselines live in
`tests/fixtures/pvec_bench_baseline.json`.

## New rows go to the store

New PVec benchmark rows are not added to the tables below. They go to the benchmark store in libviprs-bench, and `tools/report/build.sh` there builds the report page (`report/index.html`) from it in one command. The rules are in the rulebook, [docs/BENCHMARKS.md](https://github.com/libviprs/libviprs-bench/blob/main/docs/BENCHMARKS.md), under "After a run". The tables here stay as the dated record. Part of libviprs-bench#174.

## Rules every row follows

- Each figure is the median of three runs, with the min and max printed beside it. A cell that
  takes milliseconds is run in a batch inside each sample, so a sample is at least a quarter second.
  A row whose spread is over 20% is marked `unstable` and never gates.
- A run waits for a quiet host: the one-minute load average under the cpu count for three polls in
  a row. If that never happens the run refuses and prints the loads it saw, and it checks again at
  the end and discards the run if the host got busy. A number taken under load is not reported.
- Every row names its platform (`<arch>-<os>-<host>`, from `LIBVIPRS_BENCH_HOST`, which a run must
  set). arm64 rows come from mercury (native). x86_64 rows are not taken: benchmarks run on mercury only, through the queue, mercury is arm64, and a local emulation is not a measurement. The x86_64 rows that exist are the older native MARS and NAS runs, kept as the record.
- A row with a blank column is not published, the harness fails instead.

## Provider extraction (N8.2, #1433)

`tests/pvec_provider_bench.rs` measures the provider's own cost: open the drawing and resolve
model space through `BlockResolver::flatten` (every INSERT expanded, no provenance sink), and
nothing after that. Normalization is not fed, so the number is the provider's alone.

```text
LIBVIPRS_BENCH_HOST=mars cargo test --release --features pvec-convert \
    --test pvec_provider_bench -- --ignored --nocapture provider_bench
```

Set `LIBVIPRS_BENCH_BASELINE_OUT=path` to write the rows in the baseline's shape. Against the
committed baseline a run fails on more than 10% loss of entities per second or more than 15% growth
in the tracked allocation peak, on a stable row.

Columns: `entities` (flattened leaves), `entities_per_s` (median, min, max), `allocated_bytes` (all
bytes requested in one extraction), `tracked_peak` (peak of the live heap above where the run
started), `peak_rss_bytes` (process high-water mark, reset per cell), `block_frames` (block
instances opened), `advanced_curve_share` (splines over leaves).

Measured on MARS (x86_64-linux-mars, native, 28 cpus), release build, third full run, which is the
committed baseline:

| cell | entities | entities/s (median) | allocated bytes | tracked peak | peak RSS | block frames | advanced-curve share |
|---|---|---|---|---|---|---|---|
| simple | 1,000 | 395,377 | 9,258,183 | 7,718,017 | 58,736,640 | 0 | 0 |
| block_heavy | 22,440 | 389,585 | 68,651,353 | 15,244,354 | 74,412,032 | 11,220 | 0 |
| spline_heavy | 10,000 | 389,986 | 101,479,338 | 79,148,295 | 139,296,768 | 0 | 1 |
| large_industrial | 1,025,000 | 980,902 | 2,367,328,094 | 1,683,836,880 | 3,450,322,944 | 75,000 | 0 |

Three full runs on the same host disagreed with each other by more than any one run disagreed with
itself: `simple` came out at 455,451, 395,377 and a first unbatched 357,825 entities per second, so
the 10% regression gate has about that much noise under it on the smallest cell. The committed
baseline is the lowest of the batched runs for that reason. The other cells stayed within 9% of each other across the two batched runs.

The `large_industrial` row is the one to read before N8.4: extracting a million entities with no
normalization and no writer already holds a tracked peak of 1.57 GiB and a process peak of 3.2 GiB.
That is the provider's flattened leaves (each carries its own provenance stub), not the writer's.

### Advanced-curve overhead

Published as a ratio against the `simple` cell, not as an absolute claim: nanoseconds per entity on
`spline_heavy` over nanoseconds per entity on `simple` came out at 1.07 and 1.01 in the two batched
runs I took (0.82 in the first, unbatched run). A spline costs about what a line, arc or circle
costs to extract here: the provider reads the record and the cost is dominated by what surrounds it.

### Block recursion sweep

`block_heavy` at nesting depth 1 to 16, each point sized to about 2^16 instances in total so the
time per instance compares across depths (the walk is timed, the open is not):

| depth | instances | ns per instance |
|---|---|---|
| 1 | 65535 | 1475.3 |
| 2 | 65535 | 1926.6 |
| 3 | 65541 | 2537.2 |
| 4 | 65535 | 2747.9 |
| 5 | 65565 | 3538.8 |
| 6 | 65583 | 3928.3 |
| 7 | 65659 | 4358.7 |
| 8 | 65535 | 4950.7 |
| 9 | 65919 | 5564.3 |
| 10 | 66495 | 6250.8 |
| 11 | 67551 | 6876.5 |
| 12 | 69615 | 7373.8 |
| 13 | 73719 | 7863.3 |
| 14 | 81915 | 8989.4 |
| 15 | 98301 | 9915.5 |
| 16 | 65535 | 9953.2 |

Time per instance is not flat within 25%: it grows about linearly with depth, from 1.5 microseconds
at depth 1 to 10 microseconds at depth 16 (a factor of 6.7). What fits a cost linear in depth, from reading the code (I did not isolate it with a profile), is the
provenance stub every leaf carries. `AcadrustProvider` clones the instance path (`block_path: self.path.clone()`, in
`src/pvec/dwg_acadrust.rs`) into each entity it reports, and an `InstancePath` is a `Vec` of steps
that each own a block name, so each leaf costs a copy proportional to its depth, and
`InstancePath::child` copies the whole parent path again for every INSERT. I did not change the
provider to chase the number, that is out of scope here, and it is the first thing worth looking
at when N8.6 tunes.

## View and transform normalization (N8.3, #1436)

`tests/pvec_normalization_bench.rs` measures what libviprs does between the provider and PVec, one stage at a time, on `block_heavy`, `paper_space` and `large_industrial`, each at three visibility mixes. The stages, and the public call each one is:

- **visibility** (`visibility`): `ViewProfile::apply`, layer state and layout filtering.
- **records** (`records`): the plumbing that turns a kept leaf into a `Normalized2DGeometry`. It is not one of the four stages, I time it as a fifth line so the pass adds up.
- **transform** (`transform`): `push_inner_coefficients` and `promote`, with the seven non-singular N1.5 classes cycled over the entities.
- **bounds** (`bounds`): `bounds_inputs`, exact source bounds.
- **clipping** (`clip`): `apply_clip_policy`. The DWG path has no clip stage in v1 (model space only, no viewport clip), so this one is measured on a generated PDF page of 200 clips and 20,000 stroked lines, as its own pass.

```text
LIBVIPRS_BENCH_HOST=mars cargo test --release --features pvec-convert \
    --test pvec_normalization_bench -- --ignored --nocapture normalization_bench
```

The benchmark asserts its own outputs: the kept count equals an independent count from the layer names, an identity promotion leaves every bound within 4 ulps of what it was (see below), a singular matrix is refused for every entity, the stage times add up to the pass within 5% (the remainder is in the row as `unattributed`), and the 90% mix is not slower than the 0% mix. A stage that grew more than 10% in nanoseconds per entity against the baseline fails the run.

The mixes hide leaves on an off or frozen layer (`hidden` in the generator, 0, 50 or 90 percent of the leaves drawn), so the kept share is what the profile reports, not what the label says.

Measured on MARS (x86_64-linux-mars, native), release build, nanoseconds per entity (visibility per leaf met, the others per kept leaf; bounds per promoted entity), the slower of two runs, which is the committed baseline:

| cell | mix | leaves | kept | visibility | records | transform | bounds | pass (ms) | unattributed |
|---|---|---|---|---|---|---|---|---|---|
| block_heavy | 0% | 22,440 | 22,440 | 651 | 103 | 173 | 23 | 21.33 | 0.045% |
| block_heavy | 50% | 22,440 | 11,220 | 737 | 98 | 163 | 21 | 19.71 | 0.000% |
| block_heavy | 90% | 22,440 | 2,244 | 824 | 112 | 168 | 23 | 19.16 | 0.000% |
| paper_space | 0% | 2,000 | 2,000 | 134 | 94 | 161 | 22 | 0.82 | 0.011% |
| paper_space | 50% | 2,000 | 990 | 177 | 100 | 167 | 23 | 0.64 | 0.030% |
| paper_space | 90% | 2,000 | 196 | 183 | 102 | 170 | 24 | 0.42 | 0.015% |
| large_industrial | 0% | 1,025,000 | 1,025,000 | 371 | 135 | 197 | 49 | 772.01 | 0.083% |
| large_industrial | 50% | 1,025,000 | 462,536 | 421 | 154 | 202 | 52 | 621.35 | 0.104% |
| large_industrial | 90% | 1,025,000 | 92,516 | 373 | 166 | 181 | 49 | 419.03 | 0.122% |

Stage share of the pass at the 0% mix: block_heavy visibility 68%, records 11%, transform 18%, bounds 2%; paper_space visibility 33%, records 23%, transform 39%, bounds 5%; large_industrial visibility 49%, records 18%, transform 26%, bounds 7%.

Filtering pays for itself on every cell: the 90% mix finishes the pass faster than the 0% mix (block_heavy 19.2 against 21.3 ms, paper_space 0.42 against 0.82 ms, large_industrial 419 against 772 ms). Visibility is the biggest line on `block_heavy`, and I have not isolated why (my guess is that `ViewProfile::apply` walks the blocks itself, which is a second walk after the provider's).

### Transform classes

One row per class of the N1.5 matrix, over the first 200,000 kept leaves of `large_industrial` (lines, polylines, circles and arcs), composition and promotion only. The singular row is the cost of the refusal, not of a conversion: every one of the 200,000 entities was refused and none produced geometry.

| class | ns per entity | geometry | refused |
|---|---|---|---|
| identity | 167 | 200,000 | 0 |
| translation | 167 | 200,000 | 0 |
| rotation | 204 | 200,000 | 0 |
| uniform_scale | 167 | 200,000 | 0 |
| non_uniform_scale | 164 | 200,000 | 0 |
| reflection | 165 | 200,000 | 0 |
| shear | 219 | 200,000 | 0 |
| singular | 25 | 0 | 200,000 |

One thing the equality check turned up: an identity promotion is not a bit-for-bit passthrough. 9,948 of the 200,000 bounds came back a few units in the last place away from the box of the untouched curve (I did not chase which entity kinds), at most 4 ulps. That is far inside P1.2's tolerance, so the benchmark checks for at most 4 ulps and reports the count rather than demanding bit equality, and I did not change PVec's behaviour to hide it.

### Clipping

The `pdf_clip` row: `apply_clip_policy` with the analytic bounds source over 20,200 paths and 200 clips: 52 ns per painted path.

## Artifact generation and size (N8.5, #1442)

`tests/pvec_generation_bench.rs` measures what producing the artifact costs once the entities are normalized. The input to every measurement is the same: the kept leaves of a cell through the view profile, ordered, and turned into records (not timed). Only `write_geometry`, the one funnel, is timed, written three ways: plain, with PVec's spatial directory (leaf size 256), and with the directory and Tier 0 blocks (preview bound 2% of a 600 unit span). Two writes of a cell are asserted byte for byte identical.

```text
LIBVIPRS_BENCH_HOST=mars cargo test --release --features pvec-convert \
    --test pvec_generation_bench -- --ignored --nocapture generation_bench
```

**How the split is taken.** The facade does not expose its directory, so the size split is the difference between the three writes: geometry is the plain artifact, the spatial index is what the directory adds, Tier 0 is what the preview blocks add. It sums to the artifact by construction (the run asserts it), and it is not a stream by stream measurement of the file. No component or provenance stream is written yet (#1093), so those columns are zero. The compression ratio is the artifact over the source DWG, because the writer's compression is PVec's own and the facade does not expose a raw size to compare it with.

Measured on MARS (x86_64-linux-mars, native), release build, median of three batched samples, the wall time is the full write with Tier 0:

| cell | entities | wall (ms) | plain wall (ms) | artifact bytes | bytes per entity | % of source DWG | geometry | spatial index | Tier 0 | Tier 0 share |
|---|---|---|---|---|---|---|---|---|---|---|
| simple | 1,000 | 1.12 | 0.84 | 37,040 | 37.0 | 55% | 33,520 | 1,440 | 2,080 | 5.6% |
| block_heavy | 22,440 | 14.90 | 8.94 | 104,752 | 4.7 | 452% | 38,056 | 19,720 | 46,976 | 44.8% |
| spline_heavy | 10,000 | 15.82 | 14.92 | 1,872,248 | 187.2 | 85% | 1,872,248 | 0 | 0 | 0.0% |
| paper_space | 2,000 | 1.95 | 1.84 | 70,440 | 35.2 | 63% | 64,568 | 1,456 | 4,416 | 6.3% |
| large_industrial | 1,025,000 | 1002.06 | 810.90 | 13,565,128 | 13.2 | 69% | 9,277,464 | 2,843,000 | 1,444,664 | 10.6% |

The `malformed` cell has no artifact: its inputs are refused (`tests/pvec_1429_bench_corpus.rs`), and what a refusal costs is a conversion that stops early.

Things to read in the table:

- **Writing is cheap next to everything before it.** One million entities take 0.81 s to write plain and 1.00 s with the directory and Tier 0, against about 8 s for the whole conversion (docs section above).
- **`spline_heavy` gets no index and no Tier 0.** Its spatial index and Tier 0 columns are zero. That is consistent with PVec's container rule that an advanced curve is never given a spatial cell (`docs/CONTAINER.md` in `libviprs/pvec`): a drawing of B-splines is one flat geometry stream. I measured the effect and did not change anything.
- **`block_heavy` is 4.5 times its source.** A DWG stores a block once and PVec stores the flattened leaves, so a drawing that is mostly INSERTs grows. That is the cost of the visible flattened drawing (N1.4), not of the writer.
- **Determinism holds** on every cell: two writes are byte identical.
- **EPIC L.** The side by side now has a harness (`tests/pvec_1852_side_by_side.rs`, #1852): one synthetic cell is converted to a PVec artifact (`PvecConversion`) and to an EPIC L derivative (the DWG to PMTiles vector tiler on the acadrust decoder, model space, default `TilerConfig`, zoom 12), and the sizes are printed by the `sizes` test. The generation times are a separate `timing` test for the benchmark queue (three runs, the median). Sizes, same cells (debug build on the NAS, amd64, nothing timed):

  | cell | PVec artifact bytes | PMTiles bytes | PMTiles tiles |
  |---|---|---|---|
  | simple | 33,520 | 15,464,585 | 186,261 |
  | paper_space | 64,568 | 16,280,866 | 321,464 |

  The tiler default writes every zoom to 12 for these small synthetic drawings, so the derivative is about 460 and 250 times the PVec artifact. That is a property of the cells (a few thousand entities spread over a large extent) and of the default zoom, not a verdict: a drawing with real extent would tile far fewer levels. `LIBVIPRS_1852_CELLS` picks other cells. The verdict stays with N8.7.

  Generation times, release build on mercury (aarch64, container at 4 cpus and 8 GB, one other build container on the host, load 2.3 to 4), three runs and the median, main at 8a166c6b:

  | cell | PVec generation (s) | PMTiles derivative generation (s) |
  |---|---|---|
  | simple | 0.013 | 5.424 |
  | paper_space | 0.018 | 7.320 |

  The x86_64 re-run of these rows is not taken (reason under "Rules every row follows"); the N8.x tables already carry native x86_64 rows from before the benchmark rule, so the doc has a refresh missing, not a gap. It comes back when an amd64 host is put behind the bench queue. The spill re-read column is dropped: the facade exposes no re-read count and nothing consumes one. It comes back when PVec's writer reports the bytes its spill re-reads.

## Bounded-memory generation (N8.4, #1440)

The tables from here to the Decision are from before #1524, #1528 and #1537 (x64, MARS) and stay as the record of where the conversion started. The figures after the stack, the restated criterion and what is not done are under "After the stack" at the end of this section.

`tests/pvec_bounded_memory_bench.rs` measures what a whole conversion (`PvecConversion::convert`) holds in memory, and how that moves with the drawing. Every variant runs in a child process of the test binary and the drawing is written to disk by another child first, so one run's RSS cannot leak into the next and the drawing's own construction is not in the peak. Two bases are reported because they answer different questions: the counting allocator's live-heap peak above where the conversion started (the drawing's bytes are already held and excluded), and the kernel's `VmHWM` for the child.

```text
LIBVIPRS_BENCH_HOST=mars cargo test --release --features pvec-convert \
    --test pvec_bounded_memory_bench -- --ignored --nocapture bounded_memory_bench
```

**Two strategies exist to measure.** The direct one holds the classifier, the report rows, the records and the facade's writer until the artifact is sealed. The spill one (`PvecConversion::spill`, #1417, pvec#235) streams the artifact through PVec's spill writer into the `.pvec.partial` file, with an indexed write (`LeafConfig`, cell capacity 256) because the spill is only bounded for those. The two-pass bounds-then-index strategy has no code, so it has no row. Spill bytes are the peak size of the files in the spill root, sampled every 5 ms (the facade does not report what it spilled, so it is a lower bound), and bytes re-read are not exposed by the facade. The artifacts differ in size between the two strategies because the spill rows are indexed and the direct rows are not, so their artifact bytes are not comparable.

Measured on MARS (x86_64-linux-mars, native), release build, three runs per variant, the largest peak of the three, wall time the median:

| cell | scale | entities | wall (s) | tracked peak (MiB) | peak RSS (MiB) | tracked bytes per entity | artifact (bytes) |
|---|---|---|---|---|---|---|---|
| large_industrial | 0.5 | 512,500 | 3.97 | 1,396 | 1,603 | 2,855 | 11,096,408 |
| large_industrial | 1.0 | 1,025,000 | 8.16 | 2,725 | 3,149 | 2,788 | 22,172,760 |
| large_industrial | 2.0 | 2,050,000 | 16.84 | 5,384 | 6,211 | 2,754 | 43,901,552 |
| spline_heavy | 0.5 | 5,000 | 0.08 | 50 | 57 | 10,576 | 938,416 |
| spline_heavy | 1.0 | 10,000 | 0.11 | 101 | 103 | 10,542 | 1,872,248 |
| spline_heavy | 2.0 | 20,000 | 0.21 | 201 | 182 | 10,524 | 3,740,048 |
| block_heavy | 0.5 | 11,220 | 0.14 | 28 | 48 | 2,625 | 355,936 |
| block_heavy | 1.0 | 22,440 | 0.25 | 56 | 84 | 2,594 | 706,824 |
| block_heavy | 2.0 | 44,880 | 0.50 | 111 | 157 | 2,584 | 1,399,112 |

**Against the criterion, it fails, and it fails by about a factor of two.** The ceiling is 1.5 GiB process peak RSS and 1.0 GiB tracked peak for the `large_industrial` cell (more than 10^6 entities, 1,025,000 here). Measured: 3.08 GiB RSS and 2.66 GiB tracked. Boundedness fails the same way: doubling the entity count moved the tracked peak by 97.6% on `large_industrial`, 99.7% on `spline_heavy` and 99.3% on `block_heavy`, against a criterion of under 10%. The curve is linear, about 2.8 KB of tracked heap per entity on `large_industrial` and 10.5 KB on `spline_heavy` (a spline carries its control points and knots). The ceiling flags in the rows (`within_rss_ceiling`, `within_tracked_ceiling`) are false for `large_industrial` at every scale of 0.5 and above.

For comparison, the facade's writer alone costs about 310 bytes per entity (`docs/adr/pvec-tiers-and-spool-rescope.md`). The other roughly 2.5 KB per entity is libviprs: the flattened leaves with their provenance stubs, the view outcome, the records, the report rows and the diagnostics. A spool that moves only the writer's state would not reach the ceiling, and the spill measured below confirms it: the peak did not move (see the Decision section).

The spill strategy, same host and method (three runs per variant, the largest peak of the three, wall time the median, rounded up to the MiB), budget 64 MiB. MARS carried other jobs at a load of about 15 on 28 cpus, so most rows are marked unstable and none of the wall times should be read as a curve. These rows are the baseline's, and `tests/pvec_1064_memory_decision.rs` fails if the two disagree:

| strategy | cell | scale | entities | wall (s) | tracked peak (MiB) | peak RSS (MiB) | spilled, peak on disk (MiB) | spill files |
|---|---|---|---|---|---|---|---|---|
| spill | large_industrial | 0.5 | 512,500 | 8.9 | 1,396 | 1,571 | 131 | 11 |
| spill | large_industrial | 1.0 | 1,025,000 | 17.5 | 2,725 | 3,117 | 262 | 16 |
| spill | large_industrial | 2.0 | 2,050,000 | 28.1 | 5,384 | 6,181 | 522 | 26 |
| spill | spline_heavy | 1.0 | 10,000 | 0.4 | 101 | 82 | 6 | 5 |
| spill | block_heavy | 1.0 | 22,440 | 1.4 | 56 | 81 | 3 | 5 |

The budget sweep on `large_industrial` at scale 1.0 (budgets 64, 128 and 256 MiB, same three runs) gives a tracked peak of 2,725 MiB and a process peak RSS of 3,117 MiB at every budget. The spill files do move with the budget (262, 262, 117 MiB on disk, 16, 11, 5 files), the peak does not.

### Peak by stage

Where the conversion's tracked heap sits, stage by stage (#1515, a slice of #1481). `tests/pvec_bounded_memory_bench.rs::bounded_memory_stages_bench` does it with public calls only, so `src/` carries nothing for it, in two passes per run. Pass A opens the provider, applies the view profile and flattens the model space by hand, keeping each result alive, so `open`, `view` and `flatten` are cumulative: what is held once that stage is done. Pass B runs `PvecConversion::convert` with an observer that reads the allocator at the events the conversion already emits: `classify` starts at `ConversionViewResolved`, so it also covers the conversion's own flatten, and ends at the first write event, `write` at `ConversionArtifactWritten`, and `report` at `ConversionPublished`. All figures are MiB of tracked heap above where the pass started, three runs per scale, the largest of the three. *Held* is the live heap when the stage ended and *peak* the most it reached during the stage, so a stage that frees what it consumed shows a held figure under its peak. The last column is held bytes per entity. `classify` is the stage that holds the document, the view outcome, the flattened leaves and every classified record at once. Direct strategy, `large_industrial`, MARS (x86_64-linux-mars), release build. These rows are the baseline's, and `tests/pvec_1481_memory.rs` fails if the two disagree:

| kind | cell | scale | stage | held (MiB) | peak (MiB) | held bytes per entity |
|---|---|---|---|---|---|---|
| stage | large_industrial | 0.5 | open | 208 | 267 | 425 |
| stage | large_industrial | 0.5 | view | 370 | 432 | 755 |
| stage | large_industrial | 0.5 | flatten | 544 | 544 | 1112 |
| stage | large_industrial | 0.5 | classify | 512 | 1,008 | 1046 |
| stage | large_industrial | 0.5 | write | 510 | 634 | 1043 |
| stage | large_industrial | 0.5 | report | 476 | 768 | 972 |
| stage | large_industrial | 1.0 | open | 415 | 531 | 424 |
| stage | large_industrial | 1.0 | view | 739 | 863 | 755 |
| stage | large_industrial | 1.0 | flatten | 1,087 | 1,087 | 1112 |
| stage | large_industrial | 1.0 | classify | 1,023 | 2,015 | 1046 |
| stage | large_industrial | 1.0 | write | 1,020 | 1,267 | 1042 |
| stage | large_industrial | 1.0 | report | 951 | 1,536 | 972 |
| stage | large_industrial | 2.0 | open | 830 | 1,061 | 424 |
| stage | large_industrial | 2.0 | view | 1,476 | 1,724 | 755 |
| stage | large_industrial | 2.0 | flatten | 2,174 | 2,174 | 1112 |
| stage | large_industrial | 2.0 | classify | 2,045 | 4,030 | 1046 |
| stage | large_industrial | 2.0 | write | 2,038 | 2,533 | 1042 |
| stage | large_industrial | 2.0 | report | 1,900 | 3,072 | 972 |

What opening the drawing alone costs: at 1,025,000 entities the acadrust document holds 415 MiB (424 bytes an entity, 531 MiB at its peak while it is built) and that is 21% of the conversion's 2,015 MiB tracked peak. It grows in step with the entities (208, 415 and 830 MiB at 0.5, 1 and 2), as expected for a whole-file parse. The provider bench now carries the same figure per cell as `open_only_held` and `open_only_tracked_peak` (415 and 531 MiB on `large_industrial`, measured separately from the flatten, which the 1.57 GiB figure further up bundled with it). So the document alone sits well under the 1.0 GiB ceiling: it is a floor of about 40% of that ceiling, not the blocker.

What this shows about the rest. The view outcome adds 324 MiB (755 bytes an entity held, cumulative) and the flattened leaves another 348 MiB, so 1,087 MiB is held before classification starts. The peak, 2,015 MiB, is reached inside `classify`, about 930 MiB above that (that compares a pass B peak with the pass A figure for what is held before classification, so read it as an estimate), and the stage ends holding 1,023 MiB, so the peak sits about 990 MiB above where classification leaves off: that much is built and freed again before the first write event. After the write the report stage peaks at 1,536 MiB. All six peaks scale linearly with the entities. I am not proposing a cut here: the next steps pick from these figures.

The older rows in the table above (2,725 MiB tracked at 1,025,000 entities) are from before the code moved: the plain `bounded_memory_child` on today's main gives 2,015 MiB tracked and 2.4 GiB RSS at the same size, twice, and the stage run's total agrees with it to 0.01%. They are retaken after the stack in "After the stack" below.

### Decision

**libviprs ships the spill strategy** for the artifact: it is the only one with code, its bytes are the in-memory conversion's for the same configuration (`tests/pvec_1314_spool.rs`), and it takes the artifact out of memory (24 bytes an entity instead of 391 to 419 for the funnel, `docs/adr/pvec-tiers-and-spool-rescope.md`). The two-pass strategy has no code, and the numbers above give no reason to build it: the spill already removes the second pass over the writer's input.

**It does not meet the N8.4 criteria, and I am not claiming it does.** The tracked peak and the peak RSS are within about 1% with and without the spill, at every scale and every budget (2,725 MiB tracked and 3,149 MiB RSS direct, 2,725 and 3,117 MiB with the spill, at 1,025,000 entities) against ceilings of 1,024 and 1,536 MiB, and doubling the entities still moves the tracked peak by 97.6% against a criterion of under 10%. The peak is reached before the writer runs, while the classifier's flattened leaves, view outcome, records and report rows are all alive, and that is the roughly 2.5 KB an entity that sits in libviprs. The spill also costs wall time: 17.5 s against 8.16 s direct at 1,025,000 entities, though the spill rows were taken under load and are marked unstable, so I read that as slower, not as a factor. The criterion that the buffer is the knob also fails, because the peak does not move with the buffer. Meeting the ceiling needs the classifier to hand entities to the writer as it goes instead of collecting them, which is a change in `src/pvec_convert.rs`, not a tuning of the spill. That work was done in part by #1524, #1528 and #1537 and the rest is withdrawn, see "After the stack" below.

The rows up to here are x86_64 native on MARS, from before the memory PRs. The rows after the stack, on arm64 (mercury) and x86_64 (the NAS), are under "After the stack" at the end of this section.

`block_heavy` is on the clean side of the N7.5 allocation check: 22,440 entities in 11,220 instances at depth 8 hold a tracked peak of 56 MiB.

### After the stack (N8.4 close-out, #1481)

Everything above this heading was taken before #1524, #1528 and #1537, on MARS (x86_64, native). Those three change the conversion: classify now reads each entity where it sits instead of copying it three times (#1518), the geometry is dropped the moment the write returns (#1519), and the report JSON is written straight into its partial file instead of being built as one String (#1520). The rows below are the code at the tip of #1537, three runs per variant, the largest peak of the three, `large_industrial`, direct strategy.

| scale | entities | tracked peak (MiB) | peak RSS, arm64 (MiB) | peak RSS, x64 (MiB) | tracked bytes per entity | RSS bytes per entity, x64 |
|---|---|---|---|---|---|---|
| 0.5 | 512,500 | 662 | 858 | 859 | 1,354 | 1,756 |
| 1.0 | 1,025,000 | 1,323 | 1,706 | 1,687 | 1,353 | 1,726 |
| 2.0 | 2,050,000 | 2,646 | 3,327 | 3,382 | 1,353 | 1,729 |

Both sets are the bounded-memory bench, native, on a host the bench found quiet: mercury (aarch64-linux-mercury, Colima) and the NAS (x86_64-linux-nas). The process RSS is `VmHWM` of each run's own child. The tracked heap is the same on both architectures to 0.01%, so one column carries it. The 2.0 row on the NAS is marked unstable (its wall time varied), which does not touch the peaks. Both sets of rows are in `tests/fixtures/pvec_bench_baseline.json`.

Where the heap sits at 1,025,000 entities, x64 (the NAS), MiB held at the end of the stage and peak during it, against the same stages before the stack (the table in "Peak by stage"):

| stage | held before | peak before | held after | peak after |
|---|---|---|---|---|
| open | 415 | 531 | 415 | 530 |
| view (cumulative) | 739 | 863 | 738 | 862 |
| flatten (cumulative) | 1,087 | 1,087 | 1,087 | 1,087 |
| classify | 1,023 | 2,015 | 1,022 | 1,323 |
| write | 1,020 | 1,267 | 757 | 1,266 |
| report | 951 | 1,536 | 688 | 839 |

The top of the conversion went from 2,015 MiB (in classify) to 1,323 MiB, 34% lower, and the report stage from 1,536 to 839. What opening the drawing alone costs is now measured at all three scales instead of quoted: the acadrust document holds 207, 415 and 829 MiB at 0.5, 1.0 and 2.0, which is 424.4, 424.2 and 424.1 bytes an entity. That is about 31% of the 1,353 bytes an entity the whole conversion peaks at.

The spill strategy still does not move any of this: it peaks at the same 1,323 MiB tracked at 64, 128 and 256 MiB budgets, and at 1,705 MiB RSS on mercury.

**The original criteria were not met.** The ceilings were 1.5 GiB process peak RSS and 1.0 GiB tracked heap for 1,025,000 entities, and under 10% growth when the entities double. After the stack the tracked peak is 1,323 MiB (over 1.0 GiB), and doubling the entities still doubles it (+100.0%, 1,323 to 2,646 MiB). The peak RSS is 1,706 MiB on arm64 and 1,687 MiB on x64, over 1.5 GiB. Memory is linear in the entities because the provider's opened document (about 424 bytes an entity) and the report rows, which the public `ConversionReport::entities` returns, stay resident, and because the writer needs the whole drawing's bounds before its first push and re-reads every curve PVec refuses, so the geometry has to exist in full before the write. **The bounded-memory claim is withdrawn for the in-memory path.** The strategy decision above stands (libviprs ships the spill, it takes the artifact out of memory) but it does not bound the peak.

### Streamed conversion at 4,000,000 entities (#1831)

The memory row #1831 asks for, taken on mercury (aarch64-linux, Colima VM of 11.65 GiB) at epic-e 9ad1a55a, release build, `large_industrial` at scale 3.9 (3,997,500 entities, 76.9 MB of DWG). `bounded_memory_gen` wrote the drawing and `bounded_memory_child` converted it, one run each in a container limited to 4 cpus and 9 GiB (spill) or 10 GiB (direct), with `memory.events` read afterwards (oom 0 and oom_kill 0 for both). One other build container ran on the host, so the wall times are not benchmark numbers; the tracked peaks are allocation counts and do not depend on it.

| variant | tracked peak | per entity | peak RSS | cgroup memory.peak | wall (s) | artifact (bytes) |
|---|---|---|---|---|---|---|
| direct, geometry held | 6,778,158,293 (6.31 GiB) | 1,696 | 8,279,199,744 | 8,286,949,376 | 96.5 | 89,258,208 |
| spill 64 MiB, indexed (streamed) | 6,129,793,278 (5.71 GiB) | 1,533 | 7,664,398,336 | 8,074,592,256 | 221.4 | 109,880,848 |

The streamed path holds 648,365,015 bytes (0.60 GiB) less than the direct one. The acceptance asks for at least the geometry's share, about 1.7 GiB, so it is **not met**: about 1.5 KB an entity is still resident (the provider's opened document, about 424 B, plus the flattened items, the report rows and the side data). The spill files peaked at 1.07 GB on disk in 47 files. The artifacts differ in size because the spill rows are indexed.

### Where the streamed peak sits, and what I took out (#1902)

I split the streamed path's tracked heap by stage with `tests/pvec_1902_streamed_residency.rs` (`pvec_stages::measure_with`, the spill and indexed leaves of the 4M row), `large_industrial` at scale 0.05 (51,250 entities), release build, mercury aarch64, bytes an entity. Tracked heap is the same on both architectures to 0.01% and linear in the entities, so this table is the shape of the 4M row; the 4M figures are in the table after it.

| stage | held before | peak before | held after | peak after |
|---|---|---|---|---|
| open (the provider's document) | 432 | 519 | 432 | 519 |
| view (cumulative, pass A) | 905 | 906 | 905 | 906 |
| flatten (cumulative, pass A) | 1,414 | 1,414 | 1,414 | 1,414 |
| classify (up to the first chunk) | 1,204 | 1,680 | 1,045 | 1,048 |
| write (to the artifact written) | 801 | 1,597 | 565 | 1,206 |
| report | 791 | 957 | 674 | 786 |

The view and flatten rows are pass A of the harness (both kept alive on purpose) and are not the conversion. The conversion's own peak is the largest of classify, write and report: 1,680 B an entity before, 1,206 after, against 1,238 B an entity for 4.61 GiB at 3,997,500 entities. The streamed artifact is byte-identical (blake3 6b445883...1e554 before and after).

What held the 1,680 was three things behind the writer. The view outcome's included list (about 470 B an entity) was alive while the model space was flattened, so the two overlapped. The two BTreeMaps keyed by (handle, path, class) strings (`kept` and `paints`, about 250 B an entity) are now the interned, sorted rows the viewport model pass already used (`Decisions`), built straight after the view and before the flatten. The report rows (about 210 B an entity as `EntityRow`) are held interned in `ReportBuilder` and become `EntityRow` only when the report closes, so `ConversionReport::entities` is unchanged. The stored classification per written entity (about 90 B) is an index into the few distinct classifications.

The 4M row, taken after that change on the NAS (x86_64 Docker, rust:1.100.0-bookworm, release build, container fenced at 10 GiB and 4 cpus), `large_industrial` at scale 3.9 (3,997,500 entities), `bounded_memory_gen` then `bounded_memory_child` with `LIBVIPRS_BM_BUDGET=67108864` (spill 64 MiB, indexed), one run, `memory.events` read afterwards (oom 0, oom_kill 0). I took peak and byte figures only and no timing.

| variant | tracked peak | per entity | peak RSS | cgroup memory.peak | artifact (bytes) |
|---|---|---|---|---|---|
| spill 64 MiB, indexed (streamed), after | 4,279,875,202 (3.99 GiB) | 1,071 | 4.85 GB | 5.66 GB | 109,880,848 |

That is inside the 4.61 GiB the acceptance asked for (5.71 GiB, 1,533 B an entity, before). The stage table at the same scale, `tests/pvec_1902_streamed_residency.rs` with `LIBVIPRS_1902_SCALE=3.9` (spill and indexed leaves, same container), bytes an entity:

| stage | held | peak |
|---|---|---|
| open (the provider's document) | 436 | 530 |
| view (cumulative, pass A) | 834 | 834 |
| flatten (cumulative, pass A) | 1,260 | 1,260 |
| classify (up to the first chunk) | 956 | 960 |
| write (to the artifact written) | 545 | 1,066 |
| report | 674 | 766 |

The conversion's own peak is the write stage, 4,262,444,353 B, 1,066 B an entity, which agrees with the child's 1,071 within 0.5%. The classify stage holds 956 B an entity at its end, of which the provider's document is 436 and the other 520 B is what the conversion holds beyond it (I did not split that further). The geometry's share on this path was 440 B an entity before and is not held behind the writer now, so the 4.61 GiB line (1,238 B an entity) is met without restating it: 1,071 B is 0.87 of it. The 4M stage rows are lower than the 0.05 ones for the shared constants the small drawing carries once. The tracked heap is the same on both architectures to 0.01%, so the arm64 figures read the same. The flattened leaves are still held through classify, which is the remaining step of #1902 if the number has to go lower.

### The criterion, restated

What I hold the conversion to instead, and what the bench now checks (`RSS_CEILING` and `TRACKED_CEILING` in `tests/pvec_bounded_memory_bench.rs`): converting `large_industrial` (1,025,000 entities) peaks at or below **1.4 GiB tracked heap and 1.75 GiB process RSS** (the largest of three runs on a quiet native host), the tracked cost is at most **1,450 bytes per entity**, and the per-entity figures at the 0.5, 1.0 and 2.0 scales agree **within 10%** (no superlinear term). Measured: 1,323 MiB (1.29 GiB) tracked and 1,706 MiB (1.67 GiB) RSS on arm64 and 1,687 MiB (1.65 GiB) on x64, 1,353 bytes an entity, and the three scales differ by 0.03% in tracked bytes an entity (3% in RSS bytes an entity). I did not have to move any of the numbers I set out to write. The RSS margin is thin, 5% on arm64 and 6% on x64.

### What a drawing needs

Budget a host by the entities: about 1,350 bytes of tracked heap and 1,750 bytes of process RSS an entity, so a drawing of 1,000,000 entities needs about 1.3 GiB of heap and 1.7 GiB of RSS, and 2,000,000 about 2.6 GiB and 3.3 GiB. A drawing past what the host has is killed by the operating system when the allocator cannot get more. There is no guard, deliberately: no entity cap and no allocation limit, because either would be a number I picked without a case for it, and a conversion that stops early with a refusal is a different product from one that runs. A caller that cannot size its hosts should convert through EPIC L (`docs/pvec-integration-contract.md`), whose working heap is bounded by a byte budget.

### Not done

The only routes to a bounded peak, none taken here:

* **A PVec writer change**: a bounds pre-pass, or no re-read of the curves PVec refuses, so that geometry can stream into the writer as it is classified. That is in `libviprs/pvec`, and it would still leave the document (424 bytes an entity) and the rows.
* **The report rows out of memory.** Either rows written to disk as they are produced, or a summary mode, `report_rows(false)`, that keeps the totals and no rows. The mode is additive in 0.6.x, with `ConversionReport::close` then checking the totals instead of `rows.len()`. Rows to disk changes what `ConversionReport::entities` returns, which is a breaking change and so waits for 0.7.

I did not add an entity cap or the flag.

## arm64 rows (mercury, #1064)

The tables above (apart from the bounded-memory rows after the stack) are x86_64 native on MARS. These are the same four harnesses on arm64, taken on mercury (aarch64-linux-mercury, native Apple silicon under Colima, 6 cpus, 12 GiB), release build, `rust:1.99.1-bookworm` container, at libviprs main 97df887c. The host was idle (load 1 to 3 on 6 cpus) and the harness's own quiet-host check passed. The committed baseline carries these rows under the `aarch64-linux-mercury` platform, so they gate only a run on that host. x86_64 rows are not compared with them: different machines and core counts.

```text
LIBVIPRS_BENCH_HOST=mercury cargo test --release --features pvec-convert \
    --test pvec_provider_bench -- --ignored --nocapture provider_bench
```

(and the same for `pvec_normalization_bench`, `pvec_generation_bench` and `pvec_queue_sweep`.)

### Provider extraction, arm64

| cell | entities | entities/s (median) | allocated bytes | tracked peak | peak RSS | block frames | note |
|---|---|---|---|---|---|---|---|
| simple | 1,000 | 491,966 | 3,190,142 | 1,779,139 | 12,632,064 | 0 | unstable, never gates |
| block_heavy | 22,440 | 497,094 | 69,626,753 | 15,958,815 | 31,064,064 | 11,220 |  |
| spline_heavy | 10,000 | 349,897 | 50,269,926 | 27,810,425 | 59,084,800 | 0 |  |
| large_industrial | 1,025,000 | 754,139 | 1,536,819,959 | 800,557,138 | 1,237,401,600 | 75,000 |  |

Advanced-curve overhead on arm64 (`RATIO` line of the run): advanced_curve_cost_vs_simple=1.406 (spline_heavy 2858 ns per entity, simple 2033). The `simple` row is marked unstable (min 337,149 against median 491,966 entities/s, a small cell where one slow sample is a large share), so it does not gate.

The block recursion sweep, arm64 (about 2^16 instances per point):

| depth | instances | ns per instance |
|---|---|---|
| 1 | 65535 | 1398.7 |
| 2 | 65535 | 1768.9 |
| 3 | 65541 | 2358.4 |
| 4 | 65535 | 2386.5 |
| 5 | 65565 | 2974.9 |
| 6 | 65583 | 3275.8 |
| 7 | 65659 | 3633.6 |
| 8 | 65535 | 3970.2 |
| 9 | 65919 | 4546.3 |
| 10 | 66495 | 5288.1 |
| 11 | 67551 | 5685.9 |
| 12 | 69615 | 6112.6 |
| 13 | 73719 | 6694.6 |
| 14 | 81915 | 7227.3 |
| 15 | 98301 | 8130.4 |
| 16 | 65535 | 8162.1 |

Same shape as on MARS: time per instance is not flat, it grows from 1.4 microseconds at depth 1 to 8.2 at depth 16 (a factor of 5.8, against 6.7 on MARS), so the cause stated above (the per-leaf copy of the instance path) is not specific to x86_64.

### Normalization, arm64

Nanoseconds per entity, same definitions as the MARS table. `pass` is the median wall time of the whole pass.

| cell | mix | leaves | kept | visibility | records | transform | bounds | pass (ms) | unattributed |
|---|---|---|---|---|---|---|---|---|---|
| block_heavy | 0% | 22,440 | 22,440 | 828 | 120 | 181 | 28 | 25.96 | 0.012% |
| block_heavy | 50% | 22,440 | 11,220 | 968 | 124 | 181 | 28 | 25.42 | -0.106% |
| block_heavy | 90% | 22,440 | 2,244 | 1,069 | 138 | 183 | 29 | 24.76 | -0.020% |
| paper_space | 0% | 2,000 | 2,000 | 216 | 110 | 179 | 28 | 1.07 | 0.012% |
| paper_space | 50% | 2,000 | 990 | 281 | 111 | 180 | 28 | 0.88 | 0.009% |
| paper_space | 90% | 2,000 | 196 | 314 | 116 | 185 | 30 | 0.69 | 0.009% |
| large_industrial | 0% | 1,025,000 | 1,025,000 | 487 | 173 | 248 | 70 | 1004.57 | 0.221% |
| large_industrial | 50% | 1,025,000 | 462,536 | 545 | 185 | 247 | 59 | 785.46 | -0.033% |
| large_industrial | 90% | 1,025,000 | 92,516 | 539 | 183 | 214 | 56 | 594.90 | 0.017% |

The 90%-hidden pass is not slower than the 0% pass on any cell (block_heavy 24.76 ms against 25.96, paper_space 0.69 against 1.07, large_industrial 595 against 1,005), which is the rule that filtering has to pay for itself. The N1.5 promotion classes on `large_industrial` (200,000 entities each, nanoseconds per entity):

| class | ns per entity (median) | min | max | refused |
|---|---|---|---|---|
| identity | 216.1 | 215.9 | 216.6 | 0 |
| translation | 221.3 | 218.9 | 223.8 | 0 |
| rotation | 251.1 | 250.9 | 258.2 | 0 |
| uniform_scale | 216.0 | 215.9 | 216.7 | 0 |
| non_uniform_scale | 217.4 | 217.3 | 217.8 | 0 |
| reflection | 217.4 | 217.1 | 217.5 | 0 |
| shear | 270.2 | 270.2 | 270.6 | 0 |
| singular | 54.7 | 54.5 | 55.7 | 200,000 |

The identity class moves no bound by more than 4 ulps (59 bounds moved), the same as on MARS. The PDF clip pass (200 clips, 20,200 entities) came out at 62.0 ns per entity, marked unstable (max 78.6), so it does not gate.

### Generation and size, arm64

Median of three batched samples; `plain` is the write without Tier 0, `with Tier 0` the full write. Every cell is byte-identical across two runs.

| cell | entities | artefact bytes | bytes per entity | plain (s) | with Tier 0 (s) | Tier 0 share of bytes | note |
|---|---|---|---|---|---|---|---|
| simple | 1,000 | 37,040 | 37.0 | 0.0013 | 0.0017 | 5.6% |  |
| block_heavy | 22,440 | 104,744 | 4.7 | 0.0137 | 0.0237 | 44.8% |  |
| spline_heavy | 10,000 | 1,872,248 | 187.2 | 0.0267 | 0.0278 | 0.0% |  |
| paper_space | 2,000 | 70,440 | 35.2 | 0.0024 | 0.0026 | 6.3% |  |
| large_industrial | 1,025,000 | 13,565,120 | 13.2 | 1.0580 | 1.8532 | 10.6% | unstable, never gates |

The artefact bytes equal the MARS rows for `simple`, `spline_heavy` and `paper_space`, and are 8 bytes smaller for `block_heavy` (104,744 against 104,752) and `large_industrial` (13,565,120 against 13,565,128). I have not isolated the 8 bytes. The MARS rows were taken at an earlier main, so code drift is possible, but I did not check, and an architecture effect is not ruled out either. Building one commit on both hosts and comparing the artefacts byte for byte is the check that would settle it. The size split sums to the artefact size on every row; the harness fails otherwise.


## Tuning the conversion queue (N8.6, #1443)

#1064 asks for each default to be set from the curve that chose it, and for a knob with no curve to be deleted rather than defaulted.
Looking at what the code actually exposes, the conversion has **one tunable that can be swept**: `PvecConversion::queue_capacity`
(default 64, the bound of the queue between the classifier and its consumer, `src/sync_queue.rs`). There is no provider or normalization
worker count (the classifier is one thread and the consumer another), the spill budget (`SpillConfig::budget`) is set by the caller, and the sweep above shows the peak does not move with it,
and PVec's chunk size is PVec's. The two other constants in the conversion code are not throughput knobs, they set how often the run
looks at the cancel token. So the table has three constants and says which of them was swept.

<!-- defaults:begin -->
| knob | constant | file | value | chosen on | curve |
|---|---|---|---|---|---|
| queue capacity | `DEFAULT_QUEUE_CAPACITY` | `src/pvec_convert.rs` | 64 | `large_industrial`, 1,025,000 entities | swept 1 to 4096 on an idle arm64 host, see below: 32 and above are flat, 64 stays |
| entities per batch (cancel poll, progress event) | `BATCH` | `src/pvec_convert.rs` | 256 | not swept | not a throughput knob: it bounds how long a cancel waits, one batch of classifications |
| entities between cancel checks while writing | `CANCEL_EVERY` | `src/pvec/writer.rs` | 1024 | not swept | not a throughput knob: it bounds how long a cancel waits during the write |
| provider and normalization worker count | none | none | none | none | no such knob exists: one classifier thread, one consumer |
| spool buffer and spill threshold | none | none | none | none | caller-set `SpillConfig::budget`; the peak is the same at 64, 128 and 256 MiB |
| PVec chunk size | none | none | none | none | PVec's own, not exposed by the facade |
<!-- defaults:end -->

`tests/pvec_defaults_table.rs` fails if a `const NAME: usize` in `src/pvec_convert.rs` or `src/pvec/writer.rs` has no row, if a row
names a constant that is not there, and if a value moved.

### The sweep, and what I am not claiming from it

`tests/pvec_queue_sweep.rs` converts `large_industrial` at capacity 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024 and 4096, three times each,
and hashes the artifact.

- **Determinism holds.** The artifact is byte for byte identical at every capacity, in both sweeps I took. Any difference would reject the
  tuning whatever its speed, and there is none.
- **The queue is bounded as asked.** `peak_queue_depth` reached the capacity at the small capacities and one below it at 64 and above (the depth is
  sampled after each receive from the sends that completed, so it can read one low and never one high), and never went over.
- **The timing curve, taken on an idle host.** The two sweeps on MARS were unusable (every row unstable, other jobs on the host), so I took a third on mercury (aarch64-linux-mercury, native, idle: load 1 to 3 on 6 cpus), `large_industrial` at 1,025,000 entities, release build, three runs per capacity. Every row is stable (the largest spread is 4.3 percent of the median, at capacity 8) and the artifact hash is again identical at every capacity.

| capacity | peak queue depth | wall time, median (s) | min | max | against 64 |
|---|---|---|---|---|---|
| 1 | 1 | 40.55 | 39.94 | 40.60 | +413.6% |
| 2 | 2 | 24.37 | 24.03 | 24.78 | +208.7% |
| 4 | 4 | 15.91 | 15.86 | 16.09 | +101.5% |
| 8 | 8 | 11.61 | 11.20 | 11.70 | +47.0% |
| 16 | 16 | 8.88 | 8.75 | 8.95 | +12.4% |
| 32 | 32 | 7.90 | 7.87 | 7.92 | +0.1% |
| 64 (default) | 64 | 7.89 | 7.82 | 8.00 | 0 |
| 128 | 128 | 7.91 | 7.91 | 7.93 | +0.2% |
| 256 | 256 | 7.89 | 7.85 | 8.01 | -0.1% |
| 1024 | 1023 | 7.93 | 7.90 | 8.06 | +0.4% |
| 4096 | 4095 | 7.87 | 7.76 | 8.05 | -0.3% |

  The curve is a knee: capacities 1 to 16 are clearly slower (the classifier stalls on a full queue), and from 32 up the wall time is flat within 0.5 percent. The default of 64 sits on the flat part with one doubling of margin, so it **stays 64**, now chosen from a measured curve and not only kept. Nothing above 64 buys anything, and the larger the queue the more entities can sit in it, so I did not raise it. This is one arm64 host; the same sweep on x86_64 is `LIBVIPRS_BENCH_HOST=<host> cargo test --release --features pvec-convert --test pvec_queue_sweep -- --ignored --nocapture queue_sweep` and I have not published an x86_64 curve. The harness's verdict line only asks whether a capacity is faster than 64 beyond the noise, so it prints "not distinguishable from the default" for the slower ones too; I read the table, not that label.


## Instanced form byte model (E3.3b, #1843)

The question from ADR 0017: would storing a block once and placing it (an instanced form) beat what the conversion writes today, which is the flattened leaves? This is the byte half. The counters are the flattener's (`instances`, `distinct_blocks`, `prototype_leaves`, #1836), and the bytes are the plain geometry write (`write_geometry`, no index, no Tier 0), the same figure as the geometry column above. Nothing a conversion writes changes. No timing is in this section.

Assumptions. A flattened artifact costs a fixed header plus a per-leaf rate: the header (664 bytes) and the rate (1.73 bytes a leaf) come from two `block_heavy` drawings (depth 4, fanout 2, 8 and 16 roots) as a straight line through their written sizes. The instanced form stores each top-level leaf and each prototype leaf at that same rate, plus 48 bytes a placement and 16 bytes for the reference table, with the same codec. The 48 bytes is the figure from the issue, not a measured one: there is no instanced writer to measure.

Check against one hand-built case (`tests/pvec_e33b_instance_model.rs`, run on the MacBook, arm64): `block_heavy` depth 4, fanout 2, 40 roots writes 2,672 bytes and the model says 2,744 (2.69% off); one root writes 704 and the model says 716 (1.70% off). Both are inside the 5% the issue asks for. This checks the flattened side. The instanced side is the same line plus the 48-byte term, so it is as good as that assumption and no better.

Two ways to price the placements, because the first pass of this section got one wrong. "Every instance" prices a placement for each block instance the flattener opened (the counter `instances`). "Nested stored once" prices what an instanced file would actually hold: one placement per INSERT in the layout, plus one per INSERT inside a block definition (a nested INSERT is stored in its definition once, not once per instance of the outer block). The second is the favourable pricing for the instanced form, the first the unfavourable one. Per cell of the committed corpus (`pvec_bench_corpus.json`, synthetic stand-ins; the rate is refitted per cell from its own written size):

| cell | entities | instances | distinct blocks | prototype leaves | flattened bytes | instanced, every instance | flattened over instanced | instanced, nested stored once | flattened over instanced |
|---|---|---|---|---|---|---|---|---|---|
| simple | 1,000 | 0 | 0 | 0 | 33,520 | 33,536 | 1.00 | 33,536 | 1.00 |
| block_heavy | 22,440 | 11,220 | 8 | 16 | 38,056 | 539,267 | 0.07 | 3,491 | 10.90 |
| paper_space | 2,000 | 0 | 0 | 0 | 64,568 | 64,584 | 1.00 | 64,584 | 1.00 |
| spline_heavy | 10,000 | 0 | 0 | 0 | 1,872,248 | 1,872,264 | 1.00 | 1,872,264 | 1.00 |

The two real drawings in the repository with block reuse (`tests/fixtures/cad`, through acadrust, same fit):

| drawing | entities | instances | distinct blocks | prototype leaves | max depth | flattened bytes | instanced, every instance | flattened over instanced | instanced, nested stored once | flattened over instanced |
|---|---|---|---|---|---|---|---|---|---|---|
| g13_many_inserts | 30,000 | 10,000 | 1 | 3 | 1 | 46,704 | 480,685 | 0.10 | 480,685 | 0.10 |
| sample_AC1018 | 318 | 27 | 21 | 160 | 3 | 4,288 | 5,440 | 0.79 | 5,440 | 0.79 |

Reading it. The answer depends on the pricing and on the drawing, so I am not calling it. On the real drawings the instanced form is bigger under both pricings (flat-over-instanced 0.10 and 0.79): a placement at 48 bytes is dearer than a flattened leaf at about 1.5 to 1.7 bytes, and these drawings have as many placements as they have leaves to save. On the synthetic `block_heavy` cell the favourable pricing makes the instanced form 10.9 times smaller, over ADR 0017's 3x line, but that cell is deep, regular nesting generated to stress the flattener, and the flattened form of it is already tiny (38,056 bytes), so the saving is 34,565 bytes. Rate assumptions matter here: the 48 bytes is the figure from the issue, not a measured one, because there is no instanced writer to measure, and a compressed matrix would be smaller. By the rule, a real drawing over 3x or a viewport win reopens the ADR, and neither is shown: no real drawing is over 3x, and the viewport model below shows no win on bytes read. So the model supports the amendment side, with the synthetic cell recorded as the case that goes the other way. The amendment itself belongs in libviprs/pvec and is not written here.

### Viewport model (counts and time)

A viewport reads, for the flattened form, the leaves whose world position falls inside the window. The instanced form reads the placements of the instances those leaves belong to, every prototype leaf those placements name (the dependency reads, which can sit anywhere in the file), and evaluates one affine per touched leaf. The counts come first and are exact. The time column prices them with four per-read costs taken from the quiet geometry rows of libviprs/pvec#512 (G3.1), run id `20261216T161042Z-b3f8a970d5d6e9d30707c99df0dbdaea27a6c705-db959c6e` (linux-aarch64, MERCURY, pin b3f8a970d5d6, lock 03ab2464c605959b), committed here as `tests/fixtures/g35_quiet_geometry_rows.csv`. The window is placed by each leaf's first point mapped through its composed matrix, and the script is mine (whole extent, four quadrants, a centre window of a quarter of the area), not the recorded one. Counts, `block_heavy`, 22,440 leaves:

| window | flat leaves | placements | prototype leaves | transforms |
|---|---|---|---|---|
| whole | 22,440 | 11,220 | 16 | 22,440 |
| lower left | 6,724 | 3,386 | 16 | 6,724 |
| lower right | 5,545 | 2,791 | 16 | 5,545 |
| upper left | 5,369 | 2,708 | 16 | 5,369 |
| upper right | 4,802 | 2,419 | 16 | 4,802 |
| centre | 7,541 | 3,826 | 16 | 7,541 |

Reading it. Every window reads all 16 prototype leaves, and the instanced form reads about half as many placements as the flattened form reads leaves, at 48 bytes against 1.73, and adds a transform for every leaf the flattened form reads for free. On bytes read, the instanced form has no win in any window of this cell. Whether it has one on time depends on the per-transform cost and is not decided here.

The four costs, in ns (`tests/fixtures/g35_viewport_cost_rows.json` is what `tests/pvec_g16_viewport_time_model.rs` reads):

| cost | ns | taken from |
|---|---|---|
| `flat_leaf_read` | 5.46 | `point_at_ns` of a line at identity |
| `placement_read` | 3.41 | `prototype_point_at_ns` (29.09) minus the reference cubic alone (25.67): what going through a prototype adds |
| `prototype_leaf_read` | 29.09 | `prototype_point_at_ns` of the P1.3 prototype on the bspline3 curve |
| `transform` | 24.69 | mean over the ten curves of the `bounds_ns` rise from identity to `rotation-scale` (the dearest transform), clamped at zero |

Assumptions. There is still no instanced writer or reader, so these are proxies from rows that were measured, not a measured instanced read. A placement read is priced as the indirection a prototype adds to one evaluation, not as decoding 48 bytes. A flat leaf is priced as a line, which is what the block_heavy generator draws and a cheap curve (polyline is cheaper still, 3.55 ns against 5.46), so it is the favourable case for the flattened form on the other two drawings, which draw other curves too. The transform cost is the ten-curve mean, which the circle, ellipse, trimmed, composite and bezier rises drive. A line's own rise from identity to `rotation-scale` is 5.04 ns, so a drawing of lines only should be priced with that, and the second table below does. The leaves are drawn the same way by both forms, so tessellation is left out of both columns. Priced at the dearest curve (bezier, 71.9 ns) instead of the mean, the whole window of `block_heavy` would take about 1,650 us instanced instead of 592.8, which only widens the gap.

Time, in us (the counts in the first four columns):

| window | flat leaves | placements | prototype leaves | transforms | flat us | instanced us | instanced over flat |
|---|---|---|---|---|---|---|---|
| whole | 22440 | 11220 | 16 | 22440 | 122.6 | 592.8 | 4.84 |
| lower left | 6724 | 3386 | 16 | 6724 | 36.7 | 178.0 | 4.85 |
| lower right | 5545 | 2791 | 16 | 5545 | 30.3 | 146.9 | 4.85 |
| upper left | 5369 | 2708 | 16 | 5369 | 29.3 | 142.3 | 4.85 |
| upper right | 4802 | 2419 | 16 | 4802 | 26.2 | 127.3 | 4.85 |
| centre | 7541 | 3826 | 16 | 7541 | 41.2 | 199.7 | 4.85 |
| g13_many_inserts, whole | 30000 | 10000 | 3 | 30000 | 163.8 | 775.0 | 4.73 |
| sample_AC1018, whole | 318 | 28 | 304 | 318 | 1.7 | 16.8 | 9.67 |

The same windows priced per curve kind, in us. "At line rate" prices the transform at a line's own 5.04 ns and a prototype leaf as a line plus the indirection (what a drawing of lines only would cost). "At curve mean" keeps the 24.69 ns transform and still prices the prototype leaf as a line plus the indirection, so flat and instanced leaves are priced the same way. The first table prices the prototype leaf as the measured bspline3 read instead.

| window | instanced us at line rate | over flat | instanced us at curve mean | over flat |
|---|---|---|---|---|
| whole | 151.6 | 1.24 | 592.5 | 4.83 |
| lower left | 45.6 | 1.24 | 177.7 | 4.84 |
| lower right | 37.6 | 1.24 | 146.6 | 4.84 |
| upper left | 36.5 | 1.24 | 142.0 | 4.84 |
| upper right | 32.6 | 1.24 | 127.0 | 4.84 |
| centre | 51.2 | 1.24 | 199.4 | 4.84 |
| g13_many_inserts, whole | 185.5 | 1.13 | 774.9 | 4.73 |
| sample_AC1018, whole | 4.4 | 2.53 | 10.6 | 6.13 |

Reading it. `block_heavy` draws only lines, so its honest figure is the line-rate one: the instanced form is slower by 1.2 to 4.9 times on `block_heavy`, 1.24 at the line's own transform and 4.8 to 4.9 if the transform is charged at the mean of the ten curves, which this drawing never uses. `g13_many_inserts` is 1.1 to 4.7 times on the same two prices (1.13 holds if its leaves are lines). It is 6.1 to 9.7 times on `sample_AC1018`: 6.1 when its prototype leaves and its flat leaves are priced the same way, 9.7 with the measured bspline3 prototype read, on a drawing of only 318 leaves where the 304 prototype reads weigh most. (Its 2.5 at line rate is a floor that assumes every leaf is a line, which this drawing does not draw.) On `block_heavy` and `g13_many_inserts` the transform is the larger part of the instanced cost whatever it is priced at (74 to 96 percent). On `sample_AC1018` it is 36 percent of the instanced cost at line rate and 47 percent with the bspline3 prototype read, so the prototype reads weigh most there. The order never changes: No window won on time at any of the prices. `sample_AC1018` shows 28 placements where the byte table shows 27 instances: the count here is distinct block paths, not insert entities. On bytes the instanced form had no win in any window of this cell, and on time it has none either. This re-reads ADR 0017 with the time column in: the second amendment stands (under 3x on stored bytes for every measured real drawing, no viewport win), and nothing reopens it. The re-check of its figures against these rows is in libviprs/pvec (#1914 links it).

The `repeated-blocks-1e5` entry of libviprs/pvec (E1.2, #332) is the input made for this question, and the rows above could not take it because it is not a DWG the flattener can read. I priced it from the generator instead (pvec at `6a292ee1cddc`, seed `0x2b05`, the lock's digest `d03dee11...`): one block of 40 shapes placed 2,500 times on a 2.5 m grid, each placement a quarter turn plus an offset, written already flattened. Nothing here is timed, and what a conversion writes is unchanged.

| entry | leaves | prototype leaves | placements | expansion | flattened bytes, as written | prototype written alone | instanced, every placement | flattened over instanced |
|---|---|---|---|---|---|---|---|---|
| repeated-blocks-1e5 | 100,000 | 40 | 2,500 | 2,500x | 2,210,048 | 3,112 | 123,128 | 17.95 |

Where the figures come from. The 2,210,048 is the artifact's own size (the same digest as the lock, rebuilt from the seed). The 3,112 is the 40 prototype shapes written alone with the same writer, so the prototype side is measured, not fitted, and it carries its own header: 3,112 + 2,500 x 48 bytes + 16 bytes for the reference table = 123,128. The 48 bytes is still the figure from the issue and not a measured one. Deflate on the hot blocks does see the repetition: 2,500 independent copies of the prototype would be 7,780,000 bytes and the flattened artifact is 2,210,048, so it recovers a factor of 3.5, and the instanced form is still 17.95 times smaller on top of that. The byte model checks against hand-built cases the way it did above: the three-placement flattened file writes 5,368 bytes against 3,112 for the prototype alone, so a flattened copy past the first costs 1,128 bytes and a placement costs 48.

Recipe for the two generator fixtures: in a pvec checkout at that commit, take `Spec::named("repeated-blocks-1e5")`; `shapes()` is `Blocks::flatten`, placement by placement, and a footprint is the union of `Shape::bounds` over each run of 40 shapes. The prototype (3,112) and three-placement (5,368) sizes are `shape::artifact` over `blocks().prototype` and over the first 120 shapes, with the producer string `pvec-bench-corpus/1/repeated-blocks-1e5/0x2b05`.

The recorded viewport script of that entry is 200 windows (`viewports.csv` in libviprs/pvec, copied to `tests/fixtures/pvec/e33b_repeated_blocks_windows.csv`), and the 2,500 placement footprints are copied from the generator to `tests/fixtures/pvec/e33b_repeated_blocks_footprints.csv` (the union of each placement's 40 shape boxes). A window touches a placement when it overlaps that footprint, and both forms are charged for every leaf of a touched placement, which is the flattened form's upper bound. Over the 200 windows:

| | flattened | instanced |
|---|---|---|
| placements touched | n/a | 49,573 (3 to 2,500 a window) |
| leaves read | 1,982,920 | 8,000 prototype leaves (40 a window) |
| affines evaluated | 0 | 1,982,920 |
| bytes read | 43,823,484 | 3,001,904 |
| time at the recorded costs, us | 10,830 | 49,362 |

Bytes read: the instanced form reads fewer in 199 of 200 windows, 14.6 times fewer in all. The one window it does not win is the smallest, 3 placements: 120 leaves are 2,652 bytes flattened and 3,256 instanced, because the prototype's 3,112 bytes are read whole. Time: the costs are the four recorded rows of the section above (`tests/fixtures/g35_viewport_cost_rows.json`, taken from the quiet geometry rows of libviprs/pvec#512 on MERCURY, a recorded figure and not something measured for this entry). At those costs the instanced form is slower in all 200 windows, 4.5 to 6.3 times. The transform is priced at the ten-curve mean of 24.69 ns, which is the dear end for this entry. Priced at a line's own 5.04 ns, the whole-extent window comes out at 0.94, the script as a whole at 0.96, and the instanced form wins 100 of 200 windows on time (every window over about 87 placements), which taken alone is the ADR's reopen line. That price does not describe this entry, though: 62.5 percent of this entry's leaves are not lines (polylines, ellipses, trimmed curves, circles and splines), and the ones that move under a transform are the ellipses, trimmed curves and circles at +33 to +56 ns. Priced by this entry's own mix of curves from the per-curve rows above, the transform averages about 13.8 ns against 9.95 ns for a flattened read, and at that mix and at the ten-curve mean it wins no window, so the instanced form is about 1.4 times slower. I do not read the line price as this entry's, and I have not measured an instanced read, so the time column stays a model.

What the rule says about it. The entry is over the 3x line on stored bytes (17.95) and wins bytes read in 199 of 200 windows. ADR 0017's threshold has two parts, a measured drawing over 3x and a size that matters to the streaming budget, and it names a window won on time as the other reason to reopen. This entry is synthetic (generated as a stress case for repeated blocks), its flattened form is 2.2 MB and its instanced form 0.12 MB, and it wins no window on time at the ten-curve mean or at its own mix of curves (it wins 100 of 200 only at the line-only price, which does not describe it). The two real drawings are still smaller flattened. Read against #1837 as written, its amendment branch asks for under 3x, which this entry is not, so that branch does not apply as written. Its reopening branch asks for over 3x on real drawings or a viewport win: this entry is not a real drawing, and no window is won on time at the prices that describe it, so the reopening branch is not met either. Bytes read is not a reopen criterion, even though the 2026-12-13 Decision leaned on it. ADR 0017 is not reopened; the amendment records this entry as the second case, after `block_heavy`, that goes the other way on bytes. That amendment is in libviprs/pvec#544.

Reproduce: `cargo test --test pvec_e33b_repeated_blocks` checks every figure of this entry against the fixtures, and `cargo test --test pvec_e33b_repeated_blocks -- --ignored --nocapture table` prints the row and the script totals.

Reproduce: `cargo test --features 'pvec-convert dwg-acadrust' --test pvec_e33b_instance_model -- --ignored --nocapture table` prints the byte table and the viewport counts, and `cargo test --features 'pvec-convert dwg-acadrust' --test pvec_g35_viewport_time_column -- --ignored --nocapture table` prints both time tables.

### Fixed-point u8 convolution row (#1913)

The timed part of #1901: `Raster::conv` with `Precision::Integer` against `Raster::try_conv_u8_fixed`, 4096x4096 Rgb8, median of 9 after one warm-up, timed with `examples/conv_fixed_row.rs` on the fixed path as rewritten by #1909. Both kernels, one queue turn, two runs back to back.

| kernel | integer ms | fixed ms | integer / fixed |
|---|---|---|---|
| gauss_s1.4 | 1177.3 | 1121.5 | 1.05 |
| box5 | 710.2 | 651.8 | 1.09 |

The row above compares the two paths as they stood in #1913. #1901 routed `Raster::conv` with `Precision::Integer` on u8 through the fixed path and removed `try_conv_u8_fixed`, so `examples/conv_fixed_row.rs` now times `conv` alone (`conv_ms`) and the archived run keeps the comparison.

A ratio above 1.00 means the fixed path is faster. It is faster on both kernels, by 5% on gauss_s1.4 and 9% on box5. The row from 8a166c6b had the fixed path about 1.5x slower, so the rewrite turned that over. The second run agreed with the first to under 0.3% on every cell (gauss_s1.4 1179.8 and 1123.9 ms, box5 710.1 and 653.4 ms, run id `20261217T042839Z-6948dc121805de1bf8e8efc7d716c42d7ef1a2e9-423a77d6`).

- Host: `MERCURY aarch64`
- Container limits: `4 cpus, 8g`
- Commit: `6948dc121805de1bf8e8efc7d716c42d7ef1a2e9`
- Run id: `20261217T042802Z-6948dc121805de1bf8e8efc7d716c42d7ef1a2e9-423a77d6`
- Queue job: `libviprs-g34-conv-fixed`
- Load before the run: `0.02`
- Foreign containers: `none`

The run is in the benchmark store as suite `libviprs.conv-fixed` (libviprs-bench archive, same run id) and `tests/fixtures/bench_g34_conv_fixed_run.json` is that archived document. The `load.before` field of the archived document (0.45) was sampled when the document was written, not before the run, so it is not the quiet reading. The quiet reading, 0.02, is the one in the job log, and no other container ran on the host during either run. arm64 only, no x86_64 row. The decision this feeds (route `conv` through the fixed path and drop the public method, or revert #1882) stays in #1901.
