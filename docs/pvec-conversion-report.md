# The conversion report

Every conversion to PVec emits a machine-readable report of what became of each entity it met
(issue #1093, N6.7). The point is the quiet failure: a drawing converts, looks plausible, and
nothing says that 400 entities were dropped as unsupported or filtered by policy. The code is
`src/pvec/report.rs`; the report is published beside the artifact as `<artifact>.report.json` by
`pvec::publish`, both or neither.

The identity that holds in every report: the rows are exactly the entities encountered, and the
six fidelity counts add up to `encountered`. `ReportBuilder::finish` refuses to build a report
otherwise, so an entity cannot be absent from it.

## Schema, version 1

The JSON is pretty-printed from structs and sorted maps only, so the same input gives the same
bytes, whatever order the rows were pushed in and however many workers produced them.

| field | meaning |
|---|---|
| `schema_version` | The version of this schema, `1`. A reader refuses any other. |
| `totals` | Aggregates over all the rows. |
| `encountered` | Entities the conversion met. Equal to the number of `entities` rows. |
| `by_fidelity` | Rows per fidelity class. All six classes are present, with zeros: `SupportedExact`, `SupportedEquivalent`, `RequiresPVecCapability`, `RequiresExtension`, `Unsupported`, `IgnoredByPolicy`. |
| `by_source_class` | Rows per drawing class name (`LINE`, `SPLINE`...). |
| `by_semantic_type` | Rows per PVec semantic type, for the entities that produced geometry. |
| `view` | The view decisions (N4.6). |
| `space` | The space that was drawn. |
| `included` | Leaves kept. |
| `excluded_by_field` | Leaves excluded, by the view-profile field responsible. |
| `excluded_by_layer` | Leaves excluded, by layer name. |
| `xrefs` | External references (N4.5). |
| `unresolved` | Xrefs that were left out, in the order they were met. |
| `resolved` | Names of the xrefs that were resolved, sorted. A nested xref is spelled `OUTER\|INNER`. |
| `unattached` | Names a drawing was supplied for that no xref block names (absent when there are none). |
| `notes` | Note ids on how the xrefs were drawn, `xref-units-differ` when a supplied drawing declares another unit than its host (absent when there are none). |
| `name` | An unresolved xref's name. |
| `path` | The path as the drawing attached it. |
| `resolved_path` | The path under the root, when the attachment was acceptable, else null. |
| `path_refusal` | Why the path was refused (`Absolute`, `EscapesRoot`...), else null. |
| `bounds` | How the entity boxes were obtained (N6.4). |
| `exact` | Boxes in closed form, tight. |
| `hull_upper_bound` | Boxes that are the control hull: enclosing, not tight. |
| `capabilities` | The capability profile the conversion ran under (N7.2). Optional and ignorable, so it is not a version bump: absent when none was recorded. |
| `profile` | `Strict`, `Default`, `Permissive` or `Custom`. |
| `policy` | `RejectInput`, `RejectEntity` or `Downgrade`. |
| `exact_only` | True when only `SupportedExact` entities passed. |
| `allowed` | The allowed PVec capability ids, ascending. |
| `georeference` | The file name of the georeference sidecar a conversion used to publish beside the artifact (N7.3). No conversion writes one since #1554, so it is always absent; the field stays so an older report still reads. The calibration lives in the artifact now (`docs/pvec-georeference.md`). |
| `diagnostics` | The diagnostics of the conversion, in entity id order (N7.5), each as described in `docs/pvec-diagnostics.md`. Optional and ignorable, so it is not a version bump: absent when the conversion made none. |
| `components` | What the component streams of a conversion did (`PvecConversion::components`, issue #1525). Optional and ignorable, so it is not a version bump: absent when the conversion wrote no stream. `streams` (the streams written, in file order: `layer`, `line-style`, `provenance`), `dropped` (rows PVec cannot hold, keyed `stream.reason`, for example `layer.name-too-long`, with the count) and `colours_ignored` (DWG colour indices dropped under the monochrome profile, counted only when the line style stream is selected), and, when texts or fills were asked for (issues #1609 and #1624), `annotations`: source entities by `CLASS.outcome` (`TEXT.mapped`, `MTEXT.mapped`, `ATTDEF.mapped`, `HATCH.mapped`, `HATCH.unmapped`, `SOLID.mapped`), absent otherwise, with `texts` and `fills` saying which of the two choices were on (each absent when off, and both off unless the line style stream was selected too). |
| `regions` | What the room and corridor step found (`PvecConversion::regions`, issue #1526). Optional and ignorable, so it is not a version bump: absent when the step was not asked for. `rooms`, `corridors`, `gaps_closed` and `unlabelled` (faces no rule could label), `labelled` (regions with a TEXT inside), `written` (regions in PVec's semantic class stream), `dropped` (regions left out of that stream, keyed by reason: `derived-boundary` for a room that runs along a door-gap segment, which is never written as geometry, then `unlabelled`, `unwritten-boundary`, `no-boundary`, `ring-too-long`) and `refused` (a reason code such as `regions.node-limit` when the plan is past a limit; the conversion carries on without regions). The walls are the straight lines the default element rules call walls, and the gap tolerance is in drawing units. |
| `pdf` | What a PDF page conversion did beside its vector entities (`PdfConversion`, issue #1491). Optional and ignorable, so it is not a version bump: absent for a DWG. The coordinates of a PDF conversion are the page's own, in points, unscaled (the manifest says `metres_per_unit` 1.0 because PVec cannot declare points). `page`, `images`, `rasters` (images written), `images_baked` (true when every image on the page is a raster of the artifact, also for a page with none; the field a viewer reads to decide whether the pyramid of the whole page still has to carry pictures, issue #1615), `images_not_baked_reason` (`max-images`, `max-image-bytes` or `max-image-pixels` when the page was over a limit and nothing was baked, `not-requested` when the caller asked for no bake; absent otherwise), `images_refused` (reason key to count, keys in `docs/pvec-raster-producer.md`), `image_notes` (note key to count), `fills` (fill policy reason to count, `docs/pvec-hatch-policy.md`), `text_omitted`, and `calibration` (issue #1547, optional and ignorable too): `viewports` (the page's `/VP` count), `lgidicts` (its `/LGIDict` count, issue #1548), `viewport` (the index of the one chosen for its `/Measure`, even when `notes` says it could not be used; absent when no viewport has a measure), `scale` (`declared-unit` when the scale is the point, 0.0254 / 72 m times `/UserUnit`, or `plan-scale` from an `/RL` measure), `georeference` (the CRS id of a GeoPDF georeference, or `definition` when only its WKT names it, absent when there is none) and `notes`, why something the page said was not used: `rl-unit-unknown`, `rl-anisotropic`, `rl-refused`, `geo-projected-without-definition`, `geo-no-crs`, `geo-refused`, `measure-unread`, `user-unit-ignored`, and for an LGIDict `lgidict-ignored` (a viewport already gave the georeference), `lgidict-not-mapped` (a projection other than UTM on WGS 84, which would need a table), `lgidict-first-of-several`, `lgidict-refused`. An LGIDict that maps is a declared affine into `EPSG:326zz` or `EPSG:327zz` with no control points. |
| `sheet` | The paper sheet of a print-profile conversion (`ViewProfile::print_profile`, issue #1562). Optional and ignorable, so it is not a version bump: absent for model space. `layout`; `frame`, `paper` (the paper sheet is the manifest box and the clip) or `extents` (the kept geometry's extent, nothing cut), with `frame_reason` for the extents (`plot-settings-absent`, `plot-settings-not-reportable`, `paper-size-zero`, `plot-window-empty`, `unit-not-declarable`); `position`, `measured` with the paper frame when the layout has no margins and no plot origin (its paper image origin is applied, #1686), `unmeasured` otherwise, because the sheet's place from the plot origin and the margins has no measured fixture yet; `unit` and `unit_source` (`plot-paper-units` for inches or millimetres, `drawing` for the conversion's own unit); `box`, `[min x, min y, max x, max y]` in the sheet unit as decimal text; `plot`, the plot settings as stored (`paper_size`, `paper_width` and `paper_height` in millimetres as decimal text, `paper_units`, `rotation` and `plot_type` codes, `scale_numerator` and `scale_denominator` as decimal text, `style_sheet`, `print_lineweights`, `scale_lineweights`, `plot_plot_styles`), absent when the drawing stores none; `scale`, the plot scale as written into the calibration record (`1:100`); `calibration`, `plot-scale`, `plot-scale-uncertain` (not integral at 10^6, rounded, the rounding as the record's uncertainty), `caller` or `none`; `widths_dropped` (the layout does not print lineweights, so the line-style stream has no widths); `viewports`, one row per VIEWPORT (issue #1563): `handle`, `id`, `status` (`drawn`, `paper-view`, `off`, `hide-plot`, `refused`), `reason` for a refused one (`non-plan`, `perspective`, `view-height`, `twist`, `target`, `clip-bulge`, `clip-polygon` (fewer than three vertices, or one that is not finite), `clip-circle`, `clip-ellipse`, `clip-spline`, `clip-other`, `not-reported`), for a drawn one `scale` (`1:N`, one paper unit to N model units), `box` (its rectangle on the sheet, or its clip polygon's box, as decimal text) and `entities` (rows written through it), and `border`, `no-plot-layer` when the viewport sits on a layer that does not plot (issue #1577: what it shows is drawn, its border is not; absent otherwise); `clip`, counted at the sheet's edge and at each drawn viewport's: `outside` (dropped, wholly outside), `crossing` (a curve over the edge that cannot be cut exactly yet, a rational spline, refused with `view-not-enabled`), `cut` (curves cut at the edge: lines and polylines, and since #1565 conics, splines and bulged polylines, and anything a polygon clip cuts; a bulged polyline's pieces are composites, which PVec's container cannot store yet, so they are counted here and refused at the writer) and `pieces` (what the cut ones became, each its own row with the source handle); and `notes`, what was reported and not applied: `paper-units-fallback`, `plot-type-not-applied`, `caller-calibration`, `scale-zero`, `scale-not-reduced`, `scale-refused`, `plot-style-stb-unsupported` (the conversion was given an STB plot style table, which needs a style name per entity the provider does not report yet, so nothing of it was applied; a CTB is applied per ACI, #1630). and the plot settings a caller chose (#1628): `plot-area-extents`, `plot-area-window`, `plot-offset`, `plot-centered`, `plot-centre-not-applicable`, `plot-paper-overridden`, `plot-orientation`, `plot-scale-overridden`, `plot-lineweights-overridden`, `plot-fit-to-paper`, `plot-fit-ratio 1:N`, `plot-fit-no-change`, `plot-fit-skipped`, `plot-extents-empty`, `plot-settings-not-applied`; and `plot-scale-applied`, the sheet drawn at a plot scale that isn't 1:1 (#1665); and `paper-image-origin`, a non-zero paper image origin moved the paper (#1686). |
| `rows_dropped` | Present only when the sheet was converted through `PvecLayoutSet` with `keep_rows(false)` (issue #1988), or drawn for a plot. `entities`: the rows that were left out, which is `totals.encountered`; `diagnostics`: the per entity diagnostics (`ENTITY_REQUIRES_CAPABILITY`, `ENTITY_UNSUPPORTED`, `ENTITY_IGNORED_BY_POLICY`, `INSERT_NOT_EXPANDED`) that were left out. Optional and ignorable, so it is not a version bump. The totals, the summaries and every other diagnostic stay. |
| `entities` | One row per entity, in id order, empty when `rows_dropped` is present. |
| `id` | The entity's id from the ordering pass (`pvec::EntityId`). |
| `source_class` | The drawing's class name for the entity. |
| `source_handle` | The drawing's handle for the entity, null when it had none. |
| `semantic_type` | The PVec semantic type, null for an entity that produced no geometry. |
| `fidelity` | The entity's fidelity class, one of the six above. |
| `reason` | The stable reason code (`ReasonCode::code`), present exactly for `RequiresPVecCapability`, `RequiresExtension` and `Unsupported`. |
| `policy_field` | The view-profile field that excluded the entity, present exactly for `IgnoredByPolicy`. |
| `warnings` | Warnings recorded against the entity. |
| `viewport` | The handle of the viewport a model entity was drawn through on a sheet (issue #1563); absent otherwise, so a model-space report is unchanged. |

A row with a refusing class and no `reason`, an `IgnoredByPolicy` row with no `policy_field`, a
supported class with no `semantic_type`, or an unsupported, ignored or capability-less one that has
a type, cannot be built: each ignored or filtered entity names
exactly one reason.

The issue talks about five buckets (exact, equivalent, extension, unsupported, ignored). The code
has six classes, because `RequiresPVecCapability` (PVec has no entry point yet) is told apart from
`Unsupported` (the construct has no mapping). A reader who wants five adds the two.

## Compatibility rule

`schema_version` moves whenever a field is added, renamed, removed or changes meaning, with one
exception: a new optional field that a reader may ignore may be added without a bump, and this
document says so next to it. `tests/pvec_1093_report.rs` pins the full list of field paths next to
the version, so a change cannot slip in without somebody editing both. A report whose
`schema_version` is not the one the reader knows is refused (`ReportError::Schema`).

## What is not in the report

Corpus-level regression reporting (N7.8) and benchmark reports (N8.8) are separate. Preview
coverage in Tier 0 is display fidelity and, when reported, never carries a geometric-exactness
class.
