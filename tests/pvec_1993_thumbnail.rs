#![cfg(feature = "pvec-raster-thumbnail")]

use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use libviprs::cad::{CadSource, ItemHandle};
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::thumbnail::ThumbnailError;
use libviprs::pvec::{
    Annotation, Availability, DwgProvider, EntityCursor, EntityScope, EntityStyle, Facet,
    FacetSource, InstancePath, LayerState, LayoutId, LayoutKind, LayoutPlot, LayoutState,
    ProvenanceStub, ProviderCaps, ProviderError, RawEntity, RawGeometry, SourceColour, SourceFact,
    SourceLimits, SourceLineweight, SourceUnit, TextAnchorV, ViewProfile,
};
use libviprs::pvec_convert::{
    PlotSettings, PvecConversion, PvecConversionOutput, PvecConvertError,
};
use libviprs::thumbnail::ThumbnailStyle;

#[path = "common/pvec_bench.rs"]
mod pvec_bench;

const MIB: u64 = 1 << 20;

#[derive(Clone)]
struct Mock {
    plot: LayoutPlot,
    model: Vec<RawEntity>,
    paper: Vec<RawEntity>,
    layers: Vec<LayerState>,
    texts: HashMap<u64, Annotation>,
}

fn drawings() -> &'static Mutex<HashMap<Vec<u8>, Mock>> {
    static D: OnceLock<Mutex<HashMap<Vec<u8>, Mock>>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(HashMap::new()))
}

struct VecCursor(std::vec::IntoIter<RawEntity>);

impl EntityCursor for VecCursor {
    fn next_entity(&mut self) -> Result<Option<RawEntity>, ProviderError> {
        Ok(self.0.next())
    }
}

impl DwgProvider for Mock {
    fn probe(_: CadSource<'_>) -> Result<bool, ProviderError> {
        Ok(false)
    }
    fn open(source: CadSource<'_>) -> Result<Self, ProviderError> {
        let CadSource::Bytes(key) = source else {
            panic!("the tests hand over bytes");
        };
        drawings()
            .lock()
            .unwrap()
            .get(key)
            .cloned()
            .ok_or_else(|| ProviderError::Open {
                provider: "mock-1993",
                detail: "no drawing for this key".into(),
            })
    }
    fn name(&self) -> &'static str {
        "mock-1993"
    }
    fn caps(&self) -> &ProviderCaps {
        static CAPS: OnceLock<ProviderCaps> = OnceLock::new();
        CAPS.get_or_init(|| {
            Facet::ALL.iter().fold(ProviderCaps::new(), |c, f| {
                c.with(*f, Availability::Reported, FacetSource::DecoderAdapter)
            })
        })
    }
    fn layouts(&self) -> Result<Vec<LayoutState>, ProviderError> {
        Ok(vec![
            LayoutState {
                id: LayoutId(0),
                name: "Model".into(),
                kind: LayoutKind::Model,
                block_name: "*Model_Space".into(),
            },
            LayoutState {
                id: LayoutId(1),
                name: "A".into(),
                kind: LayoutKind::Paper,
                block_name: "*Paper_Space".into(),
            },
        ])
    }
    fn layout_plot(
        &self,
        layout: LayoutId,
    ) -> Result<libviprs::pvec::SourceFact<LayoutPlot>, ProviderError> {
        match layout.0 {
            1 => Ok(SourceFact::Present(self.plot.clone())),
            n => Err(ProviderError::NoSuchScope(format!("layout {n}"))),
        }
    }
    fn layers(&self) -> Result<Vec<LayerState>, ProviderError> {
        Ok(self.layers.clone())
    }
    fn entities<'a>(
        &'a self,
        scope: &EntityScope,
    ) -> Result<Box<dyn EntityCursor + 'a>, ProviderError> {
        let list = match scope {
            EntityScope::Layout(LayoutId(0)) => self.model.clone(),
            EntityScope::Layout(LayoutId(1)) => self.paper.clone(),
            other => return Err(ProviderError::NoSuchScope(format!("{other:?}"))),
        };
        Ok(Box::new(VecCursor(list.into_iter())))
    }
    fn annotation(&self, handle: ItemHandle) -> Option<Annotation> {
        self.texts.get(&handle.get()).cloned()
    }
}

fn layer(name: &str, colour: Option<SourceColour>, lineweight: Option<i16>) -> LayerState {
    LayerState {
        name: name.into(),
        plottable: true,
        color: colour,
        lineweight,
        ..LayerState::default()
    }
}

fn ent(
    handle: u64,
    class: &str,
    layer: &str,
    style: EntityStyle,
    geometry: RawGeometry,
) -> RawEntity {
    RawEntity {
        style,
        geometry,
        provenance: ProvenanceStub {
            handle: Some(ItemHandle::new(handle)),
            class_name: class.into(),
            block_path: InstancePath::root(),
            layer: layer.into(),
        },
    }
}

fn line_on(handle: u64, layer: &str, a: [f64; 2], b: [f64; 2]) -> RawEntity {
    ent(
        handle,
        "LINE",
        layer,
        EntityStyle::absent(),
        RawGeometry::Line {
            start: [a[0], a[1], 0.0],
            end: [b[0], b[1], 0.0],
        },
    )
}

fn coloured_line(handle: u64, layer: &str, colour: SourceColour) -> RawEntity {
    ent(
        handle,
        "LINE",
        layer,
        EntityStyle {
            colour: SourceFact::Present(colour),
            lineweight: SourceFact::Absent,
            linetype: SourceFact::Absent,
        },
        RawGeometry::Line {
            start: [10.0, 10.0, 0.0],
            end: [90.0, 40.0, 0.0],
        },
    )
}

fn weighted_line(handle: u64, hundredths: u16) -> RawEntity {
    ent(
        handle,
        "LINE",
        "0",
        EntityStyle {
            colour: SourceFact::Absent,
            lineweight: SourceFact::Present(SourceLineweight::Hundredths(hundredths)),
            linetype: SourceFact::Absent,
        },
        RawGeometry::Line {
            start: [10.0, 25.0, 0.0],
            end: [90.0, 25.0, 0.0],
        },
    )
}

fn text_entity(handle: u64) -> RawEntity {
    ent(
        handle,
        "TEXT",
        "0",
        EntityStyle::absent(),
        RawGeometry::Unmapped {
            reason: "text".into(),
        },
    )
}

fn plot(width: f64, height: f64) -> LayoutPlot {
    LayoutPlot {
        paper_size: "TEST_SHEET".into(),
        paper_width: width,
        paper_height: height,
        paper_units: 1,
        plot_type: 5,
        window: [0.0; 4],
        scale_numerator: 1.0,
        scale_denominator: 1.0,
        rotation: 0,
        margins: [0.0; 4],
        origin: [0.0; 2],
        paper_image_origin: [0.0; 2],
        limits: [0.0; 4],
        style_sheet: "monochrome.ctb".into(),
        print_lineweights: true,
        scale_lineweights: false,
        plot_plot_styles: true,
        plot_viewport_borders: true,
        draw_viewports_first: false,
    }
}

fn mock(paper: Vec<RawEntity>, model: Vec<RawEntity>, layers: Vec<LayerState>) -> Mock {
    Mock {
        plot: plot(420.0, 297.0),
        model,
        paper,
        layers,
        texts: HashMap::new(),
    }
}

fn plain_layers() -> Vec<LayerState> {
    vec![layer("0", None, None)]
}

fn scratch(tag: &str) -> PathBuf {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("libviprs-1993-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn register(tag: &str, mock: Mock) -> Vec<u8> {
    let key = format!("{tag}-{}", std::process::id()).into_bytes();
    drawings().lock().unwrap().insert(key.clone(), mock);
    key
}

fn sheet_a(
    tag: &str,
    mock: Mock,
    tune: impl FnOnce(PvecConversion<'_>) -> PvecConversion<'_>,
) -> Result<PvecConversionOutput, PvecConvertError> {
    let key = register(tag, mock);
    let dir = scratch(tag);
    let dest = dir.join("sheet.pvec");
    let conversion = PvecConversion::new(CadSource::Bytes(&key), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile("A"))
        .plot_settings(PlotSettings::default());
    tune(conversion).convert_with::<Mock>()
}

fn model_of(
    tag: &str,
    mock: Mock,
    tune: impl FnOnce(PvecConversion<'_>) -> PvecConversion<'_>,
) -> Result<PvecConversionOutput, PvecConvertError> {
    let key = register(tag, mock);
    let dir = scratch(tag);
    let dest = dir.join("model.pvec");
    let conversion =
        PvecConversion::new(CadSource::Bytes(&key), &dest).unit(SourceUnit::Millimeters);
    tune(conversion).convert_with::<Mock>()
}

fn sample_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cad/sample_AC1018.dwg")
}

fn sample_png(tag: &str, width: u32) -> PvecConversionOutput {
    let dir = scratch(tag);
    let path = sample_path();
    PvecConversion::new(CadSource::Path(&path), &dir.join("sample.pvec"))
        .thumbnail(width)
        .convert()
        .expect("the sample converts")
}

fn industrial(entities: u64) -> Vec<u8> {
    pvec_bench::generate(
        "large_industrial",
        &serde_json::json!({ "entities": entities, "parts": 20 }),
    )
}

fn industrial_conversion(
    tag: &str,
    bytes: &[u8],
    tune: impl FnOnce(PvecConversion<'_>) -> PvecConversion<'_>,
) -> PvecConversionOutput {
    let dir = scratch(tag);
    let dest = dir.join("plant.pvec");
    let conversion = PvecConversion::new(CadSource::Bytes(bytes), &dest).unit(SourceUnit::Meters);
    tune(conversion).convert().expect("the plant converts")
}

struct Header {
    color: png::ColorType,
    palette: Option<Vec<u8>>,
}

fn header(bytes: &[u8]) -> Header {
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let reader = decoder.read_info().expect("a PNG header");
    let info = reader.info();
    Header {
        color: info.color_type,
        palette: info.palette.as_ref().map(|p| p.to_vec()),
    }
}

fn luma(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let img = image::load_from_memory(bytes)
        .expect("it decodes")
        .to_luma8();
    (img.width(), img.height(), img.into_raw())
}

fn coverage(bytes: &[u8]) -> (u32, u32, Vec<f64>) {
    let (w, h, px) = luma(bytes);
    (w, h, px.iter().map(|&p| f64::from(255 - p)).collect())
}

fn png_of(out: &PvecConversionOutput) -> &[u8] {
    out.thumbnail.as_deref().expect("a thumbnail was asked for")
}

fn ssim(a: &[f64], b: &[f64], width: usize, height: usize) -> f64 {
    let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
    let mut total = 0.0;
    let mut windows = 0u32;
    for y in (0..height.saturating_sub(7)).step_by(8) {
        for x in (0..width.saturating_sub(7)).step_by(8) {
            let at = |s: &[f64]| -> Vec<f64> {
                (0..8)
                    .flat_map(|j| (0..8).map(move |i| (i, j)))
                    .map(|(i, j)| s[(y + j) * width + x + i])
                    .collect()
            };
            let (wa, wb) = (at(a), at(b));
            let mean = |w: &[f64]| w.iter().sum::<f64>() / 64.0;
            let (ma, mb) = (mean(&wa), mean(&wb));
            let va = wa.iter().map(|v| (v - ma).powi(2)).sum::<f64>() / 63.0;
            let vb = wb.iter().map(|v| (v - mb).powi(2)).sum::<f64>() / 63.0;
            let cov = wa
                .iter()
                .zip(&wb)
                .map(|(p, q)| (p - ma) * (q - mb))
                .sum::<f64>()
                / 63.0;
            total += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            windows += 1;
        }
    }
    total / f64::from(windows.max(1))
}

fn stats_of(out: &PvecConversionOutput) -> libviprs::pvec::thumbnail::ThumbnailStats {
    out.thumbnail_stats
        .expect("the conversion reports what the thumbnail drew")
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_png_has_one_ink_one_paper_and_ramp_greys_only() {
    let out = sample_png("t1", 256);
    let bytes = png_of(&out);
    let head = header(bytes);
    assert!(
        matches!(
            head.color,
            png::ColorType::Grayscale | png::ColorType::Indexed
        ),
        "a grey or palette picture, not {:?}",
        head.color
    );
    let rgb = image::load_from_memory(bytes).unwrap().to_rgb8();
    assert!(
        rgb.pixels().all(|p| p[0] == p[1] && p[1] == p[2]),
        "no colour anywhere"
    );
    let (_, _, px) = luma(bytes);
    let inked = px.iter().filter(|&&p| p < 250).count();
    assert!(
        inked * 1000 >= px.len(),
        "at least 0.1% of the pixels carry ink"
    );
    let mut values: Vec<u8> = px.clone();
    values.sort_unstable();
    values.dedup();
    assert!(values.len() >= 2, "ink and paper at least");
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_layer_colours_do_not_change_the_png() {
    let build = |layer_colour: SourceColour, entity_colour: SourceColour| {
        mock(
            vec![
                coloured_line(1, "0", entity_colour),
                line_on(2, "0", [10.0, 100.0], [300.0, 120.0]),
            ],
            Vec::new(),
            vec![layer("0", Some(layer_colour), None)],
        )
    };
    let red = sheet_a(
        "t2-red",
        build(SourceColour::Aci(1), SourceColour::Aci(7)),
        |c| c.thumbnail(300),
    )
    .unwrap();
    let blue = sheet_a(
        "t2-blue",
        build(
            SourceColour::Aci(5),
            SourceColour::True {
                r: 12,
                g: 200,
                b: 90,
            },
        ),
        |c| c.thumbnail(300),
    )
    .unwrap();
    assert_eq!(png_of(&red), png_of(&blue));
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_a_ctb_given_to_the_conversion_does_not_change_the_png() {
    let ctb = acadrust::plot_style::PlotStyleTable::from_bytes(
        "Langara_2024-LW0.ctb",
        include_bytes!("fixtures/cad/langara/Langara_2024-LW0.ctb"),
    )
    .unwrap();
    let drawing = || {
        mock(
            vec![
                coloured_line(1, "0", SourceColour::Aci(1)),
                weighted_line(2, 70),
            ],
            Vec::new(),
            plain_layers(),
        )
    };
    let none = sheet_a("t3-none", drawing(), |c| c.thumbnail(300)).unwrap();
    let langara = sheet_a("t3-langara", drawing(), |c| {
        c.thumbnail(300).plot_style_table(ctb)
    })
    .unwrap();
    let builtin = sheet_a("t3-builtin", drawing(), |c| {
        c.thumbnail(300)
            .plot_style_table(libviprs::cad::plot_files::default_plot_style())
    })
    .unwrap();
    assert_eq!(png_of(&none), png_of(&langara));
    assert_eq!(png_of(&none), png_of(&builtin));
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_png_is_smaller_than_the_rgb_one() {
    let plant = industrial(20_000);
    for width in [128u32, 256, 512, 1024] {
        let cases = [
            sample_png(&format!("t4-sample-{width}"), width),
            industrial_conversion(&format!("t4-plant-{width}"), &plant, |c| c.thumbnail(width)),
        ];
        for out in &cases {
            let bytes = png_of(out);
            let (w, h, px) = luma(bytes);
            let rgb: Vec<u8> = px.iter().flat_map(|&p| [p, p, p]).collect();
            let mut as_rgb = Vec::new();
            image::ImageEncoder::write_image(
                image::codecs::png::PngEncoder::new(&mut as_rgb),
                &rgb,
                w,
                h,
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();
            assert!(
                bytes.len() < as_rgb.len(),
                "{width} px: {} bytes against {} as RGB8",
                bytes.len(),
                as_rgb.len()
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_hidden_text_carriers_are_not_stroked() {
    let mut drawing = mock(vec![text_entity(1)], Vec::new(), plain_layers());
    drawing.texts.insert(
        1,
        Annotation::Text {
            position: [20.0, 140.0, 0.0],
            height: 12.0,
            rotation: 0.0,
            content: "PLANT ROOM".into(),
            normal: [0.0, 0.0, 1.0],
            width_factor: 1.0,
            oblique: 0.0,
            anchor: (0.0, TextAnchorV::Baseline),
            fit: None,
            block_width: 0.0,
            line_spacing: 1.0,
        },
    );
    let out = sheet_a("t5", drawing, |c| {
        c.thumbnail(512).texts(true).components(StreamSelection {
            line_style: true,
            ..StreamSelection::NONE
        })
    })
    .unwrap();
    let (_, _, px) = luma(png_of(&out));
    let darkest = px.iter().copied().min().unwrap();
    assert!(
        darkest >= 203,
        "no pixel darker than the 20% tint: {darkest}"
    );
    assert!(
        stats_of(&out).hidden >= 1,
        "the carrier is counted as hidden"
    );
}

fn two_weights(thin_row: f64, thick_row: f64, width: u32) -> PvecConversionOutput {
    let height = (f64::from(width) * 297.0 / 420.0).round();
    let y_of = |row: f64| 297.0 - row * 297.0 / height;
    let drawing = mock(
        vec![
            line_on(1, "THIN", [20.0, y_of(thin_row)], [400.0, y_of(thin_row)]),
            line_on(
                2,
                "THICK",
                [20.0, y_of(thick_row)],
                [400.0, y_of(thick_row)],
            ),
        ],
        Vec::new(),
        vec![
            layer("THIN", None, Some(13)),
            layer("THICK", None, Some(200)),
        ],
    );
    sheet_a(&format!("t67-{width}"), drawing, |c| c.thumbnail(width)).unwrap()
}

fn column_profile(out: &PvecConversionOutput) -> Vec<f64> {
    let (w, h, cov) = coverage(png_of(out));
    (0..h as usize)
        .map(|r| cov[r * w as usize + (w as usize) / 2] / 255.0)
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_lineweight_shows_on_paper() {
    let profile = column_profile(&two_weights(100.5, 400.5, 1024));
    let thick: f64 = profile[380..420].iter().sum();
    let thin_rows = profile[80..120].iter().filter(|&&c| c > 0.05).count();
    let thin_peak = profile[80..120].iter().copied().fold(0.0, f64::max);
    assert!(thick >= 3.0, "a 2 mm line is at least 3 px of ink: {thick}");
    assert!(
        thin_rows <= 1,
        "a 0.13 mm line is one pixel row: {thin_rows}"
    );
    assert!(
        (0.2..=0.5).contains(&thin_peak),
        "and it fades to its own coverage: {thin_peak}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_thin_lines_fade_not_vanish_at_128() {
    let profile = column_profile(&two_weights(25.5, 65.5, 128));
    let thin_peak = profile[15..35].iter().copied().fold(0.0, f64::max);
    let thick_peak = profile[55..75].iter().copied().fold(0.0, f64::max);
    assert!(
        thin_peak >= 0.2,
        "the thin line is still there: {thin_peak}"
    );
    assert!(
        thick_peak > thin_peak + 0.1,
        "and the thick one is darker: {thick_peak} against {thin_peak}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_small_width_draws_fewer_segments() {
    let plant = industrial(20_000);
    let small = stats_of(&industrial_conversion("t8-128", &plant, |c| {
        c.thumbnail(128)
    }));
    let large = stats_of(&industrial_conversion("t8-1024", &plant, |c| {
        c.thumbnail(1024)
    }));
    assert!(
        small.segments * 5 < large.segments * 2,
        "{} segments at 128 against {} at 1024",
        small.segments,
        large.segments
    );
    assert!(small.dots > 0, "sub-pixel curves become dots");
    assert_eq!(small.curves, large.curves, "the same drawing is looked at");
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_batch_never_holds_the_drawing() {
    let plant = industrial(200_000);
    for width in [128u32, 1024] {
        let stats = stats_of(&industrial_conversion(
            &format!("t9-{width}"),
            &plant,
            |c| c.thumbnail(width),
        ));
        assert!(
            stats.batch_peak_segments <= 65_536,
            "{width} px: a batch of {} segments",
            stats.batch_peak_segments
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_peak_child() {
    let (Ok(entities), Ok(with)) = (
        std::env::var("PVEC_1993_ENTITIES"),
        std::env::var("PVEC_1993_THUMBNAIL"),
    ) else {
        return;
    };
    let plant = industrial(entities.parse().unwrap());
    assert!(pvec_bench::reset_peak_rss(), "the peak can be reset here");
    industrial_conversion("t10-child", &plant, |c| {
        if with == "1" { c.thumbnail(128) } else { c }
    });
    println!("PEAK={}", pvec_bench::peak_rss().expect("VmHWM"));
}

fn child_peak(entities: u64, thumbnail: bool) -> u64 {
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "pvec_1993_peak_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PVEC_1993_ENTITIES", entities.to_string())
        .env("PVEC_1993_THUMBNAIL", if thumbnail { "1" } else { "0" })
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "the child ran: {text}");
    text.lines()
        .find_map(|l| l.split_once("PEAK=").map(|(_, v)| v.trim()))
        .expect("the child printed its peak")
        .parse()
        .unwrap()
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_draw_peak_does_not_grow_with_entities() {
    if !cfg!(target_os = "linux") {
        return;
    }
    let draw =
        |entities: u64| child_peak(entities, true).saturating_sub(child_peak(entities, false));
    let (small, large) = (draw(20_000), draw(200_000));
    assert!(
        small.abs_diff(large) < 8 * MIB,
        "the draw stage costs {} MiB at 20k entities and {} MiB at 200k",
        small / MIB,
        large / MIB
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_over_the_memory_cap_is_an_error() {
    let square = || {
        mock(
            Vec::new(),
            vec![
                line_on(1, "0", [0.0, 0.0], [100.0, 100.0]),
                line_on(2, "0", [0.0, 100.0], [100.0, 0.0]),
            ],
            plain_layers(),
        )
    };
    let capped = std::panic::catch_unwind(|| {
        model_of("t11-cap", square(), |c| {
            let mut limits = SourceLimits::default();
            limits.max_allocation_bytes = 32 * MIB;
            c.limits(limits).thumbnail(4096)
        })
    });
    let huge =
        std::panic::catch_unwind(|| model_of("t11-huge", square(), |c| c.thumbnail(100_000)));
    match capped.expect("no panic at the cap") {
        Err(PvecConvertError::AllocationBudget { stage, .. }) => assert_eq!(stage, "thumbnail"),
        other => panic!(
            "expected the allocation budget, got {:?}",
            other.map(|_| ())
        ),
    }
    assert!(
        matches!(
            huge.expect("no panic at 100000 px"),
            Err(PvecConvertError::Thumbnail(ThumbnailError::TooLarge { .. }))
        ),
        "a side over the limit is a typed error"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_matches_the_supersampled_reference() {
    let plant = industrial(20_000);
    for width in [128u32, 256, 512, 1024] {
        let pairs = [
            (sample_png(&format!("t12-sample-{width}"), width), {
                let dir = scratch(&format!("t12-sample-ref-{width}"));
                let path = sample_path();
                PvecConversion::new(CadSource::Path(&path), &dir.join("ref.pvec"))
                    .thumbnail(width)
                    .thumbnail_supersample(4)
                    .convert()
                    .expect("the reference converts")
            }),
            (
                industrial_conversion(&format!("t12-plant-{width}"), &plant, |c| {
                    c.thumbnail(width)
                }),
                industrial_conversion(&format!("t12-plant-ref-{width}"), &plant, |c| {
                    c.thumbnail(width).thumbnail_supersample(4)
                }),
            ),
        ];
        for (dense, (thumb, reference)) in [false, true].into_iter().zip(&pairs) {
            assert!(thumb.thumbnail_stats.is_some(), "the size-aware drawer ran");
            let (w, h, a) = coverage(png_of(thumb));
            let (rw, rh, b) = coverage(png_of(reference));
            assert_eq!((w, h), (rw, rh));
            let score = ssim(&a, &b, w as usize, h as usize);
            let (floor, top) = match (dense, width) {
                (false, _) => (0.95, 1.25),
                (true, 128) => (0.59, 1.25),
                (true, 256) => (0.85, 1.25),
                (true, 512) => (0.91, 1.25),
                (true, _) => (0.94, 1.25),
            };
            assert!(score >= floor, "{width} px, dense {dense}: SSIM {score}");
            let ratio = a.iter().sum::<f64>() / b.iter().sum::<f64>().max(1.0);
            assert!(
                (0.80..=top).contains(&ratio),
                "{width} px, dense {dense}: ink ratio {ratio}"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_artifact_bytes_do_not_change_with_a_thumbnail() {
    let drawing = || {
        mock(
            Vec::new(),
            vec![
                line_on(1, "0", [0.0, 0.0], [100.0, 300.0]),
                weighted_line(2, 50),
            ],
            plain_layers(),
        )
    };
    let bytes = |tag: &str, tune: fn(PvecConversion<'_>) -> PvecConversion<'_>| {
        let out = model_of(tag, drawing(), tune).unwrap();
        fs::read(&out.artifact).unwrap()
    };
    let none = bytes("t13-none", |c| c);
    let plain = bytes("t13-plain", |c| c.thumbnail(512));
    let styled = bytes("t13-styled", |c| {
        c.thumbnail(512).thumbnail_style(ThumbnailStyle {
            ink: [0, 0, 128],
            paper: [255, 250, 240],
        })
    });
    assert_eq!(none, plain);
    assert_eq!(none, styled);
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_model_frame_equals_the_manifest_bounds() {
    let drawing = mock(
        Vec::new(),
        vec![
            line_on(1, "0", [0.0, 0.0], [100.0, 300.0]),
            line_on(2, "0", [100.0, 0.0], [0.0, 300.0]),
        ],
        plain_layers(),
    );
    let out = model_of("t14", drawing, |c| c.thumbnail(400)).unwrap();
    let manifest = open_published(&out.artifact).unwrap().manifest().bounds;
    let (bw, bh) = (
        manifest.max[0] - manifest.min[0],
        manifest.max[1] - manifest.min[1],
    );
    let pad = bw.max(bh) * 0.02;
    let (fw, fh) = (bw + 2.0 * pad, bh + 2.0 * pad);
    let (w, h, cov) = coverage(png_of(&out));
    assert_eq!(w, 400);
    assert_eq!(h, (400.0 * fh / fw).round() as u32);
    let scale = f64::from(w) / fw;
    let first_col = (0..w as usize)
        .find(|&c| (0..h as usize).any(|r| cov[r * w as usize + c] > 0.0))
        .unwrap();
    let expected = pad * scale;
    assert!(
        (first_col as f64 - expected).abs() <= 1.5,
        "ink starts at column {first_col}, the margin is {expected}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_ink_and_paper_are_parameters() {
    let out = sample_png("t15-base", 256);
    assert!(out.thumbnail.is_some());
    let dir = scratch("t15");
    let path = sample_path();
    let styled = PvecConversion::new(CadSource::Path(&path), &dir.join("sample.pvec"))
        .thumbnail(256)
        .thumbnail_style(ThumbnailStyle {
            ink: [0, 0, 128],
            paper: [255, 250, 240],
        })
        .convert()
        .unwrap();
    let bytes = png_of(&styled);
    let head = header(bytes);
    assert_eq!(head.color, png::ColorType::Indexed);
    let palette = head.palette.expect("a palette");
    assert_eq!(&palette[..3], &[255, 250, 240], "entry 0 is the paper");
    assert_eq!(
        &palette[palette.len() - 3..],
        &[0, 0, 128],
        "the last is the ink"
    );
    let rgb = image::load_from_memory(bytes).unwrap().to_rgb8();
    let mut used: Vec<[u8; 3]> = rgb.pixels().map(|p| p.0).collect();
    used.sort_unstable();
    used.dedup();
    assert!(used.len() >= 2);
    assert!(
        used.iter().all(|p| palette.chunks(3).any(|c| c == p)),
        "every pixel comes from the palette"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_empty_sheet_gives_blank_paper() {
    let drawing = mock(vec![text_entity(1)], Vec::new(), plain_layers());
    let out = sheet_a("t16", drawing, |c| c.thumbnail(200)).unwrap();
    let (w, h, px) = luma(png_of(&out));
    assert_eq!((w, h), (200, 141));
    assert!(px.iter().all(|&p| p == 255), "paper all over");
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_a_tall_frame_is_widened_not_refused() {
    let line = mock(
        Vec::new(),
        vec![line_on(1, "0", [0.0, 0.0], [0.0, 1000.0])],
        plain_layers(),
    );
    let out = model_of("t17-tall", line, |c| c.thumbnail(512))
        .expect("a vertical line converts with a thumbnail");
    let (w, h, px) = luma(png_of(&out));
    assert_eq!((w, h), (512, 4096), "the height is held at the side limit");
    let ink_columns: Vec<usize> = (0..w as usize)
        .filter(|x| (0..h as usize).any(|y| px[y * w as usize + x] < 250))
        .collect();
    assert!(!ink_columns.is_empty(), "the line is drawn");
    let middle = w as usize / 2;
    assert!(
        ink_columns.iter().all(|x| x.abs_diff(middle) <= 3),
        "the line stays at the centre of the widened frame: {ink_columns:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1993_supersample_is_clamped_and_budgeted() {
    let square = || {
        mock(
            Vec::new(),
            vec![
                line_on(1, "0", [0.0, 0.0], [100.0, 70.0]),
                line_on(2, "0", [0.0, 70.0], [100.0, 0.0]),
            ],
            plain_layers(),
        )
    };
    for factor in [8u32, 1000, u32::MAX] {
        let result = std::panic::catch_unwind(|| {
            model_of(&format!("t18-{factor}"), square(), |c| {
                let mut limits = SourceLimits::default();
                limits.max_allocation_bytes = 32 * MIB;
                c.limits(limits)
                    .thumbnail(512)
                    .thumbnail_supersample(factor)
            })
        });
        match result.unwrap_or_else(|_| panic!("no panic at factor {factor}")) {
            Err(PvecConvertError::AllocationBudget { stage, .. }) => {
                assert_eq!(stage, "thumbnail")
            }
            other => panic!(
                "factor {factor}: expected the allocation budget, got {:?}",
                other.map(|_| ())
            ),
        }
    }
}

fn spline_file() -> Vec<u8> {
    pvec_bench::generate("spline_heavy", &serde_json::json!({ "splines": 2000 }))
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_thin_lines_are_drawn_straight_into_the_pixels() {
    let plant = industrial(20_000);
    for width in [128u32, 512] {
        let stats = stats_of(&industrial_conversion(
            &format!("t19-{width}"),
            &plant,
            |c| c.thumbnail(width),
        ));
        assert!(stats.segments > 0);
        assert_eq!(
            stats.hairline_segments, stats.segments,
            "{width} px: every thin segment skips the stroker"
        );
    }
    let sample = stats_of(&sample_png("t19-sample", 256));
    assert!(
        sample.hairline_segments > 0,
        "the sample has thin lines: {sample:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_thick_lines_still_go_through_the_stroker() {
    let stats = stats_of(&two_weights(100.5, 400.5, 1024));
    assert_eq!(stats.segments, 2);
    assert_eq!(
        stats.hairline_segments, 1,
        "the 0.13 mm line is a hairline, the 2 mm line is not: {stats:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_the_supersampled_reference_has_no_hairlines() {
    let plant = industrial(20_000);
    let stats = stats_of(&industrial_conversion("t21", &plant, |c| {
        c.thumbnail(128).thumbnail_supersample(4)
    }));
    assert!(stats.segments > 0);
    assert_eq!(stats.hairline_segments, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_the_counts_do_not_change() {
    let plant = industrial(20_000);
    let splines = spline_file();
    let drawn = |out: &PvecConversionOutput| {
        let s = stats_of(out);
        (
            s.curves,
            s.segments,
            s.dots,
            s.batch_peak_segments,
            s.canvas_bytes,
        )
    };
    let sample = |width: u32| drawn(&sample_png(&format!("t22-sample-{width}"), width));
    let spline = |width: u32| {
        let dir = scratch(&format!("t22-spline-{width}"));
        let out = PvecConversion::new(CadSource::Bytes(&splines), &dir.join("s.pvec"))
            .unit(SourceUnit::Millimeters)
            .thumbnail(width)
            .convert()
            .expect("the splines convert");
        drawn(&out)
    };
    let plant_of = |width: u32| {
        drawn(&industrial_conversion(
            &format!("t22-plant-{width}"),
            &plant,
            |c| c.thumbnail(width),
        ))
    };
    assert_eq!(sample(128), (186, 194, 89, 194, 2_127_232));
    assert_eq!(sample(512), (186, 416, 28, 416, 2_575_872));
    assert_eq!(spline(128), (2000, 11_884, 0, 11_884, 2_150_912));
    assert_eq!(spline(512), (2000, 32_997, 0, 32_997, 2_954_752));
    assert_eq!(plant_of(128), (77_000, 151_590, 16_510, 65_536, 2_178_432));
    assert_eq!(plant_of(512), (77_000, 302_044, 1_047, 65_535, 3_402_752));
}

fn thin_line_ink(tag: &str, from: [f64; 2], to: [f64; 2]) -> (f64, f64) {
    let drawing = mock(
        vec![line_on(1, "THIN", from, to)],
        Vec::new(),
        vec![layer("THIN", None, Some(13))],
    );
    let out = sheet_a(tag, drawing, |c| c.thumbnail(1024)).unwrap();
    let (_, _, cov) = coverage(png_of(&out));
    let per_mm = 1024.0 / 420.0;
    let length = (to[0] - from[0]).hypot(to[1] - from[1]) * per_mm;
    (
        cov.iter().sum::<f64>() / 255.0,
        length * (0.13 * per_mm).clamp(0.25, 1.0),
    )
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_a_thin_line_keeps_its_ink_at_any_angle() {
    let lines = [
        ("flat", [20.0, 100.0], [400.0, 100.37]),
        ("shallow", [20.0, 30.0], [400.0, 120.0]),
        ("diagonal", [30.0, 20.0], [250.0, 240.0]),
        ("steep", [100.0, 10.0], [140.0, 280.0]),
        ("upright", [200.0, 10.0], [200.4, 280.0]),
    ];
    for (name, from, to) in lines {
        let (measured, expected) = thin_line_ink(&format!("t23-{name}"), from, to);
        assert!(
            (measured / expected - 1.0).abs() < 0.10,
            "{name}: {measured} of ink against {expected}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_pieces_and_duplicates_do_not_change_the_ink() {
    let (from, to) = ([20.0, 50.0], [400.0, 170.0]);
    let ink = |tag: &str, paper: Vec<RawEntity>| {
        let drawing = mock(paper, Vec::new(), vec![layer("THIN", None, Some(13))]);
        let out = sheet_a(tag, drawing, |c| c.thumbnail(1024)).unwrap();
        coverage(png_of(&out)).2.iter().sum::<f64>() / 255.0
    };
    let whole = ink("t24-whole", vec![line_on(1, "THIN", from, to)]);
    let at = |n: f64| {
        [
            from[0] + (to[0] - from[0]) * n / 10.0,
            from[1] + (to[1] - from[1]) * n / 10.0,
        ]
    };
    let pieces = ink(
        "t24-pieces",
        (0..10)
            .map(|n| line_on(n + 1, "THIN", at(n as f64), at(n as f64 + 1.0)))
            .collect(),
    );
    let twice = ink(
        "t24-twice",
        vec![line_on(1, "THIN", from, to), line_on(2, "THIN", from, to)],
    );
    assert!(
        (pieces / whole - 1.0).abs() < 0.03,
        "{pieces} against {whole}"
    );
    assert!(
        (twice / whole - 1.0).abs() < 0.02,
        "{twice} against {whole}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pvec_1997_the_picture_does_not_depend_on_the_entity_order() {
    let lines = || {
        vec![
            line_on(1, "THIN", [20.0, 20.0], [400.0, 280.0]),
            line_on(2, "THIN", [20.0, 280.0], [400.0, 20.0]),
            line_on(3, "THIN", [210.0, 10.0], [211.0, 290.0]),
            line_on(4, "THIN", [10.0, 150.0], [410.0, 150.5]),
        ]
    };
    let render = |tag: &str, paper: Vec<RawEntity>| {
        let drawing = mock(paper, Vec::new(), vec![layer("THIN", None, Some(13))]);
        sheet_a(tag, drawing, |c| c.thumbnail(512)).unwrap()
    };
    let forward = render("t25-forward", lines());
    let mut reversed = lines();
    reversed.reverse();
    let backward = render("t25-backward", reversed);
    assert!(
        png_of(&forward) == png_of(&backward),
        "the same lines in the other order draw other pixels"
    );
}
