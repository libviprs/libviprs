#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Underlay, UnderlayDefinition, UnderlayType};
use acadrust::objects::ObjectType;
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::content::Operation;
use lopdf::{Document, Object};

const SHEET: &str = "Sheet A";
const PT_PER_MM: f64 = 72.0 / 25.4;
const NOTE: &str = "underlay-content-not-drawn page.pdf";
const RAMP: &str = "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 50 0] /Extend [true true] \
                    /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>";
const RINGS: &str = "<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [50 50 0 50 50 40] \
                     /Function << /FunctionType 2 /Domain [0 1] /C0 [1 1 0] /C1 [0 0.5 0] /N 1 >> >>";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1844-sh-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn drawing() -> Vec<u8> {
    let mut doc = CadDocument::new();
    let layout = doc.add_layout(SHEET).expect("layout");
    let Some(ObjectType::Layout(l)) = doc.objects.get_mut(&layout) else {
        panic!("the layout object");
    };
    l.paper_size = "ISO_A3_(420.00_x_297.00_MM)".into();
    l.paper_width = 420.0;
    l.paper_height = 297.0;
    l.plot_paper_units = 1;
    l.plot_type = 5;
    l.plot_scale_numerator = 1.0;
    l.plot_scale_denominator = 1.0;
    l.plot_flags.print_lineweights = true;
    let mut def = UnderlayDefinition::pdf("page.pdf", "1");
    def.handle = doc.allocate_handle();
    let handle = def.handle;
    doc.objects
        .insert(handle, ObjectType::UnderlayDefinition(def));
    let mut e = Underlay::new(UnderlayType::Pdf);
    e.definition_handle = handle;
    e.insertion_point = Vector3::new(50.0, 50.0, 0.0);
    e.set_scale(1.0);
    doc.add_entity_to_layout(EntityType::Underlay(e), SHEET)
        .expect("underlay");
    DwgWriter::write_to_vec(&doc).expect("write")
}

fn write_page(content: &str, shading: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Shading << /S0 5 0 R >> /ExtGState << /Mask << /SMask << /S /Alpha >> >> >> >> >>"
            .to_owned(),
        format!(
            "<< /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        ),
        shading.to_owned(),
    ];
    let mut out = String::from("%PDF-1.5\n");
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out += &format!("{} 0 obj\n{o}\nendobj\n", i + 1);
    }
    let xref = out.len();
    out += &format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for off in offsets {
        out += &format!("{off:010} 00000 n \n");
    }
    out += &format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    );
    out.into_bytes()
}

struct Plotted {
    notes: Vec<String>,
    ops: Vec<Operation>,
}

fn plot(tag: &str, content: &str, shading: &str) -> Plotted {
    let dir = scratch(tag);
    fs::write(dir.join("page.pdf"), write_page(content, shading)).unwrap();
    plot_dir(&dir)
}

fn plot_dir(dir: &Path) -> Plotted {
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(&drawing()), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .underlays(dir)
        .texts(true)
        .fills(true)
        .plot_style_table(PlotStyleTable::identity("own.ctb"))
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let pdf = Document::load(&dest).unwrap();
    let ops = pdf
        .get_and_decode_page_content(pdf.get_pages()[&1])
        .unwrap()
        .operations;
    Plotted {
        notes: out.notes,
        ops,
    }
}

fn real(o: &Object) -> f64 {
    o.as_float()
        .map(f64::from)
        .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
}

struct Fill {
    colour: [f64; 3],
    points: Vec<[f64; 2]>,
}

fn fills(ops: &[Operation]) -> Vec<Fill> {
    let (mut colour, mut points, mut out) = ([0.0; 3], Vec::<[f64; 2]>::new(), Vec::new());
    for o in ops {
        let pt = |i: usize| {
            [
                real(&o.operands[i]) / PT_PER_MM,
                real(&o.operands[i + 1]) / PT_PER_MM,
            ]
        };
        match o.operator.as_str() {
            "rg" => {
                colour = [
                    real(&o.operands[0]),
                    real(&o.operands[1]),
                    real(&o.operands[2]),
                ]
            }
            "m" | "l" => points.push(pt(0)),
            "c" => points.push(pt(4)),
            "re" => {
                let (p, w, h) = (
                    pt(0),
                    real(&o.operands[2]) / PT_PER_MM,
                    real(&o.operands[3]) / PT_PER_MM,
                );
                points.extend([p, [p[0] + w, p[1] + h]]);
            }
            "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" => out.push(Fill {
                colour,
                points: std::mem::take(&mut points),
            }),
            "S" | "s" | "n" => points.clear(),
            _ => {}
        }
    }
    out
}

fn bbox(f: &Fill) -> [f64; 4] {
    let x = f.points.iter().map(|q| q[0]);
    let y = f.points.iter().map(|q| q[1]);
    [
        x.clone().fold(f64::MAX, f64::min),
        y.clone().fold(f64::MAX, f64::min),
        x.fold(f64::MIN, f64::max),
        y.fold(f64::MIN, f64::max),
    ]
}

fn extent(fills: &[Fill]) -> [f64; 4] {
    fills
        .iter()
        .map(bbox)
        .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |a, b| {
            [
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]
        })
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.1
}

fn shaded(ops: &[Operation]) -> Vec<Fill> {
    fills(ops)
        .into_iter()
        .filter(|f| f.colour != [0.0, 1.0, 0.0])
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1844_an_sh_paint_fills_its_clip_with_bands() {
    let p = plot(
        "clip",
        "q 10 10 40 40 re W n /S0 sh Q 0 1 0 rg 70 70 10 10 re f",
        RAMP,
    );
    let bands = shaded(&p.ops);
    assert!((16..=64).contains(&bands.len()), "{}", bands.len());
    let [x0, y0, x1, y1] = extent(&bands);
    assert!(
        near(x0, 60.0) && near(y0, 60.0) && near(x1, 100.0) && near(y1, 100.0),
        "{:?}",
        [x0, y0, x1, y1]
    );
    let first = bands
        .iter()
        .min_by(|a, b| bbox(a)[0].total_cmp(&bbox(b)[0]))
        .unwrap();
    let last = bands
        .iter()
        .max_by(|a, b| bbox(a)[2].total_cmp(&bbox(b)[2]))
        .unwrap();
    assert!(
        first.colour[0] > 0.7 && first.colour[2] < 0.3,
        "{:?}",
        first.colour
    );
    assert!(
        last.colour[2] > 0.5 && last.colour[0] < 0.5,
        "{:?}",
        last.colour
    );
    assert!(!p.notes.iter().any(|n| n == NOTE), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1844_an_sh_paint_with_no_clip_covers_the_page() {
    let p = plot("page", "/S0 sh", RAMP);
    let [x0, y0, x1, y1] = extent(&shaded(&p.ops));
    assert!(
        near(x0, 50.0) && near(y0, 50.0) && near(x1, 150.0) && near(y1, 150.0),
        "{:?}",
        [x0, y0, x1, y1]
    );
    assert!(!p.notes.iter().any(|n| n == NOTE), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1844_a_radial_sh_paint_draws_rings() {
    let p = plot("radial", "/S0 sh", RINGS);
    let rings = shaded(&p.ops);
    assert!((16..=64).contains(&rings.len()), "{}", rings.len());
    assert!(!p.notes.iter().any(|n| n == NOTE), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1844_an_sh_paint_under_a_soft_mask_is_noted_and_not_drawn() {
    let p = plot(
        "masked",
        "q /Mask gs 10 10 40 40 re W n /S0 sh Q 0 1 0 rg 70 70 10 10 re f",
        RAMP,
    );
    assert!(shaded(&p.ops).is_empty());
    assert_eq!(fills(&p.ops).len(), 1, "the flat fill still draws");
    assert!(p.notes.iter().any(|n| n == NOTE), "{:?}", p.notes);
}
