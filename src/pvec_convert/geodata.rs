//! A drawing's GEODATA as the PVEC georeference (#1785).
//!
//! GEODATA names one point twice: the design point in the drawing and the reference point in the
//! CRS, with the direction of grid north in the drawing and the metres a drawing unit stands for.
//! That is an affine, and it goes into the calibration block as a declared georeference. A drawing
//! this cannot place says why, in the notes vocabulary of the sheet report, and writes nothing:
//! guessing a georeference would put a plan in the wrong place on a map without saying so.

use super::calibration::{
    Calibration, CrsDefinition, CrsKind, DefinitionFormat, Georeference, GeoreferenceMethod,
    ScaleClaim, ScaleProvenance,
};
use crate::pvec::GeodataFact;

/// The text between `open` and the next `"`, for an attribute written `name="value"`.
fn attribute<'a>(text: &'a str, open: &str) -> Option<&'a str> {
    let rest = &text[text.find(open)? + open.len()..];
    rest.split('"').next()
}

/// The EPSG code of a MapGuide definition: the alias in the `EPSG Code` namespace.
fn epsg(xml: &str) -> Option<String> {
    xml.split("<Alias ")
        .skip(1)
        .filter_map(|a| a.split("</Alias>").next())
        .find(|a| a.contains("<Namespace>EPSG Code</Namespace>"))
        .and_then(|a| attribute(a, "id=\""))
        .filter(|id| !id.is_empty() && id.chars().all(|c| c.is_ascii_digit()))
        .map(|id| format!("EPSG:{id}"))
}

/// The calibration GEODATA gives, or the reason it cannot be placed.
pub(super) fn calibration(g: &GeodataFact) -> Result<Calibration, &'static str> {
    match g.coordinate_type {
        1 | 2 => {}
        3 => return Err("geographic-coordinates"),
        _ => return Err("coordinate-type-unknown"),
    }
    if g.sea_level_correction {
        return Err("sea-level-correction");
    }
    let factor = match g.scale_estimation_method {
        1 => 1.0,
        2 => g.user_scale_factor,
        _ => return Err("scale-method-not-supported"),
    };
    let scale = g.horizontal_unit_scale * factor;
    if !(scale.is_finite() && scale > 0.0) {
        return Err("unit-scale");
    }
    let [nx, ny] = g.north;
    let length = nx.hypot(ny);
    if !(length.is_finite() && length > 0.0) {
        return Err("north-direction");
    }
    let (nx, ny) = (nx / length, ny / length);

    let xml = g.definition.trim_start().starts_with('<');
    let (crs_id, definition, kind) = if xml {
        let id = epsg(&g.definition).ok_or("no-crs")?;
        let uom = attribute(&g.definition, "<Axis uom=\"").ok_or("crs-unit-unknown")?;
        if !(uom.eq_ignore_ascii_case("meter") || uom.eq_ignore_ascii_case("metre")) {
            return Err("crs-unit-not-metre");
        }
        let kind = if g.definition.contains("<ProjectedCoordinateSystem") {
            CrsKind::Projected
        } else {
            CrsKind::Engineering
        };
        (Some(id), None, kind)
    } else if g.definition.starts_with("PROJCS[") {
        let lower = g.definition.to_ascii_lowercase();
        if !(lower.contains("unit[\"metre\"") || lower.contains("unit[\"meter\"")) {
            return Err("crs-unit-not-metre");
        }
        let text = CrsDefinition {
            format: DefinitionFormat::Wkt1,
            text: g.definition.clone(),
        };
        (None, Some(text), CrsKind::Projected)
    } else {
        return Err("no-crs");
    };

    // East is grid north turned a quarter turn clockwise, so a drawing point (x, y) at offset
    // (dx, dy) from the design point is dx * ny - dy * nx metres east and dx * nx + dy * ny north.
    let [dx, dy, _] = g.design_point;
    let [easting, northing, _] = g.reference_point;
    let (a, b, c, d) = (scale * ny, -scale * nx, scale * nx, scale * ny);
    let affine = [
        a,
        b,
        c,
        d,
        easting - (a * dx + b * dy),
        northing - (c * dx + d * dy),
    ];
    let georeference = Georeference {
        affine,
        crs_kind: kind,
        method: GeoreferenceMethod::Declared,
        crs_id,
        definition,
        control_points: Vec::new(),
        residual_max: 0.0,
    };
    let claim = ScaleClaim {
        metres_per_source_unit: scale,
        provenance: ScaleProvenance::Georeference,
        uncertainty: None,
        note: "from the drawing's GEODATA".into(),
    };
    Calibration::new(Some(claim), Some(georeference), None).map_err(|_| "calibration-refused")
}
