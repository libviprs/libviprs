//! The replaceable DWG provider traits (N4.1, #1072).
//!
//! Normalization reads a drawing through [`DwgProvider`] and [`EntityCursor`] and
//! never names the reader behind them, so the first provider and a native Rust
//! decoder are interchangeable and can be run against each other.
//!
//! # Who owns what
//!
//! | name | responsibility | side |
//! |---|---|---|
//! | [`DwgProvider`] | open, probe, enumerate layouts and layers | provider |
//! | [`EntityCursor`] | one deterministic traversal pass | provider |
//! | [`RawEntity`] | provider-neutral entity payload | boundary |
//! | [`LayerState`], [`LayoutState`] | off/frozen/locked, model vs paper | boundary |
//! | [`BlockRef`], [`SourceTransform`] | insert reference, 6-value affine | boundary |
//! | [`ProvenanceStub`] | handle, class name, block path, layer | boundary |
//! | [`ProviderCaps`] | what this provider can and cannot report | boundary |
//!
//! `layers()` is the one method beyond the issue's "open, probe, enumerate layouts":
//! [`LayerState`] is a boundary type, so something on the provider side has to hand
//! it over.
//!
//! # A raw entity carries parameters, never a decoder handle
//!
//! A [`RawEntity`] is the numbers the drawing stores, as the drawing stores them:
//! radians as radians, a spline's full knot vector with its repeats, an INSERT as a
//! block name plus the transform its own fields describe. A provider does not
//! expand blocks, apply layer visibility, flatten a curve, or compare two
//! coordinates. Expansion and composition are N4.4 and N3.4, and every numeric
//! rule is PVec's. Because of that [`RawEntity`] has no `PartialEq`: float equality
//! is a geometric question with a scale term, so a test that wants to know two
//! traversals agree compares the fields itself.
//!
//! # Absent is not the same as unreportable
//!
//! A knot vector can be missing from an entity because the drawing never had one
//! (a fit-point spline) or because this provider has no way to read it. Treating
//! those alike is how a curve gets resampled and called exact. [`SourceFact`] keeps
//! them apart per value, and [`ProviderCaps`] says up front which facets a provider
//! can report at all, with the source of each (the decoder adapter, or the decoder
//! directly). A consumer that meets [`SourceFact::NotReportable`] on a spline's knots
//! classifies the entity `RequiresExtension` (N3.5's enum, not redefined here) and
//! never rebuilds the curve from points.
//!
//! # Instance paths
//!
//! A leaf reached through nested INSERTs is not identified by its own handle: the
//! same handle repeats once per instance. [`InstancePath`] is the ordered chain of
//! `(block name, insert handle)` pairs from the layout down to the block holding the
//! entity, and [`ProvenanceStub::block_path`] carries it. The provider does not
//! walk the chain. The consumer that descends into a block hands the path it took
//! to [`EntityScope::BlockDefinition`], and the provider stamps it onto every
//! entity of that traversal untouched.
//!
//! # Coordinates
//!
//! Source-space `f64`, unconverted. The only value checked here is a
//! [`SourceTransform`], which is finite-checked at construction; promotion,
//! degeneracy and singular handling are P3.8's, applied in N3.4.

use std::collections::BTreeMap;
use std::fmt;

use thiserror::Error;

use crate::cad::{CadSource, ItemHandle};
use crate::pvec::units::SourceUnit;

/// A source-space point, `[x, y, z]`, as the drawing stores it.
pub type Point3 = [f64; 3];

/// Whether an extrusion normal is the Z axis, and which way it points: `Some(false)` for +Z,
/// `Some(true)` for -Z (the OCS mirror `x -> -x`), `None` for a normal that tilts the plane out of
/// the drawing's, which the 2D model cannot carry.
///
/// A drawing computes its normals, so a Z axis often arrives with a rounding error in it
/// (`1.0000000000000002`, or an `x` of `1e-16`). The test is therefore relative: `x` and `y` must
/// be at most 1e-9 of `z`. At that size the plane is off by under a millionth of a millimetre on a
/// kilometre of drawing, so snapping to the axis moves nothing anybody can see.
#[cfg(feature = "pvec-normalized")]
#[must_use]
pub(crate) fn z_axis_flip(normal: Point3) -> Option<bool> {
    let [x, y, z] = normal;
    let limit = z.abs() * 1e-9;
    (z.is_finite() && z != 0.0 && x.abs() <= limit && y.abs() <= limit).then_some(z < 0.0)
}

/// Whether two z values are one plane up to float noise (#1695).
///
/// A drawing computes its end points, so a 2D entity can come back with a z of 1.87e-13 at one end
/// and -1.75e-13 at the other. They are the same plane when they differ by at most 1e-9 of the
/// larger of `span` (the entity's plan length or extent), either z and 1.0. The factor is the one
/// the viewport direction and twist use (#1660), so a float error scales with the coordinates and
/// not with an absolute epsilon. The floor of 1.0 keeps a tiny or zero length entity from having a
/// zero tolerance, and still leaves it a billionth of a drawing unit, so a real offset (1.0 of z on
/// a 300 unit line, or any z on a segment with no plan length) is not noise. Equal values always
/// match, and a tolerance that is not a finite number matches nothing but equal values.
#[cfg(any(feature = "pvec-normalized", feature = "pvec-spline"))]
#[must_use]
pub(crate) fn same_z(a: f64, b: f64, span: f64) -> bool {
    let tolerance = 1e-9 * span.max(a.abs()).max(b.abs()).max(1.0);
    a == b || (tolerance.is_finite() && (a - b).abs() <= tolerance)
}

/// Why a provider call failed.
///
/// Carries strings, never the reader's own error type, so no foreign type reaches
/// a signature.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ProviderError {
    /// The bytes are not a drawing this provider reads.
    #[error("{provider}: not a drawing this provider reads: {detail}")]
    Unrecognised {
        /// The provider's name.
        provider: &'static str,
        /// What was wrong with the source.
        detail: String,
    },
    /// The reader refused the drawing after recognising it.
    #[error("{provider}: could not open the drawing: {detail}")]
    Open {
        /// The provider's name.
        provider: &'static str,
        /// The reader's message.
        detail: String,
    },
    /// The provider has no way to report this facet at all, see [`ProviderCaps`].
    #[error("this provider cannot report {0:?}")]
    CannotReport(Facet),
    /// A coefficient that is not finite was offered to a [`SourceTransform`].
    #[error("non-finite value in {field}")]
    NonFinite {
        /// Which coefficient.
        field: &'static str,
    },
    /// The scope names a layout or block the drawing does not have.
    #[error("no such scope: {0}")]
    NoSuchScope(String),
}

/// Where an entity traversal starts.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EntityScope {
    /// The entities a layout owns: model space, or one paper layout.
    Layout(LayoutId),
    /// A block definition's entities, reached through `reached_via`.
    ///
    /// `reached_via` is stamped onto every [`ProvenanceStub::block_path`] of the
    /// traversal as given. The provider does not check it against the drawing.
    BlockDefinition {
        /// The block's name.
        name: String,
        /// The INSERT chain the consumer followed to get here.
        reached_via: InstancePath,
    },
}

/// A layout's position in [`DwgProvider::layouts`], stable for one opened drawing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LayoutId(pub u32);

/// Model space, or a paper-space layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayoutKind {
    /// Model space.
    Model,
    /// A paper-space layout.
    Paper,
}

/// One layout of the drawing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutState {
    /// The id to open it with.
    pub id: LayoutId,
    /// The layout's own name (`Model`, `Layout1`).
    pub name: String,
    /// Model space or paper space.
    pub kind: LayoutKind,
    /// The block record that owns the layout's entities (`*Model_Space`).
    pub block_name: String,
}

/// One layer's state flags and properties, as the layer table stores them.
///
/// Not applied to anything. Which of these hides an entity is the visible-drawing
/// rule's (N1.4), and a viewport freeze is not here at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerState {
    /// The layer's name.
    pub name: String,
    /// The layer's own handle, when the drawing gives one.
    pub handle: Option<ItemHandle>,
    /// Switched off.
    pub off: bool,
    /// Frozen.
    pub frozen: bool,
    /// Locked.
    pub locked: bool,
    /// The layer prints. `false` is a no-plot layer (`Defpoints` is one by default); a print
    /// leaves it out, a model-space view keeps it (#1560).
    pub plottable: bool,
    /// The layer's colour, `None` when the drawing gives it none (#1626).
    pub color: Option<SourceColour>,
    /// The layer's linetype name.
    pub linetype: String,
    /// The layer's lineweight in hundredths of a millimetre, `None` for a default, by-layer or
    /// by-block weight.
    pub lineweight: Option<i16>,
    /// The layer's transparency alpha, 0 opaque to 255 clear, `None` when it is not explicit.
    pub transparency: Option<u8>,
    /// The plot style name, `None` when the layer names none.
    pub plot_style: Option<String>,
    /// The layer's description, empty when it has none.
    pub description: String,
    /// Frozen by default in viewports made after this (flags bit 2). Read and shown; this crate
    /// never makes viewports, so it decides nothing.
    pub frozen_in_new_viewports: bool,
    /// The layer belongs to an external reference (its name is `xref|layer`).
    pub xref_dependent: bool,
}

impl Default for LayerState {
    /// A layer that shows and prints: on, thawed, unlocked, plottable, nothing else set.
    fn default() -> Self {
        Self {
            name: String::new(),
            handle: None,
            off: false,
            frozen: false,
            locked: false,
            plottable: true,
            color: None,
            linetype: "Continuous".into(),
            lineweight: None,
            transparency: None,
            plot_style: None,
            description: String::new(),
            frozen_in_new_viewports: false,
            xref_dependent: false,
        }
    }
}

/// Which properties a [`NamedLayerState`] restores (AutoCAD saves a mask with each state).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayerStateMask {
    /// On or off.
    pub on: bool,
    /// Frozen or thawed.
    pub frozen: bool,
    /// Locked or unlocked.
    pub locked: bool,
    /// Plot or no-plot.
    pub plot: bool,
    /// Frozen in new viewports.
    pub new_viewport_frozen: bool,
    /// Colour.
    pub color: bool,
    /// Linetype.
    pub linetype: bool,
    /// Lineweight.
    pub lineweight: bool,
    /// Plot style.
    pub plot_style: bool,
    /// Transparency.
    pub transparency: bool,
    /// The settings of the viewport the state was saved from.
    pub viewport: bool,
}

/// A named layer state stored in the drawing (`ACAD_LAYERSTATES`), as the drawing stores it
/// (#1626). Nothing here is applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedLayerState {
    /// The state's name.
    pub name: String,
    /// Its description, empty when it has none.
    pub description: String,
    /// What the state restores.
    pub mask: LayerStateMask,
    /// AutoCAD hides the state from its own list (a state it saved for itself).
    pub hidden: bool,
    /// The layers the state records, with the values it saved. Only `name`, `off`, `frozen`,
    /// `locked`, `plottable` and `frozen_in_new_viewports` and the styling fields mean anything
    /// here; the rest are as [`LayerState::default`] leaves them.
    pub layers: Vec<LayerState>,
}

/// A layout's plot settings, as the drawing stores them (#1560). Nothing here is applied: which
/// of these places, scales or drops anything is the print profile's.
///
/// The codes are the drawing's own numbers, unmapped, so a value this crate has no name for
/// still crosses the boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutPlot {
    /// The paper size's name (`ISO_A3_(420.00_x_297.00_MM)`), empty when there is none.
    pub paper_size: String,
    /// The paper's width in millimetres; zero when the drawing does not say.
    pub paper_width: f64,
    /// The paper's height in millimetres; zero when the drawing does not say.
    pub paper_height: f64,
    /// The plot paper units code: 0 inches, 1 millimetres, 2 pixels.
    pub paper_units: i16,
    /// What is plotted: 0 display, 1 extents, 2 limits, 3 a named view, 4 a window, 5 the layout.
    pub plot_type: i16,
    /// The plot window, `[min_x, min_y, max_x, max_y]`, used when `plot_type` is a window.
    pub window: [f64; 4],
    /// Paper units of the plot scale.
    pub scale_numerator: f64,
    /// Drawing units of the plot scale.
    pub scale_denominator: f64,
    /// The plot rotation code: 0 none, 1 a quarter turn, 2 a half turn, 3 three quarters.
    pub rotation: i16,
    /// The unprintable margins in millimetres, `[left, bottom, right, top]`.
    pub margins: [f64; 4],
    /// The plot origin in millimetres.
    pub origin: [f64; 2],
    /// The paper image origin (DXF groups 148 and 149), `[x, y]` in paper-space drawing units;
    /// zero when the drawing does not say. It places the paper on the plot, at the plot scale.
    pub paper_image_origin: [f64; 2],
    /// The layout's limits (the Layout object's minimum and maximum), `[min_x, min_y, max_x,
    /// max_y]` in paper-space drawing units; zero when the drawing does not say. Read and carried;
    /// the paper image origin is what places the sheet.
    pub limits: [f64; 4],
    /// The plot style table the layout names (`monochrome.ctb`), empty when it names none. The
    /// file itself is not read.
    pub style_sheet: String,
    /// Lineweights print.
    pub print_lineweights: bool,
    /// Lineweights scale with the plot scale.
    pub scale_lineweights: bool,
    /// Plot styles apply.
    pub plot_plot_styles: bool,
    /// Viewport borders print.
    pub plot_viewport_borders: bool,
    /// What the viewports show is drawn before the paper-space entities.
    pub draw_viewports_first: bool,
}

/// A value the drawing may not have, or the provider may not be able to read.
///
/// The three arms are the whole point: [`Absent`](Self::Absent) is a fact about the
/// drawing, [`NotReportable`](Self::NotReportable) is a fact about the provider, and
/// they lead to different outcomes downstream.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SourceFact<T> {
    /// The drawing has it and here it is.
    Present(T),
    /// The drawing does not have it.
    Absent,
    /// The drawing may well have it, and this provider cannot read it.
    NotReportable,
}

impl<T> SourceFact<T> {
    /// The value, when there is one.
    #[must_use]
    pub fn present(&self) -> Option<&T> {
        match self {
            Self::Present(v) => Some(v),
            _ => None,
        }
    }

    /// True for [`SourceFact::NotReportable`].
    #[must_use]
    pub fn is_not_reportable(&self) -> bool {
        matches!(self, Self::NotReportable)
    }
}

/// The six coefficients of a 2D affine map, finite-checked.
///
/// Row-major, translation last, the order of `Transform2::new` in the N1.5 harness:
/// `[m00, m01, m10, m11, tx, ty]`, so `x' = m00*x + m01*y + tx` and
/// `y' = m10*x + m11*y + ty`. There is no `PartialEq`: two maps are equal under the
/// numeric policy, not under `==`.
#[derive(Debug, Clone, Copy)]
pub struct SourceTransform {
    coefficients: [f64; 6],
}

const COEFFICIENT_NAMES: [&str; 6] = ["m00", "m01", "m10", "m11", "tx", "ty"];

impl SourceTransform {
    /// The identity map.
    pub const IDENTITY: Self = Self {
        coefficients: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };

    /// Wraps six coefficients, refusing a NaN or an infinity.
    ///
    /// # Errors
    ///
    /// [`ProviderError::NonFinite`] naming the first coefficient that is not finite.
    /// Nothing else is checked: a singular or near-singular map is N3.4's to refuse
    /// under PVec's numeric policy.
    pub fn new(coefficients: [f64; 6]) -> Result<Self, ProviderError> {
        for (value, name) in coefficients.iter().zip(COEFFICIENT_NAMES) {
            if !value.is_finite() {
                return Err(ProviderError::NonFinite { field: name });
            }
        }
        Ok(Self { coefficients })
    }

    /// The six coefficients, in the order above.
    #[must_use]
    pub const fn coefficients(&self) -> [f64; 6] {
        self.coefficients
    }
}

/// The grid an INSERT places its block on (a MINSERT is rows times columns).
///
/// A plain INSERT is one row, one column, zero spacing. The spacings are in the
/// INSERT's own units and are not applied to [`BlockRef::transform`].
#[derive(Debug, Clone, Copy)]
pub struct ArrayGrid {
    /// Rows.
    pub rows: u32,
    /// Columns.
    pub columns: u32,
    /// Distance between rows.
    pub row_spacing: f64,
    /// Distance between columns.
    pub column_spacing: f64,
}

impl ArrayGrid {
    /// One instance, no spacing.
    pub const SINGLE: Self = Self {
        rows: 1,
        columns: 1,
        row_spacing: 0.0,
        column_spacing: 0.0,
    };
}

/// An INSERT, as a reference to a block and the map its own fields describe.
///
/// `transform` is the placement of the grid's first instance: scale, then rotate,
/// then translate by the insertion point, with the block's base point taken out
/// first. It is in the INSERT's own coordinate system: `normal` is reported
/// verbatim, and an INSERT whose normal is not the Z axis needs the arbitrary-axis
/// step N4.4 owns. `elevation` and `z_scale` are the third axis of the same map, which
/// a plan can ignore while the normal is the Z axis and cannot once it is not (#1609).
#[derive(Debug, Clone)]
pub struct BlockRef {
    /// The referenced block's name, as the INSERT spells it.
    pub block_name: String,
    /// The map from the block's coordinates to the INSERT's container.
    pub transform: SourceTransform,
    /// The extrusion direction of the INSERT.
    pub normal: Point3,
    /// MINSERT rows and columns.
    pub grid: ArrayGrid,
    /// Where the block's `z = 0` lands along `normal`: the insertion point's z less the base
    /// point's z times `z_scale`, in the INSERT's own coordinate system.
    pub elevation: f64,
    /// The Z scale factor.
    pub z_scale: f64,
}

/// One step of an [`InstancePath`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct InstanceStep {
    /// The block the INSERT referenced.
    pub block_name: String,
    /// The INSERT's own handle.
    pub insert_handle: ItemHandle,
    pub cell: Option<(u32, u32)>,
}

/// The ordered chain of INSERTs between a layout and an entity, outermost first.
///
/// Empty for an entity a layout owns directly. Equality here compares names and
/// handles, which are exact identities, so deriving it is fine.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct InstancePath {
    steps: Vec<InstanceStep>,
}

impl InstancePath {
    /// The empty path.
    #[must_use]
    pub fn root() -> Self {
        Self::default()
    }

    /// This path with one more INSERT at the end.
    #[must_use]
    pub fn child(&self, block_name: impl Into<String>, insert_handle: ItemHandle) -> Self {
        self.child_at(block_name, insert_handle, None)
    }

    #[must_use]
    pub fn child_at(
        &self,
        block_name: impl Into<String>,
        insert_handle: ItemHandle,
        cell: Option<(u32, u32)>,
    ) -> Self {
        let mut steps = self.steps.clone();
        steps.push(InstanceStep {
            block_name: block_name.into(),
            insert_handle,
            cell,
        });
        Self { steps }
    }

    /// The steps, outermost first.
    #[must_use]
    pub fn steps(&self) -> &[InstanceStep] {
        &self.steps
    }

    /// How many INSERTs deep.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.steps.len()
    }

    /// True for the empty path.
    #[must_use]
    pub fn is_root(&self) -> bool {
        self.steps.is_empty()
    }
}

impl fmt::Display for InstancePath {
    /// `VC_OUTER@58/VC_MID@55`, or `/` for the empty path. Handles are hex.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.steps.is_empty() {
            return f.write_str("/");
        }
        for (i, step) in self.steps.iter().enumerate() {
            if i > 0 {
                f.write_str("/")?;
            }
            write!(f, "{}@{:X}", step.block_name, step.insert_handle.get())?;
        }
        Ok(())
    }
}

/// Where an entity came from, enough to find it in the drawing again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceStub {
    /// The entity's own handle, when the drawing gives one.
    pub handle: Option<ItemHandle>,
    /// The drawing's class name for it (`LINE`, `LWPOLYLINE`).
    pub class_name: String,
    /// The INSERT chain the traversal was reached through.
    pub block_path: InstancePath,
    /// The entity's own layer name. Not the effective layer: a leaf on layer "0"
    /// inside an INSERT takes its INSERT's layer, and applying that is the
    /// consumer's (N1.4, V1-2).
    pub layer: String,
}

/// What a provider reports about one entity beyond its geometry, kept apart from
/// [`RawEntity`] so the geometry payload stays free of policy inputs.
///
/// Each value is a [`SourceFact`]: `Absent` is a fact about the drawing, `NotReportable`
/// a fact about the provider.
#[derive(Debug, Clone)]
pub struct EntityFacts {
    /// The entity's own visibility flag. `Present(false)` is an invisible entity.
    pub visible: SourceFact<bool>,
    /// A layer that replaces the one in [`ProvenanceStub::layer`], when the drawing
    /// gives the entity a second one.
    pub layer_override: SourceFact<String>,
    /// What the provider itself would answer to "is this drawn", layer state
    /// included. Policy does not trust it, it is compared against.
    pub provider_visible: SourceFact<bool>,
}

impl EntityFacts {
    /// Facts a provider cannot read at all.
    pub const NOT_REPORTABLE: Self = Self {
        visible: SourceFact::NotReportable,
        layer_override: SourceFact::NotReportable,
        provider_visible: SourceFact::NotReportable,
    };
}

/// A paper-space viewport entity, as the drawing stores it. Nothing here is applied.
///
/// The view fields (#1560) are what a model-to-paper map needs; whether a view can be mapped
/// exactly (plan, untwisted, not perspective, a positive height) is the print profile's call.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewportEntity {
    /// The viewport entity's handle.
    pub handle: ItemHandle,
    /// The paper layout that holds it.
    pub layout: LayoutId,
    /// The viewport's number. In an AutoCAD drawing 1 is the paper-space view itself, not a
    /// window onto the model; a DWG does not store the number, so the reader gives 1 to the first
    /// viewport of the layout's list. Every viewport is listed, 1 included: which one is the paper
    /// view is the print profile's call (#1560).
    pub id: i16,
    /// The viewport's own visibility (its On flag, and not an invisible entity).
    pub visible: bool,
    /// What the viewport is clipped to.
    pub clip: ViewportClip,
    /// Names of the layers frozen in this viewport only.
    pub frozen_layers: Vec<String>,
    /// The viewport's own layer: a viewport on a no-plot layer does not print.
    pub layer: String,
    /// The centre of the viewport on the sheet, paper-space units.
    pub center: [f64; 2],
    /// The viewport's width on the sheet, paper-space units.
    pub width: f64,
    /// The viewport's height on the sheet, paper-space units.
    pub height: f64,
    /// The centre of the view, in the view's own coordinates (DCS), model units.
    pub view_center: [f64; 2],
    /// How much model space the viewport's height shows, model units.
    pub view_height: f64,
    /// The view target point, model coordinates.
    pub view_target: Point3,
    /// The view direction from the target, model coordinates, as stored: plan view is `[0, 0, 1]`
    /// up to float noise, which the reader does not remove (#1660).
    pub view_direction: Point3,
    /// The twist angle in radians, as stored (its sign against AutoCAD is not measured yet).
    pub twist: f64,
    /// A perspective view.
    pub perspective: bool,
    /// The viewport is hidden when plotting.
    pub hide_plot: bool,
    /// The drawing switches non-rectangular clipping on. [`clip`](Self::clip) says what the
    /// boundary is, whichever way this is set.
    pub non_rectangular_clipping: bool,
}

/// What a viewport is clipped to (#1560).
///
/// A boundary entity that is not a polyline used to come back as the viewport's rectangle,
/// which is wrong on a print. Each kind is named here instead, so the print profile can refuse
/// what it cannot clip.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ViewportClip {
    /// No boundary entity: the viewport's own rectangle, corners counter-clockwise from the
    /// lower left, paper-space units.
    Rectangle([[f64; 2]; 4]),
    /// An LWPOLYLINE or 2D POLYLINE boundary: its vertices in order, with their bulges, paper-space
    /// units. The last vertex joins the first.
    Polygon(Vec<RawVertex>),
    /// A CIRCLE boundary, by handle.
    Circle(ItemHandle),
    /// An ELLIPSE boundary, by handle.
    Ellipse(ItemHandle),
    /// A SPLINE boundary, by handle.
    Spline(ItemHandle),
    /// The boundary handle names an entity of another class, or none.
    Other {
        /// The boundary handle.
        handle: ItemHandle,
        /// The class name, or `UNKNOWN` when the handle names no entity.
        class_name: String,
    },
}

/// An external-reference block record, as the drawing stores it (issue #1378).
///
/// An INSERT of this block places the attached drawing. The path is verbatim: confining it
/// under a root is [`XrefSession`](super::xref::XrefSession)'s job, and opening it is the
/// caller's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XrefAttachment {
    /// The block record's name, which the INSERTs spell.
    pub block_name: String,
    /// The attachment path, verbatim.
    pub path: String,
    /// An overlay: nested overlays are not pulled in by the drawing that attaches this one.
    pub overlay: bool,
    /// The drawing marks the xref as unloaded.
    pub unloaded: bool,
}

/// The text style a `TEXT` or `MTEXT` entity names, with the fonts its table entry points at
/// (issue #1381). Nothing is looked up on disk: whether a font is installed is the caller's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextStyleRef {
    /// The style name the entity used, whether or not the style table has it.
    pub style_name: String,
    /// The SHX font file of the style, empty when the table lacks the style or names none.
    pub font_file: String,
    /// The SHX big font file, empty when there is none.
    pub big_font_file: String,
    /// The TrueType family of the style, empty when there is none.
    pub true_type_font: String,
}

/// One vertex of a polyline: position and the bulge toward the next vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawVertex {
    /// X.
    pub x: f64,
    /// Y.
    pub y: f64,
    /// The bulge (the tangent of a quarter of the included angle), verbatim.
    pub bulge: f64,
}

/// The geometry parameters of one entity.
///
/// Angles are radians as stored. Closed polylines do not repeat their first vertex,
/// they set `closed`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum RawGeometry {
    /// A line segment.
    Line {
        /// Start.
        start: Point3,
        /// End.
        end: Point3,
    },
    /// A polyline with optional bulges.
    Polyline {
        /// The vertices, in order.
        vertices: Vec<RawVertex>,
        /// Whether the last vertex joins the first.
        closed: bool,
        /// Z of the polyline's plane.
        elevation: f64,
        /// Extrusion direction.
        normal: Point3,
    },
    /// A circular arc, counter-clockwise from `start_angle` to `end_angle`.
    Arc {
        /// Centre.
        center: Point3,
        /// Radius.
        radius: f64,
        /// Start angle, radians.
        start_angle: f64,
        /// End angle, radians.
        end_angle: f64,
        /// Extrusion direction.
        normal: Point3,
    },
    /// A full circle.
    Circle {
        /// Centre.
        center: Point3,
        /// Radius.
        radius: f64,
        /// Extrusion direction.
        normal: Point3,
    },
    /// An ellipse or elliptical arc.
    Ellipse {
        /// Centre.
        center: Point3,
        /// The major semi-axis as a vector from the centre.
        major_axis: Point3,
        /// Minor over major.
        minor_ratio: f64,
        /// Start parameter, radians.
        start_parameter: f64,
        /// End parameter, radians.
        end_parameter: f64,
        /// Extrusion direction.
        normal: Point3,
    },
    /// A B-spline, with the parts the ISO profile needs kept apart.
    Spline {
        /// Degree.
        degree: u32,
        /// Control points.
        control_points: Vec<Point3>,
        /// The full knot vector with its repeats, which is how multiplicity travels.
        knots: SourceFact<Vec<f64>>,
        /// One weight per control point. [`SourceFact::Absent`] means not rational.
        weights: SourceFact<Vec<f64>>,
        /// Whether the spline is periodic.
        periodic: SourceFact<bool>,
        /// Whether the spline is closed.
        closed: bool,
    },
    /// An INSERT. Not expanded.
    Insert(BlockRef),
    /// An entity the provider saw and does not map. Counted, never dropped.
    Unmapped {
        /// Why it is not mapped.
        reason: String,
    },
}

/// What an `IMAGE` entity says of its frame (#1667): the file its definition names and where the
/// picture sits, in the coordinates of the block the entity is in. Pixels come from the file, so
/// nothing here is a pixel.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ImageFrame {
    /// The path the definition carries, as the drawing spells it (a Windows path as often as not).
    pub file_name: String,
    /// The lower-left corner of the picture.
    pub insert: Point3,
    /// One pixel across, along the picture's bottom edge.
    pub u: Point3,
    /// One pixel up, along its left edge.
    pub v: Point3,
    /// The picture's size in pixels, as the entity records it.
    pub size: [f64; 2],
    /// Whether the entity is switched on for display.
    pub visible: bool,
    /// The clip boundary in pixel units (the stored vertices, so an edge is a vertex plus one
    /// half), top-left origin, y down. Empty when there is no clip, two vertices for a rectangle
    /// (opposite corners) and three or more for a polygon.
    pub clip: Vec<[f64; 2]>,
    /// Whether the clip keeps what is outside the boundary.
    pub clip_inverted: bool,
    /// The brightness, contrast and fade the entity carries, 0 to 100; 50, 50 and 0 leave the picture
    /// as it is (#1742).
    pub adjust: [u8; 3],
    /// The entity's transparency flag: a bitonal picture drops its white (#1742).
    pub transparent: bool,
    /// Whether the definition says the file is loaded; an unloaded one is not drawn (#1742).
    pub loaded: bool,
    /// IMAGEFRAME, from the drawing's RASTERVARIABLES object: 0 no frame, 1 frame shown and plotted,
    /// 2 shown on screen only. A drawing with no such object reads 0 (#1794).
    pub frame_mode: u8,
}

/// What a drawing's GEODATA says (#1785): where a point of the drawing sits on the earth, as the
/// object stores it. Nothing here is checked; the conversion decides whether it can place it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GeodataFact {
    /// The coordinate type: 0 unknown, 1 local grid, 2 projected grid, 3 geographic.
    pub coordinate_type: i16,
    /// The point in the drawing's coordinates (WCS) that the reference point names.
    pub design_point: [f64; 3],
    /// The same point in the CRS: easting and northing, or longitude and latitude.
    pub reference_point: [f64; 3],
    /// The direction of grid north in the drawing.
    pub north: [f64; 2],
    /// Metres per drawing unit.
    pub horizontal_unit_scale: f64,
    /// How the scale was estimated: 1 none, 2 user specified, 3 grid scale factor, 4 prismoidal.
    pub scale_estimation_method: i32,
    /// The user specified scale factor.
    pub user_scale_factor: f64,
    /// Whether sea level correction is on.
    pub sea_level_correction: bool,
    /// The coordinate system definition as the drawing stores it: MapGuide XML or WKT.
    pub definition: String,
}

/// Which file format an underlay is (#1742).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnderlayKind {
    /// A PDF page.
    Pdf,
    /// A DWF sheet.
    Dwf,
    /// A DGN model.
    Dgn,
}

/// What a `PDFUNDERLAY`, `DWFUNDERLAY` or `DGNUNDERLAY` says (#1742): the file and page it names, whether
/// it is shown, and where a point of the page lands.
#[derive(Debug, Clone, PartialEq)]
pub struct UnderlayFact {
    /// The format.
    pub kind: UnderlayKind,
    /// The path the definition stores, as the drawing spells it.
    pub file_name: String,
    /// The page, sheet or model the definition names.
    pub page: String,
    /// Whether the entity is switched on (flag bit 2); AutoCAD shows nothing for one that is off.
    pub on: bool,
    /// Whether the definition is unloaded.
    pub unloaded: bool,
    /// From a point of the page to the drawing: `[a, b, c, d, tx, ty]` with `x' = a x + c y + tx` and
    /// `y' = b x + d y + ty`, the insertion point, the scale and the rotation put together. `None` for an
    /// underlay whose normal is not the Z axis.
    pub map: Option<[f64; 6]>,
    /// The height of the plane the page lies in.
    pub elevation: f64,
    /// The clip in page units: empty for none, two corners of a rectangle, or the vertices of a polygon.
    pub clip: Vec<[f64; 2]>,
    /// Whether the clip keeps what is outside it.
    pub clip_inverted: bool,
    /// The fade toward white, 0 to 80 percent; 0 leaves the page's colours alone.
    pub fade: u8,
    /// Whether the entity shows the page in one grey, by luminance.
    pub monochrome: bool,
    /// The contrast, 20 to 100; 100 leaves the page's colours alone and less moves each toward the
    /// paper's white by `(100 - contrast) / 100` before the fade (#1795).
    pub contrast: u8,
}

/// An attachment nobody in the stack can draw (#1742).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttachmentKind {
    /// A `POINTCLOUD` or `POINTCLOUDEX`, whose scan is an `.rcp` or `.rcs` file.
    PointCloud,
    /// A coordination model, whose file is an `.nwd` or `.nwc`.
    CoordinationModel,
}

/// An XCLIP boundary (#1741): the polygon an INSERT's block is cut to, in the block definition's own
/// coordinates (a two point rectangle is already four corners). An inverted clip is stored as the
/// polygon to keep, so it is the same shape.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct InsertClip {
    /// The boundary vertices, at least three.
    pub boundary: Vec<[f64; 2]>,
    /// The clip also has a front or back plane, which a plan ignores.
    pub planes_ignored: bool,
}

/// What a `SHAPE` entity says (#1751): which shape of which compiled shape file it draws, and where.
/// The outline is not in the drawing, so the conversion looks `file` up in the fonts directory.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ShapeFact {
    /// The insertion point, in the coordinates of the block the entity is in.
    pub position: Point3,
    /// The size, a multiplier of the shape's own units.
    pub size: f64,
    /// The rotation in radians.
    pub rotation: f64,
    /// The relative X scale, 1 when the entity leaves it alone.
    pub x_scale: f64,
    /// The oblique angle in radians.
    pub oblique: f64,
    /// The shape's number in its file.
    pub number: u32,
    /// The shape's name, which finds it when the number is 0.
    pub name: String,
    /// The shape file the entity's style names, as the style spells it; empty when the style is not
    /// found.
    pub file: String,
    /// The extrusion normal.
    pub normal: Point3,
}

/// What a complex linetype puts along its dashes (#1751): its text and shape elements, each at the
/// place in the pattern where the table lists it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ComplexLinetype {
    /// The pattern's period, the sum of its dash, gap and dot lengths, in pattern units.
    pub period: f64,
    /// The dash, gap and dot lengths as the table lists them (positive pen down, negative pen up,
    /// zero a dot), without the text and shape elements, which have no length.
    pub pen: Vec<f64>,
    /// The text and shape elements, in pattern order.
    pub symbols: Vec<LinetypeSymbol>,
}

/// One text or shape element of a complex linetype.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LinetypeSymbol {
    /// How far along the pattern the element sits: the lengths of the dashes and gaps before it.
    pub at: f64,
    /// What it shows.
    pub content: SymbolContent,
    /// The file its style names (a shape file, or a font), empty when the style is not found.
    pub file: String,
    /// The style's fixed text height, 0 when the height is free.
    pub style_height: f64,
    /// The style's width factor.
    pub width_factor: f64,
    /// The scale (`S=`), a text's height when the style's is free.
    pub scale: f64,
    /// The rotation (`R=`) in radians, from the line unless `absolute`.
    pub rotation: f64,
    /// The rotation is from the X axis (`A=`).
    pub absolute: bool,
    /// The element stays readable whatever way the line runs (`U=`).
    pub upright: bool,
    /// The offset (`X=`, `Y=`): along the line, then across it.
    pub offset: [f64; 2],
}

/// What a complex linetype element shows.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SymbolContent {
    /// A shape of the style's shape file, by number.
    Shape(u32),
    /// A string.
    Text(String),
}

/// What an `OLE2FRAME` carries to draw (#1705): the two corners of the frame and the picture the
/// application cached for display. A linked object has its cached picture and nothing else: the
/// linked file is never opened.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OleFrame {
    /// The upper-left corner of the frame, in the coordinates of the block the entity is in.
    pub upper_left: Point3,
    /// The lower-right corner.
    pub lower_right: Point3,
    /// The cached picture, or `None` when the object stores none.
    pub preview: Option<OlePreview>,
}

/// The cached picture of an `OLE2FRAME`, tagged with how its bytes are read.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum OlePreview {
    /// An enhanced metafile record stream.
    Emf(Vec<u8>),
    /// A whole raster file: PNG, JPEG, GIF or BMP.
    Raster(Vec<u8>),
    /// A DIB without a file header (a `BITMAPINFO` and the bits).
    Dib(Vec<u8>),
    /// A Windows metafile.
    Wmf(Vec<u8>),
}

/// What the saved graphics of a custom object draw (#1749), in the coordinates of the block it sits
/// in and projected onto the sheet's plane.
#[derive(Debug, Clone, Default)]
pub struct ProxyDrawn {
    /// The class of the object, as the notes name it (`ACAD_PROXY_ENTITY`, an AEC wall's DXF name).
    pub class: String,
    /// The strokes, in the order the graphics draw them.
    pub strokes: Vec<ProxyStroke>,
    /// The solid regions and text runs.
    pub runs: Vec<Annotation>,
    /// What to say about it: the notes of the sheet's vocabulary (`proxy-graphics-box-only <class>`,
    /// `proxy-graphics-missing <class>`, `proxy-graphics-record-skipped <type>`).
    pub notes: Vec<String>,
}

/// One polyline of a custom object's graphics. A colour or a lineweight the graphics set replaces
/// the object's own for this stroke; one they leave alone is `None`.
#[derive(Debug, Clone)]
pub struct ProxyStroke {
    /// The vertices, with the bulge of the segment that starts at each.
    pub vertices: Vec<RawVertex>,
    /// Whether the last vertex joins the first.
    pub closed: bool,
    /// The colour the graphics set.
    pub colour: Option<SourceColour>,
    /// The lineweight the graphics set, in hundredths of a millimetre.
    pub lineweight: Option<u16>,
}

/// A hyperlink attached to an entity (#1750), as the drawing stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityHyperlink {
    /// The address, unchecked: a scheme nobody vetted, or a relative path.
    pub uri: String,
    /// The description the person gave it, possibly empty.
    pub description: String,
}

/// What a text-like or fill-like entity draws, in the coordinates of the block it sits in, for the
/// text and hatch component streams (#1609). A provider that cannot report one says nothing.
///
/// Not part of [`RawGeometry`]: PVec carries neither as a curve, so the entity stays
/// [`RawGeometry::Unmapped`] and the conversion asks for this by handle.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Annotation {
    /// One run of text: `TEXT`, `MTEXT`, a visible `ATTDEF`, a `MULTILEADER`'s text, a
    /// `TOLERANCE`'s frame text, or the measurement of a DIMENSION whose block is missing (#1658).
    Text {
        /// The insertion point.
        position: Point3,
        /// The text height, strictly positive.
        height: f64,
        /// The rotation in radians.
        rotation: f64,
        /// The characters to draw, with the drawing's formatting codes already read.
        content: String,
        /// The extrusion normal.
        normal: Point3,
        /// The width factor, 1.0 when the style leaves it alone.
        width_factor: f64,
        /// The oblique (slant) angle in radians, 0.0 for upright text and for MTEXT (#1790).
        oblique: f64,
        /// Where `position` sits on the printed block of text: the fraction of the block's width
        /// from its left edge (0, a half or 1) and the vertical reference. A TEXT is a block of
        /// one line, and an MTEXT's block is its rectangle, as wide as its reference width or its
        /// widest line, whichever is more.
        anchor: (f64, TextAnchorV),
        /// For a TEXT that is aligned or fitted between two points, the distance between them and
        /// whether the height scales with it (aligned) or stays (fit); `position` is then the start
        /// of the run.
        fit: Option<(f64, bool)>,
        /// The MTEXT reference rectangle's width, 0.0 when the drawing leaves it open and for TEXT.
        block_width: f64,
        /// The MTEXT line spacing factor, 1.0 for TEXT.
        line_spacing: f64,
    },
    /// A filled region: `HATCH` or `SOLID`.
    Fill {
        /// One closed ring per boundary loop, in the plane at `elevation`.
        rings: Vec<Vec<RawVertex>>,
        /// The plane height of the rings.
        elevation: f64,
        /// The extrusion normal.
        normal: Point3,
        /// For a pattern fill, its name, angle in radians and scale; `None` for a solid fill.
        pattern: Option<(String, f64, f64)>,
        /// The fill colour as red, green, blue and alpha, one byte each.
        rgba: u32,
        /// Boundary loops the provider could not read (an edge that is not a curve, or edges that
        /// do not join). A fill with any is not a region the stream can describe whole.
        unread_loops: u32,
        /// For a pattern fill, the lines its pattern is made of, as the drawing stores them (already
        /// scaled and turned by the hatch's own scale and angle); empty for a solid fill and for a
        /// provider that does not read them.
        pattern_lines: Vec<PatternLine>,
    },
}

/// One line family of a hatch pattern: the lines run at `angle`, one through `base` and the next
/// `offset` from it, where `offset.0` is along the lines and `offset.1` across them. The fields vary
/// together per line family.
#[derive(Debug, Clone, PartialEq)]
pub struct PatternLine {
    /// The direction of the lines in radians.
    pub angle: f64,
    /// A point one of the lines passes through, in the hatch's plane.
    pub base: [f64; 2],
    /// From one line to the next: along the line, then across it.
    pub offset: [f64; 2],
    /// Dash lengths, positive for a dash and negative for a gap, zero for a dot; empty for a
    /// continuous line.
    pub dashes: Vec<f64>,
}

/// Which edge of a block of text [`Annotation::Text::position`] sits on, vertically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TextAnchorV {
    /// The top of the first line's capitals.
    Top,
    /// Halfway between the top of the first line's capitals and the last line's descenders.
    Middle,
    /// The bottom of the last line's descenders.
    Bottom,
    /// The first line's baseline.
    Baseline,
}

/// A colour as the drawing states it, after the BYLAYER rule has been applied.
///
/// There is no `ByLayer` arm: a provider resolves BYLAYER through the layer table, so
/// what leaves the boundary is the colour the entity is drawn in, or
/// [`SourceColour::ByBlock`] when only the enclosing INSERT can say. Two colours are
/// equal when the drawing wrote the same thing: an ACI index and a true colour that
/// happen to look alike are different values, nothing is approximated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SourceColour {
    /// An AutoCAD Color Index, 1 to 255.
    Aci(u8),
    /// A true colour.
    True {
        /// Red.
        r: u8,
        /// Green.
        g: u8,
        /// Blue.
        b: u8,
    },
    /// BYBLOCK: the colour of the INSERT that placed the entity. Left for the
    /// consumer to resolve along the INSERT chain, because the provider hands out
    /// one block definition at a time.
    ByBlock,
    /// BYLAYER, handed on only where the layer is the INSERT chain's to name: an entity on layer
    /// `0` inside a block takes the layer of the INSERT that places it, which the provider cannot
    /// see (#1638). Anywhere else the provider resolves BYLAYER through the layer table itself.
    ByLayer,
}

/// A lineweight as the drawing states it, after the BYLAYER rule has been applied.
///
/// Same shape as [`SourceColour`]: no `ByLayer` arm, and [`SourceLineweight::ByBlock`]
/// is left for the INSERT chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SourceLineweight {
    /// A weight in hundredths of a millimetre (`25` is 0.25 mm).
    Hundredths(u16),
    /// The drawing's default weight (`LWDEFAULT`), whatever the viewer makes of it.
    Default,
    /// BYBLOCK, see [`SourceColour::ByBlock`].
    ByBlock,
}

/// A linetype as the drawing states it, after the BYLAYER rule has been applied.
///
/// There is no `ByLayer` arm, see [`SourceColour`]. `Continuous` is a pattern with no elements,
/// which a consumer reads as a solid line. A name the linetype table lacks is `Absent`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum SourceLinetype {
    /// A pattern: signed element lengths (positive pen down, negative pen up, zero a dot), and the
    /// entity's own linetype scale. The header's global scale is not applied here.
    Pattern {
        /// The linetype's name in the drawing's table (`DASHED`, `Continuous`).
        name: String,
        /// The elements, in drawing units before scaling.
        elements: Vec<f64>,
        /// The entity's `linetype_scale`.
        scale: f64,
    },
    /// BYBLOCK, see [`SourceColour::ByBlock`].
    ByBlock,
}

/// The colour, lineweight and linetype facets of one entity.
///
/// `Absent` means the drawing gives no usable value (a BYLAYER entity on a layer the
/// table does not have, or one whose own colour is not a colour). `NotReportable`
/// means the provider cannot read the facet at all.
#[derive(Debug, Clone)]
pub struct EntityStyle {
    /// The colour.
    pub colour: SourceFact<SourceColour>,
    /// The lineweight.
    pub lineweight: SourceFact<SourceLineweight>,
    /// The linetype (#1093).
    pub linetype: SourceFact<SourceLinetype>,
}

impl EntityStyle {
    /// Both facets [`SourceFact::Absent`]: the drawing gives the entity neither.
    #[must_use]
    pub fn absent() -> Self {
        Self {
            colour: SourceFact::Absent,
            lineweight: SourceFact::Absent,
            linetype: SourceFact::Absent,
        }
    }

    /// Both facets [`SourceFact::NotReportable`], for a provider that reads neither.
    #[must_use]
    pub fn not_reportable() -> Self {
        Self {
            colour: SourceFact::NotReportable,
            lineweight: SourceFact::NotReportable,
            linetype: SourceFact::NotReportable,
        }
    }
}

/// One entity as the boundary carries it.
///
/// No `PartialEq`, see the module docs.
#[derive(Debug, Clone)]
pub struct RawEntity {
    /// What it is.
    pub geometry: RawGeometry,
    /// Where it came from.
    pub provenance: ProvenanceStub,
    /// Its colour and lineweight (#1264).
    pub style: EntityStyle,
}

impl RawEntity {
    /// The path a consumer takes into this entity's block, when it is an INSERT with
    /// a handle: this entity's own path plus one step.
    #[must_use]
    pub fn child_path(&self) -> Option<InstancePath> {
        match (&self.geometry, self.provenance.handle) {
            (RawGeometry::Insert(r), Some(h)) => {
                Some(self.provenance.block_path.child(r.block_name.clone(), h))
            }
            _ => None,
        }
    }

    /// The facets this entity carries as [`SourceFact::NotReportable`].
    #[must_use]
    pub fn not_reportable(&self) -> Vec<Facet> {
        let mut out = Vec::new();
        if let RawGeometry::Spline {
            knots,
            weights,
            periodic,
            ..
        } = &self.geometry
        {
            if knots.is_not_reportable() {
                out.push(Facet::KnotMultiplicity);
            }
            if weights.is_not_reportable() {
                out.push(Facet::Weights);
            }
            if periodic.is_not_reportable() {
                out.push(Facet::Periodicity);
            }
        }
        if self.style.colour.is_not_reportable() {
            out.push(Facet::Colour);
        }
        if self.style.lineweight.is_not_reportable() {
            out.push(Facet::Lineweight);
        }
        if self.style.linetype.is_not_reportable() {
            out.push(Facet::Linetype);
        }
        out
    }

    /// The facets this entity carries as present or absent, so the provider read them.
    #[must_use]
    pub fn reported(&self) -> Vec<Facet> {
        let mut out = Vec::new();
        if let RawGeometry::Spline {
            knots,
            weights,
            periodic,
            ..
        } = &self.geometry
        {
            if !knots.is_not_reportable() {
                out.push(Facet::KnotMultiplicity);
            }
            if !weights.is_not_reportable() {
                out.push(Facet::Weights);
            }
            if !periodic.is_not_reportable() {
                out.push(Facet::Periodicity);
            }
        }
        if !self.style.colour.is_not_reportable() {
            out.push(Facet::Colour);
        }
        if !self.style.lineweight.is_not_reportable() {
            out.push(Facet::Lineweight);
        }
        if !self.style.linetype.is_not_reportable() {
            out.push(Facet::Linetype);
        }
        out
    }
}

/// Something a provider may or may not be able to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Facet {
    /// [`LayerState`] from [`DwgProvider::layers`].
    LayerState,
    /// [`NamedLayerState`] from [`DwgProvider::layer_states`] (#1626).
    NamedLayerStates,
    /// [`LayoutState`] from [`DwgProvider::layouts`].
    LayoutState,
    /// A spline's knot vector with its repeats.
    KnotMultiplicity,
    /// A spline's weights.
    Weights,
    /// A spline's periodicity.
    Periodicity,
    /// An entity's colour, [`EntityStyle::colour`] (#1264).
    Colour,
    /// An entity's lineweight, [`EntityStyle::lineweight`] (#1264).
    Lineweight,
    /// An entity's linetype, [`EntityStyle::linetype`] (#1093).
    Linetype,
    /// An entity's own visibility flag, from [`DwgProvider::entity_facts`].
    EntityVisibility,
    /// A per-entity layer that replaces the one in its provenance, from
    /// [`DwgProvider::entity_facts`].
    LayerOverride,
    /// Paper-space viewport entities, from [`DwgProvider::viewports`].
    ViewportEntities,
    /// The drawing's external-reference block records, from [`DwgProvider::xref_blocks`].
    XrefAttachments,
    /// The text style of `TEXT` and `MTEXT` entities, from [`DwgProvider::text_styles`].
    TextStyle,
    /// A layout's plot settings, from [`DwgProvider::layout_plot`] (#1560).
    LayoutPlot,
}

impl Facet {
    /// Every facet.
    pub const ALL: [Facet; 15] = [
        Facet::LayerState,
        Facet::NamedLayerStates,
        Facet::LayoutState,
        Facet::KnotMultiplicity,
        Facet::Weights,
        Facet::Periodicity,
        Facet::Colour,
        Facet::Lineweight,
        Facet::Linetype,
        Facet::EntityVisibility,
        Facet::LayerOverride,
        Facet::ViewportEntities,
        Facet::XrefAttachments,
        Facet::TextStyle,
        Facet::LayoutPlot,
    ];
}

/// Whether a provider can read a facet at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Availability {
    /// The provider reads it. When the drawing has it the value is
    /// [`SourceFact::Present`]; when it does not, [`SourceFact::Absent`]. Never
    /// [`SourceFact::NotReportable`].
    Reported,
    /// The provider cannot read it. Every value is [`SourceFact::NotReportable`],
    /// whether or not the drawing has one.
    CannotReport,
}

/// Which layer of the stack a facet is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FacetSource {
    /// Through the existing decoder adapter ([`CadDecoder`](crate::cad::CadDecoder)).
    DecoderAdapter,
    /// From the decoder directly, because the adapter does not expose it.
    DecoderDirect,
}

/// One row of [`ProviderCaps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FacetCap {
    /// The facet.
    pub facet: Facet,
    /// Whether it can be read.
    pub availability: Availability,
    /// Where it is read from.
    pub source: FacetSource,
}

/// What a provider can and cannot report.
///
/// A facet with no row is [`Availability::CannotReport`]: a provider has to claim a
/// capability to have it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderCaps {
    rows: Vec<FacetCap>,
}

impl ProviderCaps {
    /// No capabilities.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the row for `facet`, replacing an earlier one.
    #[must_use]
    pub fn with(mut self, facet: Facet, availability: Availability, source: FacetSource) -> Self {
        self.rows.retain(|r| r.facet != facet);
        self.rows.push(FacetCap {
            facet,
            availability,
            source,
        });
        self.rows.sort_by_key(|r| r.facet);
        self
    }

    /// The row for `facet`, when the provider declared one.
    #[must_use]
    pub fn get(&self, facet: Facet) -> Option<&FacetCap> {
        self.rows.iter().find(|r| r.facet == facet)
    }

    /// Whether `facet` can be read. No row means it cannot.
    #[must_use]
    pub fn availability(&self, facet: Facet) -> Availability {
        self.get(facet)
            .map_or(Availability::CannotReport, |r| r.availability)
    }

    /// The rows, ordered by facet.
    #[must_use]
    pub fn rows(&self) -> &[FacetCap] {
        &self.rows
    }

    /// Facets where `entity` contradicts these caps: a value marked
    /// [`SourceFact::NotReportable`] under a facet the provider claims to read, or a
    /// present or absent value under one it says it cannot.
    #[must_use]
    pub fn violations(&self, entity: &RawEntity) -> Vec<Facet> {
        let mut out: Vec<Facet> = entity
            .not_reportable()
            .into_iter()
            .filter(|f| self.availability(*f) == Availability::Reported)
            .collect();
        out.extend(
            entity
                .reported()
                .into_iter()
                .filter(|f| self.availability(*f) == Availability::CannotReport),
        );
        out.sort();
        out
    }
}

/// One deterministic pass over a scope's entities.
///
/// Two cursors opened on the same drawing with the same scope yield the same
/// sequence, field by field: the order is the drawing's own storage order, never a
/// hash order or a thread race. A cursor is fused: after `Ok(None)` it keeps
/// returning `Ok(None)`.
pub trait EntityCursor {
    /// The next entity, `Ok(None)` at the end.
    ///
    /// # Errors
    ///
    /// A [`ProviderError`] when the reader fails partway. The cursor stays usable
    /// only if the provider documents it.
    fn next_entity(&mut self) -> Result<Option<RawEntity>, ProviderError>;

    /// Drains the cursor.
    ///
    /// # Errors
    ///
    /// The first error [`next_entity`](Self::next_entity) returns.
    fn collect_all(&mut self) -> Result<Vec<RawEntity>, ProviderError> {
        let mut out = Vec::new();
        while let Some(e) = self.next_entity()? {
            out.push(e);
        }
        Ok(out)
    }
}

/// A reader of DWG drawings, as normalization sees it.
///
/// The type is the opened drawing: [`open`](Self::open) returns `Self`, so there is
/// no "not open yet" state to check for. The instance methods are object safe, so
/// a consumer can hold `&dyn DwgProvider`, and the two constructors are
/// `where Self: Sized` so a differential run can be generic over `P: DwgProvider`.
pub trait DwgProvider {
    /// Reads only enough of `source` to say whether this provider would open it.
    ///
    /// # Errors
    ///
    /// [`ProviderError`] when the source cannot be read at all. A readable file in
    /// a format this provider does not take is `Ok(false)`.
    fn probe(source: CadSource<'_>) -> Result<bool, ProviderError>
    where
        Self: Sized;

    /// Opens a drawing. The returned provider owns what it needs, so `source` does
    /// not have to outlive it.
    ///
    /// # Errors
    ///
    /// [`ProviderError::Unrecognised`] or [`ProviderError::Open`].
    fn open(source: CadSource<'_>) -> Result<Self, ProviderError>
    where
        Self: Sized;

    /// This provider's name, for reports.
    fn name(&self) -> &'static str;

    /// What this provider can and cannot report.
    fn caps(&self) -> &ProviderCaps;

    /// Every layout, model space first when the drawing has one, then paper layouts
    /// in tab order. The order is stable for one opened drawing.
    ///
    /// # Errors
    ///
    /// [`ProviderError::CannotReport`] with [`Facet::LayoutState`] when the caps say so.
    fn layouts(&self) -> Result<Vec<LayoutState>, ProviderError>;

    /// The plot settings of one layout (#1560). [`SourceFact::Absent`] when the drawing has
    /// none for it, as a drawing before R2000 has none at all.
    ///
    /// The default says the provider cannot report them.
    ///
    /// # Errors
    ///
    /// [`ProviderError::CannotReport`] with [`Facet::LayoutPlot`] when the caps say so, and
    /// [`ProviderError::NoSuchScope`] for a layout [`layouts`](Self::layouts) did not list.
    fn layout_plot(&self, layout: LayoutId) -> Result<SourceFact<LayoutPlot>, ProviderError> {
        let _ = layout;
        Err(ProviderError::CannotReport(Facet::LayoutPlot))
    }

    /// The handle of the layout's own object (the Layout, not its block record), the key a
    /// layout keeps across revisions of a drawing (#1626). [`None`] when the drawing gives none
    /// or the provider cannot report it.
    fn layout_handle(&self, layout: LayoutId) -> Option<ItemHandle> {
        let _ = layout;
        None
    }

    /// The layer table, in the drawing's own order.
    ///
    /// # Errors
    ///
    /// [`ProviderError::CannotReport`] with [`Facet::LayerState`] when the caps say so.
    fn layers(&self) -> Result<Vec<LayerState>, ProviderError>;

    /// The drawing's own identity as its header stores it, `(fingerprint GUID, version GUID)`:
    /// the first is set once and kept across saves, the second changes on every save. `None` for
    /// one the header does not carry (#1635).
    ///
    /// The default says the drawing carries neither.
    ///
    /// # Errors
    ///
    /// [`ProviderError`] when the header cannot be read.
    fn drawing_guids(&self) -> Result<(Option<String>, Option<String>), ProviderError> {
        Ok((None, None))
    }

    /// The plot configuration (the PC3) the layout's page setup names, `None` when it names none
    /// (#1635). The default says it names none.
    fn layout_plot_config(&self, layout: LayoutId) -> Option<String> {
        let _ = layout;
        None
    }

    /// The named layer states the drawing stores, in the drawing's order (#1626). Empty when it
    /// stores none.
    ///
    /// The default says the provider cannot report them.
    ///
    /// # Errors
    ///
    /// [`ProviderError::CannotReport`] with [`Facet::NamedLayerStates`] when the caps say so.
    fn layer_states(&self) -> Result<Vec<NamedLayerState>, ProviderError> {
        Err(ProviderError::CannotReport(Facet::NamedLayerStates))
    }

    /// Per-entity facts for every entity of `scope`, by handle. An entity with no
    /// handle has no entry.
    ///
    /// The default says the provider cannot report them.
    ///
    /// # Errors
    ///
    /// [`ProviderError::CannotReport`] with [`Facet::EntityVisibility`] when the caps
    /// say so, and [`ProviderError::NoSuchScope`] as for [`entities`](Self::entities).
    fn entity_facts(
        &self,
        scope: &EntityScope,
    ) -> Result<BTreeMap<ItemHandle, EntityFacts>, ProviderError> {
        let _ = scope;
        Err(ProviderError::CannotReport(Facet::EntityVisibility))
    }

    /// The background an MTEXT blanks behind its text (#1743): the border scale and the colour, `None`
    /// for the drawing's own background (the paper). `None` when it has no background fill.
    ///
    /// The default says there is none.
    fn text_background(&self, handle: ItemHandle) -> Option<(f64, Option<u32>)> {
        let _ = handle;
        None
    }

    /// The solid colour a hatch has under its pattern (#1763), as RGBA, from its
    /// HATCHBACKGROUNDCOLOR XDATA. `None` when it has none.
    ///
    /// The default says there is none.
    fn hatch_background(&self, handle: ItemHandle) -> Option<u32> {
        let _ = handle;
        None
    }

    /// The draw order the block's ACAD_SORTENTS table gives (#1747): an entity's handle to its sort
    /// handle. An entity with no entry sorts by its own handle. Empty when the block has no table.
    ///
    /// The default says there is none, so a provider that does not read the table draws in handle
    /// order.
    ///
    /// # Errors
    ///
    /// [`ProviderError::NoSuchScope`] as for [`entities`](Self::entities).
    fn sort_handles(
        &self,
        scope: &EntityScope,
    ) -> Result<BTreeMap<ItemHandle, u64>, ProviderError> {
        let _ = scope;
        Ok(BTreeMap::new())
    }

    /// Every viewport entity of every paper layout, in storage order.
    ///
    /// The default says the provider cannot report them.
    ///
    /// # Errors
    ///
    /// [`ProviderError::CannotReport`] with [`Facet::ViewportEntities`] when the caps say so.
    fn viewports(&self) -> Result<Vec<ViewportEntity>, ProviderError> {
        Err(ProviderError::CannotReport(Facet::ViewportEntities))
    }

    /// The unit the drawing declares for its coordinates, when it declares one. The default says
    /// the provider does not know; an xref's unit is compared with its host's through this (#1631).
    fn declared_unit(&self) -> Option<SourceUnit> {
        None
    }

    /// The header's global linetype scale (`LTSCALE`), which multiplies every pattern's lengths.
    /// The default is 1, so a provider that does not read it leaves the patterns as they are
    /// (#1685). The entity's own scale already holds `CELTSCALE` as it was when the entity was
    /// made, so that one is not applied again.
    fn global_linetype_scale(&self) -> f64 {
        1.0
    }

    /// The header's `PSLTSCALE`: with it set, the patterns of model space seen through a viewport
    /// are paper units like the sheet's own, and with it clear they are model units that the
    /// viewport scales (#1685). The default is AutoCAD's own, set.
    fn paper_space_linetype_scaling(&self) -> bool {
        true
    }

    /// Whether the polyline `handle` plots its linetype as one pattern through all its vertices
    /// (its PLINEGEN flag set) rather than starting the pattern anew on every side (#1691). The
    /// entity's own flag is what the plot follows: the header's PLINEGEN only seeds the polylines
    /// drawn after it, so a provider reads the header only for a handle it cannot find. The
    /// default is continuous, so a provider that does not read the flag changes nothing.
    fn polyline_linetype_generation(&self, _handle: ItemHandle) -> bool {
        true
    }

    /// The start and end width of each vertex of the polyline `handle`, in the polyline's own
    /// units and the vertices' order, with the entity's constant or default width filled in
    /// where a vertex gives none (#1718). A vertex's pair is the width of the side that leaves
    /// it. `None` when the polyline has no width, so a provider that does not read widths
    /// changes nothing.
    fn polyline_widths(&self, _handle: ItemHandle) -> Option<Vec<[f64; 2]>> {
        None
    }

    /// The drawing's external-reference block records, in the block table's order.
    ///
    /// The default says the provider cannot report them.
    ///
    /// # Errors
    ///
    /// [`ProviderError::CannotReport`] with [`Facet::XrefAttachments`] when the caps say so.
    fn xref_blocks(&self) -> Result<Vec<XrefAttachment>, ProviderError> {
        Err(ProviderError::CannotReport(Facet::XrefAttachments))
    }

    /// The text style of every `TEXT` and `MTEXT` entity of `scope`, by handle. An entity with no
    /// handle has no entry.
    ///
    /// The default says the provider cannot report them.
    ///
    /// # Errors
    ///
    /// [`ProviderError::CannotReport`] with [`Facet::TextStyle`] when the caps say so, and
    /// [`ProviderError::NoSuchScope`] as for [`entities`](Self::entities).
    fn text_styles(
        &self,
        scope: &EntityScope,
    ) -> Result<BTreeMap<ItemHandle, TextStyleRef>, ProviderError> {
        let _ = scope;
        Err(ProviderError::CannotReport(Facet::TextStyle))
    }

    /// What the `TEXT` or `MTEXT` entity with this handle says and where it is anchored, in the
    /// coordinates of the block it sits in, or `None` for any other entity (#1526). The conversion
    /// reads room names off it. The default has no text to give.
    fn text_anchor(&self, handle: ItemHandle) -> Option<(String, Point3)> {
        let _ = handle;
        None
    }

    /// What the `TEXT`, `MTEXT`, `ATTDEF`, `HATCH` or `SOLID` entity with this handle draws, or
    /// `None` for any other entity, for one that is not drawn (an invisible attribute definition)
    /// or when the provider has nothing to give (#1609). A `MULTILEADER` answers with its text and
    /// a `TOLERANCE` with its frame's text, and a DIMENSION the provider could not report as an
    /// INSERT of its block may answer with its measurement (#1658). The default has none.
    fn annotation(&self, handle: ItemHandle) -> Option<Annotation> {
        let _ = handle;
        None
    }

    /// The lines the `LEADER`, `MULTILEADER` or `TOLERANCE` with this handle draws, as open and
    /// closed polylines in the coordinates of the block it sits in (#1671): a leader's line and
    /// arrowhead, and the cell frame of a tolerance. They are geometry, so they do not depend on
    /// the texts choice; the text of a `MULTILEADER` and a `TOLERANCE` is
    /// [`annotation`](Self::annotation). The default has none.
    fn annotation_lines(&self, handle: ItemHandle) -> Vec<RawGeometry> {
        let _ = handle;
        Vec::new()
    }

    /// What the `ATTDEF` with this handle draws when it is reached through the `INSERT` with that
    /// handle, or `None` when it draws nothing there (#1609). AutoCAD draws a constant definition's
    /// value and the INSERT's own `ATTRIB` value for any other, never the definition's tag. The
    /// default draws nothing.
    fn inserted_attribute(&self, attdef: ItemHandle, insert: ItemHandle) -> Option<Annotation> {
        let _ = (attdef, insert);
        None
    }

    /// The frame of the `IMAGE` entity with this handle, in the coordinates of the block it sits
    /// in, or `None` for any other entity (#1667). The conversion places the image from it when
    /// the caller said where the image files are. The default has none.
    fn image_frame(&self, handle: ItemHandle) -> Option<ImageFrame> {
        let _ = handle;
        None
    }

    /// The drawing's GEODATA, the one on model space when there are several, or `None` (#1785). The
    /// default has none.
    fn geodata(&self) -> Option<GeodataFact> {
        None
    }

    /// The underlay the entity `handle` is, or `None` for any other entity (#1742). The default has none.
    fn underlay(&self, handle: ItemHandle) -> Option<UnderlayFact> {
        let _ = handle;
        None
    }

    /// The `SHAPE` entity with this handle, or `None` for any other entity (#1751). The default
    /// has none.
    fn shape_fact(&self, handle: ItemHandle) -> Option<ShapeFact> {
        let _ = handle;
        None
    }

    /// The text and shape elements of the linetype called `name`, or `None` when it has none or
    /// is not there (#1751). The default has none.
    fn complex_linetype(&self, name: &str) -> Option<ComplexLinetype> {
        let _ = name;
        None
    }

    /// Whether the drawing keeps the layer state of its xrefs (`VISRETAIN` 1, the default): then a
    /// layer row `XREF|LAYER` of this drawing is what a plot shows, and with 0 the xref file's own row
    /// is (#1741).
    fn retains_xref_layer_state(&self) -> bool {
        true
    }

    /// The XCLIP boundary of the INSERT with this handle, or `None` for an INSERT with none or a
    /// clip that is switched off (#1741). The default has none.
    fn insert_clip(&self, handle: ItemHandle) -> Option<InsertClip> {
        let _ = handle;
        None
    }

    /// Whether any INSERT of the drawing carries an XCLIP boundary, so a consumer that has to cut
    /// to it knows to look (#1741). The default says no.
    fn has_insert_clips(&self) -> bool {
        false
    }

    /// `XCLIPFRAME`: 0 draws no clip frame, 1 draws and plots it, 2 draws it and does not plot
    /// it (#1741). The default is 0.
    fn xclip_frame(&self) -> u8 {
        0
    }

    /// The text style the `TEXT` or `MTEXT` entity with this handle names, with the fonts its table
    /// entry points at (#1744), or `None` for any other entity. The default has none.
    fn text_style(&self, handle: ItemHandle) -> Option<TextStyleRef> {
        let _ = handle;
        None
    }

    /// Every text style of the drawing's style table (#1744). The default has none.
    fn text_style_table(&self) -> Vec<TextStyleRef> {
        Vec::new()
    }

    /// The file paths the drawing's image definitions carry, verbatim and in no particular order
    /// (#1746). A definition counts whether or not an entity uses it. The default has none.
    fn image_files(&self) -> Vec<String> {
        Vec::new()
    }

    /// The kind and file of the point cloud or coordination model the entity `handle` is, or `None` for
    /// any other entity (#1742). The conversion names the file in a note and draws nothing.
    fn attachment(&self, handle: ItemHandle) -> Option<(AttachmentKind, String)> {
        let _ = handle;
        None
    }

    /// The frame and cached picture of the `OLE2FRAME` entity with this handle, or `None` for any
    /// other entity (#1705). The conversion draws the picture when the caller asked for it
    /// (`PvecConversion::ole_previews`). The
    /// default has none.
    fn ole_frame(&self, handle: ItemHandle) -> Option<OleFrame> {
        let _ = handle;
        None
    }

    /// What a plot of the paper layout `layout` cannot draw as the drawing stores it, in the notes
    /// vocabulary of the sheet report (#1748): `table-block-missing`, `table-data-link <source>`,
    /// `viewport-shadeplot-not-applied <layout>` and `geomap-image-not-drawn` (#1742). These are facts
    /// about the drawing that no entity of the walk carries. `geomap-image-not-drawn` is per drawing,
    /// so it repeats on every sheet, whether or not that sheet shows the map. The default has none.
    fn sheet_notes(&self, layout: &str) -> Vec<String> {
        let _ = layout;
        Vec::new()
    }

    /// What the graphics saved with the custom object with this handle draw (#1749), or `None` for
    /// an entity that is not a custom object and has none. The conversion asks only for entities it
    /// has no mapping for. The default has none.
    fn proxy_graphics(&self, handle: ItemHandle) -> Option<ProxyDrawn> {
        let _ = handle;
        None
    }

    /// The hyperlink attached to the entity with this handle (`PE_URL` extended data in a DWG), as
    /// the drawing stores it and unchecked, or `None` for an entity with none (#1750). The default
    /// has none.
    fn hyperlink(&self, handle: ItemHandle) -> Option<EntityHyperlink> {
        let _ = handle;
        None
    }

    /// The drawing's HYPERLINKBASE, empty when it has none (#1750). The default has none.
    fn hyperlink_base(&self) -> String {
        String::new()
    }

    /// Opens one traversal pass.
    ///
    /// # Errors
    ///
    /// [`ProviderError::NoSuchScope`] when the layout or block is not in the drawing.
    fn entities<'a>(
        &'a self,
        scope: &EntityScope,
    ) -> Result<Box<dyn EntityCursor + 'a>, ProviderError>;
}
