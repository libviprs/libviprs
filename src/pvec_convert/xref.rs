//! Xref resolution (#1631): the drawings a caller supplies for a host's xref blocks, served as if
//! they were block definitions of the host, so the view pass and the flatten pass walk them with
//! the rules they already apply (layer rules, the shared limits, depth, composed transforms).
//!
//! An xref's model space is the block `NAME`; a block of that drawing is `NAME|BLOCK`; its layers
//! are `NAME|LAYER` (layer `0` and `Defpoints` keep their name, as AutoCAD keeps them). A host
//! layer table row of the same name wins over the xref's own, because that row is the one a user
//! sees and switches. Nested xrefs prefix again: `NAME|INNER|LAYER`.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use super::xclip::{self, Cut, MAX_RING_VERTICES, MAX_RINGS, Ring};

use super::{OPENED_BYTES_PER_SOURCE_BYTE, PvecConvertError};
use crate::cad::plot_files::PlotFileError;
use crate::cad::support_files::{Lookup, SupportDir};
use crate::cad::{CadSource, ItemHandle};
use crate::pvec::{
    Annotation, AttachmentKind, ComplexLinetype, DwgProvider, EntityCursor, EntityFacts,
    EntityHyperlink, EntityScope, ImageFrame, InsertClip, InstancePath, LayerState, LayoutId,
    LayoutKind, LayoutPlot, LayoutState, NamedLayerState, OleFrame, ProviderCaps, ProviderError,
    ProxyDrawn, RawEntity, RawGeometry, ShapeFact, SourceFact, SourceUnit, TextStyleRef,
    UnderlayFact, ViewportEntity, XrefAttachment,
};

/// What a conversion learned about its xrefs, for the report.
#[derive(Debug, Default)]
pub(super) struct XrefNote {
    /// The xref blocks whose drawing was entered, spelled as the walk reaches them.
    pub resolved: BTreeSet<String>,
    /// Supplied names that no xref block record of any drawing carries.
    pub unattached: Vec<String>,
    /// `xref-units-differ` when a supplied drawing declares another unit than its host.
    pub notes: Vec<String>,
}

struct Node<P> {
    key: String,
    provider: P,
}

/// The host drawing with the supplied xref drawings behind it.
pub(super) struct XrefProvider<P> {
    host: P,
    nodes: Vec<Node<P>>,
    note: Arc<Mutex<XrefNote>>,
    /// The clip rings an INSERT's block inherits from the clipped blocks around it, in that block's
    /// own coordinates, by the INSERT's path (#1741).
    clips: Mutex<HashMap<InstancePath, Vec<Ring>>>,
}

impl<P: DwgProvider> XrefProvider<P> {
    /// `host` alone, behind the wrapper that cuts a block to its XCLIP boundary (#1741).
    pub(super) fn clipped(host: P, note: Arc<Mutex<XrefNote>>) -> Self {
        Self {
            host,
            nodes: Vec::new(),
            note,
            clips: Mutex::default(),
        }
    }

    /// The drawing whose block table holds the INSERT that entered `key`: the host for `None`.
    fn drawing(&self, key: Option<&str>) -> &P {
        key.and_then(|k| self.nodes.iter().find(|n| n.key.eq_ignore_ascii_case(k)))
            .map_or(&self.host, |n| &n.provider)
    }

    /// The rings `scope`'s entities are cut to: what its INSERT's block inherits from the clipped
    /// blocks around it, and the INSERT's own XCLIP boundary.
    fn rings(&self, scope: &EntityScope, routed: &Routed<'_, P>) -> Vec<Ring> {
        let EntityScope::BlockDefinition { reached_via, .. } = scope else {
            return Vec::new();
        };
        let Some(step) = reached_via.steps().last() else {
            return Vec::new();
        };
        let mut rings = self
            .clips
            .lock()
            .expect("the clips are not poisoned")
            .get(reached_via)
            .cloned()
            .unwrap_or_default();
        // The INSERT lives in the drawing that holds it: an xref's own model space is entered from
        // the drawing one level up.
        let holder = if routed.stamp.is_some() {
            routed
                .key
                .and_then(|k| k.rsplit_once('|').map(|(up, _)| up))
        } else {
            routed.key
        };
        if let Some(clip) = self.drawing(holder).insert_clip(step.insert_handle) {
            let mut shared = self.note.lock().expect("the note is not poisoned");
            if clip.boundary.len() > MAX_RING_VERTICES {
                if !shared.notes.iter().any(|n| n.starts_with("xclip-refused")) {
                    shared
                        .notes
                        .push("xclip-refused too many vertices".to_owned());
                }
            } else {
                if clip.planes_ignored && !shared.notes.iter().any(|n| n == "xclip-planes-ignored")
                {
                    shared.notes.push("xclip-planes-ignored".to_owned());
                }
                rings.push(clip.boundary);
            }
        }
        rings.truncate(MAX_RINGS);
        rings
    }
}

/// The most bytes one xref drawing may have.
pub(super) const MAX_XREF_BYTES: usize = 256 << 20;
/// The most xref drawings one plot opens.
pub(super) const MAX_XREFS: usize = 256;

/// The walk that opens the drawings a host's xref blocks name, and theirs in turn.
struct Walk<'s, 'a, P> {
    supplied: &'s [(String, CadSource<'a>)],
    support: Option<SupportDir>,
    max_depth: u32,
    notes: Vec<String>,
    nodes: Vec<Node<P>>,
    matched: Vec<bool>,
    spent: u64,
    ceiling: u64,
}

impl<P: DwgProvider> Walk<'_, '_, P> {
    /// Opens what `provider`'s xref blocks name. `near` is the folder the provider's own file sits
    /// in, under the root, and `chain` identifies the files being walked, outermost first.
    fn scan(
        &mut self,
        provider: &P,
        prefix: Option<&str>,
        depth: u32,
        near: Option<&Path>,
        chain: &mut Vec<String>,
    ) -> Result<(), PvecConvertError> {
        for record in provider.xref_blocks().unwrap_or_default() {
            let name = record.block_name.as_str();
            // Down to one level past the walk's own depth limit, so that limit is what refuses a
            // nesting that is too deep; below that the drawings are not opened at all.
            if depth > self.max_depth {
                self.notes.push(format!("xref-too-deep {name}"));
                continue;
            }
            if record.unloaded {
                self.notes.push(format!("xref-unloaded {name}"));
                continue;
            }
            if record.overlay && depth > 1 {
                self.notes.push(format!("xref-overlay-skipped {name}"));
                continue;
            }
            let by_name = self
                .supplied
                .iter()
                .position(|(n, _)| n.eq_ignore_ascii_case(name));
            let (child, identity, folder) = if let Some(i) = by_name {
                self.matched[i] = true;
                let id = format!("name:{}", name.to_ascii_lowercase());
                if chain.contains(&id) {
                    self.notes.push(format!("xref-cycle {name}"));
                    continue;
                }
                let child = P::open(self.supplied[i].1).map_err(PvecConvertError::Open)?;
                (child, id, None)
            } else if let Some(support) = self.support.as_mut() {
                let found = match support
                    .lookup(&record.path, near)
                    .map_err(PvecConvertError::PlotFile)?
                {
                    Lookup::Found(f) => f,
                    Lookup::NotFound => {
                        self.notes.push(format!("xref-not-found {}", record.path));
                        continue;
                    }
                    Lookup::Refused(note) => {
                        self.notes.push(note);
                        self.notes.push(format!("xref-not-found {}", record.path));
                        continue;
                    }
                };
                self.notes.extend(found.ambiguous.clone());
                let id = format!("path:{}", found.path().display());
                if chain.contains(&id) {
                    self.notes.push(format!("xref-cycle {name}"));
                    continue;
                }
                if self.nodes.len() >= MAX_XREFS {
                    return Err(PvecConvertError::PlotFile(PlotFileError::TooMany(
                        self.nodes.len() + 1,
                    )));
                }
                let bytes = support
                    .read(&found, MAX_XREF_BYTES)
                    .map_err(PvecConvertError::PlotFile)?;
                // What opening it will take, charged before it is opened (#1726).
                self.spent = self.spent.saturating_add(
                    (bytes.len() as u64).saturating_mul(OPENED_BYTES_PER_SOURCE_BYTE),
                );
                if self.spent > self.ceiling {
                    return Err(PvecConvertError::AllocationBudget {
                        stage: "xref",
                        layout: String::new(),
                        observed: self.spent,
                        ceiling: self.ceiling,
                    });
                }
                let folder = found
                    .path()
                    .parent()
                    .and_then(|p| p.strip_prefix(support.root()).ok())
                    .map(Path::to_path_buf);
                let child = P::open(CadSource::Bytes(&bytes)).map_err(PvecConvertError::Open)?;
                (child, id, folder)
            } else {
                continue;
            };
            let key = match prefix {
                Some(p) => format!("{p}|{name}"),
                None => name.to_owned(),
            };
            chain.push(identity);
            self.scan(&child, Some(&key), depth + 1, folder.as_deref(), chain)?;
            chain.pop();
            self.nodes.push(Node {
                key,
                provider: child,
            });
        }
        Ok(())
    }
}

/// Opens the drawings the host's xref blocks name, and theirs in turn: the ones the caller supplied
/// by name, else the ones found under `dir` by the stored path. An unloaded xref, an overlay nested
/// under an attached one, a cycle and a nesting past `max_depth` are skipped and noted; a file that
/// is not found is noted with its stored path, and one that is found and refused stops the plot.
/// `ceiling` is the allocation budget the opened drawings are charged to, less what `carried`
/// already holds.
pub(super) fn attach<P: DwgProvider>(
    host: P,
    supplied: &[(String, CadSource<'_>)],
    dir: Option<&Path>,
    max_depth: u32,
    note: Arc<Mutex<XrefNote>>,
    budget: (u64, u64),
) -> Result<XrefProvider<P>, PvecConvertError> {
    let support = dir
        .map(SupportDir::open)
        .transpose()
        .map_err(PvecConvertError::PlotFile)?;
    let mut walk = Walk {
        supplied,
        support,
        max_depth: max_depth.saturating_add(1),
        notes: Vec::new(),
        nodes: Vec::new(),
        matched: vec![false; supplied.len()],
        spent: budget.1,
        ceiling: budget.0,
    };
    walk.scan(&host, None, 1, None, &mut Vec::new())?;
    let Walk {
        nodes, mut notes, ..
    } = walk;
    // A name is attached when any opened drawing, the host included, has an xref block of that name.
    let mut records: Vec<XrefAttachment> = host.xref_blocks().unwrap_or_default();
    for n in &nodes {
        records.extend(n.provider.xref_blocks().unwrap_or_default());
    }
    let unattached = supplied
        .iter()
        .filter(|(name, _)| {
            !records
                .iter()
                .any(|r| r.block_name.eq_ignore_ascii_case(name))
        })
        .map(|(name, _)| name.clone())
        .collect();
    if let Some(unit) = host.declared_unit()
        && nodes
            .iter()
            .any(|n| n.provider.declared_unit().is_some_and(|u| u != unit))
    {
        notes.push("xref-units-differ".to_owned());
    }
    let mut seen = BTreeSet::new();
    notes.retain(|n| seen.insert(n.clone()));
    let mut shared = note.lock().expect("the note is not poisoned");
    shared.unattached = unattached;
    shared.notes = notes;
    drop(shared);
    Ok(XrefProvider {
        host,
        nodes,
        note,
        clips: Mutex::default(),
    })
}

fn keeps_name(layer: &str) -> bool {
    layer == "0" || layer.eq_ignore_ascii_case("Defpoints")
}

/// Where a scope is served from: the provider, the scope there, and the xref's key when it is one.
struct Routed<'s, P> {
    provider: &'s P,
    scope: EntityScope,
    key: Option<&'s str>,
    /// The INSERT chain to stamp on an xref's model space, which the provider read as a layout and
    /// so did not stamp.
    stamp: Option<InstancePath>,
}

impl<P: DwgProvider> XrefProvider<P> {
    fn route(&self, scope: &EntityScope) -> Result<Routed<'_, P>, ProviderError> {
        let EntityScope::BlockDefinition { name, reached_via } = scope else {
            return Ok(Routed {
                provider: &self.host,
                scope: scope.clone(),
                key: None,
                stamp: None,
            });
        };
        if let Some(n) = self.nodes.iter().find(|n| n.key.eq_ignore_ascii_case(name)) {
            let model = n
                .provider
                .layouts()?
                .into_iter()
                .find(|l| l.kind == LayoutKind::Model)
                .ok_or_else(|| ProviderError::NoSuchScope(format!("model space of {name}")))?;
            self.note
                .lock()
                .expect("the note is not poisoned")
                .resolved
                .insert(n.key.clone());
            return Ok(Routed {
                provider: &n.provider,
                scope: EntityScope::Layout(model.id),
                key: Some(&n.key),
                stamp: Some(reached_via.clone()),
            });
        }
        let inside = self
            .nodes
            .iter()
            .filter(|n| {
                name.len() > n.key.len()
                    && name.is_char_boundary(n.key.len())
                    && name[..n.key.len()].eq_ignore_ascii_case(&n.key)
                    && name[n.key.len()..].starts_with('|')
            })
            .max_by_key(|n| n.key.len());
        Ok(match inside {
            Some(n) => Routed {
                provider: &n.provider,
                scope: EntityScope::BlockDefinition {
                    name: name[n.key.len() + 1..].to_owned(),
                    reached_via: reached_via.clone(),
                },
                key: Some(&n.key),
                stamp: None,
            },
            None => Routed {
                provider: &self.host,
                scope: scope.clone(),
                key: None,
                stamp: None,
            },
        })
    }
}

/// An xref's entities with the names of the host's namespace, cut to the clip rings of their block.
struct Prefixed<'a, P> {
    inner: Box<dyn EntityCursor + 'a>,
    key: Option<&'a str>,
    stamp: Option<InstancePath>,
    /// What cuts these entities; empty for a block with no clip around it.
    rings: Vec<Ring>,
    /// Whether the drawing has any XCLIP at all, so the INSERTs are worth a look.
    clipping: bool,
    owner: &'a XrefProvider<P>,
    /// The drawing these entities are read from.
    reader: &'a P,
    queue: VecDeque<RawEntity>,
}

impl<P: DwgProvider> Prefixed<'_, P> {
    /// An INSERT met in a clipped block hands its rings on, in its block's own coordinates, and
    /// one with a boundary of its own and `XCLIPFRAME` 1 gets the frame drawn.
    fn meet_insert(&mut self, e: &RawEntity) {
        let (RawGeometry::Insert(r), Some(h)) = (&e.geometry, e.provenance.handle) else {
            return;
        };
        let Some(path) = e.child_path() else { return };
        let m = r.transform.coefficients();
        if !self.rings.is_empty()
            && let Some(inv) = xclip::inverse(m)
        {
            let handed = self.rings.iter().map(|g| xclip::mapped(g, inv)).collect();
            self.owner
                .clips
                .lock()
                .expect("the clips are not poisoned")
                .insert(path, handed);
        }
        if self.owner.host.xclip_frame() == 1
            && let Some(InsertClip { boundary, .. }) = self.reader.insert_clip(h)
            && boundary.len() <= MAX_RING_VERTICES
        {
            let mut frame = e.clone();
            frame.provenance.handle = None;
            frame.provenance.class_name = "LWPOLYLINE".to_owned();
            frame.geometry = RawGeometry::Polyline {
                vertices: xclip::mapped(&boundary, m)
                    .into_iter()
                    .map(|p| crate::pvec::RawVertex {
                        x: p[0],
                        y: p[1],
                        bulge: 0.0,
                    })
                    .collect(),
                closed: true,
                elevation: 0.0,
                normal: [0.0, 0.0, 1.0],
            };
            self.queue.push_back(frame);
        }
    }
}

impl<P: DwgProvider> EntityCursor for Prefixed<'_, P> {
    fn next_entity(&mut self) -> Result<Option<RawEntity>, ProviderError> {
        loop {
            if let Some(e) = self.queue.pop_front() {
                return Ok(Some(e));
            }
            let Some(mut e) = self.inner.next_entity()? else {
                return Ok(None);
            };
            if let Some(path) = &self.stamp {
                e.provenance.block_path = path.clone();
            }
            if let Some(key) = self.key {
                if !keeps_name(&e.provenance.layer) {
                    e.provenance.layer = format!("{key}|{}", e.provenance.layer);
                }
                if let RawGeometry::Insert(r) = &mut e.geometry {
                    r.block_name = format!("{key}|{}", r.block_name);
                }
            }
            if !self.clipping {
                return Ok(Some(e));
            }
            self.meet_insert(&e);
            if self.rings.is_empty() || matches!(e.geometry, RawGeometry::Insert(_)) {
                return Ok(Some(e));
            }
            match xclip::cut(&e.geometry, &self.rings) {
                (Cut::Whole, anchored) => {
                    if anchored {
                        self.not_cut(&e);
                    }
                    return Ok(Some(e));
                }
                (Cut::Nothing, anchored) => {
                    if anchored {
                        self.not_cut(&e);
                    }
                }
                (Cut::Pieces(pieces), _) => {
                    let mut pieces = pieces.into_iter();
                    let Some(first) = pieces.next() else { continue };
                    for g in pieces {
                        let mut more = e.clone();
                        more.geometry = g;
                        self.queue.push_back(more);
                    }
                    e.geometry = first;
                    return Ok(Some(e));
                }
            }
        }
    }
}

impl<P: DwgProvider> Prefixed<'_, P> {
    fn not_cut(&self, e: &RawEntity) {
        let note = format!("xclip-not-cut {}", e.provenance.class_name);
        let mut shared = self.owner.note.lock().expect("the note is not poisoned");
        if !shared.notes.contains(&note) {
            shared.notes.push(note);
        }
    }
}

impl<P: DwgProvider> DwgProvider for XrefProvider<P> {
    fn probe(_: CadSource<'_>) -> Result<bool, ProviderError> {
        Ok(false)
    }

    fn open(_: CadSource<'_>) -> Result<Self, ProviderError> {
        Err(ProviderError::Open {
            provider: "xref",
            detail: "a host with its xrefs is built from the host, not opened".into(),
        })
    }

    fn name(&self) -> &'static str {
        self.host.name()
    }

    fn caps(&self) -> &ProviderCaps {
        self.host.caps()
    }

    fn declared_unit(&self) -> Option<SourceUnit> {
        self.host.declared_unit()
    }

    fn global_linetype_scale(&self) -> f64 {
        self.host.global_linetype_scale()
    }

    fn paper_space_linetype_scaling(&self) -> bool {
        self.host.paper_space_linetype_scaling()
    }

    fn layouts(&self) -> Result<Vec<LayoutState>, ProviderError> {
        self.host.layouts()
    }

    fn layout_plot(&self, layout: LayoutId) -> Result<SourceFact<LayoutPlot>, ProviderError> {
        self.host.layout_plot(layout)
    }

    // What the host answers about itself and by handle, which an xref drawing's own handles
    // would collide with: the wrapper adds xrefs and clips and takes nothing else away.
    fn layout_handle(&self, layout: LayoutId) -> Option<ItemHandle> {
        self.host.layout_handle(layout)
    }

    fn drawing_guids(&self) -> Result<(Option<String>, Option<String>), ProviderError> {
        self.host.drawing_guids()
    }

    fn layout_plot_config(&self, layout: LayoutId) -> Option<String> {
        self.host.layout_plot_config(layout)
    }

    fn layer_states(&self) -> Result<Vec<NamedLayerState>, ProviderError> {
        self.host.layer_states()
    }

    fn polyline_linetype_generation(&self, handle: ItemHandle) -> bool {
        self.host.polyline_linetype_generation(handle)
    }

    fn polyline_widths(&self, handle: ItemHandle) -> Option<Vec<[f64; 2]>> {
        self.host.polyline_widths(handle)
    }

    fn annotation_lines(&self, handle: ItemHandle) -> Vec<RawGeometry> {
        self.host.annotation_lines(handle)
    }

    fn image_frame(&self, handle: ItemHandle) -> Option<ImageFrame> {
        self.host.image_frame(handle)
    }

    fn ole_frame(&self, handle: ItemHandle) -> Option<OleFrame> {
        self.host.ole_frame(handle)
    }

    fn shape_fact(&self, handle: ItemHandle) -> Option<ShapeFact> {
        self.host.shape_fact(handle)
    }

    fn complex_linetype(&self, name: &str) -> Option<ComplexLinetype> {
        self.host.complex_linetype(name)
    }

    fn image_files(&self) -> Vec<String> {
        self.host.image_files()
    }

    fn text_style(&self, handle: ItemHandle) -> Option<TextStyleRef> {
        self.host.text_style(handle)
    }

    fn text_style_table(&self) -> Vec<TextStyleRef> {
        self.host.text_style_table()
    }

    fn retains_xref_layer_state(&self) -> bool {
        self.host.retains_xref_layer_state()
    }

    fn insert_clip(&self, handle: ItemHandle) -> Option<InsertClip> {
        self.host.insert_clip(handle)
    }

    fn has_insert_clips(&self) -> bool {
        self.host.has_insert_clips()
    }

    fn xclip_frame(&self) -> u8 {
        self.host.xclip_frame()
    }

    fn sort_handles(
        &self,
        scope: &EntityScope,
    ) -> Result<BTreeMap<ItemHandle, u64>, ProviderError> {
        let r = self.route(scope)?;
        r.provider.sort_handles(&r.scope)
    }

    fn text_background(&self, handle: ItemHandle) -> Option<(f64, Option<u32>)> {
        self.host.text_background(handle)
    }

    fn hatch_background(&self, handle: ItemHandle) -> Option<u32> {
        self.host.hatch_background(handle)
    }

    fn underlay(&self, handle: ItemHandle) -> Option<UnderlayFact> {
        self.host.underlay(handle)
    }

    fn attachment(&self, handle: ItemHandle) -> Option<(AttachmentKind, String)> {
        self.host.attachment(handle)
    }

    fn sheet_notes(&self, layout: &str) -> Vec<String> {
        self.host.sheet_notes(layout)
    }

    fn proxy_graphics(&self, handle: ItemHandle) -> Option<ProxyDrawn> {
        self.host.proxy_graphics(handle)
    }

    fn hyperlink(&self, handle: ItemHandle) -> Option<EntityHyperlink> {
        self.host.hyperlink(handle)
    }

    fn geodata(&self) -> Option<crate::pvec::GeodataFact> {
        self.host.geodata()
    }

    fn hyperlink_base(&self) -> String {
        self.host.hyperlink_base()
    }

    fn layers(&self) -> Result<Vec<LayerState>, ProviderError> {
        let mut out = self.host.layers()?;
        let mut at: BTreeMap<String, usize> = out
            .iter()
            .enumerate()
            .map(|(i, l)| (l.name.to_ascii_lowercase(), i))
            .collect();
        // VISRETAIN 1: the host's row is what the user switched, and it wins. VISRETAIN 0: the xref
        // file's own row replaces it (#1741).
        let retain = self.host.retains_xref_layer_state();
        for n in &self.nodes {
            for l in n.provider.layers()? {
                if keeps_name(&l.name) {
                    continue;
                }
                let name = format!("{}|{}", n.key, l.name);
                match at.get(&name.to_ascii_lowercase()) {
                    Some(&i) if !retain => {
                        out[i] = LayerState {
                            name: out[i].name.clone(),
                            handle: out[i].handle,
                            ..l
                        };
                    }
                    Some(_) => {}
                    None => {
                        at.insert(name.to_ascii_lowercase(), out.len());
                        out.push(LayerState {
                            name,
                            handle: None,
                            ..l
                        });
                    }
                }
            }
        }
        Ok(out)
    }

    fn entity_facts(
        &self,
        scope: &EntityScope,
    ) -> Result<BTreeMap<ItemHandle, EntityFacts>, ProviderError> {
        let r = self.route(scope)?;
        r.provider.entity_facts(&r.scope)
    }

    fn viewports(&self) -> Result<Vec<ViewportEntity>, ProviderError> {
        self.host.viewports()
    }

    fn xref_blocks(&self) -> Result<Vec<XrefAttachment>, ProviderError> {
        Ok(self
            .host
            .xref_blocks()?
            .into_iter()
            .filter(|x| {
                !self
                    .nodes
                    .iter()
                    .any(|n| n.key.eq_ignore_ascii_case(&x.block_name))
            })
            .collect())
    }

    fn text_styles(
        &self,
        scope: &EntityScope,
    ) -> Result<BTreeMap<ItemHandle, TextStyleRef>, ProviderError> {
        let r = self.route(scope)?;
        r.provider.text_styles(&r.scope)
    }

    // Handles are per drawing and these three are asked by handle alone, so an xref's text is
    // answered from the host's table: an xref's own text keeps no anchor or annotation.
    fn text_anchor(&self, handle: ItemHandle) -> Option<(String, [f64; 3])> {
        self.host.text_anchor(handle)
    }

    fn annotation(&self, handle: ItemHandle) -> Option<Annotation> {
        self.host.annotation(handle)
    }

    fn inserted_attribute(&self, attdef: ItemHandle, insert: ItemHandle) -> Option<Annotation> {
        self.host.inserted_attribute(attdef, insert)
    }

    fn entities<'a>(
        &'a self,
        scope: &EntityScope,
    ) -> Result<Box<dyn EntityCursor + 'a>, ProviderError> {
        let r = self.route(scope)?;
        let inner = r.provider.entities(&r.scope)?;
        let clipping = self.host.has_insert_clips()
            || self.nodes.iter().any(|n| n.provider.has_insert_clips());
        let rings = if clipping {
            self.rings(scope, &r)
        } else {
            Vec::new()
        };
        Ok(Box::new(Prefixed {
            inner,
            key: r.key,
            stamp: r.stamp,
            rings,
            clipping,
            owner: self,
            reader: r.provider,
            queue: VecDeque::new(),
        }))
    }
}
