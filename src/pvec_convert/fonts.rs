use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use acadrust::shx::ShxFont;

use crate::cad::plot_files::{
    MAX_PLOT_FONT_BYTES, MAX_PLOT_FONTS, PlotFileError, TrueTypeFace, load_shx_font, load_truetype,
};
use crate::cad::support_files::{Lookup, SupportDir};
use crate::pvec::TextStyleRef;

#[derive(Debug, Clone, PartialEq)]
pub struct TextFace {
    pub style: TextStyleRef,
    pub anchor: f64,
    pub width: f64,
    pub width_factor: f64,
    pub oblique: f64,
}

#[derive(Debug, Clone)]
pub(crate) enum Face {
    Builtin,
    Shx(Arc<ShxFont>, Option<Arc<ShxFont>>),
    TrueType(usize, Arc<TrueTypeFace>, String),
}

enum Loaded {
    Shx(Arc<ShxFont>),
    TrueType(usize, Arc<TrueTypeFace>, String),
}

pub(crate) struct FontSet {
    dir: Option<SupportDir>,
    loaded: HashMap<String, Option<Loaded>>,
    resolved: HashMap<(String, String, String), Face>,
    notes: Vec<String>,
    next_face: usize,
}

fn bare(stored: &str) -> &str {
    stored.rsplit(['\\', '/']).next().unwrap_or_default()
}

impl FontSet {
    pub(crate) fn open(dir: Option<&Path>) -> Result<Self, PlotFileError> {
        Ok(Self {
            dir: dir.map(SupportDir::open).transpose()?,
            loaded: HashMap::new(),
            resolved: HashMap::new(),
            notes: Vec::new(),
            next_face: 0,
        })
    }

    pub(crate) fn notes(&self) -> &[String] {
        &self.notes
    }

    fn note(&mut self, note: String) {
        if !self.notes.contains(&note) {
            self.notes.push(note);
        }
    }

    fn load(
        &mut self,
        stored: &str,
        truetype: bool,
        near_note: Option<String>,
    ) -> Result<Option<&Loaded>, PlotFileError> {
        let key = format!("{}:{}", u8::from(truetype), stored.to_ascii_lowercase());
        if !self.loaded.contains_key(&key) {
            if self.loaded.len() >= MAX_PLOT_FONTS {
                return Err(PlotFileError::TooMany(self.loaded.len() + 1));
            }
            let mut raised: Vec<String> = Vec::new();
            let bytes = match self.dir.as_mut() {
                None => None,
                Some(dir) => match dir.lookup(stored, None)? {
                    Lookup::Found(found) => {
                        raised.extend(found.ambiguous.clone());
                        Some(dir.read(&found, MAX_PLOT_FONT_BYTES)?)
                    }
                    Lookup::NotFound => None,
                    Lookup::Refused(note) => {
                        raised.push(note);
                        None
                    }
                },
            };
            for n in raised {
                self.note(n);
            }
            let entry = match bytes {
                Some(bytes) => Some(if truetype {
                    let n = self.next_face;
                    self.next_face += 1;
                    {
                        let stem: String = bare(stored)
                            .rsplit_once('.')
                            .map_or(bare(stored), |(s, _)| s)
                            .chars()
                            .filter(char::is_ascii_alphanumeric)
                            .collect();
                        Loaded::TrueType(n, Arc::new(load_truetype(&bytes)?), stem)
                    }
                } else {
                    Loaded::Shx(Arc::new(load_shx_font(&bytes)?))
                }),
                None => None,
            };
            if entry.is_none()
                && let Some(n) = near_note
            {
                self.note(n);
            }
            self.loaded.insert(key.clone(), entry);
        }
        Ok(self.loaded.get(&key).and_then(Option::as_ref))
    }

    pub(crate) fn face(&mut self, style: &TextStyleRef) -> Result<Face, PlotFileError> {
        let id = (
            style.font_file.clone(),
            style.big_font_file.clone(),
            style.true_type_font.clone(),
        );
        if let Some(f) = self.resolved.get(&id) {
            return Ok(f.clone());
        }
        let face = self.resolve(style)?;
        self.resolved.insert(id, face.clone());
        Ok(face)
    }

    fn resolve(&mut self, style: &TextStyleRef) -> Result<Face, PlotFileError> {
        let (named, truetype) = if !style.font_file.trim().is_empty() {
            let f = style.font_file.trim();
            (f.to_owned(), f.to_ascii_lowercase().ends_with(".ttf"))
        } else if !style.true_type_font.trim().is_empty() {
            (format!("{}.ttf", style.true_type_font.trim()), true)
        } else {
            return Ok(Face::Builtin);
        };
        let lower = named.to_ascii_lowercase();
        let stem = bare(&lower).trim_end_matches(".shx").to_owned();
        let stand_in: Option<&'static [u8]> = match (truetype, stem.as_str()) {
            (false, "romans") => Some(include_bytes!("../../data/hershey/romans.shx")),
            (false, "romand") => Some(include_bytes!("../../data/hershey/romand.shx")),
            _ => None,
        };
        if self.dir.is_none() && stand_in.is_none() {
            return Ok(Face::Builtin);
        }
        let stored = if truetype || lower.ends_with(".shx") {
            named.clone()
        } else if bare(&lower).contains('.') {
            self.note(format!("font-substituted {}", bare(&named)));
            return Ok(Face::Builtin);
        } else {
            format!("{named}.shx")
        };
        let note = format!("font-substituted {}", bare(&stored));
        let missing = if stand_in.is_some() { None } else { Some(note) };
        match self.load(&stored, truetype, missing)? {
            Some(Loaded::TrueType(n, f, name)) => Ok(Face::TrueType(*n, f.clone(), name.clone())),
            Some(Loaded::Shx(font)) => {
                let font = font.clone();
                let big = if style.big_font_file.trim().is_empty() {
                    None
                } else {
                    let b = style.big_font_file.trim();
                    let b = if b.to_ascii_lowercase().ends_with(".shx") {
                        b.to_owned()
                    } else {
                        format!("{b}.shx")
                    };
                    let miss = format!("big-font-not-found {}", bare(&b));
                    match self.load(&b, false, Some(miss))? {
                        Some(Loaded::Shx(f)) => Some(f.clone()),
                        _ => None,
                    }
                };
                Ok(Face::Shx(font, big))
            }
            None => match (stand_in, truetype) {
                (Some(bytes), _) => {
                    let key = format!("stand-in:{stem}");
                    if !self.loaded.contains_key(&key) {
                        let font = Loaded::Shx(Arc::new(load_shx_font(bytes)?));
                        self.loaded.insert(key.clone(), Some(font));
                    }
                    match self.loaded.get(&key) {
                        Some(Some(Loaded::Shx(f))) => Ok(Face::Shx(f.clone(), None)),
                        _ => Ok(Face::Builtin),
                    }
                }
                (None, false) => match self.load("simplex.shx", false, None)? {
                    Some(Loaded::Shx(f)) => Ok(Face::Shx(f.clone(), None)),
                    _ => Ok(Face::Builtin),
                },
                (None, true) => Ok(Face::Builtin),
            },
        }
    }
}
