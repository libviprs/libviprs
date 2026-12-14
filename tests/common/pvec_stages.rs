
#![allow(dead_code)]

use std::path::Path;
use std::sync::{Arc, Mutex};

use libviprs::cad::CadSource;
use libviprs::observe::{EngineEvent, EngineObserver};
use libviprs::pvec::SourceUnit;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::flatten::{BlockResolver, FlattenBounds, LineageStore};
use libviprs::pvec::provenance::NoProvenance;
use libviprs::pvec::view_profile::ViewProfile;
use libviprs::pvec::{DwgProvider, EntityScope, LayoutKind};
use libviprs::pvec_convert::PvecConversion;
use serde_json::{Map, Value, json};

use super::pvec_alloc;

pub const STAGES: [&str; 6] = ["open", "view", "flatten", "classify", "write", "report"];

struct Cuts {
    base: u64,
    from: u64,
    mark: pvec_alloc::Mark,
    out: Map<String, Value>,
}

impl Cuts {
    fn new() -> Self {
        let base = pvec_alloc::live();
        Self {
            base,
            from: 0,
            mark: pvec_alloc::mark(),
            out: Map::new(),
        }
    }

    fn cut(&mut self, stage: &str) {
        let peak = self.from + pvec_alloc::since(self.mark).0;
        self.mark = pvec_alloc::mark();
        let held = pvec_alloc::live().saturating_sub(self.base);
        self.from = held;
        self.out.insert(
            stage.to_owned(),
            json!({"held": held, "peak": peak.max(held)}),
        );
    }
}

struct Watch {
    cuts: Mutex<Cuts>,
}

impl EngineObserver for Watch {
    fn on_event(&self, event: EngineEvent) {
        let mut c = self.cuts.lock().unwrap();
        let seen = |c: &Cuts, s: &str| c.out.contains_key(s);
        match event {
            EngineEvent::ConversionSourceOpened { .. } => c.cut("b_open"),
            EngineEvent::ConversionViewResolved { .. } => c.cut("b_view"),
            EngineEvent::ConversionChunkWritten { .. }
            | EngineEvent::ConversionSpoolSpilled { .. }
                if !seen(&c, "classify") =>
            {
                c.cut("classify")
            }
            EngineEvent::ConversionArtifactWritten { .. } => {
                if !seen(&c, "classify") {
                    c.cut("classify");
                }
                c.cut("write");
            }
            EngineEvent::ConversionPublished => c.cut("report"),
            _ => {}
        }
    }
}

pub fn measure(bytes: &[u8], dest: &Path, unit: SourceUnit) -> Value {
    measure_with(bytes, dest, unit, |conversion| conversion)
}

pub fn measure_with(
    bytes: &[u8],
    dest: &Path,
    unit: SourceUnit,
    configure: impl FnOnce(PvecConversion<'_>) -> PvecConversion<'_>,
) -> Value {
    let mut a = Cuts::new();
    {
        let provider = AcadrustProvider::open(CadSource::Bytes(bytes)).expect("opens");
        a.cut("open");
        let profile = ViewProfile::default_profile();
        let view = profile.apply(&provider).expect("applies the view profile");
        a.cut("view");
        let layout = provider
            .layouts()
            .expect("layouts")
            .into_iter()
            .find(|l| l.kind == LayoutKind::Model)
            .expect("model space");
        let flat = BlockResolver::new(&provider, FlattenBounds::from_profile(&profile))
            .flatten(
                &EntityScope::Layout(layout.id),
                "stages",
                &layout.name,
                &mut NoProvenance,
                &mut LineageStore::new(),
            )
            .expect("flattens");
        a.cut("flatten");
        std::hint::black_box((&view, &flat));
    }
    let watch = Arc::new(Watch {
        cuts: Mutex::new(Cuts::new()),
    });
    let out = configure(PvecConversion::new(CadSource::Bytes(bytes), dest).unit(unit))
        .observer(watch.clone())
        .convert()
        .expect("converts");
    let b = watch.cuts.lock().unwrap().out.clone();
    let mut stages = Map::new();
    for name in STAGES {
        let v = a
            .out
            .get(name)
            .or_else(|| b.get(name))
            .unwrap_or_else(|| panic!("no {name}"));
        stages.insert(name.to_owned(), v.clone());
    }
    let top = stages
        .values()
        .map(|v| v["peak"].as_u64().unwrap())
        .max()
        .unwrap();
    let conversion = ["classify", "write", "report"]
        .iter()
        .map(|name| stages[*name]["peak"].as_u64().unwrap())
        .max()
        .unwrap();
    json!({
        "stages": stages,
        "tracked_peak": top,
        "conversion_peak": conversion,
        "entities": out.report.totals.encountered,
    })
}

pub fn open_only(bytes: &[u8]) -> (u64, u64) {
    let base = pvec_alloc::live();
    let m = pvec_alloc::mark();
    let provider = AcadrustProvider::open(CadSource::Bytes(bytes)).expect("opens");
    let held = pvec_alloc::live().saturating_sub(base);
    let peak = pvec_alloc::since(m).0;
    drop(provider);
    (held, peak.max(held))
}
