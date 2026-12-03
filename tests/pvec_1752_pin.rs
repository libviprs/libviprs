//! Issue 1752 (D1.3): the pinned pvec carries the two component streams of libviprs/pvec#324 and the calibration
//! extension of #322, so wipeouts, links and GEODATA can be written. Written before the pin moved, so it starts red.
#![cfg(feature = "pvec-write")]

use pvec_capabilities::{Class, FORMAT_VERSION, Registry, Requirement, Version, ids};
use pvec_components::{BackgroundFillStream, Calibration, EntityLink, EntityLinkStream};
use pvec_entity::EntityId;

#[test]
fn the_pinned_registry_lists_background_fill_and_entity_link() {
    let r = Registry::v1();
    for (id, name) in [(27, "background_fill"), (28, "entity_link")] {
        let c = r
            .get(pvec_capabilities::CapabilityId::new(id))
            .unwrap_or_else(|| panic!("{id} is not registered"));
        assert_eq!(c.name, name);
        assert_eq!(
            (c.class, c.requirement),
            (Class::Component, Requirement::Optional)
        );
    }
    assert_eq!(
        (ids::BACKGROUND_FILL.get(), ids::ENTITY_LINK.get()),
        (27, 28)
    );
}

#[test]
fn the_pinned_format_version_is_1_4_0() {
    assert_eq!(FORMAT_VERSION, Version::new(1, 4, 0));
}

#[test]
fn a_link_and_a_background_fill_round_trip_through_the_pinned_codec() {
    let links = EntityLinkStream {
        links: vec![EntityLink {
            entity: EntityId::new(3).unwrap(),
            uri: "http://www.example.com".into(),
            description: String::new(),
        }],
    };
    assert_eq!(
        EntityLinkStream::decode(&links.encode().unwrap()).unwrap(),
        links
    );
    assert!(links.into_stream(&Registry::v1()).is_ok());
    let fills = BackgroundFillStream {
        hatches: vec![0, 2],
    };
    assert_eq!(
        BackgroundFillStream::decode(&fills.encode().unwrap()).unwrap(),
        fills
    );
}

#[test]
fn the_pinned_calibration_carries_the_322_extension() {
    let c = Calibration {
        scale: None,
        georeference: None,
        external_id: String::new(),
        ext: None,
    };
    assert_eq!(c.records(), 0);
}
