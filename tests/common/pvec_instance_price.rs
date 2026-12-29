#![allow(dead_code)]

#[derive(Debug, Default, PartialEq)]
pub struct Reads {
    pub placements: u64,
    pub flat_leaves: u64,
    pub prototype_leaves: u64,
    pub transforms: u64,
}

pub fn parse_boxes(csv: &str) -> Vec<[f64; 4]> {
    csv.lines()
        .skip(1)
        .map(|l| {
            let f: Vec<f64> = l
                .split(',')
                .skip(1)
                .map(|v| v.parse().expect("a number"))
                .collect();
            [f[0], f[1], f[2], f[3]]
        })
        .collect()
}

pub fn reads(footprints: &[[f64; 4]], leaves_per_placement: u64, window: [f64; 4]) -> Reads {
    let placements = footprints
        .iter()
        .filter(|f| f[0] < window[2] && f[2] > window[0] && f[1] < window[3] && f[3] > window[1])
        .count() as u64;
    Reads {
        placements,
        flat_leaves: placements * leaves_per_placement,
        prototype_leaves: if placements > 0 {
            leaves_per_placement
        } else {
            0
        },
        transforms: placements * leaves_per_placement,
    }
}

pub fn instanced_bytes(prototype_bytes: u64, placements: u64) -> u64 {
    prototype_bytes + 48 * placements + 16
}
