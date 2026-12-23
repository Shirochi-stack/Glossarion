//! Where the names stand in the relations diagram, for both apps: `fixtures/relations_layout.json` holds
//! invented pictures and where PySide6 puts everything (`tests/test_relations_layout_parity.py` writes and
//! checks them; it says there what a delicate one is).

use glossarion_core::relations_layout::{arrange, Arrangement, Point, Size};
use serde::Deserialize;

/// Pixels.
const TOLERANCE: f64 = 0.01;

#[derive(Deserialize)]
struct Case {
    name: String,
    focus: Option<usize>,
    /// Another picture with another system's last digits of sin and cos: checked where it was written.
    delicate: bool,
    nodes: Vec<(String, f64, f64)>,
    edges: Vec<(usize, usize, Option<Size>)>,
    expected: Expected,
}

#[derive(Deserialize)]
struct Expected {
    capped: bool,
    positions: Vec<Point>,
    spots: Vec<Option<f64>>,
}

fn arranged(case: &Case) -> Arrangement {
    let names: Vec<(String, Size)> = case.nodes.iter().map(|(id, w, h)| (id.clone(), (*w, *h))).collect();
    arrange(&names, &case.edges, case.focus)
}

fn furthest(found: &Arrangement, expected: &Expected) -> f64 {
    let apart = found.positions.iter().zip(&expected.positions).map(|(p, q)| (p[0] - q[0]).abs().max((p[1] - q[1]).abs()));
    apart.fold(0.0, f64::max)
}

#[test]
fn every_name_and_label_stands_where_pyside6_puts_it() {
    let cases: Vec<Case> = serde_json::from_str(include_str!("fixtures/relations_layout.json")).unwrap();
    assert!(cases.len() > 20);
    let mut wrong = Vec::new();
    for case in cases.iter().filter(|case| cfg!(windows) || !case.delicate) {
        let found = arranged(case);
        let apart = furthest(&found, &case.expected);
        let same_spots = found.spots.len() == case.expected.spots.len()
            && found.spots.iter().zip(&case.expected.spots).all(|(t, wanted)| {
                t.is_some() == wanted.is_some() && (t.unwrap_or(0.0) - wanted.unwrap_or(0.0)).abs() <= 1e-4
            });
        println!("{}: {apart:.2e} px at most", case.name);
        if found.positions.len() != case.expected.positions.len()
            || apart > TOLERANCE
            || !same_spots
            || found.labels_capped != case.expected.capped
        {
            wrong.push(format!("{} (up to {apart} px, labels {same_spots})", case.name));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
