//! The review's Preview snippets match PySide6 / Flet exactly: `tests/fixtures/name_check_snippets.json`
//! was written by Python's `glossary_name_check.finding_snippets` / `source_snippets` (default widths
//! and limits).
use glossarion_qa::glossary_name_check::{
    finding_snippets, source_snippets, Finding, KIND_VARIANT, PREVIEW_LIMIT, PREVIEW_WIDTH, SOURCE_PREVIEW_LIMIT,
    SOURCE_PREVIEW_WIDTH,
};
use serde_json::Value;

fn triples(v: &Value) -> Vec<[String; 3]> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let p = |i: usize| s[i].as_str().unwrap().to_string();
            [p(0), p(1), p(2)]
        })
        .collect()
}

#[test]
fn preview_snippets_match_the_python_fixture() {
    let text = include_str!("fixtures/name_check_snippets.json");
    let cases: Vec<Value> = serde_json::from_str(text).unwrap();
    assert!(cases.len() >= 8);
    for (i, case) in cases.iter().enumerate() {
        let finding = Finding {
            raw: case["raw"].as_str().unwrap().into(),
            expected: String::new(),
            entry_type: "character".into(),
            kind: KIND_VARIANT,
            variants: case["variants"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect(),
            occurrences: 0,
            origin: String::new(),
            autofix_level: 1,
        };
        let markup = case["markup"].as_str().unwrap();
        let source = case["source"].as_str().unwrap();
        assert_eq!(
            finding_snippets(markup, &finding, PREVIEW_WIDTH, PREVIEW_LIMIT),
            triples(&case["translation"]),
            "case {i}: translation"
        );
        assert_eq!(
            source_snippets(source, &finding, SOURCE_PREVIEW_WIDTH, SOURCE_PREVIEW_LIMIT),
            triples(&case["source_snippets"]),
            "case {i}: source"
        );
    }
}
