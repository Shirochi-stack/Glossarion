//! Where the names of the relations diagram stand (`glossarion_core::relations_layout`). The desktop UI
//! measures the names and labels in the font it draws them with, and asks here.

use crate::{err_resp, AppState};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use glossarion_core::relations_layout::{arrange, Size};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct Request {
    /// Every name with its box, the names in the order of the graph.
    names: Vec<(String, Size)>,
    /// The two names of every line (their places in `names`) and its label's size.
    lines: Vec<(usize, usize, Option<Size>)>,
    focus: Option<usize>,
}

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router.route("/api/relations/layout", post(layout_route))
}

async fn layout_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Request>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    // off the async threads: a book with 300 names takes a third of a second
    match tokio::task::spawn_blocking(move || answer(&body)).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, format!("The diagram could not be arranged: {e}")),
    }
}

/// `{positions, spots, capped}`, in the order of the request.
fn answer(body: &Request) -> Result<Value, &'static str> {
    let count = body.names.len();
    let known = body.lines.iter().all(|(a, b, _)| *a < count && *b < count) && body.focus.is_none_or(|i| i < count);
    let mut sizes = body.names.iter().map(|(_, size)| size).chain(body.lines.iter().filter_map(|(.., size)| size.as_ref()));
    if !known || !sizes.all(|(w, h)| (0.0..1e5).contains(w) && (0.0..1e5).contains(h)) {
        return Err("The diagram's names, lines and sizes do not fit together");
    }
    let found = arrange(&body.names, &body.lines, body.focus);
    Ok(json!({"positions": found.positions, "spots": found.spots, "capped": found.labels_capped}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(body: Value) -> Result<Value, &'static str> {
        answer(&serde_json::from_value(body).unwrap())
    }

    #[test]
    fn answers_in_the_order_of_the_request() {
        let names = json!([["mir", [60.0, 35.0]], ["tal", [50.0, 35.0]], ["ora", [55.0, 35.0]]]);
        let found = ask(json!({"names": names, "lines": [[0, 1, [80.0, 20.0]], [1, 2, null]], "focus": 1})).unwrap();
        assert_eq!(found["positions"].as_array().unwrap().len(), 3);
        // the picture is built round the focus: the middle of 900 x 612
        assert_eq!(found["positions"][1], json!([450.0, 306.0]));
        assert!(found["spots"][0].is_number() && found["spots"][1].is_null());
        assert_eq!(found["capped"], false);
    }

    #[test]
    fn refuses_lines_of_names_it_was_not_given() {
        let names = json!([["mir", [60.0, 35.0]]]);
        assert!(ask(json!({"names": names, "lines": [[0, 1, null]], "focus": null})).is_err());
        assert!(ask(json!({"names": names, "lines": [], "focus": 3})).is_err());
        assert!(ask(json!({"names": [["mir", [-1.0, 35.0]]], "lines": [], "focus": null})).is_err());
    }
}
