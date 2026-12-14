#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    // A PDF import starts this exe again as a worker (it exits here); a panic on a malformed PDF then
    // ends only the worker, never the app (the release profile aborts on panic).
    glossarion_server::run_pdf_worker_if_requested();
    glossarion_desktop_lib::run()
}
