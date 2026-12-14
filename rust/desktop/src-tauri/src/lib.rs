//! Tauri shell: sidecar lifecycle, platform-appropriate window styling, macOS vibrancy/menu,
//! tray status, safe folder reveal, and logical window geometry persistence.

mod console;
mod sidecar;
mod updater;

use serde::{Deserialize, Serialize};
use sidecar::{Connection, SidecarState};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

struct MinimizeToTray(Arc<AtomicBool>);
use tauri::{
    menu::{Menu, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    LogicalSize, Manager, RunEvent, WindowEvent,
};
#[cfg(target_os = "macos")]
use tauri::{menu::Submenu, Emitter};

/// Window, tray and menu name (matches productName in tauri.conf.json).
const APP_TITLE: &str = "Glossarion Rust (experimental)";
#[cfg(not(target_os = "linux"))]
use tauri::{WebviewUrl, WebviewWindowBuilder};

#[derive(Serialize, Deserialize)]
struct WindowGeom {
    width: f64,
    height: f64,
    maximized: bool,
}

fn geom_path(app: &tauri::AppHandle) -> Option<PathBuf> {
    app.path().app_data_dir().ok().map(|d| d.join("window-state.json"))
}

fn save_geom(win: &tauri::WebviewWindow) {
    let Some(path) = geom_path(win.app_handle()) else { return };
    let Ok(size) = win.inner_size() else { return };
    let scale = win.scale_factor().unwrap_or(1.0).max(0.5);
    let width = (size.width as f64) / scale;
    let height = (size.height as f64) / scale;
    let maximized = win.is_maximized().unwrap_or(false);
    if !(900.0..=3840.0).contains(&width) || !(580.0..=2160.0).contains(&height) {
        return;
    }
    let geom = WindowGeom { width, height, maximized };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string(&geom) {
        let _ = std::fs::write(path, json);
    }
}

fn restore_geom(win: &tauri::WebviewWindow) {
    let Some(path) = geom_path(win.app_handle()) else { return };
    let Ok(raw) = std::fs::read_to_string(path) else { return };
    let Ok(geom) = serde_json::from_str::<WindowGeom>(&raw) else { return };
    if (960.0..=3200.0).contains(&geom.width) && (620.0..=2000.0).contains(&geom.height) {
        let _ = win.set_size(LogicalSize::new(geom.width, geom.height));
    }
    if geom.maximized {
        let _ = win.maximize();
    }
}

#[tauri::command]
async fn get_sidecar_connection(state: tauri::State<'_, SidecarState>) -> Result<Connection, String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || state.wait_ready(std::time::Duration::from_secs(90)))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn toggle_floating_pill(app: tauri::AppHandle, show: Option<bool>) -> Result<bool, String> {
    // On Linux GTK/Wayland, borderless transparent mini-windows render inconsistently;
    // return false so the frontend uses its crisp in-app floating progress dock instead.
    #[cfg(target_os = "linux")]
    {
        let _ = (app, show);
        return Ok(false);
    }
    #[cfg(not(target_os = "linux"))]
    {
        if let Some(win) = app.get_webview_window("pill") {
            let visible = win.is_visible().unwrap_or(false);
            let next = show.unwrap_or(!visible);
            if next {
                let _ = win.show();
                let _ = win.set_focus();
            } else {
                let _ = win.hide();
            }
            return Ok(next);
        }
        if show == Some(false) {
            return Ok(false);
        }
        WebviewWindowBuilder::new(&app, "pill", WebviewUrl::App("index.html?pill=1".into()))
            .title("Glossarion Rust Progress")
            .inner_size(380.0, 56.0)
            .resizable(false)
            .decorations(false)
            .transparent(true)
            .always_on_top(true)
            .skip_taskbar(true)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(true)
    }
}

#[tauri::command]
fn update_tray_status(app: tauri::AppHandle, text: String) {
    if let Some(tray) = app.tray_by_id("main-tray") {
        let _ = tray.set_tooltip(Some(text.clone()));
        #[cfg(target_os = "macos")]
        let _ = tray.set_title(Some(text));
    }
}

#[tauri::command]
fn reveal_path(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    if !target.exists() {
        return Err("Path does not exist".into());
    }
    let dir = if target.is_dir() { target } else { target.parent().unwrap_or(&target).to_path_buf() };
    #[cfg(target_os = "macos")]
    let status = Command::new("open").arg(&dir).spawn();
    #[cfg(target_os = "windows")]
    let status = Command::new("explorer").arg(&dir).spawn();
    #[cfg(target_os = "linux")]
    let status = Command::new("xdg-open").arg(&dir).spawn();
    status.map(|_| ()).map_err(|e| e.to_string())
}

/// Extensions `open_file` never hands to the OS: programs, scripts, installers, shortcuts and
/// app bundles would run instead of opening.
const BLOCKED_OPEN_EXTENSIONS: &[&str] = &[
    "exe", "com", "bat", "cmd", "ps1", "psm1", "psd1", "vbs", "vbe", "js", "jse", "wsf", "wsh", "msi",
    "msp", "msix", "msixbundle", "appx", "appxbundle", "scr", "pif", "cpl", "hta", "lnk", "url",
    "reg", "inf", "scf", "jar", "sh", "bash", "zsh", "csh", "ksh", "fish", "command", "tool", "app",
    "pkg", "dmg", "appimage", "deb", "rpm", "run", "bin", "desktop", "py", "pyw", "pl", "rb", "php",
    "dll", "so", "dylib", "sys", "drv", "workflow", "action", "scpt", "applescript",
];

fn is_blocked_open_target(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| BLOCKED_OPEN_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Open an existing document or folder with its default app (reports, EPUBs, output folders).
/// Never a program or script, and never through a shell (`cmd /C start` split paths on `&`).
#[tauri::command]
fn open_file(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    if !target.is_absolute() {
        return Err("Only absolute paths can be opened".into());
    }
    let meta = std::fs::metadata(&target).map_err(|_| "File does not exist".to_string())?;
    if !(meta.is_file() || meta.is_dir()) {
        return Err("Only files and folders can be opened".into());
    }
    // Check the link target too: a harmless name may point at a program.
    let resolved = std::fs::canonicalize(&target).unwrap_or_else(|_| target.clone());
    if is_blocked_open_target(&target) || is_blocked_open_target(&resolved) {
        return Err("Glossarion Rust does not open programs or scripts".into());
    }
    tauri_plugin_opener::open_path(&target, None::<&str>).map_err(|e| e.to_string())
}

/// "Show CMD" (`show_cmd`): open or hide the console window and the log echo into it.
#[tauri::command]
fn set_show_cmd(enabled: bool) -> bool {
    console::apply(enabled)
}

#[tauri::command]
fn set_minimize_to_tray(state: tauri::State<'_, MinimizeToTray>, enabled: bool) {
    state.0.store(enabled, Ordering::SeqCst);
}

fn apply_platform_chrome(window: &tauri::WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use tauri::TitleBarStyle;
        use window_vibrancy::{apply_vibrancy as mac_vibrancy, NSVisualEffectMaterial};
        let _ = window.set_title_bar_style(TitleBarStyle::Overlay);
        let _ = mac_vibrancy(window, NSVisualEffectMaterial::Sidebar, None, None);
    }
    #[cfg(target_os = "windows")]
    {
        use window_vibrancy::apply_mica;
        let _ = apply_mica(window, None);
    }
    #[cfg(target_os = "linux")]
    let _ = window;
}

/// On Linux Wayland, compositors resolve the panel/titlebar icon via `<app_id>.desktop`
/// rather than `set_icon()`. Register user-local XDG entries with the embedded Halgakos chibi
/// icon so Wayland shows the chibi instead of the generic Wayland "W" icon.
#[cfg(target_os = "linux")]
fn ensure_linux_wayland_icon() {
    const CHIBI_PNG: &[u8] = include_bytes!("../icons/128x128@2x.png");
    let data_home = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    let Some(base) = data_home else { return };

    let icon_dir = base.join("icons/hicolor/256x256/apps");
    let apps_dir = base.join("applications");
    if std::fs::create_dir_all(&icon_dir).is_err() || std::fs::create_dir_all(&apps_dir).is_err() {
        return;
    }

    let icon_path = icon_dir.join("glossarion-rust.png");
    if std::fs::read(&icon_path).map(|b| b != CHIBI_PNG).unwrap_or(true) {
        let _ = std::fs::write(&icon_path, CHIBI_PNG);
    }
    let alt_icon_path = icon_dir.join("io.glossarion.rust.png");
    if std::fs::read(&alt_icon_path).map(|b| b != CHIBI_PNG).unwrap_or(true) {
        let _ = std::fs::write(&alt_icon_path, CHIBI_PNG);
    }

    let exe = std::env::current_exe()
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "glossarion-rust".to_string());
    let icon_str = icon_path.to_string_lossy();

    for app_id in ["glossarion-rust", "io.glossarion.rust"] {
        let desktop_file = apps_dir.join(format!("{app_id}.desktop"));
        let entry = format!(
            "[Desktop Entry]\nType=Application\nName=Glossarion Rust\nExec=\"{exe}\"\nIcon={icon_str}\nStartupWMClass={app_id}\nNoDisplay=true\n"
        );
        if std::fs::read_to_string(&desktop_file).map(|s| s != entry).unwrap_or(true) {
            let _ = std::fs::write(desktop_file, entry);
        }
    }
}

#[cfg(target_os = "macos")]
fn build_macos_menu(app: &tauri::AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let settings = MenuItem::with_id(app, "open_settings", "Settings…", true, Some("CmdOrCtrl+,"))?;
    let palette = MenuItem::with_id(app, "command_palette", "Command Palette…", true, Some("CmdOrCtrl+K"))?;
    let run_tx = MenuItem::with_id(app, "run_translation", "Run Translation", true, Some("CmdOrCtrl+Enter"))?;

    let app_menu = Submenu::with_items(
        app,
        "Glossarion Rust",
        true,
        &[
            &PredefinedMenuItem::about(app, None, None)?,
            &PredefinedMenuItem::separator(app)?,
            &settings,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::hide(app, None)?,
            &PredefinedMenuItem::quit(app, None)?,
        ],
    )?;
    let edit_menu = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
        ],
    )?;
    let actions_menu = Submenu::with_items(app, "Translation", true, &[&run_tx, &palette])?;
    Menu::with_items(app, &[&app_menu, &edit_menu, &actions_menu])
}

pub fn run() {
    let state = SidecarState::default();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .manage(state)
        .manage(updater::UpdaterState::default())
        .setup(|app| {
            #[cfg(target_os = "linux")]
            ensure_linux_wayland_icon();

            // The app's own data folder (identifier io.glossarion.rust), never ~/.glossarion.
            let data_dir = app.path().app_data_dir()?;
            let state = app.state::<SidecarState>().inner().clone();
            std::thread::spawn(move || state.start(data_dir));
            std::thread::spawn(updater::cleanup_previous_update);
            if let Some(win) = app.get_webview_window("main") {
                let version = app.package_info().version.to_string();
                let _ = win.set_title(&format!("{APP_TITLE} {version}"));
            }

            let tray_flag = Arc::new(AtomicBool::new(false));
            app.manage(MinimizeToTray(tray_flag.clone()));

            if let Some(win) = app.get_webview_window("main") {
                if let Some(icon) = app.default_window_icon() {
                    let _ = win.set_icon(icon.clone());
                }
                apply_platform_chrome(&win);
                restore_geom(&win);
                let win_clone = win.clone();
                let tray_flag_ev = tray_flag.clone();
                win.on_window_event(move |event| match event {
                    WindowEvent::Resized(_) => {
                        save_geom(&win_clone);
                    }
                    WindowEvent::CloseRequested { api, .. } => {
                        save_geom(&win_clone);
                        if tray_flag_ev.load(Ordering::SeqCst) {
                            api.prevent_close();
                            let _ = win_clone.hide();
                        }
                    }
                    _ => {}
                });
            }

            // Only attach a global OS menu bar on macOS; on Linux GTK it adds an unwanted top bar.
            #[cfg(target_os = "macos")]
            {
                if let Ok(menu) = build_macos_menu(app.handle()) {
                    let _ = app.set_menu(menu);
                }
                app.on_menu_event(|app, event| {
                    let _ = app.emit("gl-menu-action", event.id().as_ref());
                });
            }

            let show_item = MenuItem::with_id(app, "tray_show", "Show Glossarion Rust", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "tray_quit", "Quit", true, None::<&str>)?;
            let tray_menu = Menu::with_items(app, &[&show_item, &PredefinedMenuItem::separator(app)?, &quit_item])?;

            let mut tray_builder = TrayIconBuilder::with_id("main-tray")
                .menu(&tray_menu)
                .tooltip(APP_TITLE)
                .on_menu_event(|app, event| match event.id().as_ref() {
                    "tray_show" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                    "tray_quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                        if let Some(w) = tray.app_handle().get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                });
            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _ = tray_builder.build(app);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_sidecar_connection,
            toggle_floating_pill,
            update_tray_status,
            reveal_path,
            open_file,
            set_minimize_to_tray,
            set_show_cmd,
            updater::app_info,
            updater::check_for_updates,
            updater::download_update,
            updater::install_update,
            updater::restart_after_update,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Glossarion Rust");

    app.run(|handle, event| match event {
        RunEvent::Exit => handle.state::<SidecarState>().kill(),
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { has_visible_windows, .. } => {
            if !has_visible_windows {
                if let Some(w) = handle.get_webview_window("main") {
                    let _ = w.show();
                    let _ = w.set_focus();
                }
            }
        }
        _ => {}
    });
}
