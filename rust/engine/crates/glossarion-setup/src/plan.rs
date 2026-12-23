//! Screen 3: what each app can add, in the groups and words of the apps' own Packages tab, with sizes,
//! defaults and what a tick implies.
//!
//! * PySide6: `runtime_packages.CATALOG` (`catalog.json`) with the sizes of the release's package manifest.
//! * Rust: `glossarion_translator::packages` (ONNX Runtime, libtorch, models), its own sizes.
//! * Flet: nothing to add here. Its app cannot be started to install a package without opening its window, so
//!   what is not built in is added in the app itself, and the note says where.

use crate::catalog::{python_catalog, Manifest};
use crate::{format_size, AppId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::path::Path;

pub const GROUPS: [(&str, &str); 3] = [("mandatory", "Mandatory"), ("recommended", "Recommended"), ("optional", "Optional")];

/// The note of Flet's packages screen (`sampleApi.ts` has the same words).
pub const FLET_NOTE: &str =
    "There is nothing to add here for Flet. You can add packages such as Video subtitles (ffmpeg) later in the app, \
     in Settings > App updates > Packages.";

/// One download inside a package (Rust packages list theirs; the same file in two packages counts once).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ItemSize {
    pub name: String,
    pub size: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PackageChoice {
    pub id: String,
    pub title: String,
    pub purpose: String,
    /// mandatory / recommended / optional
    pub group: String,
    pub size: u64,
    pub size_text: String,
    /// the size is a catalog estimate, not read from the release
    pub approx: bool,
    pub ticked: bool,
    pub locked: bool,
    #[serde(default)]
    pub needs_any: Vec<String>,
    #[serde(default)]
    pub replaces: Vec<String>,
    #[serde(default)]
    pub items: Vec<ItemSize>,
    /// Already on this computer with nothing left to download (Rust: the data folder holds it; Change
    /// packages: installed now). Shown as "Installed", never with a size.
    #[serde(default)]
    pub installed: bool,
    /// "NVIDIA GeForce RTX 4070" on the GPU package when the card was found
    #[serde(default)]
    pub note: String,
    /// Another build of that package (`gpu` of `pytorch`): the screen shows the two as one entry with a
    /// CPU / GPU choice, the base package chosen by default.
    #[serde(default)]
    pub variant_of: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PackageList {
    pub app: AppId,
    pub app_size: u64,
    pub packages: Vec<PackageChoice>,
    /// `[id, title]` in display order
    pub groups: Vec<(String, String)>,
    pub gpu_name: Option<String>,
    /// Shown instead of a list when the app has nothing to add (Flet)
    pub note: String,
}

fn groups() -> Vec<(String, String)> {
    GROUPS.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
}

fn app_choice(app: AppId, app_size: u64) -> PackageChoice {
    PackageChoice {
        id: "app".into(),
        title: "Glossarion".into(),
        purpose: format!("The app itself ({}).", app.title()),
        group: "mandatory".into(),
        size: app_size,
        size_text: format_size(app_size),
        approx: false,
        ticked: true,
        locked: true,
        needs_any: vec![],
        replaces: vec![],
        items: vec![],
        installed: false,
        note: String::new(),
        variant_of: String::new(),
    }
}

/// Default ticks: Recommended, a variant only when it is what this computer already has (then not its base).
fn default_ticks(packages: &mut [PackageChoice]) {
    for p in packages.iter_mut().filter(|p| !p.locked) {
        p.ticked = if p.variant_of.is_empty() { p.group == "recommended" } else { p.installed };
    }
    let chosen_variants: Vec<String> = packages.iter().filter(|p| p.ticked && !p.variant_of.is_empty()).map(|p| p.variant_of.clone()).collect();
    for p in packages.iter_mut().filter(|p| chosen_variants.contains(&p.id)) {
        p.ticked = false;
    }
}

/// The NVIDIA card's name from the driver, `None` without one.
pub fn gpu_name() -> Option<String> {
    glossarion_translator::compute::nvidia_gpu_name()
}

/// PySide6: the catalog's packages that exist for Windows and are in the manifest (the local voice and
/// ffmpeg are downloaded by the app itself and are listed with their catalog estimate).
pub fn pyside_list(app_size: u64, manifest: &Manifest, gpu: Option<&str>) -> PackageList {
    let mut packages = vec![app_choice(AppId::Pyside6, app_size)];
    for e in python_catalog() {
        if e.id == "app" || !e.platforms.iter().any(|p| p == "windows") {
            continue;
        }
        let (size, approx) = match manifest.sizes.get(&e.id) {
            Some(s) => (*s, false),
            None if !e.delegate.is_empty() => (e.approx_size, true),
            None => continue,
        };
        packages.push(PackageChoice {
            ticked: false,
            group: e.group.clone(),
            size,
            size_text: format_size(size),
            approx,
            locked: false,
            note: if e.id == "gpu" { gpu.unwrap_or("").to_string() } else { String::new() },
            variant_of: e.variant_of,
            id: e.id,
            title: e.title,
            purpose: e.purpose,
            needs_any: e.needs_any,
            replaces: e.replaces,
            items: vec![],
            installed: false,
        });
    }
    default_ticks(&mut packages);
    PackageList { app: AppId::Pyside6, app_size, packages, groups: groups(), gpu_name: gpu.map(String::from), note: String::new() }
}

/// Flet: nothing to choose here; the note says what is added in the app itself.
pub fn flet_list(app_size: u64) -> PackageList {
    PackageList {
        app: AppId::Flet,
        app_size,
        packages: vec![app_choice(AppId::Flet, app_size)],
        groups: groups(),
        gpu_name: None,
        note: FLET_NOTE.into(),
    }
}

/// Rust: the engine's own packages (`packages.rs`), as they would download into `data_dir`.
pub fn rust_list(app_size: u64, data_dir: &Path) -> PackageList {
    use glossarion_translator::packages;
    let settings = default_manga_settings();
    let gpu = gpu_name();
    let mut list = vec![app_choice(AppId::Rust, app_size)];
    for def in packages::CATALOG.iter().filter(|d| d.id != "app") {
        let Ok(st) = packages::status(data_dir, &settings, def.id) else { continue };
        if st.state == packages::STATE_UNAVAILABLE {
            continue;
        }
        let items: Vec<ItemSize> =
            st.items.iter().filter(|i| !i.installed && i.size > 0).map(|i| ItemSize { name: i.name.clone(), size: i.size }).collect();
        let size: u64 = items.iter().map(|i| i.size).sum();
        // already in the data folder (the Rust app downloaded it): "Installed", not "0 B"; part of it there:
        // only what is left counts
        let installed = st.state == packages::STATE_INSTALLED && st.included_in.is_none();
        list.push(PackageChoice {
            id: st.id,
            title: st.title,
            purpose: st.purpose,
            ticked: false,
            group: st.group,
            size,
            size_text: if installed { String::new() } else { format_size(size) },
            approx: false,
            locked: false,
            needs_any: vec![],
            replaces: if def.id == "gpu" { vec!["pytorch".into()] } else { vec![] },
            items,
            installed,
            note: if def.id == "gpu" { gpu.clone().unwrap_or_default() } else { String::new() },
            variant_of: st.variant_of.unwrap_or_default(),
        });
    }
    default_ticks(&mut list);
    PackageList { app: AppId::Rust, app_size, packages: list, groups: groups(), gpu_name: gpu, note: String::new() }
}

/// The engine's default manga settings (the installer has no config of its own).
pub fn default_manga_settings() -> glossarion_translator::manga_settings::MangaSettings {
    use glossarion_core::{config::ConfigStore, db::Db};
    glossarion_translator::manga_settings::MangaSettings::load(&ConfigStore::new(Db::open_in_memory().expect("in-memory db")))
}

/// Change packages: the installed ones are ticked and marked, the rest unticked.
pub fn mark_installed(list: &mut PackageList, installed: &[String]) {
    for p in list.packages.iter_mut().filter(|p| !p.locked) {
        p.installed = installed.contains(&p.id);
        p.ticked = p.installed;
        if p.installed {
            p.size_text.clear();
        }
    }
}

/// What a set of ticks really installs.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Resolution {
    /// The ids to install (the app excluded), in install order
    pub ids: Vec<String>,
    /// Plain sentences about what was added or left out
    pub notes: Vec<String>,
    /// Bytes to download including the app
    pub total: u64,
    pub total_text: String,
}

/// Apply the catalog's rules to `chosen`: a package that needs PyTorch brings PyTorch (CPU) with it unless
/// PyTorch (GPU) is chosen; PyTorch (GPU) replaces PyTorch (CPU). The total counts every file once
/// and, for the app + packages, includes the app's own download.
pub fn resolve_selection(list: &PackageList, chosen: &[String]) -> Resolution {
    let by_id = |id: &str| list.packages.iter().find(|p| p.id == id);
    let title = |id: &str| by_id(id).map(|p| p.title.clone()).unwrap_or_else(|| id.to_string());
    let mut ids: Vec<String> = Vec::new();
    for c in chosen {
        if c != "app" && by_id(c).is_some() && !ids.contains(c) {
            ids.push(c.clone());
        }
    }
    let mut notes = Vec::new();
    // replaced packages go
    for p in &list.packages {
        if ids.contains(&p.id) {
            for r in &p.replaces {
                if ids.contains(r) {
                    ids.retain(|i| i != r);
                    notes.push(format!("{} replaces {}, so {} is left out.", p.title, title(r), title(r)));
                }
            }
        }
    }
    // needs_any: bring the first one the app offers
    let snapshot = ids.clone();
    for id in &snapshot {
        let Some(p) = by_id(id) else { continue };
        if !p.needs_any.is_empty() && !p.needs_any.iter().any(|n| ids.contains(n)) {
            if let Some(n) = p.needs_any.iter().find(|n| by_id(n).is_some()) {
                notes.push(format!("{} needs {}, which is added.", p.title, title(n)));
                ids.push(n.clone());
            }
        }
    }
    // install order: the catalog's (GPU before manga, so the models use the GPU runtime)
    let order = |id: &String| match id.as_str() {
        "gpu" => 0,
        "pytorch" => 1,
        "manga" => 2,
        _ => 3,
    };
    ids.sort_by_key(order);
    let chosen_choices: Vec<&PackageChoice> = ids.iter().filter_map(|i| by_id(i)).collect();
    let has_gpu = ids.iter().any(|i| i == "gpu");
    let mut total = list.app_size;
    let mut seen: HashSet<String> = HashSet::new();
    let mut with_items = BTreeSet::new();
    for p in &chosen_choices {
        if p.items.is_empty() {
            total += p.size;
        } else {
            with_items.insert(p.id.clone());
            for it in &p.items {
                // the CPU ONNX Runtime is not downloaded when the GPU build is
                let cpu_ort = it.name.starts_with("ONNX Runtime") && !it.name.contains("(GPU)");
                if has_gpu && cpu_ort {
                    continue;
                }
                if seen.insert(it.name.clone()) {
                    total += it.size;
                }
            }
        }
    }
    Resolution { ids, notes, total, total_text: format_size(total) }
}

/// Change packages: the same rules, but the app and the packages already installed are not downloaded again.
pub fn resolve_change(list: &PackageList, chosen: &[String], installed: &[String]) -> Resolution {
    let mut list = list.clone();
    list.app_size = 0;
    for p in list.packages.iter_mut().filter(|p| installed.contains(&p.id)) {
        p.size = 0;
        p.items.clear();
    }
    resolve_selection(&list, chosen)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest() -> Manifest {
        let mut m = Manifest::default();
        for (id, mb) in [("manga", 78u64), ("gpu", 2041), ("pytorch", 175), ("huggingface", 32), ("qa_truncation", 35), ("argos", 59)] {
            m.sizes.insert(id.into(), mb << 20);
        }
        m
    }

    #[test]
    fn pyside_groups_and_defaults() {
        let l = pyside_list(134 << 20, &manifest(), None);
        let g = |id: &str| l.packages.iter().find(|p| p.id == id).unwrap();
        assert_eq!(l.packages[0].id, "app");
        assert!(l.packages[0].locked && l.packages[0].ticked);
        assert_eq!((g("manga").group.as_str(), g("manga").ticked), ("recommended", true));
        // one PyTorch entry in Recommended: CPU ticked, the GPU build its unticked choice
        assert_eq!((g("pytorch").group.as_str(), g("pytorch").ticked), ("recommended", true));
        assert_eq!((g("gpu").group.as_str(), g("gpu").ticked, g("gpu").variant_of.as_str()), ("recommended", false, "pytorch"));
        assert_eq!(g("gpu").title, "PyTorch (GPU)");
        assert!(!g("argos").ticked);
        // the words are the catalog's
        assert_eq!(g("manga").title, "Manga translation");
        assert!(g("manga").purpose.starts_with("OCR, bubble detection"));
        assert_eq!(g("manga").size, 78 << 20);
        assert_eq!(g("manga").size_text, "78 MB");
        // the voice is not in the manifest: catalog estimate
        assert!(g("local_voice").approx);
        assert!(g("ffmpeg").approx && !g("ffmpeg").ticked);
        assert!(!g("manga").approx);
    }

    #[test]
    fn an_nvidia_card_names_the_card_but_cpu_stays_the_default() {
        let l = pyside_list(1, &manifest(), Some("NVIDIA GeForce RTX 4070"));
        let gpu = l.packages.iter().find(|p| p.id == "gpu").unwrap();
        assert_eq!((gpu.group.as_str(), gpu.ticked), ("recommended", false));
        assert_eq!(gpu.note, "NVIDIA GeForce RTX 4070");
        assert_eq!(l.gpu_name.as_deref(), Some("NVIDIA GeForce RTX 4070"));
        assert!(l.packages.iter().find(|p| p.id == "pytorch").unwrap().ticked);
    }

    #[test]
    fn what_this_computer_has_is_installed_not_zero_bytes() {
        let choice = |id: &str, variant_of: &str, installed: bool| PackageChoice {
            id: id.into(),
            title: id.into(),
            purpose: String::new(),
            group: "recommended".into(),
            size: 0,
            size_text: String::new(),
            approx: false,
            ticked: false,
            locked: false,
            needs_any: vec![],
            replaces: vec![],
            items: vec![],
            installed,
            note: String::new(),
            variant_of: variant_of.into(),
        };
        // the GPU build is here: it is the ticked choice, not the CPU one
        let mut p = vec![choice("manga", "", true), choice("pytorch", "", false), choice("gpu", "pytorch", true)];
        default_ticks(&mut p);
        assert_eq!(p.iter().map(|c| c.ticked).collect::<Vec<_>>(), [true, false, true]);
        // nothing here: CPU
        let mut p = vec![choice("pytorch", "", false), choice("gpu", "pytorch", false)];
        default_ticks(&mut p);
        assert_eq!(p.iter().map(|c| c.ticked).collect::<Vec<_>>(), [true, false]);
        // Change packages: an installed package shows no size
        let mut l = pyside_list(1, &manifest(), None);
        mark_installed(&mut l, &["manga".to_string()]);
        let manga = l.packages.iter().find(|p| p.id == "manga").unwrap();
        assert!(manga.installed && manga.size_text.is_empty());
    }

    #[test]
    fn a_rust_package_already_in_the_data_folder_is_installed() {
        use glossarion_translator::{compute::Device, torch_deps, torch_runner};
        let tmp = tempfile::tempdir().unwrap();
        let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
        let Some(cpu) = torch_deps::torch_asset_for(os, arch, Device::Cpu) else { return };
        let before = rust_list(1, tmp.path());
        let pt = before.packages.iter().find(|p| p.id == "pytorch").unwrap();
        assert!(!pt.installed && pt.size > 0 && !pt.size_text.is_empty() && pt.ticked);
        // the Rust app already downloaded CPU libtorch and its runner into the data folder
        let dir = torch_deps::asset_dir(tmp.path(), cpu);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("installed.json"), b"{}").unwrap();
        std::fs::write(dir.join(torch_deps::core_library(cpu.os)), b"core").unwrap();
        if let Some(shim) = torch_runner::shim_for(cpu.os, cpu.arch) {
            std::fs::write(dir.join(shim.file), vec![0u8; shim.size as usize]).unwrap();
        }
        let after = rust_list(1, tmp.path());
        let pt = after.packages.iter().find(|p| p.id == "pytorch").unwrap();
        assert!(pt.installed && pt.ticked, "{pt:?}");
        assert_eq!((pt.size, pt.size_text.as_str()), (0, ""));
        // nothing is fetched for it
        let r = resolve_selection(&after, &["pytorch".to_string()]);
        assert_eq!(r.total, 1);
    }

    #[test]
    fn packages_missing_from_the_manifest_are_not_offered() {
        let mut m = manifest();
        m.sizes.remove("argos");
        let l = pyside_list(1, &m, None);
        assert!(l.packages.iter().all(|p| p.id != "argos"));
    }

    #[test]
    fn flet_has_nothing_to_add_here_and_says_where_packages_are() {
        let l = flet_list(100 << 20);
        assert_eq!(l.packages.len(), 1);
        assert!(l.note.contains("Video subtitles (ffmpeg)") && l.note.contains("Settings > App updates > Packages"));
    }

    #[test]
    fn the_rust_list_is_the_engines_packages_with_the_apps_words() {
        let tmp = tempfile::tempdir().unwrap();
        let l = rust_list(10 << 20, tmp.path());
        let ids: Vec<&str> = l.packages.iter().map(|p| p.id.as_str()).collect();
        // no Hugging Face / Argos in Rust (the engine marks them unavailable)
        assert!(!ids.contains(&"huggingface") && !ids.contains(&"argos"), "{ids:?}");
        assert_eq!(ids[0], "app");
        let manga = l.packages.iter().find(|p| p.id == "manga").unwrap();
        assert_eq!(manga.title, "Manga translation");
        assert!(manga.purpose.starts_with("OCR, bubble detection"));
        assert!(manga.ticked);
        if cfg!(all(windows, target_arch = "x86_64")) {
            // ONNX Runtime and the models, each with a size
            assert!(manga.size > 0 && manga.items.iter().any(|i| i.name.starts_with("ONNX Runtime")));
            let gpu = l.packages.iter().find(|p| p.id == "gpu").unwrap();
            assert_eq!(gpu.replaces, ["pytorch"]);
            assert!(gpu.size > manga.size);
        }
    }

    #[test]
    fn selection_rules() {
        let l = pyside_list(100 << 20, &manifest(), None);
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // manga alone
        let r = resolve_selection(&l, &ids(&["manga"]));
        assert_eq!(r.ids, ["manga"]);
        assert_eq!(r.total, (100 + 78) << 20);
        // a package that needs PyTorch brings it
        let r = resolve_selection(&l, &ids(&["argos"]));
        assert_eq!(r.ids, ["pytorch", "argos"]);
        assert!(r.notes[0].contains("needs PyTorch (CPU)"));
        assert_eq!(r.total, (100 + 175 + 59) << 20);
        // PyTorch (GPU) replaces PyTorch (CPU) and serves what needs it
        let r = resolve_selection(&l, &ids(&["argos", "pytorch", "gpu", "manga"]));
        assert_eq!(r.ids, ["gpu", "manga", "argos"]);
        assert!(r.notes.iter().any(|n| n.contains("replaces PyTorch (CPU)")));
        assert_eq!(r.total, (100 + 2041 + 78 + 59) << 20);
        // unknown ids and the app are ignored
        assert_eq!(resolve_selection(&l, &ids(&["app", "nope"])).ids, Vec::<String>::new());
    }

    #[test]
    fn change_packages_does_not_count_the_app_or_what_is_installed() {
        let l = pyside_list(100 << 20, &manifest(), None);
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // manga is there; adding argos brings PyTorch (CPU): only those two are downloaded
        let r = resolve_change(&l, &ids(&["manga", "argos"]), &ids(&["manga"]));
        assert_eq!(r.ids, ["pytorch", "manga", "argos"]);
        assert_eq!(r.total, (175 + 59) << 20);
        // nothing new: nothing to download
        assert_eq!(resolve_change(&l, &ids(&["manga"]), &ids(&["manga"])).total, 0);
    }
    #[test]
    fn rust_items_count_once_and_the_cpu_runtime_goes_with_the_gpu_build() {
        let item = |n: &str, mb: u64| ItemSize { name: n.into(), size: mb << 20 };
        let pkg = |id: &str, items: Vec<ItemSize>, replaces: Vec<&str>| PackageChoice {
            id: id.into(),
            title: id.into(),
            purpose: String::new(),
            group: "optional".into(),
            size: items.iter().map(|i| i.size).sum(),
            size_text: String::new(),
            approx: false,
            ticked: false,
            locked: false,
            needs_any: vec![],
            replaces: replaces.into_iter().map(String::from).collect(),
            items,
            installed: false,
            note: String::new(),
            variant_of: String::new(),
        };
        let l = PackageList {
            app: AppId::Rust,
            app_size: 10 << 20,
            packages: vec![
                app_choice(AppId::Rust, 10 << 20),
                pkg("manga", vec![item("ONNX Runtime 1.22.0", 20), item("model", 100)], vec![]),
                pkg("qa_truncation", vec![item("minilm", 5), item("ONNX Runtime 1.22.0", 20)], vec![]),
                pkg("gpu", vec![item("ONNX Runtime 1.22.0 (GPU)", 300), item("libtorch", 1000)], vec!["pytorch"]),
                pkg("pytorch", vec![item("libtorch cpu", 200)], vec![]),
            ],
            groups: groups(),
            gpu_name: None,
            note: String::new(),
        };
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let r = resolve_selection(&l, &ids(&["qa_truncation", "manga"]));
        assert_eq!(r.total, (10 + 5 + 20 + 100) << 20); // one ONNX Runtime
        let r = resolve_selection(&l, &ids(&["manga", "gpu", "pytorch"]));
        assert_eq!(r.ids, ["gpu", "manga"]);
        assert_eq!(r.total, (10 + 300 + 1000 + 100) << 20); // CPU runtime not fetched, no CPU libtorch
    }
}
