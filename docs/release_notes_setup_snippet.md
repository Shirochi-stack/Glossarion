**New features**

- **Setup installer.** One small file, `B_Glossarion_Setup_v<ver>.exe`, installs Glossarion for you. Pick PySide6, Flet or Rust, tick the extras you want (manga support, NVIDIA GPU, offline translator), and it downloads only those and opens the app. It installs to your own user folder, so it needs no admin rights. Later you can add or remove extras in Settings, Update Manager, Packages.
- **The folder version updates itself.** `Glossarion_v<ver>.zip` is the PySide6 app Setup installs. Unzipped by hand, it also updates from the Update Manager now and can add the same extras.
- **Windows may warn when you open the Setup file.** The file is not signed yet. Click "More info", then "Run anyway".