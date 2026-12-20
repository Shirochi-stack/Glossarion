**New features**

- **Setup installer.** One small file installs Glossarion for you. Pick PySide6, Flet or Rust, tick the extras you want (manga support, NVIDIA GPU, offline translator), and it downloads only those and opens the app. It installs to your own user folder, so it needs no admin rights. Later you can add or remove extras in Settings, Update Manager, Packages. Download the one for your computer:
  - Windows: `B_Glossarion_Setup_v<ver>.exe`
  - macOS (Apple silicon and Intel): `B_Glossarion_Setup_v<ver>_MAC.dmg`
  - Linux (64-bit): `B_Glossarion_Setup_v<ver>_Linux.AppImage`
- **The folder version updates itself.** `Glossarion_v<ver>.zip` is the PySide6 app Setup installs. Unzipped by hand, it also updates from the Update Manager now and can add the same extras.
- **On macOS and Linux, Setup installs the Flet and Rust apps.** The PySide6 app is still Windows only, so Setup shows it greyed out there. Flet on a Mac needs Apple silicon. On macOS the app goes into your own Applications folder; on Linux it goes into `~/.local/share/Glossarion` with an entry in your applications menu.
- **Your computer may warn when you open the Setup file.** The files are not signed yet. Windows: click "More info", then "Run anyway". macOS: right-click Glossarion Setup, choose Open, then Open again. Linux: make the AppImage executable (`chmod +x`) and run it.
