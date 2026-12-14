//! "Show CMD" (`show_cmd`, Settings > Payloads & Debug), like Glossarion's `console_window.py`: the
//! Windows release build has no console (`windows_subsystem = "windows"`); with the setting on it
//! opens one at runtime and the engine echoes the run log into it. Once opened the console is only
//! hidden and shown again. Its Close button is removed (closing a console ends the app) and Ctrl+C
//! is ignored. Debug builds keep the terminal they were started from.

/// Show or hide the console; returns whether it is shown.
pub fn apply(show: bool) -> bool {
    glossarion_server::set_console_echo(show);
    platform::apply(show)
}

#[cfg(all(windows, not(debug_assertions)))]
mod platform {
    use std::sync::Mutex;

    const SW_HIDE: i32 = 0;
    const SW_SHOWNOACTIVATE: i32 = 4;
    const SC_CLOSE: u32 = 0xF060;
    const MF_BYCOMMAND: u32 = 0;
    const CP_UTF8: u32 = 65001;

    #[link(name = "kernel32")]
    extern "system" {
        fn AllocConsole() -> i32;
        fn GetConsoleWindow() -> isize;
        fn SetConsoleTitleW(title: *const u16) -> i32;
        fn SetConsoleCtrlHandler(handler: isize, add: i32) -> i32;
        fn SetConsoleOutputCP(code_page: u32) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn ShowWindow(hwnd: isize, cmd: i32) -> i32;
        fn GetSystemMenu(hwnd: isize, revert: i32) -> isize;
        fn DeleteMenu(menu: isize, position: u32, flags: u32) -> i32;
    }

    static ALLOCATED: Mutex<bool> = Mutex::new(false);

    pub fn apply(show: bool) -> bool {
        let mut allocated = ALLOCATED.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain Win32 console calls with no pointers kept beyond the call.
        unsafe {
            if show {
                if !*allocated {
                    if GetConsoleWindow() == 0 && AllocConsole() == 0 {
                        return false;
                    }
                    *allocated = true;
                    let title: Vec<u16> = "Glossarion console".encode_utf16().chain(Some(0)).collect();
                    SetConsoleTitleW(title.as_ptr());
                    SetConsoleOutputCP(CP_UTF8);
                    SetConsoleCtrlHandler(0, 1);
                    let hwnd = GetConsoleWindow();
                    let menu = GetSystemMenu(hwnd, 0);
                    if menu != 0 {
                        DeleteMenu(menu, SC_CLOSE, MF_BYCOMMAND);
                    }
                }
                let hwnd = GetConsoleWindow();
                hwnd != 0 && {
                    ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                    true
                }
            } else {
                if *allocated {
                    let hwnd = GetConsoleWindow();
                    if hwnd != 0 {
                        ShowWindow(hwnd, SW_HIDE);
                    }
                }
                false
            }
        }
    }
}

#[cfg(not(all(windows, not(debug_assertions))))]
mod platform {
    /// Nothing to open: other systems and debug builds keep the terminal they started from.
    pub fn apply(show: bool) -> bool {
        show
    }
}
