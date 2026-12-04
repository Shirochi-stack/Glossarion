# flet-glossarion-webview-windows

In-repo Flet 1.0.3 extension for **Flet Mini's Windows build** (`flet build windows`,
`.github/workflows/build-flet-mini.yml`): a `WindowsWebView` control drawn by Microsoft Edge WebView2
through the `webview_windows` Flutter plugin.

flet-webview 1.0.3 draws nothing on Windows ("Webview is not yet supported on this Platform"), so the
Windows build uses this control wherever the phone builds and macOS use `flet_webview.WebView`: the
Reader's pages, the QA report, the SDLXLIFF Notepad, the style preview and the hidden pages of the in-app
browser routes. The app picks the class in one place
(`glossarion_mobile.ui.reader.reader_view.webview_class`) and passes the same arguments.

API (flet-webview's names for what the app uses):

- properties `url` (loaded once WebView2 is ready), `prevent_links` (URL prefixes a link click never
  follows; `window.open` is always denied), `bgcolor`;
- events `on_page_started`, `on_page_ended`, `on_url_change` (`data` = the URL), `on_web_resource_error`
  (`data` = the error), `on_console_message` (`message`, `severity_level`; every `console.*` call of the
  page, forwarded through WebView2's `postMessage` by a script added to every document);
- methods `load_request`, `run_javascript`, `reload`, `get_current_url`, `get_title`, `load_html`.

It is listed only in `[tool.flet.windows].dependencies` of `src/mobile/pyproject.toml` (and
`[tool.flet].dev_packages`), so the Android, iOS, macOS and Linux builds never include it. Under
`flet run` the stock Flet client has no such control: `windows_webview_available(page)` is True only in
the built app (its client sets `FLET_PLATFORM=windows`), and `GLOSSARION_WINDOWS_WEBVIEW_DISABLE=1` turns
it off on one PC.

Needs the Microsoft Edge WebView2 Runtime (part of Windows 11 and of current Windows 10). Without it the
control shows why and fires `on_web_resource_error`.

Layout as `flet-glossarion-native`:

```
src/flet_glossarion_webview_windows/          Python package (WindowsWebView control)
src/flutter/flet_glossarion_webview_windows/  Dart package (Extension + the control's widget)
```
