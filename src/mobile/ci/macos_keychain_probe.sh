#!/bin/bash
# TEMP diagnostics (remove with the probe lines in .github/actions/flet-mini-build/action.yml): why the built Flet
# Mini .app gets "Keychain Not Found" for flutter_secure_storage's legacy-keychain write while a CLI write works.
# Usage: macos_keychain_probe.sh <built glossarion.app> <work dir>
set -u
APP="$1"
W="$2"
mkdir -p "$W"
echo "=== built app signature"
codesign -dv --verbose=4 "$APP" 2>&1 | grep -v "^Hash\|^CandidateCDHash\|^CDHash" | head -20
echo "=== built app entitlements"
codesign -d --entitlements :- "$APP" > "$W/ents.plist" 2>/dev/null
plutil -p "$W/ents.plist" 2>&1
echo "=== built app Info.plist (keychain / bundle keys)"
plutil -p "$APP/Contents/Info.plist" 2>&1 | grep -i "bundleid\|keychain\|LSUIElement\|executable\|minimum" || true

cat > "$W/kc_probe.swift" <<'SWIFT'
import Foundation
import Security
let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "/dev/stdout"
var lines: [String] = []
func log(_ s: String) { lines.append(s); try? lines.joined(separator: "\n").appending("\n").write(toFile: out, atomically: true, encoding: .utf8) }
log("HOME=\(ProcessInfo.processInfo.environment["HOME"] ?? "-") bundle=\(Bundle.main.bundleIdentifier ?? "-") pid=\(getpid())")
var kc: SecKeychain?
let ds = SecKeychainCopyDefault(&kc)
if ds == errSecSuccess, let kc = kc {
    var len = UInt32(1024)
    var path = [CChar](repeating: 0, count: 1024)
    SecKeychainGetPath(kc, &len, &path)
    log("default keychain: \(String(cString: path))")
} else {
    log("default keychain status \(ds)")
}
var list: CFArray?
let ls = SecKeychainCopySearchList(&list)
log("search list status \(ls): \((list as? [SecKeychain])?.count ?? -1) keychains")
// flutter_secure_storage 10.3.1 write() with flet's MacOsOptions(uses_data_protection_keychain=False) defaults
let base: [CFString: Any] = [kSecClass: kSecClassGenericPassword, kSecAttrAccount: "glossarion.probe.\(getpid())",
                             kSecAttrService: "flet_secure_storage_service",
                             kSecAttrAccessible: kSecAttrAccessibleWhenUnlocked, kSecAttrSynchronizable: false]
var q = base
q[kSecMatchLimit] = kSecMatchLimitOne
let t0 = Date()
let cs = SecItemCopyMatching(q as CFDictionary, nil)
log("contains status \(cs) in \(String(format: "%.3f", Date().timeIntervalSince(t0))) s")
var add = base
add[kSecValueData] = Data("x".utf8)
let t1 = Date()
let s = SecItemAdd(add as CFDictionary, nil)
log("SecItemAdd status \(s) (\((SecCopyErrorMessageString(s, nil) as String?) ?? "")) in \(String(format: "%.3f", Date().timeIntervalSince(t1))) s")
SWIFT
xcrun swiftc -O -o "$W/kcprobe" "$W/kc_probe.swift" 2>&1 | grep -v "deprecated" | tail -5

# run "<label>" <command...>: up to 25 s, a screenshot when it still waits, then its output
run() {
  local label="$1"; shift
  local out="$W/$label.txt"
  rm -f "$out"
  "$@" "$out" >/dev/null 2>&1 &
  local pid=$!
  for _ in $(seq 1 25); do [ -f "$out" ] && grep -q "SecItemAdd" "$out" && break; sleep 1; done
  if ! { [ -f "$out" ] && grep -q "SecItemAdd" "$out"; }; then
    screencapture -x "$RUNNER_TEMP/flet-mini-screen-probe-$label.png" 2>/dev/null
    echo "--- $label: still waiting after 25 s (screenshot flet-mini-screen-probe-$label.png)"
  else
    echo "--- $label"
  fi
  kill "$pid" 2>/dev/null; pkill -f "KCProbe-$label" 2>/dev/null
  cat "$out" 2>/dev/null || echo "(no output)"
}

bundle() {  # bundle <label> <codesign args...>: an .app around the probe, ad-hoc signed
  local label="$1"; shift
  local app="$W/KCProbe-$label.app"
  rm -rf "$app"; mkdir -p "$app/Contents/MacOS"
  cp "$W/kcprobe" "$app/Contents/MacOS/kcprobe"
  cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.glossarion.kcprobe.$label</string>
<key>CFBundleExecutable</key><string>kcprobe</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleName</key><string>KCProbe</string>
</dict></plist>
PLIST
  codesign --force --sign - "$@" "$app" 2>&1 | tail -2
  echo "$app"
}

run cli "$W/kcprobe"
mkdir -p "$W/apphome"
run cli-apphome env HOME="$W/apphome" "$W/kcprobe"  # HOME set to an app folder, as the app's bootstrap did
plain=$(bundle plain | tail -1)
run app-plain "$plain/Contents/MacOS/kcprobe"
ents=$(bundle ents --entitlements "$W/ents.plist" | tail -1)
run app-ents "$ents/Contents/MacOS/kcprobe"
rt=$(bundle runtime --options runtime | tail -1)
run app-runtime "$rt/Contents/MacOS/kcprobe"
both=$(bundle both --options runtime --entitlements "$W/ents.plist" | tail -1)
run app-both "$both/Contents/MacOS/kcprobe"
# the same .app launched through LaunchServices, as a user opens it
run open-both open -n -a "$both" --args
exit 0
