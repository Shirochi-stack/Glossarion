#!/bin/sh
# Run a command the way a Linux desktop session would host the built Flet Mini app (build-flet-mini.yml,
# .github/actions/flet-mini-build: the smoke run and the update end-to-end test): a D-Bus session bus, an
# unlocked login keyring (Secret Service, which flutter_secure_storage's libsecret needs; without it the
# encryption keys fall back to a file and the strict self-test fails) and an X display (xvfb-run). The display
# lives as long as the command, so an app the command restarts (the updated app) still has it.
#   linux_desktop_session.sh <command> [args...]
set -e
exec dbus-run-session -- sh -c '
  set -e
  eval "$(printf "glossarion-ci" | gnome-keyring-daemon --unlock --components=secrets | sed "s/^/export /")"
  exec xvfb-run -a --server-args="-screen 0 1280x1024x24" "$@"' session "$@"
