#!/usr/bin/env bash
# Background alert job for macOS (launchd). Runs `python -m alerts.run` every 15 minutes
# while you're logged in and the Mac is awake. Price checks only fire during market hours;
# the daily summary goes out once after 4:15 PM ET on trading days.
#
#   scripts/alerts_launchd.sh install     # install + start
#   scripts/alerts_launchd.sh uninstall   # stop + remove
#   scripts/alerts_launchd.sh status      # is it loaded? last log lines
#   scripts/alerts_launchd.sh run         # one pass right now, in this terminal
set -euo pipefail

LABEL="com.stockpredictor.alerts"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG_DIR="$PROJECT_DIR/logs"
DOMAIN="gui/$(id -u)"

case "${1:-status}" in
  install)
    [ -x "$PYTHON" ] || { echo "Missing $PYTHON (create the .venv first)"; exit 1; }
    mkdir -p "$LOG_DIR" "$HOME/Library/LaunchAgents"
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PYTHON</string>
    <string>-m</string>
    <string>alerts.run</string>
  </array>
  <key>WorkingDirectory</key><string>$PROJECT_DIR</string>
  <key>StartInterval</key><integer>900</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$LOG_DIR/alerts.launchd.out</string>
  <key>StandardErrorPath</key><string>$LOG_DIR/alerts.launchd.err</string>
  <key>ProcessType</key><string>Background</string>
</dict>
</plist>
EOF
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    launchctl bootstrap "$DOMAIN" "$PLIST"
    echo "Installed $LABEL (every 15 min). Logs: $LOG_DIR/alerts.log"
    echo "If the log shows 'Operation not permitted', macOS is blocking background access to"
    echo "the Desktop folder: allow it in System Settings → Privacy & Security → Full Disk Access"
    echo "for $(readlink -f "$PYTHON" 2>/dev/null || echo "$PYTHON"), or move the project out of Desktop."
    ;;
  uninstall)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "Removed $LABEL"
    ;;
  status)
    if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
      echo "$LABEL is loaded."
      launchctl print "$DOMAIN/$LABEL" | grep -E "state =|last exit code|runs =" || true
    else
      echo "$LABEL is not installed."
    fi
    [ -f "$LOG_DIR/alerts.log" ] && { echo "--- last log lines"; tail -n 5 "$LOG_DIR/alerts.log"; }
    [ -s "$LOG_DIR/alerts.launchd.err" ] && { echo "--- stderr"; tail -n 5 "$LOG_DIR/alerts.launchd.err"; }
    ;;
  run)
    cd "$PROJECT_DIR" && "$PYTHON" -m alerts.run
    ;;
  *)
    echo "usage: $0 {install|uninstall|status|run}"; exit 2 ;;
esac
