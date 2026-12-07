#!/bin/sh
# Run on the RK3588 board with sudo, after installing the RKNN3 1.2.0 M.2 package.
#
# Why: the RKNN3 1.2.0 systemd unit changed to
#   Type=simple, ExecStartPre=-rknn3_startup (no args, flashes EP firmware),
#   ExecStart=rknn3_transfer_proxy (long-running)
# while the board's ZTL customisation was written for 1.1.0:
#   - ZTL rknn3_startup wrapper requires {start|stop|restart}; with no args it only
#     prints usage -> firmware never flashed -> RK1828 stays in MaskROM (Offline)
#   - ZTL drop-in forces Type=oneshot -> service hangs in "activating" because the
#     proxy (ExecStart) never exits
# Fix: give the wrapper a no-arg/"flash" mode (MaskROM-only flash, no proxy handling)
# and rewrite the drop-in to keep the stock Type=simple.
set -eu

W=/usr/sbin/ztl-rknn3-startup.sh
BK="${BK:-$(getent passwd "${SUDO_USER:-root}" | cut -d: -f6)/rknn3_backup_v1.1.0}"
mkdir -p "$BK"
[ -f "$BK/ztl-rknn3-startup.sh.pre-1.2.0-fix" ] || cp -a "$W" "$BK/ztl-rknn3-startup.sh.pre-1.2.0-fix"

if ! grep -q '^	flash)' "$W"; then
python3 - "$W" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = 'case "$1" in\n'
new = '''case "${1:-flash}" in
	flash)
		# RKNN3 1.2.0 unit: ExecStartPre=rknn3_startup (no args), ExecStart=rknn3_transfer_proxy.
		# Only bring up the EP firmware here; systemd owns the proxy process.
		if ! check_device_available; then
			load_driver_module || echo "warning: failed to get pcie-rkep"
			check_device_available || { echo "Failed to load driver or find device"; ensure_smi_tmp; exit 0; }
		fi
		flash_all
		ensure_smi_tmp
		exit 0
		;;
'''
assert s.count(old) == 1, "unexpected wrapper layout"
s = s.replace(old, new, 1).replace('{start|stop|restart}', '{flash|start|stop|restart}')
open(p, "w").write(s)
PY
fi
sh -n "$W"
install -m 755 "$W" /bin/rknn3_startup

DROPIN='# ZTL override for RKNN3 1.2.0 stock unit (Type=simple, ExecStart=rknn3_transfer_proxy).
# Sleep first (EP / PCIe link may not be ready right after boot), then flash the
# EP firmware only if it is in MaskROM (ZTL rknn3_startup "flash" mode).
[Service]
ExecStartPre=
ExecStartPre=/bin/sleep 3
ExecStartPre=-/bin/rknn3_startup flash'
for d in /etc/systemd/system/rknn3.service.d /usr/lib/systemd/system/rknn3.service.d; do
	mkdir -p "$d"
	printf '%s\n' "$DROPIN" > "$d/ztl.conf"
	chmod 644 "$d/ztl.conf"
done

systemctl daemon-reload
systemctl restart rknn3
echo "rknn3 restarted"
