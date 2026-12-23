#!/bin/bash
# T0-c: fetch at most 60 MAGNDATA entries (fixed list, one request every 3 s). Not a bulk download.
# Bulk access needs a registered Bilbao Crystallographic Server account (see notes/LOG.md).
cd "$(dirname "$0")/../data/magndata_probe" || exit 1
for c in 0 1; do for i in $(seq 1 30); do
  id="$c.$i"
  [ -s "$id.mcif" ] && continue
  code=$(curl -sS -m 30 -A "research-script/0.1" -o "$id.mcif" -w "%{http_code}" "https://www.cryst.ehu.eus/magndata/mcif/$id.mcif")
  echo "$id $code $(stat -c %s "$id.mcif" 2>/dev/null)" >> fetch_log.txt
  sleep 3
done; done
