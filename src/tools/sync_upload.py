"""Offline sync for the v3 daemon's SQLite database (Final Sprint Guide, Step 5).

Every record is stored with synced = 0. When a network (or a USB drive) is available, this script sends
the unsynced rows in batches and marks each batch synced = 1 only after it was delivered, so nothing is
lost or sent twice if the connection drops halfway.

Usage (from the jetson_transfer folder):
    python3 tools/sync_upload.py --db runs/step5_int8/s4a.db --status
    python3 tools/sync_upload.py --db runs/step5_int8/s4a.db --url https://<server>/api/records
    python3 tools/sync_upload.py --db runs/step5_int8/s4a.db --export-dir /media/usb/s4a_export

--url POSTs each batch as JSON ({"table": ..., "rows": [...]}) and expects an HTTP 2xx reply.
--export-dir writes each batch as a JSON file instead (for carrying the data on a USB drive).
"""
import argparse
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import datetime

TABLES = ("sensor_records", "detections")


def status(db):
    for table in TABLES:
        total, unsynced = db.execute(f"SELECT COUNT(*), COALESCE(SUM(synced = 0), 0) FROM {table}").fetchone()
        print(f"  {table:15s} {total:7d} rows, {unsynced:7d} not synced yet")


def deliver_url(url, table, rows, timeout):
    body = json.dumps({"table": table, "rows": rows}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return 200 <= resp.status < 300


def deliver_file(folder, table, rows, batch_no):
    os.makedirs(folder, exist_ok=True)
    name = f"{table}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{batch_no:04d}.json"
    tmp = os.path.join(folder, name + ".part")
    with open(tmp, "w") as f:
        json.dump({"table": table, "rows": rows}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(folder, name))  # The file appears only once it is complete
    return True


def main():
    parser = argparse.ArgumentParser(description="Upload or export the rows that are not synced yet")
    parser.add_argument("--db", required=True, help="Path to s4a.db")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--url", help="Server endpoint that accepts a JSON POST per batch")
    target.add_argument("--export-dir", help="Folder to write JSON batch files into (e.g. a USB drive)")
    parser.add_argument("--status", action="store_true", help="Only show how many rows are not synced")
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    db = sqlite3.connect(args.db, timeout=10)
    db.row_factory = sqlite3.Row
    print(f"Database: {args.db}")
    status(db)
    if args.status or not (args.url or args.export_dir):
        if not args.status:
            print("Nothing sent: pass --url or --export-dir.")
        return

    sent = 0
    for table in TABLES:
        batch_no = 0
        while True:
            rows = db.execute(f"SELECT rowid AS _rowid, * FROM {table} WHERE synced = 0 ORDER BY rowid LIMIT ?",
                              (args.batch,)).fetchall()
            if not rows:
                break
            batch_no += 1
            payload = [{k: r[k] for k in r.keys() if k not in ("_rowid", "synced")} for r in rows]
            try:
                ok = (deliver_url(args.url, table, payload, args.timeout) if args.url
                      else deliver_file(args.export_dir, table, payload, batch_no))
            except (urllib.error.URLError, OSError) as e:
                print(f"Stopped: could not deliver ({e}). The remaining rows stay unsynced for the next try.")
                status(db)
                sys.exit(1)
            if not ok:
                print("Stopped: the server did not accept the batch. The remaining rows stay unsynced.")
                sys.exit(1)
            ids = [r["_rowid"] for r in rows]
            db.execute(f"UPDATE {table} SET synced = 1 WHERE rowid IN ({','.join('?' * len(ids))})", ids)
            db.commit()  # Marked synced only after the batch was delivered
            sent += len(rows)
    print(f"Sent {sent} rows.")
    status(db)


if __name__ == "__main__":
    main()
