"""Restore a backup. STOP the Streamlit app first.

    python -m scripts.restore_backup                    (list backups)
    python -m scripts.restore_backup backup_XXXX.zip    (restore one)
"""
from services.ingestion_service import reconcile_index      # imported after the restore
import sys
from pathlib import Path

import config
from services.backup_service import list_backups, restore_backup

if len(sys.argv) < 2:
    for backup in list_backups():
        print(f"{backup.name}  {backup.stat().st_size / 1024:.0f} KB")
    print("\nRestore with: python -m scripts.restore_backup <backup file name>")
    sys.exit(0)

path = Path(sys.argv[1])
if not path.exists():
    path = config.BACKUP_DIR / sys.argv[1]
if "--yes" not in sys.argv:
    if input(f"Replace the current data with {path.name}? Type yes to continue: ").strip() != "yes":
        sys.exit("Cancelled.")

print(restore_backup(path))

print("Rebuilding the search index (this re-embeds every chunk)...")
print(reconcile_index())
print("Done. Start the app again.")
