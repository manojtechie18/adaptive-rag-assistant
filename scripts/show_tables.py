import sqlite3

import config

conn = sqlite3.connect(config.DB_PATH)
rows = conn.execute(
    "SELECT name FROM sqlite_master WHERE type = 'table' "
    "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'chunks_fts_%' ORDER BY name"
).fetchall()
print([r[0] for r in rows])
conn.close()
