import time
from SearchMultipleSongCloud import connect_to_db

conn = connect_to_db()
cursor = conn.cursor()

start = time.time()
cursor.execute("""
    SELECT COUNT(*) 
    FROM "CALA_MDM_FINGERPRINTS" 
    WHERE "intHash" = '12345'
""")
result = cursor.fetchone()
elapsed = time.time() - start

print(f"Query took: {elapsed:.3f}s")