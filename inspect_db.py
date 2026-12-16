#!/usr/bin/env python
import sqlite3

db_path = "data/processed/energysense.db"
conn = sqlite3.connect(db_path)
c = conn.cursor()

# Get all tables
c.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = c.fetchall()
print('Tables:', [t[0] for t in tables])
print()

# Inspect each table's schema
for table in tables:
    tname = table[0]
    c.execute(f'PRAGMA table_info({tname})')
    print(f'\n{tname} schema:')
    for col in c.fetchall():
        print(f'  {col}')

# Also check data sample from energy_readings
print('\n\nSample energy_readings data:')
c.execute('SELECT * FROM energy_readings LIMIT 3')
for row in c.fetchall():
    print(f'  {row}')

# Check building_metadata data
print('\n\nSample building_metadata data:')
c.execute('SELECT * FROM building_metadata')
for row in c.fetchall():
    print(f'  {row}')

# Check weather_readings data
print('\n\nSample weather_readings data:')
c.execute('SELECT * FROM weather_readings LIMIT 3')
for row in c.fetchall():
    print(f'  {row}')

conn.close()