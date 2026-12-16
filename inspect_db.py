#!/usr/bin/env python
import sqlite3

conn = sqlite3.connect('data/processed/energysense.db')
c = conn.cursor()

c.execute('SELECT MIN(timestamp), MAX(timestamp) FROM energy_readings')
row = c.fetchone()
print(f'Timestamp range: {row[0]} to {row[1]}')

c.execute('SELECT building_id, COUNT(*) as cnt FROM energy_readings GROUP BY building_id ORDER BY cnt DESC')
results = c.fetchall()
print('Per-building counts:')
for row in results:
    print(f'  {row[0]}: {row[1]:,}')

c.execute('SELECT SUM(CASE WHEN electricity_consumption IS NULL THEN 1 ELSE 0 END) FROM energy_readings')
print(f'Null electricity: {c.fetchone()[0]}')

c.execute('SELECT SUM(CASE WHEN electricity_consumption = 0 THEN 1 ELSE 0 END) FROM energy_readings')
print(f'Zero readings: {c.fetchone()[0]}')

c.execute('SELECT SUM(CASE WHEN electricity_consumption < 0 THEN 1 ELSE 0 END) FROM energy_readings')
print(f'Negative readings: {c.fetchone()[0]}')

conn.close()