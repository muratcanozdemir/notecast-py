# SQLite full-text search

Tags: tech, sqlite

FTS5 virtual tables index text for `MATCH` queries ranked by bm25. An
external-content table indexes another table's columns without storing a
second copy; triggers keep the index in step with inserts, updates and
deletes.
