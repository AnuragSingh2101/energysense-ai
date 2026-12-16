#!/usr/bin/env python
"""
Phase 5: Recommendation Storage for EnergySense AI

Handles persistence of recommendations in the SQLite database.
Supports creating, reading, filtering, and updating recommendations.
Prevents duplicate recommendations on repeated runs.
"""

import sqlite3
import os
import json
from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import uuid

# Database path
DEFAULT_DB_PATH = "data/processed/energysense.db"

# SQL statements
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS energy_recommendations (
    recommendation_id TEXT PRIMARY KEY,
    building_id TEXT NOT NULL,
    opportunity_type TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT,
    recommended_action TEXT,
    supporting_evidence TEXT,
    measured_values TEXT,
    baseline_values TEXT,
    priority TEXT NOT NULL,
    confidence TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    related_anomaly_event_ids TEXT,
    status TEXT DEFAULT 'new',
    created_at TEXT NOT NULL,
    updated_at TEXT
);
"""

INSERT_SQL = """
INSERT OR IGNORE INTO energy_recommendations 
    (recommendation_id, building_id, opportunity_type, title, description,
     recommended_action, supporting_evidence, measured_values, baseline_values,
     priority, confidence, generated_at, related_anomaly_event_ids, status, created_at, updated_at)
VALUES
    (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?)
"""

GET_BY_ID_SQL = """
SELECT recommendation_id, building_id, opportunity_type, title, description,
       recommended_action, supporting_evidence, measured_values, baseline_values,
       priority, confidence, generated_at, related_anomaly_event_ids, status, created_at, updated_at
FROM energy_recommendations
WHERE recommendation_id = ?
"""

GET_BY_BUILDING_SQL = """
SELECT recommendation_id, building_id, opportunity_type, title, description,
       recommended_action, supporting_evidence, measured_values, baseline_values,
       priority, confidence, generated_at, related_anomaly_event_ids, status, created_at, updated_at
FROM energy_recommendations
WHERE building_id = ?
ORDER BY priority DESC, generated_at DESC
"""

GET_BY_PRIORITY_SQL = """
SELECT recommendation_id, building_id, opportunity_type, title, description,
       recommended_action, supporting_evidence, measured_values, baseline_values,
       priority, confidence, generated_at, related_anomaly_event_ids, status, created_at, updated_at
FROM energy_recommendations
WHERE priority = ?
ORDER BY generated_at DESC
"""

GET_BY_TYPE_SQL = """
SELECT recommendation_id, building_id, opportunity_type, title, description,
       recommended_action, supporting_evidence, measured_values, baseline_values,
       priority, confidence, generated_at, related_anomaly_event_ids, status, created_at, updated_at
FROM energy_recommendations
WHERE opportunity_type = ?
ORDER BY priority DESC, generated_at DESC
"""

GET_NEW_SQL = """
SELECT recommendation_id, building_id, opportunity_type, title, description,
       recommended_action, supporting_evidence, measured_values, baseline_values,
       priority, confidence, generated_at, related_anomaly_event_ids, status, created_at, updated_at
FROM energy_recommendations
WHERE status = 'new'
ORDER BY generated_at DESC
"""

UPDATE_STATUS_SQL = """
UPDATE energy_recommendations
SET status = ?, updated_at = ?
WHERE recommendation_id = ?
"""

DELETE_SQL = """
DELETE FROM energy_recommendations
WHERE recommendation_id = ?
"""

COUNT_BY_BUILDING_SQL = """
SELECT COUNT(*) FROM energy_recommendations WHERE building_id = ?
"""

COUNT_BY_TYPE_SQL = """
SELECT COUNT(*) FROM energy_recommendations WHERE opportunity_type = ?
"""

COUNT_BY_PRIORITY_SQL = """
SELECT COUNT(*) FROM energy_recommendations WHERE priority = ?
"""


class RecommendationDB:
    """Handles storage and retrieval of recommendations in SQLite."""
    
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._ensure_table_exists()
    
    def _ensure_table_exists(self):
        """Create the table if it doesn't exist."""
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(CREATE_TABLE_SQL)
            conn.commit()
        finally:
            conn.close()
    
    def _serialize(self, value: Any) -> str | None:
        """Serialize a value to JSON string for storage."""
        if value is None:
            return None
        if isinstance(value, (str, int, float, bool)):
            return str(value)
        try:
            return json.dumps(value, default=str)
        except Exception:
            return str(value)
    
    def _deserialize(self, value: str | None) -> Any:
        """Deserialize a JSON string from storage."""
        if value is None:
            return None
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    
    def create(
        self,
        building_id: str,
        opportunity_type: str,
        title: str,
        description: str,
        recommended_action: str,
        supporting_evidence: dict[str, any],
        measured_values: dict[str, any],
        baseline_values: dict[str, any],
        priority: str,
        confidence: str,
        related_anomaly_event_ids: List[str] | None = None,
    ) -> Optional[str]:
        """
        Create a new recommendation in the database.
        
        Returns:
            recommendation_id if created, or None if duplicate (status='new' already exists)
        """
        rec_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        
        # Serialize complex fields
        supp_evidence = self._serialize(supporting_evidence)
        measured = self._serialize(measured_values)
        baseline = self._serialize(baseline_values)
        
        # Check if a recommendation with same building_id, opportunity_type, and evidence already exists with status='new'
        existing = self.get_existing_new(building_id, opportunity_type)
        if existing:
            # Update existing instead of creating duplicate
            self.update_status(existing["recommendation_id"], "under_review")
            return existing["recommendation_id"]
        
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(INSERT_SQL, (
                rec_id,
                building_id,
                opportunity_type,
                title,
                description,
                recommended_action,
                supp_evidence,
                measured,
                baseline,
                priority,
                confidence,
                now,
                json.dumps(related_anomaly_event_ids) if related_anomaly_event_ids else None,
                now,
                now,
            ))
            conn.commit()
        finally:
            conn.close()
        
        return rec_id
    
    def get_existing_new(self, building_id: str, opportunity_type: str) -> Optional[Dict]:
        """Check if a new recommendation already exists for this building+type combo."""
        conn = sqlite3.connect(self.db_path)
        try:
            # Look for new recommendations with same building and opportunity type
            cursor = conn.execute(
                f"SELECT recommendation_id FROM energy_recommendations "
                f"WHERE building_id = ? AND opportunity_type = ? AND status = 'new'",
                (building_id, opportunity_type)
            )
            row = cursor.fetchone()
            if row:
                # Get full record
                return self._get_full_record(conn, row[0])
            return None
        finally:
            conn.close()
    
    def _get_full_record(self, conn, recommendation_id: str) -> Optional[Dict]:
        """Get full record from connection."""
        cursor = conn.execute(GET_BY_ID_SQL, (recommendation_id,))
        row = cursor.fetchone()
        if row:
            cols = [desc[0] for desc in cursor.description]
            return dict(zip(cols, row))
        return None
    
    def get_by_id(self, recommendation_id: str) -> Optional[Dict]:
        """Get a recommendation by its ID."""
        conn = sqlite3.connect(self.db_path)
        try:
            return self._get_full_record(conn, recommendation_id)
        finally:
            conn.close()
    
    def get_by_building(self, building_id: str) -> List[Dict]:
        """Get all recommendations for a building, ordered by priority then generated_at."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(GET_BY_BUILDING_SQL, (building_id,))
            columns = [desc[0] for desc in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        finally:
            conn.close()
    
    def get_by_priority(self, priority: str) -> List[Dict]:
        """Get all recommendations with a specific priority."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(GET_BY_PRIORITY_SQL, (priority,))
            columns = [desc[0] for desc in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        finally:
            conn.close()
    
    def get_by_type(self, opportunity_type: str) -> List[Dict]:
        """Get all recommendations of a specific opportunity type."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(GET_BY_TYPE_SQL, (opportunity_type,))
            columns = [desc[0] for desc in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        finally:
            conn.close()
    
    def get_new(self) -> List[Dict]:
        """Get all recommendations with status='new', ordered by most recent first."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(GET_NEW_SQL)
            columns = [desc[0] for desc in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
        finally:
            conn.close()
    
    def update_status(
        self,
        recommendation_id: str,
        status: str,
        updated_at: Optional[str] = None,
    ) -> bool:
        """
        Update recommendation status.
        
        Returns:
            True if updated, False if recommendation not found
        """
        if updated_at is None:
            updated_at = datetime.now(timezone.utc).isoformat()
        
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(
                UPDATE_STATUS_SQL,
                (status, updated_at, recommendation_id)
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()
    
    def delete(self, recommendation_id: str) -> bool:
        """
        Delete a recommendation.
        
        Returns:
            True if deleted, False if not found
        """
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(DELETE_SQL, (recommendation_id,))
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()
    
    def count_by_building(self, building_id: str) -> int:
        """Count recommendations for a building."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(COUNT_BY_BUILDING_SQL, (building_id,))
            return cursor.fetchone()[0]
        finally:
            conn.close()
    
    def count_by_type(self, opportunity_type: str) -> int:
        """Count recommendations by opportunity type."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(COUNT_BY_TYPE_SQL, (opportunity_type,))
            return cursor.fetchone()[0]
        finally:
            conn.close()
    
    def count_by_priority(self, priority: str) -> int:
        """Count recommendations by priority."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(COUNT_BY_PRIORITY_SQL, (priority,))
            return cursor.fetchone()[0]
        finally:
            conn.close()
    
    def get_statistics(self) -> Dict[str, any]:
        """Get overall statistics about recommendations in the database."""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute("""
                SELECT 
                    status, priority, opportunity_type,
                    COUNT(*) as count
                FROM energy_recommendations
                GROUP BY status, priority, opportunity_type
            """)
            
            stats = {
                "total": 0,
                "by_status": {},
                "by_priority": {},
                "by_type": {},
            }
            
            for row in cursor.fetchall():
                status, priority, opportunity_type, count = row
                stats["total"] += count
                stats["by_status"][status] = stats["by_status"].get(status, 0) + count
                stats["by_priority"][priority] = stats["by_priority"].get(priority, 0) + count
                stats["by_type"][opportunity_type] = stats["by_type"].get(opportunity_type, 0) + count
            
            return stats
        finally:
            conn.close()