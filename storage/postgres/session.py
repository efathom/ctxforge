"""
PostgreSQL session store implementation.

Provides persistent session storage with JSONB, optimistic locking, and full ACID support.
"""

import json
from typing import Any, Dict, List, Optional

from ctxforge.core.exceptions import ConcurrencyError, StorageError
from ctxforge.core.session import Session
from ctxforge.engine.registry import registry
from ctxforge.protocols.storage import ISessionStore
from ctxforge.storage.connection import (
    PostgresConfig,
    PostgresConnectionManager,
    validate_sql_identifier,
)

# SQL statements for table creation
CREATE_SESSIONS_TABLE = """
CREATE TABLE IF NOT EXISTS {table_name} (
    session_id VARCHAR(255) PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    state TEXT NOT NULL DEFAULT 'active',
    data JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_{table_name}_user_id ON {table_name}(user_id);
CREATE INDEX IF NOT EXISTS idx_{table_name}_updated_at ON {table_name}(updated_at);
"""


@registry.register_session_store("postgres")
class PostgresSessionStore(ISessionStore):
    """
    PostgreSQL-based session store.
    
    Features:
    - JSONB storage for flexible session data
    - Optimistic locking with version checking
    - Indexed queries by user_id
    - Full ACID transaction support
    """
    
    def __init__(
        self,
        config: Optional[PostgresConfig] = None,
        connection_manager: Optional[PostgresConnectionManager] = None,
    ):
        """
        Initialize the PostgreSQL session store.
        
        Args:
            config: PostgreSQL configuration
            connection_manager: Optional pre-existing connection manager
        """
        self.config = config or PostgresConfig()
        validate_sql_identifier(self.config.sessions_table, "sessions_table")
        self._manager = connection_manager or PostgresConnectionManager(self.config)
        self._owns_connection = connection_manager is None
        self._initialized = False
    
    async def connect(self) -> None:
        """Connect to PostgreSQL."""
        if not self._manager.is_connected:
            await self._manager.connect()
    
    async def disconnect(self) -> None:
        """Disconnect from PostgreSQL."""
        if self._owns_connection and self._manager.is_connected:
            await self._manager.disconnect()

    async def close(self) -> None:
        """Lifecycle alias for ctxforge-managed teardown."""
        await self.disconnect()
    
    async def initialize(self) -> None:
        """Create tables if they don't exist."""
        if self._initialized:
            return
        
        await self.connect()
        
        sql = CREATE_SESSIONS_TABLE.format(table_name=self.config.sessions_table)
        await self._manager.execute(sql)
        self._initialized = True
    
    def _serialize_session(self, session: Session) -> Dict[str, Any]:
        """Serialize session to dict for JSONB storage."""
        return json.loads(session.model_dump_json())
    
    def _deserialize_session(self, row: Any) -> Session:
        """Deserialize session from database row."""
        data = row["data"]
        if isinstance(data, str):
            data = json.loads(data)
        return Session.model_validate(data)
    
    async def load(self, session_id: str, user_id: str) -> Session:
        """Load or create a session."""
        await self.initialize()
        
        query = f"""
            SELECT data FROM {self.config.sessions_table}
            WHERE session_id = $1
        """
        
        row = await self._manager.fetchrow(query, session_id)
        
        if row:
            return self._deserialize_session(row)
        
        # Create new session
        return Session(session_id=session_id, user_id=user_id)
    
    async def save(self, session: Session) -> None:
        """Save a session with optimistic locking."""
        await self.initialize()
        
        # Check current version
        version_query = f"""
            SELECT version FROM {self.config.sessions_table}
            WHERE session_id = $1
        """
        
        current_version = await self._manager.fetchval(
            version_query, session.session_id
        )
        
        if current_version is not None and current_version > session.version:
            raise ConcurrencyError(
                "Session was modified by another process",
                session_id=session.session_id,
                expected_version=session.version,
                actual_version=current_version,
            )
        
        # Prepare incremented copy without mutating caller's session before persistence succeeds
        candidate = session.model_copy(deep=True)
        candidate.increment_version()
        
        # Upsert the session with optimistic version guard
        upsert_query = f"""
            INSERT INTO {self.config.sessions_table}
            (session_id, user_id, version, state, data, created_at, updated_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (session_id) DO UPDATE SET
                user_id = EXCLUDED.user_id,
                version = EXCLUDED.version,
                state = EXCLUDED.state,
                data = EXCLUDED.data,
                updated_at = EXCLUDED.updated_at
            WHERE {self.config.sessions_table}.version < EXCLUDED.version
        """
        
        try:
            status = await self._manager.execute(
                upsert_query,
                candidate.session_id,
                candidate.user_id,
                candidate.version,
                json.dumps(candidate.state.model_dump()),
                json.dumps(self._serialize_session(candidate)),
                candidate.created_at,
                candidate.updated_at,
            )
        except Exception as e:
            raise StorageError(f"Failed to save session: {e}") from e

        if isinstance(status, str) and status.endswith(" 0"):
            raise ConcurrencyError(
                "Session was modified by another process during save",
                session_id=session.session_id,
                expected_version=session.version,
                actual_version=candidate.version,
            )

        session.version = candidate.version
        session.updated_at = candidate.updated_at
    
    async def delete(self, session_id: str) -> bool:
        """Delete a session."""
        await self.initialize()
        
        query = f"""
            DELETE FROM {self.config.sessions_table}
            WHERE session_id = $1
            RETURNING session_id
        """
        
        result = await self._manager.fetchval(query, session_id)
        return result is not None
    
    async def exists(self, session_id: str) -> bool:
        """Check if a session exists."""
        await self.initialize()
        
        query = f"""
            SELECT 1 FROM {self.config.sessions_table}
            WHERE session_id = $1
        """
        
        result = await self._manager.fetchval(query, session_id)
        return result is not None
    
    async def list_sessions(
        self,
        user_id: str,
        limit: int = 10,
        offset: int = 0,
    ) -> List[Session]:
        """List sessions for a user."""
        await self.initialize()
        
        query = f"""
            SELECT data FROM {self.config.sessions_table}
            WHERE user_id = $1
            ORDER BY updated_at DESC
            LIMIT $2 OFFSET $3
        """
        
        rows = await self._manager.fetch(query, user_id, limit, offset)
        
        return [self._deserialize_session(row) for row in rows]
    
    async def clear(self) -> None:
        """Clear all sessions (for testing)."""
        await self.initialize()
        
        query = f"TRUNCATE TABLE {self.config.sessions_table}"
        await self._manager.execute(query)

