"""L0 原始分级日志 + L2 软遗忘长期记忆存储引擎（SQLite + 向量/词法混合召回）。

核心工程原则：
1. 物理零丢失（Physical Zero-Data-Loss）：
   - L0 `conversation_logs` 表追加写入每一轮对话（哪怕是闲聊），永不执行物理 DELETE；
   - 按 `user_id -> conversation_id -> session_id -> turn_index` 四级拆分，并用联合索引遵循最左前缀原则，
     彻底杜绝把全量历史塞进单键导致的 BigKey / 页溢出 / 写放大问题；
2. 逻辑软遗忘（Logical Soft-Forgetting）：
   - L2 `long_term_memories` 用 `status`（active / superseded / archived）与 `superseded_by` 演进链管理生命周期；
   - 召回公式：`0.5 * semantic_sim + 0.3 * exp(-lambda * delta_days) + 0.2 * importance`；
   - 命中召回的记忆自动刷新 `last_accessed_at` 与 `access_count`（抗遗忘再激活），长期未用或超过 `ttl_days`
     则自然衰减或转入 `archived`（冷数据归档，不污染推理上下文但保留完整审计记录）。
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from deep_research.config import get_embedding_client, settings
from deep_research.memory.schemas import (
    ConversationLogEntry,
    ConversationSummary,
    MemoryRecord,
    MemoryScope,
    MemoryType,
    RecalledMemory,
)

logger = logging.getLogger("deep_research.memory")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MEMORY_DB = PROJECT_ROOT / "data" / "memory" / "memory.db"


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _iso_str(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _lexical_similarity(query: str, text: str) -> float:
    """无 Embedding API 时的确定性词法 + 字符双字组相似度兜底（范围 0~1）。"""
    def _tokens(s: str) -> set[str]:
        s = s.lower().strip()
        words = set(re.findall(r"[a-z0-9_+#.-]+", s))
        cjk = re.findall(r"[\u4e00-\u9fff]", s)
        bigrams = {cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)}
        return words | set(cjk) | bigrams

    q_toks = _tokens(query)
    t_toks = _tokens(text)
    if not q_toks or not t_toks:
        return 0.0
    inter = len(q_toks & t_toks)
    # 使用 Dice 系数，对短 query 匹配长记忆比 Jaccard 更友好
    return min(1.0, (2.0 * inter) / (len(q_toks) + len(t_toks)))


class ThreeTierMemoryStore:
    """统一管理 L0 原始分级日志与 L2 软遗忘长期记忆的 SQLite 存储引擎。"""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_MEMORY_DB,
        *,
        use_embeddings: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.use_embeddings = use_embeddings
        self._embed_client = None
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """事务上下文管理器：确保正常退出提交、异常回滚，且 finally 必定关闭文件句柄。"""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            # 开启 WAL 模式提升并发读写性能，开启外键约束
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            # L0：原始分级对话日志表（永不物理删除，按四级层级拆分杜绝 BigKey）
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_logs (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id         TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    session_id      TEXT NOT NULL,
                    turn_index      INTEGER NOT NULL,
                    role            TEXT NOT NULL,
                    content         TEXT NOT NULL,
                    metadata_json   TEXT NOT NULL DEFAULT '{}',
                    created_at      TEXT NOT NULL
                );
                """
            )
            # 联合索引（遵循最左前缀原则：支持按 user、user+conversation、user+conversation+session 高效查询）
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_logs_hierarchy
                ON conversation_logs (user_id, conversation_id, session_id, turn_index);
                """
            )

            # L2：软遗忘长期记忆表（多作用域 + 版本演进链 + 衰减/再激活元数据）
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS long_term_memories (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope            TEXT NOT NULL DEFAULT 'user',
                    owner_id         TEXT NOT NULL,
                    memory_type      TEXT NOT NULL DEFAULT 'semantic',
                    content          TEXT NOT NULL,
                    embedding_json   TEXT,
                    importance       REAL NOT NULL DEFAULT 0.5,
                    status           TEXT NOT NULL DEFAULT 'active',
                    superseded_by    INTEGER,
                    source_log_id    INTEGER,
                    created_at       TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL,
                    access_count     INTEGER NOT NULL DEFAULT 0,
                    ttl_days         INTEGER,
                    FOREIGN KEY (superseded_by) REFERENCES long_term_memories(id),
                    FOREIGN KEY (source_log_id) REFERENCES conversation_logs(id)
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_mem_scope_owner_status
                ON long_term_memories (scope, owner_id, status);
                """
            )

    # ========================================================================
    # Embedding 计算（失败自动降级词法相似度，保证高可用）
    # ========================================================================

    def _embed_text(self, text: str) -> list[float] | None:
        if not self.use_embeddings:
            return None
        try:
            if self._embed_client is None:
                self._embed_client = get_embedding_client()
            resp = self._embed_client.embeddings.create(
                model=settings.embedding_model,
                input=[text[:2000]],
            )
            vec = np.asarray(resp.data[0].embedding, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            return [round(float(x), 6) for x in vec.tolist()]
        except Exception as exc:
            logger.warning("记忆向量化失败，自动降级为词法相似度: %s", exc)
            return None

    # ========================================================================
    # L0：原始分级对话日志（Append-only，永不删除）
    # ========================================================================

    def _resolve_session_and_turn(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        conversation_id: str,
        session_id: str | None,
        max_turns_per_session: int,
    ) -> tuple[str, int]:
        """自动维护 conversation -> session -> turn_index 分段，避免单段无限膨胀。"""
        if session_id:
            row = conn.execute(
                """
                SELECT COALESCE(MAX(turn_index), 0) AS max_turn
                FROM conversation_logs
                WHERE user_id = ? AND conversation_id = ? AND session_id = ?
                """,
                (user_id, conversation_id, session_id),
            ).fetchone()
            return session_id, int(row["max_turn"]) + 1

        # 查找该会话下最新的一条记录，判断当前 session 是否已达到分段上限
        latest = conn.execute(
            """
            SELECT session_id, turn_index
            FROM conversation_logs
            WHERE user_id = ? AND conversation_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id, conversation_id),
        ).fetchone()

        if latest is None:
            return "sess-001", 1

        last_sess = str(latest["session_id"])
        last_turn = int(latest["turn_index"])
        if last_turn < max_turns_per_session:
            return last_sess, last_turn + 1

        # 当前分段已满，自动切分下一段（sess-001 -> sess-002）
        m = re.search(r"(\d+)$", last_sess)
        next_num = (int(m.group(1)) + 1) if m else 2
        return f"sess-{next_num:03d}", 1

    def append_log(
        self,
        *,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        max_turns_per_session: int = 20,
        now: datetime | None = None,
    ) -> ConversationLogEntry:
        """向 L0 原始日志表追加单条消息（包括闲聊），永不覆盖或删除历史。"""
        ts = _iso_str(_utc_now(now))
        meta = metadata or {}
        with self._connect() as conn:
            resolved_sess, turn_idx = self._resolve_session_and_turn(
                conn, user_id, conversation_id, session_id, max_turns_per_session
            )
            cur = conn.execute(
                """
                INSERT INTO conversation_logs
                    (user_id, conversation_id, session_id, turn_index, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    conversation_id,
                    resolved_sess,
                    turn_idx,
                    role,
                    content,
                    json.dumps(meta, ensure_ascii=False),
                    ts,
                ),
            )
            log_id = int(cur.lastrowid)

        return ConversationLogEntry(
            id=log_id,
            user_id=user_id,
            conversation_id=conversation_id,
            session_id=resolved_sess,
            turn_index=turn_idx,
            role=role,  # type: ignore[arg-type]
            content=content,
            metadata=meta,
            created_at=ts,
        )

    def get_recent_logs(
        self,
        user_id: str,
        *,
        conversation_id: str | None = None,
        session_id: str | None = None,
        limit: int = 20,
    ) -> list[ConversationLogEntry]:
        """按最左前缀索引高效拉取最近 N 条原始日志（返回按时间正序排列）。"""
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        if conversation_id:
            clauses.append("conversation_id = ?")
            params.append(conversation_id)
            if session_id:
                clauses.append("session_id = ?")
                params.append(session_id)

        sql = (
            f"SELECT * FROM conversation_logs WHERE {' AND '.join(clauses)} "
            f"ORDER BY id DESC LIMIT ?"
        )
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        entries = [
            ConversationLogEntry(
                id=int(r["id"]),
                user_id=str(r["user_id"]),
                conversation_id=str(r["conversation_id"]),
                session_id=str(r["session_id"]),
                turn_index=int(r["turn_index"]),
                role=str(r["role"]),  # type: ignore[arg-type]
                content=str(r["content"]),
                metadata=json.loads(r["metadata_json"] or "{}"),
                created_at=str(r["created_at"]),
            )
            for r in reversed(rows)
        ]
        return entries

    def count_logs(self, user_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM conversation_logs WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            return int(row["cnt"])

    def list_conversations(self, user_id: str, *, limit: int = 20) -> list[ConversationSummary]:
        """按 user_id 聚合全部历史对话窗口（充分利用 idx_logs_hierarchy 最左前缀索引）。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    conversation_id,
                    COUNT(*) AS message_count,
                    COUNT(DISTINCT session_id) AS session_count,
                    MAX(created_at) AS last_active_at,
                    MAX(id) AS last_id,
                    (
                        SELECT content
                        FROM conversation_logs AS sub
                        WHERE sub.user_id = conversation_logs.user_id
                          AND sub.conversation_id = conversation_logs.conversation_id
                          AND sub.role = 'user'
                        ORDER BY sub.id ASC
                        LIMIT 1
                    ) AS first_user_msg
                FROM conversation_logs
                WHERE user_id = ?
                GROUP BY conversation_id
                ORDER BY last_id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()

        summaries: list[ConversationSummary] = []
        for r in rows:
            raw_title = (r["first_user_msg"] or r["conversation_id"]).strip().replace("\n", " ")
            title = raw_title[:36] + ("..." if len(raw_title) > 36 else "")
            summaries.append(
                ConversationSummary(
                    conversation_id=str(r["conversation_id"]),
                    user_id=user_id,
                    title=title,
                    message_count=int(r["message_count"]),
                    session_count=int(r["session_count"]),
                    last_active_at=str(r["last_active_at"]),
                )
            )
        return summaries

    def get_conversation_window(
        self,
        user_id: str,
        conversation_id: str,
        *,
        limit: int = 6,
    ) -> list[ConversationLogEntry]:
        """按时间局部性拉取当前对话窗口最近 N 条消息（供多轮指代消解使用）。"""
        return self.get_recent_logs(user_id, conversation_id=conversation_id, limit=limit)

    def get_last_assistant_reply(self, user_id: str, conversation_id: str) -> str:
        """获取当前对话窗口最近一次助手交付内容（供多轮追问改写/精简短路直达 Writer）。"""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT content
                FROM conversation_logs
                WHERE user_id = ? AND conversation_id = ? AND role = 'assistant'
                ORDER BY id DESC
                LIMIT 1
                """,
                (user_id, conversation_id),
            ).fetchone()
        return str(row["content"]) if row else ""

    @staticmethod
    def format_history_window(
        entries: Sequence[ConversationLogEntry],
        *,
        max_chars_per_turn: int = 360,
    ) -> str:
        """将最近 L0 滑动窗口格式化为紧凑文本，用于指代消解与路由判断。"""
        if not entries:
            return ""
        lines: list[str] = []
        for e in entries:
            role_label = "用户" if e.role == "user" else "助手"
            snippet = e.content.strip().replace("\n", " ")
            if len(snippet) > max_chars_per_turn:
                snippet = snippet[:max_chars_per_turn] + "..."
            lines.append(f"[{role_label}] {snippet}")
        return "\n".join(lines)

    # ========================================================================
    # L2：软遗忘长期记忆（ADD / UPDATE 演进链 / ARCHIVE / 混合打分召回）
    # ========================================================================

    def _row_to_record(self, r: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=int(r["id"]),
            scope=str(r["scope"]),  # type: ignore[arg-type]
            owner_id=str(r["owner_id"]),
            memory_type=str(r["memory_type"]),  # type: ignore[arg-type]
            content=str(r["content"]),
            importance=float(r["importance"]),
            status=str(r["status"]),  # type: ignore[arg-type]
            superseded_by=int(r["superseded_by"]) if r["superseded_by"] is not None else None,
            source_log_id=int(r["source_log_id"]) if r["source_log_id"] is not None else None,
            created_at=str(r["created_at"]),
            last_accessed_at=str(r["last_accessed_at"]),
            access_count=int(r["access_count"]),
            ttl_days=int(r["ttl_days"]) if r["ttl_days"] is not None else None,
        )

    def add_memory(
        self,
        *,
        owner_id: str,
        content: str,
        scope: MemoryScope = "user",
        memory_type: MemoryType = "semantic",
        importance: float = 0.6,
        source_log_id: int | None = None,
        ttl_days: int | None = None,
        now: datetime | None = None,
    ) -> MemoryRecord:
        """新增一条 active 状态的长期记忆。"""
        ts = _iso_str(_utc_now(now))
        emb = self._embed_text(content)
        emb_json = json.dumps(emb) if emb is not None else None

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO long_term_memories
                    (scope, owner_id, memory_type, content, embedding_json, importance,
                     status, superseded_by, source_log_id, created_at, last_accessed_at,
                     access_count, ttl_days)
                VALUES (?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?, 0, ?)
                """,
                (
                    scope,
                    owner_id,
                    memory_type,
                    content.strip(),
                    emb_json,
                    max(0.0, min(1.0, float(importance))),
                    source_log_id,
                    ts,
                    ts,
                    ttl_days,
                ),
            )
            mem_id = int(cur.lastrowid)
            row = conn.execute(
                "SELECT * FROM long_term_memories WHERE id = ?", (mem_id,)
            ).fetchone()
        return self._row_to_record(row)

    def update_memory(
        self,
        old_memory_id: int,
        *,
        new_content: str,
        importance: float | None = None,
        source_log_id: int | None = None,
        ttl_days: int | None = None,
        now: datetime | None = None,
    ) -> MemoryRecord:
        """冲突覆盖更新：插入新记忆，并将旧记忆标记为 superseded + 指向新 ID（绝不物理删除）。"""
        ts = _iso_str(_utc_now(now))
        emb = self._embed_text(new_content)
        emb_json = json.dumps(emb) if emb is not None else None

        with self._connect() as conn:
            old_row = conn.execute(
                "SELECT * FROM long_term_memories WHERE id = ?", (old_memory_id,)
            ).fetchone()
            if old_row is None:
                raise ValueError(f"待更新的旧记忆不存在: id={old_memory_id}")

            new_imp = (
                max(0.0, min(1.0, float(importance)))
                if importance is not None
                else float(old_row["importance"])
            )
            cur = conn.execute(
                """
                INSERT INTO long_term_memories
                    (scope, owner_id, memory_type, content, embedding_json, importance,
                     status, superseded_by, source_log_id, created_at, last_accessed_at,
                     access_count, ttl_days)
                VALUES (?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?, 0, ?)
                """,
                (
                    old_row["scope"],
                    old_row["owner_id"],
                    old_row["memory_type"],
                    new_content.strip(),
                    emb_json,
                    new_imp,
                    source_log_id,
                    ts,
                    ts,
                    ttl_days if ttl_days is not None else old_row["ttl_days"],
                ),
            )
            new_id = int(cur.lastrowid)

            # 软遗忘核心动作：旧记录不删，仅切换状态并记录演进指针 superseded_by
            conn.execute(
                """
                UPDATE long_term_memories
                SET status = 'superseded', superseded_by = ?
                WHERE id = ?
                """,
                (new_id, old_memory_id),
            )
            new_row = conn.execute(
                "SELECT * FROM long_term_memories WHERE id = ?", (new_id,)
            ).fetchone()

        return self._row_to_record(new_row)

    def archive_memory(self, memory_id: int) -> bool:
        """将不再活跃的记忆软归档为 archived（冷数据保留，默认不参与线上召回）。"""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE long_term_memories SET status = 'archived' WHERE id = ? AND status = 'active'",
                (memory_id,),
            )
            return cur.rowcount > 0

    def expire_stale_memories(self, now: datetime | None = None) -> int:
        """巡检超过 ttl_days 的 active 记忆，软归档为 archived（绝不物理删除）。"""
        current = _utc_now(now)
        expired_ids: list[int] = []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, last_accessed_at, ttl_days
                FROM long_term_memories
                WHERE status = 'active' AND ttl_days IS NOT NULL
                """
            ).fetchall()
            for r in rows:
                delta_days = (current - _parse_iso(str(r["last_accessed_at"]))).total_seconds() / 86400.0
                if delta_days > float(r["ttl_days"]):
                    expired_ids.append(int(r["id"]))
            if expired_ids:
                placeholders = ",".join("?" for _ in expired_ids)
                conn.execute(
                    f"UPDATE long_term_memories SET status = 'archived' WHERE id IN ({placeholders})",
                    expired_ids,
                )
        return len(expired_ids)

    def recall(
        self,
        query: str,
        *,
        user_id: str,
        team_id: str | None = None,
        include_agent_scope: bool = True,
        top_k: int = 5,
        decay_lambda: float = 0.05,
        min_score: float = 0.25,
        now: datetime | None = None,
        refresh_access: bool = True,
    ) -> list[RecalledMemory]:
        """三维混合召回：0.5*语义相似度 + 0.3*艾宾浩斯时间衰减 + 0.2*重要度。

        - 自动先执行一次 TTL 软归档巡检；
        - 仅检索 `status = 'active'` 的有效记忆；
        - 命中返回后自动刷新 `last_accessed_at` 与 `access_count`（抗遗忘再激活）。
        """
        current = _utc_now(now)
        self.expire_stale_memories(now=current)

        # 构造多作用域隔离条件：(scope, owner_id)
        scope_pairs: list[tuple[str, str]] = [("user", user_id)]
        if team_id:
            scope_pairs.append(("team", team_id))
        if include_agent_scope:
            scope_pairs.append(("agent", "global"))

        where_parts = ["(scope = ? AND owner_id = ?)" for _ in scope_pairs]
        params: list[Any] = []
        for sc, oid in scope_pairs:
            params.extend([sc, oid])

        sql = (
            f"SELECT * FROM long_term_memories "
            f"WHERE status = 'active' AND ({' OR '.join(where_parts)})"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        query_emb = self._embed_text(query)
        query_vec = np.asarray(query_emb, dtype=np.float32) if query_emb is not None else None

        scored: list[RecalledMemory] = []
        for r in rows:
            rec = self._row_to_record(r)

            # 1) 语义相似度得分（优先余弦相似度，向量不可用时降级为词法相似度）
            sem_score = _lexical_similarity(query, rec.content)
            if query_vec is not None and r["embedding_json"]:
                try:
                    mem_vec = np.asarray(json.loads(r["embedding_json"]), dtype=np.float32)
                    if mem_vec.shape == query_vec.shape:
                        cos_sim = float(np.dot(query_vec, mem_vec))
                        # 将 [-1, 1] 映射到 [0, 1]，同时与词法重合度取较大值防纯关键词漏召回
                        vec_score = max(0.0, min(1.0, (cos_sim + 1.0) / 2.0 if cos_sim < 0 else cos_sim))
                        sem_score = max(vec_score, sem_score)
                except Exception:
                    pass

            # 2) 艾宾浩斯指数时间衰减得分：exp(-lambda * delta_days)
            delta_days = max(
                0.0,
                (current - _parse_iso(rec.last_accessed_at)).total_seconds() / 86400.0,
            )
            recency_score = math.exp(-decay_lambda * delta_days)

            # 3) 重要度得分
            imp_score = max(0.0, min(1.0, rec.importance))

            # 三维加权综合分
            final_score = 0.5 * sem_score + 0.3 * recency_score + 0.2 * imp_score
            if final_score >= min_score:
                scored.append(
                    RecalledMemory(
                        record=rec,
                        semantic_score=round(sem_score, 4),
                        recency_score=round(recency_score, 4),
                        importance_score=round(imp_score, 4),
                        final_score=round(final_score, 4),
                    )
                )

        scored.sort(key=lambda item: item.final_score, reverse=True)
        top_hits = scored[:top_k]

        # 抗遗忘再激活：被成功召回的记忆刷新最近访问时间并累加命中次数
        if refresh_access and top_hits:
            ts = _iso_str(current)
            with self._connect() as conn:
                for hit in top_hits:
                    conn.execute(
                        """
                        UPDATE long_term_memories
                        SET last_accessed_at = ?, access_count = access_count + 1
                        WHERE id = ?
                        """,
                        (ts, hit.record.id),
                    )
                    hit.record.last_accessed_at = ts
                    hit.record.access_count += 1

        return top_hits

    def list_memories(
        self,
        *,
        owner_id: str,
        scope: MemoryScope | None = None,
        include_inactive: bool = True,
    ) -> list[MemoryRecord]:
        """查询某作用域/用户的记忆列表（含演进链 superseded 与冷归档 archived）。"""
        clauses = ["owner_id = ?"]
        params: list[Any] = [owner_id]
        if scope:
            clauses.append("scope = ?")
            params.append(scope)
        if not include_inactive:
            clauses.append("status = 'active'")

        sql = (
            f"SELECT * FROM long_term_memories "
            f"WHERE {' AND '.join(clauses)} "
            f"ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'superseded' THEN 1 ELSE 2 END, id DESC"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def format_recalled_for_prompt(self, recalled: Sequence[RecalledMemory]) -> str:
        """将召回的长期记忆格式化为简洁可控的上下文块，注入 Planner/Writer。"""
        if not recalled:
            return ""
        lines = ["以下是与当前用户及课题高度相关的长期记忆（请在规划与报告风格中自然遵循）："]
        for item in recalled:
            rec = item.record
            lines.append(
                f"- [Mem-{rec.id}|{rec.scope}/{rec.memory_type}|综合分={item.final_score:.2f}] {rec.content}"
            )
        return "\n".join(lines)
