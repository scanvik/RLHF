"""Live web collection and persistent curated knowledge for the serving gateway."""

import asyncio
import json
import os
import tempfile
import threading
from pathlib import Path

from loguru import logger

from core.config import settings
from core.schemas import ScrapedDocumentSchema
from curation.cluster import ClusterDeduplicator
from curation.orchestrator import DEFAULT_ANCHOR_BASELINE
from curation.pipeline import CurationPipeline
from curation.replay_buffer import ExperienceReplayBuffer
from evaluation.benchmark_suite import GoldenBenchmarkSuite
from ingestion.provenance import ProvenanceLogger
from ingestion.router import IngestionRouter
from retrieval.hybrid import HybridRetriever
from retrieval.schemas import RetrievalDocument


class LiveKnowledgeService:
    """Collect, curate, persist, and index source-backed documents for queries."""

    def __init__(
        self,
        retriever: HybridRetriever,
        corpus_path: Path | None = None,
        provenance_path: Path | None = None,
    ):
        self.retriever = retriever
        self.corpus_path = corpus_path or settings.DATA_DIR / "knowledge_corpus.jsonl"
        provenance_path = provenance_path or settings.DATA_DIR / "provenance_manifest.jsonl"
        self.provenance = ProvenanceLogger(manifest_path=str(provenance_path))
        self._corpus_lock = threading.RLock()
        self.router = IngestionRouter(provenance_logger=self.provenance)
        self.curation = CurationPipeline()
        self.curation.register_benchmark_suite(GoldenBenchmarkSuite.load_default_suite())
        self.cluster_deduplicator = ClusterDeduplicator()
        self.replay_buffer = ExperienceReplayBuffer(anchor_ratio=settings.ANCHOR_DATA_RATIO)
        self.replay_buffer.add_anchor_data(DEFAULT_ANCHOR_BASELINE)
        self._lock = asyncio.Lock()
        self._load_corpus()

    def _load_corpus(self) -> None:
        if not self.corpus_path.exists():
            return
        loaded = 0
        with self.corpus_path.open(encoding="utf-8") as corpus_file:
            for line in corpus_file:
                if not line.strip():
                    continue
                item = json.loads(line)
                document = RetrievalDocument(
                    doc_id=item["sha256_hash"],
                    text=item["text"],
                    url=item["url"],
                    metadata={"sha256_hash": item["sha256_hash"]},
                )
                self.curation.process_document(
                    ScrapedDocumentSchema(
                        url=item["url"],
                        raw_html=item["text"],
                        clean_markdown=item["text"],
                        sha256_hash=item["sha256_hash"],
                    )
                )
                self.retriever.add_document(document)
                self.replay_buffer.add_web_data([item["text"]])
                loaded += 1
        logger.info(f"Loaded {loaded} persistent knowledge documents from {self.corpus_path}")

    async def collect_and_index(self, query: str, max_results: int = 5) -> dict:
        async with self._lock:
            intent, scraped_docs = await self.router.route_and_fetch(
                query,
                max_results=max_results,
            )
            if not scraped_docs:
                return {
                    "intent": intent.value,
                    "fetched": 0,
                    "accepted": 0,
                    "indexed": 0,
                    "filter_stats": {},
                }

            cleaned_docs, filter_stats = self.curation.process_batch(
                scraped_docs, defer_lsh_indexing=True
            )
            candidate_pairs = []
            for index, left in enumerate(cleaned_docs):
                for right in cleaned_docs[index + 1 :]:
                    similarity = self.curation.minhash_lsh.jaccard_similarity(
                        left.minhash_signature,
                        right.minhash_signature,
                    )
                    if similarity >= self.curation.minhash_lsh.threshold:
                        candidate_pairs.append((left.url, right.url))

            canonical_docs, cluster_stats = self.cluster_deduplicator.deduplicate(
                cleaned_docs,
                candidate_pairs,
            )
            self.curation.index_canonical(canonical_docs)
            indexed = 0
            for document in canonical_docs:
                accepted_count = self.replay_buffer.add_web_data([document])
                if not accepted_count:
                    continue
                record = {
                    "url": document.url,
                    "text": document.clean_text,
                    "sha256_hash": document.sha256_hash,
                }
                with self._corpus_lock:
                    self.corpus_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.corpus_path.open("a", encoding="utf-8") as corpus_file:
                        corpus_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                self.retriever.add_document(
                    RetrievalDocument(
                        doc_id=document.sha256_hash,
                        text=document.clean_text,
                        url=document.url,
                        metadata={"sha256_hash": document.sha256_hash},
                    )
                )
                indexed += 1

            return {
                "intent": intent.value,
                "fetched": len(scraped_docs),
                "accepted": len(cleaned_docs),
                "indexed": indexed,
                "filter_stats": filter_stats,
                "cluster_stats": cluster_stats,
                "replay_stats": self.replay_buffer.get_stats(),
            }

    def _read_corpus_records_unlocked(self) -> list[dict]:
        if not self.corpus_path.exists():
            return []
        records: list[dict] = []
        with self.corpus_path.open(encoding="utf-8") as corpus_file:
            for line_number, line in enumerate(corpus_file, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise TypeError("record must be a JSON object")
                    records.append(item)
                except (json.JSONDecodeError, TypeError) as exc:
                    logger.warning(
                        f"Skipping malformed corpus record on line {line_number} of {self.corpus_path}: {exc}"
                    )
        return records

    def list_corpus_records(self, status: str | None = None) -> list[dict]:
        """List persisted corpus records, optionally filtered by supervision review status."""
        if status not in (None, "reviewed", "unreviewed"):
            raise ValueError(f"Unsupported supervision status filter: {status!r}")
        with self._corpus_lock:
            records = self._read_corpus_records_unlocked()
        if status == "reviewed":
            return [r for r in records if r.get("supervision_status") == "reviewed"]
        if status == "unreviewed":
            return [r for r in records if r.get("supervision_status") != "reviewed"]
        return records

    def get_supervision_stats(self) -> dict[str, int]:
        """Return counts of total, reviewed, and unreviewed persisted corpus records."""
        records = self.list_corpus_records()
        reviewed = sum(1 for r in records if r.get("supervision_status") == "reviewed")
        return {
            "total": len(records),
            "reviewed": reviewed,
            "unreviewed": len(records) - reviewed,
        }

    def review_record(self, sha256_hash: str, instruction: str, answer: str) -> dict:
        """Attach reviewed SFT instruction/answer supervision to an indexed corpus record."""
        clean_hash = sha256_hash.strip() if isinstance(sha256_hash, str) else ""
        clean_instruction = instruction.strip() if isinstance(instruction, str) else ""
        clean_answer = answer.strip() if isinstance(answer, str) else ""
        if not clean_hash or not clean_instruction or not clean_answer:
            raise ValueError("sha256_hash, instruction, and answer must be non-empty strings.")

        with self._corpus_lock:
            records = self._read_corpus_records_unlocked()
            target = next((r for r in records if r.get("sha256_hash") == clean_hash), None)
            if target is None:
                raise KeyError(f"No corpus record found for sha256_hash={clean_hash!r}.")

            source_text = str(target.get("text", "")).strip()
            if " ".join(clean_answer.split()).casefold() == " ".join(source_text.split()).casefold():
                raise ValueError("Reviewed answer must not be a verbatim copy of the full source text.")

            is_leaked, _ = self.curation.contamination_guard.is_contaminated(
                f"{source_text}\n{clean_instruction}\n{clean_answer}"
            )
            if is_leaked:
                raise ValueError("Reviewed supervision leaks a golden release benchmark case.")

            target["instruction"] = clean_instruction
            target["answer"] = clean_answer
            target["supervision_status"] = "reviewed"

            # Atomic rewrite so concurrent readers never observe a truncated JSONL file
            self.corpus_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=str(self.corpus_path.parent),
                    prefix=f".{self.corpus_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as tmp_file:
                    tmp_path = tmp_file.name
                    for record in records:
                        tmp_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    tmp_file.flush()
                    os.fsync(tmp_file.fileno())
                os.replace(tmp_path, self.corpus_path)
            except Exception:
                if tmp_path is not None and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise

            return dict(target)
