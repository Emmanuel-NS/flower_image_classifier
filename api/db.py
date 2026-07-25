"""SQLite persistence for uploaded retrain assets and training runs."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "mlops.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH.as_posix()}")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class UploadedImage(Base):
    __tablename__ = "uploaded_images"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(512), nullable=False)
    class_label = Column(String(64), nullable=False)
    storage_path = Column(String(1024), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, index=True)
    status = Column(String(32), nullable=False, default="queued")
    trigger = Column(String(64), nullable=False, default="manual")
    accuracy = Column(Float, nullable=True)
    loss = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    n_train = Column(Integer, nullable=True)
    message = Column(Text, nullable=True)
    started_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    finished_at = Column(DateTime, nullable=True)


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)


def add_uploaded_image(filename: str, class_label: str, storage_path: str) -> Dict[str, Any]:
    session = SessionLocal()
    try:
        row = UploadedImage(
            filename=filename,
            class_label=class_label,
            storage_path=storage_path,
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return {
            "id": row.id,
            "filename": row.filename,
            "class_label": row.class_label,
            "storage_path": row.storage_path,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
    finally:
        session.close()


def list_uploaded_images(limit: int = 200) -> List[Dict[str, Any]]:
    session = SessionLocal()
    try:
        rows = (
            session.query(UploadedImage)
            .order_by(UploadedImage.created_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "filename": r.filename,
                "class_label": r.class_label,
                "storage_path": r.storage_path,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    finally:
        session.close()


def create_training_run(trigger: str = "manual") -> int:
    session = SessionLocal()
    try:
        run = TrainingRun(status="running", trigger=trigger)
        session.add(run)
        session.commit()
        session.refresh(run)
        return run.id
    finally:
        session.close()


def finish_training_run(
    run_id: int,
    status: str,
    metrics: Optional[Dict[str, Any]] = None,
    message: Optional[str] = None,
) -> None:
    session = SessionLocal()
    try:
        run = session.get(TrainingRun, run_id)
        if not run:
            return
        run.status = status
        run.finished_at = datetime.now(timezone.utc)
        run.message = message
        if metrics:
            run.accuracy = metrics.get("accuracy")
            run.loss = metrics.get("loss")
            run.f1_score = metrics.get("f1_score")
            run.precision = metrics.get("precision")
            run.recall = metrics.get("recall")
            run.n_train = metrics.get("n_train")
        session.commit()
    finally:
        session.close()


def list_training_runs(limit: int = 50) -> List[Dict[str, Any]]:
    session = SessionLocal()
    try:
        rows = (
            session.query(TrainingRun)
            .order_by(TrainingRun.started_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "status": r.status,
                "trigger": r.trigger,
                "accuracy": r.accuracy,
                "loss": r.loss,
                "f1_score": r.f1_score,
                "precision": r.precision,
                "recall": r.recall,
                "n_train": r.n_train,
                "message": r.message,
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
            }
            for r in rows
        ]
    finally:
        session.close()
