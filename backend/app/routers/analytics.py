from typing import List, Dict, Any
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import AuditLog, User
from backend.app.security import get_current_user
from ml.pipeline import evaluate_data_leakage_impact

router = APIRouter(prefix="/analytics", tags=["Traçabilité, Audit & Contrôle Qualité"])


@router.get("/audit", response_model=List[Dict[str, Any]])
def get_audit_trail(
    limit: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Registre d'audit médico-légal obligatoire (Loi 2004-63 / INPDP).
    Trace l'identité des soignants, les identifiants patients consultés, les actions et les timestamps.
    """
    logs = db.query(AuditLog).order_by(AuditLog.timestamp.desc()).limit(limit).all()

    result = []
    for log in logs:
        user_name = log.user.username if log.user else "Système"
        patient_code = log.patient.patient_code if log.patient else "-"
        result.append({
            "id": log.id,
            "username": user_name,
            "patient_code": patient_code,
            "action": log.action,
            "details": log.details,
            "ip_address": log.ip_address or "127.0.0.1",
            "timestamp": log.timestamp.isoformat(),
        })
    return result


@router.get("/data-leakage-benchmark")
def get_leakage_benchmark(current_user: User = Depends(get_current_user)):
    """
    Retourne la démonstration empirique de la fuite de données (Data Leakage)
    sur le dataset Heart (1025 lignes Kaggle avec duplications vs 303 lignes Cleveland uniques).
    Point clé pour la soutenance académique.
    """
    return evaluate_data_leakage_impact()
