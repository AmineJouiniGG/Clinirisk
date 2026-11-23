import io
import json
import secrets
from typing import List, Optional
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Query, Request
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models import User, Patient, DoctorDecision, AuditLog
from backend.app.schemas import (
    PatientCreate,
    PatientResponse,
    DoctorDecisionCreate,
    DoctorDecisionResponse,
    CSVImportResult,
    DiabetesInput,
    HeartInput,
    KidneyInput,
)
from backend.app.security import get_current_user
from backend.app.services.ml_service import ml_engine
from ml.data_quality_report import audit_dataframe

router = APIRouter(prefix="/patients", tags=["Gestion & Triage des Patients"])


def validate_clinical_inputs(disease_type: str, data: dict, age: int = 45, gender: str = "M") -> dict:
    """Vérifie la cohérence physiologique des variables saisies via Pydantic et normalise le profil."""
    data = dict(data)
    data["age"] = age
    data["sex"] = 1 if gender.upper() == "M" else 0

    try:
        if disease_type == "diabetes":
            validated = DiabetesInput(**data)
            return validated.model_dump()
        elif disease_type == "heart":
            validated = HeartInput(**data)
            return validated.model_dump()
        elif disease_type == "kidney":
            if "bu" not in data or data["bu"] is None:
                data["bu"] = 50.0
            validated = KidneyInput(**data)
            return validated.model_dump()
        else:
            return data
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Incohérence biologique détectée : {str(e)}",
        )


@router.post("", response_model=PatientResponse, status_code=status.HTTP_201_CREATED)
def create_patient_and_assess_risk(
    patient_in: PatientCreate,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Saisie d'un patient, calcul en temps réel du risque calibré,
    de l'IC 95 % (1000 tirages bootstrap) et des explications SHAP.
    """
    # 1. Validation clinique stricte et assainissement des biomarqueurs
    sanitized_data = validate_clinical_inputs(
        patient_in.disease_type,
        patient_in.clinical_data,
        patient_in.age,
        patient_in.gender,
    )
    patient_in.clinical_data = sanitized_data

    # 2. Générer le code anonymisé INPDP (ex: PAT-9382)
    code_suffix = secrets.token_hex(2).upper()
    patient_code = f"PAT-{patient_in.disease_type[:3].upper()}-{code_suffix}"

    # 3. Inférence prédictive complète
    inference = ml_engine.predict(patient_in.disease_type, patient_in.clinical_data)

    # 4. Enregistrement en base de données
    new_patient = Patient(
        patient_code=patient_code,
        first_name=patient_in.first_name,
        last_name=patient_in.last_name,
        age=patient_in.age,
        gender=patient_in.gender,
        disease_type=patient_in.disease_type,
        clinical_data_json=json.dumps(patient_in.clinical_data),
        risk_score=inference["risk_score"],
        ci_lower=inference["ci_lower"],
        ci_upper=inference["ci_upper"],
        risk_category=inference["risk_category"],
        shap_summary_json=json.dumps(inference["shap_summary"]),
        created_by=current_user.id,
    )
    db.add(new_patient)
    db.commit()
    db.refresh(new_patient)

    # 5. Journalisation d'audit médico-légale
    client_ip = request.client.host if request.client else "unknown"
    audit = AuditLog(
        user_id=current_user.id,
        patient_id=new_patient.id,
        action="CALCULATE_RISK",
        details=f"Évaluation {patient_in.disease_type}: Risque {inference['risk_score']}% {inference['confidence_interval_display']}",
        ip_address=client_ip,
    )
    db.add(audit)
    db.commit()

    return {
        "id": new_patient.id,
        "patient_code": new_patient.patient_code,
        "first_name": new_patient.first_name,
        "last_name": new_patient.last_name,
        "age": new_patient.age,
        "gender": new_patient.gender,
        "disease_type": new_patient.disease_type,
        "clinical_data": new_patient.clinical_data,
        "risk_score": new_patient.risk_score,
        "ci_lower": new_patient.ci_lower,
        "ci_upper": new_patient.ci_upper,
        "confidence_interval_display": f"[{new_patient.ci_lower} % – {new_patient.ci_upper} %]",
        "risk_category": new_patient.risk_category,
        "shap_summary": new_patient.shap_summary,
        "created_at": new_patient.created_at,
    }


@router.get("", response_model=List[PatientResponse])
def get_patients_triage(
    disease_type: Optional[str] = Query(None, description="Filtrer par pathologie"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retourne la liste des patients TRIÉS PAR RISQUE DÉCROISSANT (Triage Clinique).
    Permet aux médecins de prioriser immédiatement les patients les plus critiques.
    """
    query = db.query(Patient)
    if disease_type:
        query = query.filter(Patient.disease_type == disease_type)

    # Tri par risque décroissant
    patients = query.order_by(Patient.risk_score.desc()).all()

    response = []
    for p in patients:
        response.append({
            "id": p.id,
            "patient_code": p.patient_code,
            "first_name": p.first_name,
            "last_name": p.last_name,
            "age": p.age,
            "gender": p.gender,
            "disease_type": p.disease_type,
            "clinical_data": p.clinical_data,
            "risk_score": p.risk_score,
            "ci_lower": p.ci_lower,
            "ci_upper": p.ci_upper,
            "confidence_interval_display": f"[{p.ci_lower} % – {p.ci_upper} %]",
            "risk_category": p.risk_category,
            "shap_summary": p.shap_summary,
            "created_at": p.created_at,
        })
    return response


@router.get("/{patient_id}", response_model=PatientResponse)
def get_patient_detail(
    patient_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Fiche patient complète avec score calibré, IC 95% et contributions SHAP.
    Consigne une entrée dans la piste d'audit.
    """
    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Dossier patient introuvable.")

    client_ip = request.client.host if request.client else "unknown"
    audit = AuditLog(
        user_id=current_user.id,
        patient_id=patient.id,
        action="VIEW_PATIENT",
        details=f"Consultation fiche de {patient.patient_code} par {current_user.username}",
        ip_address=client_ip,
    )
    db.add(audit)
    db.commit()

    return {
        "id": patient.id,
        "patient_code": patient.patient_code,
        "first_name": patient.first_name,
        "last_name": patient.last_name,
        "age": patient.age,
        "gender": patient.gender,
        "disease_type": patient.disease_type,
        "clinical_data": patient.clinical_data,
        "risk_score": patient.risk_score,
        "ci_lower": patient.ci_lower,
        "ci_upper": patient.ci_upper,
        "confidence_interval_display": f"[{patient.ci_lower} % – {patient.ci_upper} %]",
        "risk_category": patient.risk_category,
        "shap_summary": patient.shap_summary,
        "created_at": patient.created_at,
    }


@router.post("/{patient_id}/decision", response_model=DoctorDecisionResponse)
def add_doctor_clinical_decision(
    patient_id: int,
    decision_in: DoctorDecisionCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Permet au médecin d'apposer son avis clinique, de valider ou corriger
    le niveau d'urgence suggéré par l'algorithme.
    """
    patient = db.query(Patient).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient introuvable.")

    decision = DoctorDecision(
        patient_id=patient.id,
        doctor_id=current_user.id,
        decision=decision_in.decision,
        clinical_note=decision_in.clinical_note,
    )
    db.add(decision)
    db.commit()
    db.refresh(decision)

    audit = AuditLog(
        user_id=current_user.id,
        patient_id=patient.id,
        action="DOCTOR_DECISION",
        details=f"Décision médecin : {decision_in.decision} - Note: {decision_in.clinical_note[:50]}...",
    )
    db.add(audit)
    db.commit()

    return decision


@router.get("/{patient_id}/decisions", response_model=List[DoctorDecisionResponse])
def get_patient_decisions(
    patient_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Historique des avis médicaux portés sur ce patient."""
    return (
        db.query(DoctorDecision)
        .filter(DoctorDecision.patient_id == patient_id)
        .order_by(DoctorDecision.created_at.desc())
        .all()
    )


@router.post("/import", response_model=CSVImportResult)
async def import_patients_csv(
    file: UploadFile = File(...),
    disease_type: str = Query("diabetes", pattern="^(diabetes|heart|kidney)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Import de patients en masse depuis un fichier CSV avec contrôle qualité automatique.
    Vérifie les doublons (anti-leakage) et les zéros aberrants.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Format de fichier non supporté. Veuillez soumettre un CSV.")

    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de lecture du CSV : {str(e)}")

    # Audit qualité automatique du fichier téléversé
    qc_report = audit_dataframe(df, dataset_name=file.filename)

    imported_ids = []
    error_count = 0

    for idx, row in df.iterrows():
        try:
            row_dict = row.dropna().to_dict()
            first_name = str(row_dict.pop("first_name", f"Patient_{idx+1}"))
            last_name = str(row_dict.pop("last_name", "Fictif"))
            age = int(row_dict.get("age", 45))
            gender = str(row_dict.pop("gender", "M")).upper()
            if gender not in ["M", "F"]:
                gender = "M"

            inference = ml_engine.predict(disease_type, row_dict)
            code_suffix = secrets.token_hex(2).upper()
            patient_code = f"IMP-{disease_type[:3].upper()}-{code_suffix}"

            p = Patient(
                patient_code=patient_code,
                first_name=first_name,
                last_name=last_name,
                age=age,
                gender=gender,
                disease_type=disease_type,
                clinical_data_json=json.dumps(row_dict),
                risk_score=inference["risk_score"],
                ci_lower=inference["ci_lower"],
                ci_upper=inference["ci_upper"],
                risk_category=inference["risk_category"],
                shap_summary_json=json.dumps(inference["shap_summary"]),
                created_by=current_user.id,
            )
            db.add(p)
            db.commit()
            db.refresh(p)
            imported_ids.append(p.id)
        except Exception:
            error_count += 1
            db.rollback()

    audit = AuditLog(
        user_id=current_user.id,
        action="IMPORT_CSV",
        details=f"Import CSV {file.filename}: {len(imported_ids)} patients intégrés, {error_count} erreurs. Score Qualité: {qc_report['quality_score']}/100",
    )
    db.add(audit)
    db.commit()

    return {
        "total_rows": len(df),
        "imported_count": len(imported_ids),
        "errors_count": error_count,
        "data_quality_report": qc_report,
        "imported_patient_ids": imported_ids,
    }
