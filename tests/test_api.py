import pytest
from unittest.mock import MagicMock
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database import Base
from backend.app.models import User, Patient, AuditLog
from backend.app.schemas import (
    UserCreate,
    UserLogin,
    PatientCreate,
    DoctorDecisionCreate,
)
from backend.app.routers.auth import register_user, login_for_access_token
from backend.app.routers.patients import (
    create_patient_and_assess_risk,
    get_patients_triage,
    get_patient_detail,
    add_doctor_clinical_decision,
)
from backend.app.routers.analytics import get_audit_trail
from backend.app.main import health_check

# Base de données SQLite en mémoire pour les tests unitaires
SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)


@pytest.fixture(scope="module")
def db_session():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


def test_health_check_endpoint():
    """Vérifie le point de contrôle santé et le disclaimer réglementaire (Loi 2004-63)."""
    res = health_check()
    assert res["status"] == "healthy"
    assert "Prototype académique" in res["disclaimer"]
    assert "Loi 2004-63" in res["tunisia_compliance"]


def test_register_and_auto_admin(db_session):
    """Le tout premier utilisateur enregistré devient automatiquement Administrateur actif."""
    user_in = UserCreate(
        username="dr_admin_test",
        email="admin@hopital.tn",
        password="SecurePassword2026!",
        full_name="Dr. Test Admin",
    )
    user = register_user(user_in, db=db_session)
    assert user.username == "dr_admin_test"
    assert user.is_active is True
    assert user.is_admin is True


def test_login_and_token(db_session):
    """Vérifie l'authentification et l'obtention du token JWT."""
    login_in = UserLogin(username="dr_admin_test", password="SecurePassword2026!")
    token_data = login_for_access_token(login_in, db=db_session)
    assert "access_token" in token_data
    assert token_data["token_type"] == "bearer"


def test_patient_assessment_with_shap_and_ci(db_session):
    """Vérifie la création d'un patient avec calcul de risque, IC 95% et contributions SHAP."""
    admin_user = db_session.query(User).filter_by(username="dr_admin_test").first()
    mock_request = MagicMock()
    mock_request.client.host = "127.0.0.1"

    patient_in = PatientCreate(
        first_name="Fictif",
        last_name="Patient",
        age=56,
        gender="M",
        disease_type="diabetes",
        clinical_data={
            "glucose": 170.0,
            "bmi": 33.5,
            "blood_pressure": 84.0,
            "skin_thickness": 30.0,
            "insulin": 190.0,
            "diabetes_pedigree": 0.68,
            "pregnancies": 0,
            "age": 56,
        },
    )

    res = create_patient_and_assess_risk(patient_in, request=mock_request, current_user=admin_user, db=db_session)
    assert res["risk_score"] > 0
    assert res["ci_lower"] <= res["risk_score"] <= res["ci_upper"]
    assert res["risk_category"] in ["ELEVE", "MODERE", "FAIBLE"]
    assert "top_5_risk_factors" in res["shap_summary"]
    assert len(res["shap_summary"]["top_5_risk_factors"]) > 0


def test_patient_triage_ordering(db_session):
    """Vérifie que la file de triage retourne les patients triés par risque décroissant."""
    admin_user = db_session.query(User).filter_by(username="dr_admin_test").first()
    mock_request = MagicMock()
    mock_request.client.host = "127.0.0.1"

    # Ajouter un second patient à profil faible risque
    p_low = PatientCreate(
        first_name="Profil",
        last_name="Sain",
        age=25,
        gender="F",
        disease_type="diabetes",
        clinical_data={
            "glucose": 85.0,
            "bmi": 21.0,
            "blood_pressure": 65.0,
            "skin_thickness": 15.0,
            "insulin": 40.0,
            "diabetes_pedigree": 0.15,
            "pregnancies": 0,
            "age": 25,
        },
    )
    create_patient_and_assess_risk(p_low, request=mock_request, current_user=admin_user, db=db_session)

    triage_list = get_patients_triage(disease_type=None, current_user=admin_user, db=db_session)
    assert len(triage_list) >= 2
    for i in range(len(triage_list) - 1):
        assert triage_list[i]["risk_score"] >= triage_list[i + 1]["risk_score"]


def test_doctor_decision_note(db_session):
    """Vérifie l'enregistrement de l'avis médical signé du médecin."""
    admin_user = db_session.query(User).filter_by(username="dr_admin_test").first()
    patient = db_session.query(Patient).first()

    decision_in = DoctorDecisionCreate(
        decision="CONFIRMED_HIGH_RISK",
        clinical_note="Surveillance accrue prescrite. Bilan d'hémoglobine glyquée HbA1c demandé.",
    )
    dec = add_doctor_clinical_decision(patient.id, decision_in, current_user=admin_user, db=db_session)
    assert dec.decision == "CONFIRMED_HIGH_RISK"
    assert "HbA1c" in dec.clinical_note


def test_audit_trail_recorded(db_session):
    """Vérifie que la piste d'audit médico-légale est alimentée conformément à la loi 2004-63."""
    admin_user = db_session.query(User).filter_by(username="dr_admin_test").first()
    logs = get_audit_trail(limit=50, current_user=admin_user, db=db_session)
    assert len(logs) > 0
    actions = [l["action"] for l in logs]
    assert "CALCULATE_RISK" in actions or "REGISTER" in actions
