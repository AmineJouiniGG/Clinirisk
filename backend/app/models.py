import json
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    Text,
)
from sqlalchemy.orm import relationship
from backend.app.database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(100), nullable=True)
    role = Column(String(20), default="clinician")  # "clinician" ou "admin"
    is_active = Column(Boolean, default=False)  # Compte validé par admin
    is_admin = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)

    patients = relationship("Patient", back_populates="creator")
    decisions = relationship("DoctorDecision", back_populates="doctor")
    audit_logs = relationship("AuditLog", back_populates="user")


class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    patient_code = Column(String(50), unique=True, index=True, nullable=False)  # Anonymisation INPDP
    first_name = Column(String(50), nullable=False)  # Fictif
    last_name = Column(String(50), nullable=False)   # Fictif
    age = Column(Integer, nullable=False)
    gender = Column(String(10), nullable=False)      # "M" ou "F"
    disease_type = Column(String(30), nullable=False)  # "diabetes", "heart", "kidney"
    
    # Données cliniques brutes stockées au format JSON
    clinical_data_json = Column(Text, nullable=False)
    
    # Résultats calculés rigoureusement par le modèle
    risk_score = Column(Float, nullable=False)       # ex: 87.4
    ci_lower = Column(Float, nullable=False)         # ex: 81.8
    ci_upper = Column(Float, nullable=False)         # ex: 92.3
    risk_category = Column(String(20), nullable=False)  # "ELEVE", "MODERE", "FAIBLE"
    
    # Explications SHAP stockées en JSON
    shap_summary_json = Column(Text, nullable=True)

    created_at = Column(DateTime, default=utcnow)
    created_by = Column(Integer, ForeignKey("users.id"), nullable=True)

    creator = relationship("User", back_populates="patients")
    decisions = relationship("DoctorDecision", back_populates="patient", cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="patient")

    @property
    def clinical_data(self):
        try:
            return json.loads(self.clinical_data_json)
        except Exception:
            return {}

    @property
    def shap_summary(self):
        try:
            return json.loads(self.shap_summary_json) if self.shap_summary_json else {}
        except Exception:
            return {}


class DoctorDecision(Base):
    __tablename__ = "doctor_decisions"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    doctor_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    decision = Column(String(50), nullable=False)  # ex: "CONFIRMED_HIGH_RISK", "ADJUSTED_LOW_RISK"
    clinical_note = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow)

    patient = relationship("Patient", back_populates="decisions")
    doctor = relationship("User", back_populates="decisions")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=True)
    action = Column(String(50), nullable=False)  # "LOGIN", "VIEW_PATIENT", "CALCULATE_RISK", etc.
    details = Column(Text, nullable=True)
    ip_address = Column(String(45), nullable=True)
    timestamp = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="audit_logs")
    patient = relationship("Patient", back_populates="audit_logs")
