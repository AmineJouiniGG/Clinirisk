import math
from datetime import datetime
from typing import Optional, List, Dict, Any, Union, Literal
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictFloat,
    StrictInt,
    field_validator,
)


# =====================================================================
# Validation Clinique Rigoureuse (Plages Physiologiques Humaines)
# =====================================================================

class DiabetesInput(BaseModel):
    pregnancies: int = Field(default=0, ge=0, le=25, description="Nombre de grossesses")
    glucose: float = Field(..., ge=40.0, le=600.0, description="Glycémie (mg/dL) - zéros rejetés")
    blood_pressure: float = Field(..., ge=40.0, le=260.0, description="Pression artérielle (mm Hg)")
    skin_thickness: float = Field(default=20.0, ge=0.0, le=100.0, description="Pli cutané (mm)")
    insulin: float = Field(default=80.0, ge=0.0, le=900.0, description="Insulinémie (µU/mL)")
    bmi: float = Field(..., ge=10.0, le=75.0, description="Indice de masse corporelle (kg/m²)")
    diabetes_pedigree: float = Field(default=0.45, ge=0.01, le=3.0, description="Score héréditaire")
    age: int = Field(default=45, ge=1, le=120, description="Âge du patient")

    @field_validator("glucose")
    def validate_glucose(cls, v):
        if v < 40.0:
            raise ValueError("Une glycémie inférieure à 40 mg/dL est incompatible avec la vie ou erronée.")
        return v

    @field_validator("blood_pressure")
    def validate_bp(cls, v):
        if v < 40.0:
            raise ValueError("Une pression artérielle diastolique inférieure à 40 mmHg est aberrante.")
        return v


class HeartInput(BaseModel):
    """Variables du modèle EBM cardiaque (ml/heart_model.py, dataset D1). None = non mesuré."""
    age: int = Field(default=55, ge=18, le=100)
    sex: int = Field(default=1, ge=0, le=1, description="1 = Homme, 0 = Femme")
    chest_pain_type: int = Field(..., ge=1, le=4, description="1 angor typique, 2 atypique, 3 non angineuse, 4 asymptomatique")
    resting_bp_s: Optional[float] = Field(default=None, ge=60.0, le=250.0, description="Tension artérielle au repos (mm Hg)")
    cholesterol: Optional[float] = Field(default=None, ge=80.0, le=700.0, description="Cholestérol sérique (mg/dL)")
    fasting_blood_sugar: Optional[int] = Field(default=0, ge=0, le=1, description="Glycémie à jeun > 120 mg/dL")
    resting_ecg: Optional[int] = Field(default=0, ge=0, le=2, description="0 normal, 1 anomalie ST-T, 2 HVG")
    max_heart_rate: float = Field(..., ge=50.0, le=230.0, description="Fréquence cardiaque max (bpm)")
    exercise_angina: Optional[int] = Field(default=0, ge=0, le=1, description="Angine d'effort (1=Oui, 0=Non)")
    oldpeak: Optional[float] = Field(default=0.0, ge=-3.0, le=7.0, description="Dépression ST (mm)")
    ST_slope: Optional[int] = Field(default=None, ge=1, le=3, description="1 ascendante, 2 plate, 3 descendante")

    @field_validator("*", mode="before")
    def empty_to_none(cls, v, info):
        # Champ vide -> inconnu ; 0 sur cholestérol / tension / pente ST = non mesuré (convention D1)
        if v == "" or (v == 0 and info.field_name in ("cholesterol", "resting_bp_s", "ST_slope")):
            return None
        return v


class KidneyInput(BaseModel):
    age: int = Field(default=50, ge=1, le=120)
    bp: float = Field(..., ge=40.0, le=220.0, description="Pression artérielle")
    sg: float = Field(default=1.015, ge=1.000, le=1.035, description="Densité urinaire")
    bgr: float = Field(..., ge=40.0, le=550.0, description="Glycémie aléatoire (mg/dL)")
    bu: float = Field(default=50.0, ge=5.0, le=250.0, description="Urée sanguine (mg/dL)")
    sc: float = Field(..., ge=0.1, le=25.0, description="Créatinine sérique (mg/dL)")
    hemo: float = Field(..., ge=3.0, le=22.0, description="Hémoglobine (g/dL)")
    rbc: str = Field(default="normal", description="'normal' ou 'abnormal'")
    htn: str = Field(default="no", description="'yes' ou 'no'")
    appet: str = Field(default="good", description="'good' ou 'poor'")


CKDResearchNumber = StrictInt | StrictFloat


class CKDResearchFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    age: StrictInt = Field(..., ge=1, le=120)
    bp: CKDResearchNumber
    bgr: CKDResearchNumber
    bu: CKDResearchNumber
    sc: CKDResearchNumber
    sod: CKDResearchNumber
    pot: CKDResearchNumber
    hemo: CKDResearchNumber
    pcv: CKDResearchNumber
    wbcc: CKDResearchNumber
    rbcc: CKDResearchNumber
    sg: Literal[1.005, 1.01, 1.015, 1.02, 1.025]
    al: StrictInt = Field(..., ge=0, le=5)
    su: StrictInt = Field(..., ge=0, le=5)
    rbc: Literal["normal", "abnormal"]
    pc: Literal["normal", "abnormal"]
    pcc: Literal["present", "notpresent"]
    ba: Literal["present", "notpresent"]
    htn: Literal["yes", "no"]
    dm: Literal["yes", "no"]
    cad: Literal["yes", "no"]
    appet: Literal["good", "poor"]
    pe: Literal["yes", "no"]
    ane: Literal["yes", "no"]

    @field_validator(
        "bp",
        "bgr",
        "bu",
        "sc",
        "sod",
        "pot",
        "hemo",
        "pcv",
        "wbcc",
        "rbcc",
        "sg",
    )
    @classmethod
    def validate_finite_positive_measurements(cls, value):
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or numeric_value <= 0:
            raise ValueError("Measurement must be finite and greater than zero.")
        return value


class CKDResearchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    features: CKDResearchFeatures


class CKDResearchPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    predicted_class: Literal["ckd", "notckd"]
    ckd_probability: FiniteFloat = Field(..., ge=0, le=1)
    model_name: str
    model_version: str
    schema_version: str
    disclaimer: str


class CKDResearchReadiness(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["ready", "unavailable", "incompatible"]
    ready: bool
    model_version: Optional[str] = None
    schema_version: Optional[str] = None


# =====================================================================
# Schémas Patients & Inférence
# =====================================================================

class PatientCreate(BaseModel):
    first_name: str = Field(..., min_length=2, max_length=50)
    last_name: str = Field(..., min_length=2, max_length=50)
    age: int = Field(..., ge=1, le=120)
    gender: str = Field(..., pattern="^(M|F)$")
    disease_type: str = Field(..., pattern="^(diabetes|heart|kidney)$")
    clinical_data: Dict[str, Any]


class SHAPContribution(BaseModel):
    feature: str
    label: str
    patient_value: Any
    reference_value: Any
    impact_percentage: float
    direction: str


class SHAPSummary(BaseModel):
    base_risk_score: float
    top_5_risk_factors: List[SHAPContribution]
    top_5_protective_factors: List[SHAPContribution]


class ConfidenceInterval(BaseModel):
    lower: float
    upper: float
    display: str


class PatientResponse(BaseModel):
    id: int
    patient_code: str
    first_name: str
    last_name: str
    age: int
    gender: str
    disease_type: str
    clinical_data: Dict[str, Any]
    risk_score: float
    ci_lower: float
    ci_upper: float
    confidence_interval_display: str
    risk_category: str
    shap_summary: Optional[Dict[str, Any]] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# =====================================================================
# Décision Médicale (Avis du Médecin)
# =====================================================================

class DoctorDecisionCreate(BaseModel):
    decision: str = Field(..., description="ex: 'CONFIRMED_HIGH_RISK', 'OVERRIDDEN_LOW_RISK', 'FURTHER_EXAMS'")
    clinical_note: str = Field(..., min_length=5, max_length=2000)


class DoctorDecisionResponse(BaseModel):
    id: int
    patient_id: int
    doctor_id: int
    decision: str
    clinical_note: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# =====================================================================
# Authentification & Utilisateurs
# =====================================================================

class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=30)
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(..., min_length=6)
    full_name: Optional[str] = None


class UserLogin(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: int
    username: str
    email: str
    full_name: Optional[str]
    role: str
    is_active: bool
    is_admin: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class Token(BaseModel):
    access_token: str
    token_type: str
    user: UserOut


class UserApproval(BaseModel):
    is_active: bool
    role: Optional[str] = "clinician"


# =====================================================================
# Import CSV & Audit
# =====================================================================

class CSVImportResult(BaseModel):
    total_rows: int
    imported_count: int
    errors_count: int
    data_quality_report: Dict[str, Any]
    imported_patient_ids: List[int]
