import pytest
from pydantic import ValidationError
from backend.app.schemas import DiabetesInput, HeartInput, KidneyInput


def test_glucose_zero_rejected():
    """Vérifie que la glycémie = 0 est strictement rejetée (valeur manquante non déclarée)."""
    with pytest.raises(ValidationError):
        DiabetesInput(
            glucose=0.0,  # Impossible biologiquement
            blood_pressure=80.0,
            bmi=25.0,
            age=40,
        )


def test_glucose_negative_or_extreme_rejected():
    """Vérifie le rejet des valeurs physiologiques aberrantes."""
    with pytest.raises(ValidationError):
        DiabetesInput(
            glucose=35.0,  # En dessous de 40 mg/dL
            blood_pressure=80.0,
            bmi=25.0,
            age=40,
        )
    with pytest.raises(ValidationError):
        DiabetesInput(
            glucose=750.0,  # Au dessus de 600 mg/dL
            blood_pressure=80.0,
            bmi=25.0,
            age=40,
        )


def test_blood_pressure_validation():
    """Vérifie le rejet d'une pression diastolique inférieure à 40 mmHg."""
    with pytest.raises(ValidationError):
        DiabetesInput(
            glucose=110.0,
            blood_pressure=20.0,  # Aberrant
            bmi=25.0,
            age=40,
        )


def test_valid_clinical_inputs_pass():
    """Vérifie qu'un profil médical valide est accepté sans erreur."""
    valid_pima = DiabetesInput(
        pregnancies=2,
        glucose=135.0,
        blood_pressure=76.0,
        skin_thickness=25.0,
        insulin=110.0,
        bmi=28.4,
        diabetes_pedigree=0.52,
        age=45,
    )
    assert valid_pima.glucose == 135.0
    assert valid_pima.bmi == 28.4
