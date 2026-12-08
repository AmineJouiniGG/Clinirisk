from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List

from backend.app.database import get_db
from backend.app.models import User, AuditLog
from backend.app.schemas import UserCreate, UserLogin, UserOut, Token, UserApproval
from backend.app.security import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user,
    get_current_admin_user,
)

router = APIRouter(prefix="/auth", tags=["Authentification & Accréditation"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register_user(user_in: UserCreate, db: Session = Depends(get_db)):
    """
    Inscription d'un soignant.
    Conformité : Le compte est inactif (is_active=False) par défaut et doit être validé par l'admin.
    Exception ergonomique : Le tout premier compte créé devient automatiquement Administrateur Actif.
    """
    existing_user = db.query(User).filter(
        (User.username == user_in.username) | (User.email == user_in.email)
    ).first()
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Ce nom d'utilisateur ou cet email est déjà enregistré.",
        )

    # Détecter si c'est le premier utilisateur de la plateforme
    total_users = db.query(User).count()
    is_first = total_users == 0

    new_user = User(
        username=user_in.username,
        email=user_in.email,
        hashed_password=hash_password(user_in.password),
        full_name=user_in.full_name or user_in.username,
        role="admin" if is_first else "clinician",
        is_active=True if is_first else False,  # Premier utilisateur auto-validé
        is_admin=is_first,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    # Journalisation d'audit
    audit = AuditLog(
        user_id=new_user.id,
        action="REGISTER",
        details=f"Création de compte (Rôle: {new_user.role}, Actif: {new_user.is_active})",
    )
    db.add(audit)
    db.commit()

    return new_user


@router.post("/login", response_model=Token)
def login_for_access_token(credentials: UserLogin, db: Session = Depends(get_db)):
    """Connexion et délivrance du JWT."""
    user = db.query(User).filter(User.username == credentials.username).first()
    if not user or not verify_password(credentials.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identifiants incorrects.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Compte en attente d'approbation par le médecin responsable.",
        )

    access_token = create_access_token(data={"sub": user.username, "role": user.role})

    # Consigner la connexion dans l'audit
    audit = AuditLog(
        user_id=user.id,
        action="LOGIN",
        details="Connexion réussie au portail soignant",
    )
    db.add(audit)
    db.commit()

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": user,
    }


@router.get("/me", response_model=UserOut)
def read_current_user(current_user: User = Depends(get_current_user)):
    """Retourne les informations du soignant connecté."""
    return current_user


@router.get("/users", response_model=List[UserOut])
def list_users(
    admin: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db),
):
    """(Admin) Liste de tous les utilisateurs et comptes en attente d'approbation."""
    return db.query(User).order_by(User.id.desc()).all()


@router.put("/users/{user_id}/approve", response_model=UserOut)
def approve_user(
    user_id: int,
    approval: UserApproval,
    admin: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db),
):
    """(Admin) Valide l'accès d'un compte soignant."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")

    user.is_active = approval.is_active
    if approval.role:
        user.role = approval.role
    db.commit()
    db.refresh(user)

    audit = AuditLog(
        user_id=admin.id,
        action="USER_APPROVAL",
        details=f"Validation compte {user.username}: is_active={user.is_active}, role={user.role}",
    )
    db.add(audit)
    db.commit()

    return user
