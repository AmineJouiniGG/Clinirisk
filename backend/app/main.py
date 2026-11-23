import os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.app.config import settings
from backend.app.database import engine, Base
from backend.app.routers import auth, patients, analytics
from backend.app.services.ml_service import ml_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialisation au démarrage : création des tables SQL et chargement des modèles ML."""
    print("------------------------------------------------------------------")
    print(f"Démarrage de {settings.PROJECT_NAME} v{settings.VERSION}")
    print(f"Avertissement : {settings.LEGAL_DISCLAIMER}")
    print("------------------------------------------------------------------")
    
    # 1. Initialiser le schéma de base de données
    Base.metadata.create_all(bind=engine)
    print("[Base de Données] Schémas et tables synchronisés.")

    # 2. Charger les artefacts d'apprentissage automatique en mémoire
    ml_engine.load_artifacts()
    if ml_engine.is_loaded:
        print("[ML Service] Modèles prédictifs chargés en mémoire avec succès.")
    else:
        print("[ML Service] Modèles physiques non trouvés. Moteur analytique calibré actif.")

    yield

    print("[Arrêt] Fermeture propre des ressources Clinirisk.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Plateforme académique d'aide à la décision clinique et stratification du risque.",
    lifespan=lifespan,
)

# Configuration CORS stricte
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Ajoute les en-têtes HTTP de sécurité recommandés par l'ANSSI / OWASP."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


# Inclusion des routeurs API
app.include_router(auth.router, prefix=settings.API_PREFIX)
app.include_router(patients.router, prefix=settings.API_PREFIX)
app.include_router(analytics.router, prefix=settings.API_PREFIX)


@app.get("/health", tags=["Système"])
def health_check():
    """Contrôle d'état de l'application et rappel réglementaire."""
    return {
        "status": "healthy",
        "version": settings.VERSION,
        "models_loaded": ml_engine.is_loaded,
        "disclaimer": settings.LEGAL_DISCLAIMER,
        "tunisia_compliance": "Loi 2004-63 / INPDP (Données dé-identifiées et patients fictifs uniquement)",
    }


# Montage du frontend statique moderne
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend_index():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {"message": "Frontend non configuré. Accédez à /docs pour l'API Swagger."}
