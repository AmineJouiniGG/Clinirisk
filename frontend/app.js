/**
 * CliniRisk — Script d'interface utilisateur (Fidèle aux maquettes et slides de présentation)
 */

const API_BASE = "/api";
const CKD_RESEARCH_FIELDS = [
  "age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc",
  "rbcc", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "htn", "dm",
  "cad", "appet", "pe", "ane",
];
const CKD_RESEARCH_NUMERIC_FIELDS = new Set([
  "age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc",
  "rbcc", "sg", "al", "su",
]);
const CKD_RESEARCH_INTEGER_FIELDS = new Set(["age", "al", "su"]);
let currentToken = localStorage.getItem("clinirisk_token") || null;
let currentUser = JSON.parse(localStorage.getItem("clinirisk_user") || "null");
let currentSelectedDisease = "diabetes";
let currentActivePatient = null;
let donutChartInstance = null;
let ckdResearchModelReady = false;

// =====================================================================
// Initialisation au chargement de la page
// =====================================================================
document.addEventListener("DOMContentLoaded", () => {
  checkAuthState();
  const form = document.getElementById("ckd-research-form");
  form?.querySelectorAll("input, select").forEach((field) => {
    field.addEventListener("input", () => field.setCustomValidity(""));
    field.addEventListener("change", () => field.setCustomValidity(""));
  });
  form?.addEventListener("reset", () => {
    window.setTimeout(() => {
      form.querySelectorAll("input, select").forEach((field) => field.setCustomValidity(""));
      document.getElementById("ckd-research-result")?.classList.add("hidden");
      clearCKDResearchMessage();
    }, 0);
  });
});

// =====================================================================
// AUTH STATE MACHINE — Source unique de vérité
// Appelée à l'init ET à chaque login/logout
// =====================================================================

/**
 * checkAuthState() — Point d'entrée unique pour l'état d'authentification.
 * - NON authentifié : affiche view-auth en plein écran, efface toutes données patients
 * - Authentifié : affiche app-container, charge le tableau de bord
 */
function checkAuthState() {
  const viewAuth = document.getElementById("view-auth");
  const appContainer = document.getElementById("app-container");

  if (!currentToken) {
    // --- ÉTAT DÉCONNECTÉ ---
    // 1. Montrer l'écran de connexion plein écran
    viewAuth?.classList.remove("hidden");
    viewAuth?.classList.add("flex");
    appContainer?.classList.add("hidden");
    appContainer?.classList.remove("flex");

    // 2. Effacer toutes les données patients du DOM (sécurité/RGPD)
    const patientsContainer = document.getElementById("patients-list-container");
    if (patientsContainer) patientsContainer.innerHTML = "";
    const shapBars = document.getElementById("shap-bars-container");
    if (shapBars) shapBars.innerHTML = "";
    currentActivePatient = null;
    document.getElementById("ckd-research-form")?.reset();
    document.getElementById("ckd-research-result")?.classList.add("hidden");
    clearCKDResearchMessage();
    renderCKDResearchReadiness("unavailable", "Connectez-vous pour accéder au formulaire de recherche.");

    // 3. Réinitialiser le formulaire d'auth sur "connexion"
    switchAuthSlide("connexion");

  } else {
    // --- ÉTAT CONNECTÉ ---
    // 1. Cacher l'écran auth, montrer l'application
    viewAuth?.classList.add("hidden");
    viewAuth?.classList.remove("flex");
    appContainer?.classList.remove("hidden");
    appContainer?.classList.add("flex");

    // 2. Mettre à jour le badge médecin dans la sidebar
    updateUserBadge();

    // 3. Naviguer vers le tableau de bord et charger les patients
    navigate("dashboard");
  }
}

// =====================================================================
// Navigation et Gestion des Vues (URL dynamique comme dans les slides)
// =====================================================================
function navigate(viewName) {
  const views = ["dashboard", "new-patient", "ckd-research", "patient-detail", "import-csv", "leakage-benchmark"];
  views.forEach((v) => {
    const el = document.getElementById(`view-${v}`);
    if (el) el.classList.add("hidden");
  });

  // Mise à jour visuelle des items du menu latéral
  document.querySelectorAll(".sidebar-item").forEach((btn) => {
    btn.classList.remove("bg-white/20", "text-white", "font-bold");
    btn.classList.add("text-white/80");
  });

  const navKey = viewName === "patient-detail" ? "fiches" : (viewName === "leakage-benchmark" ? "modele" : viewName);
  const activeNavBtn = document.getElementById(`nav-item-${navKey}`);
  if (activeNavBtn) {
    activeNavBtn.classList.add("bg-white/20", "text-white", "font-bold");
    activeNavBtn.classList.remove("text-white/80");
  }

  const targetView = document.getElementById(`view-${viewName}`);
  if (targetView) targetView.classList.remove("hidden");

  if (viewName === "dashboard") loadDashboardPatients();
  if (viewName === "leakage-benchmark") loadAuditLogs();
  if (viewName === "ckd-research") loadCKDResearchReadiness();
}

function renderCKDResearchReadiness(state, message = "") {
  const badge = document.getElementById("ckd-research-readiness");
  const messageEl = document.getElementById("ckd-research-readiness-message");
  const submitButton = document.getElementById("btn-submit-ckd-research");
  const labels = {
    loading: ["Vérification du modèle…", "bg-slate-100 text-slate-700", "bg-slate-400"],
    ready: ["Modèle prêt", "bg-emerald-50 text-emerald-800", "bg-emerald-500"],
    unavailable: ["Modèle indisponible", "bg-rose-50 text-rose-800", "bg-rose-500"],
    incompatible: ["Modèle incompatible", "bg-amber-50 text-amber-900", "bg-amber-500"],
  };
  const [label, badgeClasses, dotClass] = labels[state] || labels.unavailable;

  ckdResearchModelReady = state === "ready";
  if (submitButton) submitButton.disabled = !ckdResearchModelReady;
  if (badge) {
    badge.className = `inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-semibold ${badgeClasses}`;
    badge.replaceChildren();
    const dot = document.createElement("span");
    dot.className = `h-2 w-2 rounded-full ${dotClass}`;
    dot.setAttribute("aria-hidden", "true");
    const text = document.createElement("span");
    text.textContent = label;
    badge.append(dot, text);
  }
  if (messageEl) {
    messageEl.textContent = message;
    messageEl.classList.toggle("hidden", !message);
    messageEl.className = message
      ? "text-sm text-slate-600"
      : "hidden text-sm text-slate-600";
  }
}

async function loadCKDResearchReadiness() {
  renderCKDResearchReadiness("loading");
  try {
    const response = await fetch(`${API_BASE}/ckd/readiness`);
    if (!response.ok) {
      throw new Error(`L'état du modèle n'est pas disponible (HTTP ${response.status}).`);
    }

    const data = await response.json();
    if (data.status === "ready" && data.ready === true) {
      renderCKDResearchReadiness("ready", "Le modèle de recherche est disponible.");
      return;
    }
    if (data.status === "incompatible") {
      renderCKDResearchReadiness("incompatible", "Le modèle ou son manifeste n'est pas compatible avec ce serveur.");
      return;
    }
    renderCKDResearchReadiness("unavailable", "Le modèle de recherche n'est pas chargé. La prédiction est désactivée.");
  } catch (error) {
    renderCKDResearchReadiness(
      "unavailable",
      error instanceof TypeError
        ? "Impossible de joindre le serveur pour vérifier le modèle."
        : error.message,
    );
  }
}

function clearCKDResearchMessage() {
  const message = document.getElementById("ckd-research-form-error");
  if (!message) return;
  message.textContent = "";
  message.classList.add("hidden");
}

function getCKDResearchFeatures(form) {
  if (!form) {
    throw new Error("Le formulaire CKD Research est introuvable.");
  }
  if (!form.reportValidity()) return null;

  const features = {};
  for (const name of CKD_RESEARCH_FIELDS) {
    const field = form.elements.namedItem(name);
    if (!field) {
      throw new Error(`Le champ requis « ${name} » est absent du formulaire.`);
    }

    if (!CKD_RESEARCH_NUMERIC_FIELDS.has(name)) {
      features[name] = field.value;
      continue;
    }

    const value = field instanceof HTMLSelectElement
      ? Number(field.value)
      : field.valueAsNumber;
    const invalidInteger = CKD_RESEARCH_INTEGER_FIELDS.has(name) && !Number.isInteger(value);
    const invalidPositiveNumber = !CKD_RESEARCH_INTEGER_FIELDS.has(name) && (!Number.isFinite(value) || value <= 0);
    if (!Number.isFinite(value) || invalidInteger || invalidPositiveNumber) {
      field.setCustomValidity(
        CKD_RESEARCH_INTEGER_FIELDS.has(name)
          ? "Saisissez un nombre entier valide."
          : "Saisissez un nombre fini supérieur à zéro.",
      );
      field.reportValidity();
      return null;
    }
    features[name] = value;
  }
  return features;
}

function getCKDResearchAPIError(detail, fallback) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => item?.msg)
      .filter((message) => typeof message === "string");
    if (messages.length) return messages.join(" ");
  }
  if (detail && typeof detail === "object") {
    if (typeof detail.message === "string") return detail.message;
    if (typeof detail.code === "string") return detail.code;
  }
  return fallback;
}

async function submitCKDResearchPrediction(event) {
  event.preventDefault();
  if (!currentToken) {
    checkAuthState();
    return;
  }
  if (!ckdResearchModelReady) {
    showCKDResearchMessage("La prédiction est désactivée tant que le modèle n'est pas prêt.");
    return;
  }

  const form = document.getElementById("ckd-research-form");
  const submitButton = document.getElementById("btn-submit-ckd-research");
  let features;
  try {
    features = getCKDResearchFeatures(form);
  } catch (error) {
    showCKDResearchMessage(error.message);
    return;
  }
  if (!features) return;

  clearCKDResearchMessage();
  document.getElementById("ckd-research-result")?.classList.add("hidden");
  submitButton.disabled = true;
  submitButton.textContent = "Calcul en cours…";

  try {
    const response = await fetch(`${API_BASE}/ckd/predictions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${currentToken}`,
      },
      body: JSON.stringify({ features }),
    });

    let data;
    try {
      data = await response.json();
    } catch (error) {
      throw new Error("Le serveur a retourné une réponse illisible.");
    }

    if (response.status === 401) {
      logout();
      showToast("Votre session a expiré. Reconnectez-vous pour continuer.", "danger");
      return;
    }
    if (response.status === 403) {
      throw new Error("Votre compte n'est pas autorisé à effectuer cette requête.");
    }
    if (response.status === 422) {
      throw new Error(getCKDResearchAPIError(data.detail, "Les valeurs saisies ne respectent pas le schéma CKD."));
    }
    if (response.status === 503) {
      renderCKDResearchReadiness("unavailable", "Le modèle de recherche est actuellement indisponible ou incompatible.");
      throw new Error("Le modèle CKD Research n'est pas disponible. Réessayez après vérification de son état.");
    }
    if (response.status >= 500) {
      throw new Error("Le serveur n'a pas pu effectuer la prédiction. Réessayez plus tard.");
    }
    if (!response.ok) {
      throw new Error(getCKDResearchAPIError(data.detail, `La requête a échoué (HTTP ${response.status}).`));
    }

    if (
      !data
      || typeof data !== "object"
      || !["ckd", "notckd"].includes(data.predicted_class)
      || !Number.isFinite(data.ckd_probability)
      || data.ckd_probability < 0
      || data.ckd_probability > 1
      || typeof data.model_name !== "string"
      || typeof data.model_version !== "string"
      || typeof data.schema_version !== "string"
      || typeof data.disclaimer !== "string"
    ) {
      throw new Error("La réponse du serveur ne correspond pas au schéma CKD Research.");
    }
    renderCKDResearchResult(data);
  } catch (error) {
    showCKDResearchMessage(
      error instanceof TypeError
        ? "Impossible de joindre le serveur. Vérifiez votre connexion puis réessayez."
        : error.message,
    );
  } finally {
    submitButton.disabled = !ckdResearchModelReady;
    submitButton.textContent = "Calculer la prédiction de recherche";
  }
}

function renderCKDResearchResult(data) {
  document.getElementById("ckd-result-class").textContent = data.predicted_class;
  document.getElementById("ckd-result-probability").textContent =
    new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: 2 })
      .format(data.ckd_probability);
  document.getElementById("ckd-result-model").textContent = data.model_name;
  document.getElementById("ckd-result-model-version").textContent = data.model_version;
  document.getElementById("ckd-result-schema-version").textContent = data.schema_version;
  document.getElementById("ckd-result-disclaimer").textContent = data.disclaimer;
  document.getElementById("ckd-research-result").classList.remove("hidden");
}

function showCKDResearchMessage(message) {
  const element = document.getElementById("ckd-research-form-error");
  if (!element) return;
  element.textContent = message;
  element.classList.remove("hidden");
}

// =====================================================================
// Onglets Pathologies (Diabète, Cœur, Rein) dans Nouveau Patient
// =====================================================================
function selectDiseaseTab(disease) {
  currentSelectedDisease = disease;
  const diseases = ["diabetes", "heart", "kidney"];

  diseases.forEach((d) => {
    const btn = document.getElementById(`tab-btn-${d}`);
    const fields = document.getElementById(`fields-${d}`);
    if (d === disease) {
      btn.className = "disease-pill px-3.5 py-1.5 rounded-lg bg-clinipurple-700 text-white transition flex items-center space-x-1.5 shadow-sm font-bold";
      if (fields) fields.classList.remove("hidden");
    } else {
      btn.className = "disease-pill px-3.5 py-1.5 rounded-lg text-slate-600 hover:text-slate-900 transition flex items-center space-x-1.5 font-medium";
      if (fields) fields.classList.add("hidden");
    }
  });
}

// =====================================================================
// Authentification & Connexion (Slide 1 : Inscription / Connexion)
// =====================================================================

/**
 * Bascule entre les panneaux Connexion et Inscription dans view-auth
 * (utilisé aussi depuis openAuthModal pour compatibilité descendante)
 */
function openAuthModal(mode = "connexion") {
  // Si l'app est connectée, on ne fait rien (l'écran auth est caché)
  // Si déconnecté, on s'assure juste que le bon formulaire est visible
  if (!currentToken) {
    checkAuthState();
    switchAuthSlide(mode);
  }
}

function closeAuthModal() {
  // No-op — dans la nouvelle architecture, la modal n'existe plus.
  // Gardée pour compatibilité descendante avec d'anciens appels JS.
}

function switchAuthSlide(slide) {
  const leftConnexion = document.getElementById("auth-left-connexion");
  const leftInscription = document.getElementById("auth-left-inscription");
  const formConnexion = document.getElementById("form-box-connexion");
  const formInscription = document.getElementById("form-box-inscription");

  if (slide === "inscription") {
    leftConnexion?.classList.add("hidden");
    leftInscription?.classList.remove("hidden");
    formConnexion?.classList.add("hidden");
    formInscription?.classList.remove("hidden");
  } else {
    leftConnexion?.classList.remove("hidden");
    leftInscription?.classList.add("hidden");
    formConnexion?.classList.remove("hidden");
    formInscription?.classList.add("hidden");
  }
}

function setAuth(token, user) {
  currentToken = token;
  currentUser = user;
  localStorage.setItem("clinirisk_token", token);
  localStorage.setItem("clinirisk_user", JSON.stringify(user));
  checkAuthState();  // Transition vers l'app connectée
}

function logout() {
  currentToken = null;
  currentUser = null;
  localStorage.removeItem("clinirisk_token");
  localStorage.removeItem("clinirisk_user");
  showToast("Vous avez été déconnecté.", "info");
  checkAuthState();  // Transition vers l'écran de connexion plein écran
}

function updateUserBadge() {
  const nameEl = document.getElementById("user-display-name");
  const specialtyEl = document.getElementById("user-display-specialty");
  const avatarEl = document.getElementById("user-avatar-badge");
  if (currentUser) {
    const displayName = currentUser.full_name || currentUser.username;
    if (nameEl) nameEl.textContent = displayName;
    if (specialtyEl && currentUser.specialty) specialtyEl.textContent = currentUser.specialty;
    if (avatarEl) {
      const parts = displayName.split(" ");
      // Prend les initiales des deux premiers mots (ex: "Dr Amine" → "DA")
      avatarEl.textContent = parts.length > 1
        ? `${parts[0][0]}${parts[1][0]}`.toUpperCase()
        : displayName.substring(0, 2).toUpperCase();
    }
  }
}

async function handleAuthSubmit(event, mode) {
  event.preventDefault();
  const btn = mode === "login"
    ? document.getElementById("btn-login-submit")
    : document.getElementById("btn-register-submit");
  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> ${mode === "login" ? "Connexion..." : "Création..."}`;
  }

  try {
    if (mode === "login") {
      const username = document.getElementById("login-email").value.trim();
      const password = document.getElementById("login-password").value;

      const res = await fetch(`${API_BASE}/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Échec de connexion.");

      setAuth(data.access_token, data.user);
      showToast(`Bienvenue, ${data.user?.full_name || "Dr."} !`, "success");

    } else {
      const firstName = document.getElementById("reg-firstname").value.trim();
      const lastName = document.getElementById("reg-lastname").value.trim();
      const email = document.getElementById("reg-email").value.trim();
      const password = document.getElementById("reg-password").value;
      const confirm = document.getElementById("reg-confirm").value;

      if (password !== confirm) throw new Error("Les mots de passe ne correspondent pas.");

      const username = email.split("@")[0].replace(/\./g, "_");

      const res = await fetch(`${API_BASE}/auth/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username,
          email,
          password,
          full_name: `Dr ${firstName} ${lastName}`,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Erreur d'inscription.");

      showToast("Compte créé ! En attente de validation par l'administrateur.", "info");
      switchAuthSlide("connexion");
      const loginEl = document.getElementById("login-email");
      if (loginEl) loginEl.value = username;
    }
  } catch (err) {
    showToast(err.message, "danger");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = mode === "login" ? "Se connecter" : "Créer mon compte";
    }
  }
}

// =====================================================================
// Tableau de bord : Patients du jour (Exact Slide 3)
// =====================================================================
async function loadDashboardPatients() {
  if (!currentToken) return;  // Pas de requête si déconnecté
  const container = document.getElementById("patients-list-container");
  if (!container) return;

  const headers = { Authorization: `Bearer ${currentToken}` };

  try {
    const res = await fetch(`${API_BASE}/patients`, { headers });
    if (!res.ok) {
      if (res.status === 401) {
        currentToken = null;
        currentUser = null;
        localStorage.removeItem("clinirisk_token");
        localStorage.removeItem("clinirisk_user");
        checkAuthState();
        return;
      }
      throw new Error("Erreur de récupération des patients.");
    }

    const patients = await res.json();

    // Si la base est encore vide au premier lancement, peupler avec la cohorte fidèle du Slide 3
    if (patients.length === 0) {
      await seedSlidePatientsCohort();
      return;
    }

    renderDashboardList(patients);
  } catch (err) {
    console.error(err);
  }
}

function renderDashboardList(patients) {
  const container = document.getElementById("patients-list-container");
  if (!container) return;

  container.innerHTML = patients
    .map((p) => {
      // Déterminer la pilule de risque conforme au Slide 3
      let pillHtml = "";
      if (p.risk_score >= 70) {
        // Élevé • 87 % (Fond violet profond / texte blanc)
        pillHtml = `
          <span class="inline-flex items-center px-4 py-1.5 rounded-full text-xs font-black text-white bg-clinipurple-800 shadow-sm">
            Élevé • ${Math.round(p.risk_score)} %
          </span>`;
      } else if (p.risk_score >= 30) {
        // Moyen • 41 % (Fond mauve / texte blanc)
        pillHtml = `
          <span class="inline-flex items-center px-4 py-1.5 rounded-full text-xs font-black text-white bg-[#8e52a8] shadow-sm">
            Moyen • ${Math.round(p.risk_score)} %
          </span>`;
      } else {
        // Faible • 8 % (Fond lavande doux / texte violet foncé)
        pillHtml = `
          <span class="inline-flex items-center px-4 py-1.5 rounded-full text-xs font-black text-clinipurple-900 bg-[#e4daf0]">
            Faible • ${Math.round(p.risk_score)} %
          </span>`;
      }

      // Extraction des facteurs principaux à afficher
      let mainFactors = "Aucun facteur marqué";
      if (p.shap_summary && p.shap_summary.top_5_risk_factors && p.shap_summary.top_5_risk_factors.length > 0) {
        mainFactors = p.shap_summary.top_5_risk_factors
          .slice(0, 3)
          .map((f) => f.label.replace(" (IMC)", "").replace(" à jeun", "").toLowerCase())
          .join(", ");
        // Capitaliser la première lettre
        mainFactors = mainFactors.charAt(0).toUpperCase() + mainFactors.slice(1);
      }

      const genderTitle = p.gender === "F" ? "Mme" : "M.";

      return `
        <div onclick="openPatientFiche(${p.id})" class="grid grid-cols-12 px-6 py-4 hover:bg-clinipurple-50/50 transition cursor-pointer items-center text-xs">
          <div class="col-span-4 sm:col-span-3 font-bold text-slate-900 flex items-center space-x-2">
            <span>${genderTitle} ${p.last_name}, ${p.age} ans</span>
          </div>
          <div class="col-span-4 sm:col-span-3 text-center sm:text-left">
            ${pillHtml}
          </div>
          <div class="col-span-4 sm:col-span-4 text-slate-600 font-medium truncate">
            ${mainFactors}
          </div>
          <div class="hidden sm:block sm:col-span-2 text-right">
            <span class="text-clinipurple-700 font-bold hover:underline">Consulter →</span>
          </div>
        </div>`;
    })
    .join("");
}

// Auto-seed des patients identiques aux slides (Mme Haddad, M. Trabelsi, Mme Sassi, etc.)
async function seedSlidePatientsCohort() {
  const cohort = [
    {
      first_name: "Leila", last_name: "Haddad", age: 62, gender: "F", disease_type: "diabetes",
      clinical_data: { glucose: 182.0, bmi: 34.2, blood_pressure: 72.0, insulin: 168.0, skin_thickness: 32.0, pregnancies: 1, diabetes_pedigree: 0.80, age: 62 }
    },
    {
      first_name: "Mounir", last_name: "Trabelsi", age: 55, gender: "M", disease_type: "kidney",
      clinical_data: { sc: 2.5, bp: 95.0, hemo: 10.2, bgr: 160.0, bu: 65.0, htn: "yes", sg: 1.010, age: 55 }
    },
    {
      first_name: "Sonia", last_name: "Sassi", age: 48, gender: "F", disease_type: "heart",
      clinical_data: { resting_bp_s: 140.0, cholesterol: 260.0, max_heart_rate: 145.0, oldpeak: 1.5, chest_pain_type: 2, exercise_angina: 1, ST_slope: 2, fasting_blood_sugar: 0, resting_ecg: 0, age: 48 }
    },
    {
      first_name: "Youssef", last_name: "Gharbi", age: 35, gender: "M", disease_type: "diabetes",
      clinical_data: { glucose: 88.0, bmi: 22.4, blood_pressure: 68.0, insulin: 45.0, skin_thickness: 16.0, pregnancies: 0, diabetes_pedigree: 0.20, age: 35 }
    },
    {
      first_name: "Ines", last_name: "Ayari", age: 29, gender: "F", disease_type: "diabetes",
      clinical_data: { glucose: 82.0, bmi: 20.8, blood_pressure: 65.0, insulin: 38.0, skin_thickness: 14.0, pregnancies: 0, diabetes_pedigree: 0.15, age: 29 }
    }
  ];

  for (const patient of cohort) {
    try {
      await fetch(`${API_BASE}/patients`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${currentToken}`,
        },
        body: JSON.stringify(patient),
      });
    } catch (e) {}
  }
  loadDashboardPatients();
}

// =====================================================================
// Évaluation Nouveau Patient (Slide 2)
// =====================================================================
async function submitPatientAssessment(event) {
  event.preventDefault();
  if (!currentToken) {
    checkAuthState();
    return;
  }

  const btn = document.getElementById("btn-submit-eval");
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Inférence & SHAP...`;

  const fullName = document.getElementById("input-patient-name").value.trim();
  const parts = fullName.split(" ");
  const firstName = parts.length > 1 ? parts[1] : parts[0];
  const lastName = parts.length > 1 ? parts[0] : "Patient";
  const gender = document.getElementById("input-gender").value;

  // Récupérer l'âge spécifique selon l'onglet
  let age = 50;
  if (currentSelectedDisease === "diabetes") age = parseInt(document.getElementById("input-age-diabetes")?.value) || 62;
  else if (currentSelectedDisease === "heart") age = parseInt(document.getElementById("input-age-heart")?.value) || 55;
  else if (currentSelectedDisease === "kidney") age = parseInt(document.getElementById("input-age-kidney")?.value) || 62;

  // Extraire strictement les champs de l'onglet actif
  const activeBox = document.getElementById(`fields-${currentSelectedDisease}`);
  const inputs = activeBox ? activeBox.querySelectorAll("input, select") : [];

  const clinicalData = {
    age: age,
    sex: gender === "M" ? 1 : 0,
  };

  inputs.forEach((inp) => {
    if (inp.name) {
      const val = inp.value;
      const num = parseFloat(val);
      clinicalData[inp.name] = (isNaN(num) || val.trim() === "") ? val : num;
    }
  });

  const payload = {
    first_name: firstName,
    last_name: lastName,
    age: age,
    gender: gender,
    disease_type: currentSelectedDisease,
    clinical_data: clinicalData,
  };

  try {
    const res = await fetch(`${API_BASE}/patients`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${currentToken}`,
      },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Erreur d'évaluation.");

    showToast("Score calculé avec succès !", "success");
    await openPatientFiche(data.id);
  } catch (err) {
    showToast(err.message, "danger");
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-calculator text-xs"></i> <span>Calculer le risque</span>`;
  }
}

// =====================================================================
// Fiche Patient & SHAP (Slide 4 : Mme Leila Haddad, 62 ans)
// =====================================================================
async function openPatientFiche(patientId) {
  if (!currentToken) {
    checkAuthState();
    return;
  }

  try {
    const res = await fetch(`${API_BASE}/patients/${patientId}`, {
      headers: { Authorization: `Bearer ${currentToken}` },
    });
    if (!res.ok) throw new Error("Impossible de charger la fiche patient.");

    const patient = await res.json();
    currentActivePatient = patient;

    // Titre et badges patient (Slide 4)
    const genderPrefix = patient.gender === "F" ? "Mme" : "M.";
    document.getElementById("patient-full-title").textContent = `${genderPrefix} ${patient.first_name} ${patient.last_name}, ${patient.age} ans`;
    document.getElementById("patient-initials-badge").textContent = `${patient.first_name[0] || 'L'}${patient.last_name[0] || 'H'}`.toUpperCase();

    const diseaseLabels = { diabetes: "Diabète", heart: "Cardiologie", kidney: "Néphrologie" };
    document.getElementById("badge-disease-name").textContent = diseaseLabels[patient.disease_type] || patient.disease_type;
    document.getElementById("badge-dossier-num").textContent = `Dossier n° ${patient.patient_code.replace('PAT-', '2026-')}`;

    const dateStr = new Date(patient.created_at).toLocaleDateString("fr-FR");
    document.getElementById("badge-analysis-date").textContent = `Analyse du ${dateStr}`;

    // Donut de score de risque (Rose vibrant)
    const scoreVal = Math.round(patient.risk_score);
    document.getElementById("donut-pct-text").textContent = `${scoreVal} %`;
    const fmt1 = (v) => Number(v).toFixed(1).replace(".", ",");
    document.getElementById("text-ci-bounds").textContent =
      `${fmt1(patient.ci_lower)} – ${fmt1(patient.ci_upper)} % (score exact : ${fmt1(patient.risk_score)} %)`;

    // Textes dépendant de la pathologie (modèle, titre de l'explication, note par défaut)
    const isHeart = patient.disease_type === "heart";
    const modelNames = {
      heart: "Modèle : EBM (Explainable Boosting Machine), dataset D1",
      diabetes: "Modèle : DoctorAin D9 (Pima)",
      kidney: "Modèle : stacking (RF + HistGradientBoosting), calibré",
    };
    const modelEl = document.getElementById("text-model-name");
    const reportedDiabetesModel = patient.disease_type === "diabetes" && patient.shap_summary
      ? patient.shap_summary.model
      : "";
    if (modelEl) modelEl.textContent = reportedDiabetesModel || modelNames[patient.disease_type] || "";
    const titleEl = document.getElementById("explain-title");
    if (titleEl) titleEl.textContent = isHeart ? "Pourquoi ce score ? (contributions EBM)" : "Pourquoi ce score ? (SHAP)";
    const subEl = document.getElementById("explain-subtitle");
    if (subEl) {
      const who = patient.gender === "F" ? "cette patiente" : "ce patient";
      subEl.textContent = isHeart
        ? `Contribution exacte de chaque mesure au risque de ${who} (log-odds).`
        : `Contribution de chaque mesure au risque de ${who}.`;
    }
    const defaultNotes = {
      diabetes: "HbA1c à prescrire, contrôle dans 3 mois.",
      heart: "ECG d'effort et avis cardiologique à programmer.",
      kidney: "Créatinine et DFG à contrôler dans 3 mois.",
    };
    const noteEl = document.getElementById("doctor-note-textarea");
    if (noteEl) noteEl.value = defaultNotes[patient.disease_type] || "";

    // Pilule niveau de risque
    const pillRisk = document.getElementById("pill-risk-level");
    if (patient.risk_score >= 70) {
      pillRisk.textContent = "Risque élevé";
      pillRisk.className = "inline-block text-xs font-extrabold text-white bg-clinipurple-800 px-3.5 py-1 rounded-full shadow-sm";
    } else if (patient.risk_score >= 30) {
      pillRisk.textContent = "Risque moyen";
      pillRisk.className = "inline-block text-xs font-extrabold text-white bg-[#8e52a8] px-3.5 py-1 rounded-full shadow-sm";
    } else {
      pillRisk.textContent = "Risque faible";
      pillRisk.className = "inline-block text-xs font-extrabold text-clinipurple-900 bg-[#e4daf0] px-3.5 py-1 rounded-full";
    }

    // Dessin du Donut avec Chart.js
    renderDonutChart(scoreVal);

    // Rendu des barres horizontales SHAP (Exact Slide 4)
    renderSlideShapBars(patient);

    navigate("patient-detail");
  } catch (err) {
    showToast(err.message, "danger");
  }
}

function renderDonutChart(percentage) {
  const canvas = document.getElementById("risk-donut-canvas");
  if (!canvas) return;

  if (donutChartInstance) {
    donutChartInstance.destroy();
  }

  const remaining = Math.max(0, 100 - percentage);

  donutChartInstance = new Chart(canvas, {
    type: "doughnut",
    data: {
      datasets: [
        {
          data: [percentage, remaining],
          backgroundColor: ["#d9538f", "#f0edf5"], // Rose vibrant du Slide 4 et gris violet clair
          borderWidth: 0,
          cutout: "78%",
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: false,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { enabled: false },
      },
    },
  });
}

function renderSlideShapBars(patient) {
  const container = document.getElementById("shap-bars-container");
  if (!container) return;

  const shapData = patient.shap_summary || {};
  const contributions = shapData.all_contributions || [];

  // Formater les éléments avec les valeurs cliniques du patient
  // Ex: Glycémie = 182 mg/dL -> +0,31
  container.innerHTML = contributions
    .slice(0, 7)
    .map((c) => {
      const isPositive = c.impact_percentage >= 0;
      const barColor = isPositive ? "bg-clinipink-500" : "bg-clinipurple-900";
      const sign = isPositive ? "+" : "";
      
      // Conversion en valeur unitaire normalisée style Slide (+0,31)
      // EBM : contribution exacte en log-odds ; autres modèles : impact normalisé
      const rawImpact = (c.contribution_logodds !== undefined && c.contribution_logodds !== null)
        ? c.contribution_logodds
        : c.impact_percentage / 50;
      const formattedImpact = rawImpact.toFixed(2).replace(".", ",");
      const signPrefix = rawImpact >= 0 ? `+${formattedImpact}` : `${formattedImpact}`;

      // Largeur proportionnelle de la barre
      const barWidth = (c.contribution_logodds !== undefined && c.contribution_logodds !== null)
        ? Math.min(Math.abs(c.contribution_logodds) * 60, 100)
        : Math.min(Math.abs(c.impact_percentage) * 3, 100);

      // Unités
      let unit = "";
      if (c.feature === "glucose" || c.feature === "bgr") unit = " mg/dL";
      else if (c.feature === "bmi") unit = "";
      else if (c.feature === "age") unit = " ans";
      else if (c.feature === "blood_pressure" || c.feature === "trestbps" || c.feature === "bp" || c.feature === "resting_bp_s") unit = " mmHg";
      else if (c.feature === "cholesterol") unit = " mg/dL";
      else if (c.feature === "max_heart_rate") unit = " bpm";
      else if (c.feature === "oldpeak") unit = " mm";
      else if (c.feature === "insulin") unit = " µU/mL";

      return `
        <div class="flex items-center text-xs py-1">
          <div class="w-64 shrink-0 text-slate-800 font-semibold leading-snug pr-2" title="${c.label} = ${c.patient_value}${unit}">
            ${c.label} = ${c.patient_value}${unit}
          </div>
          <div class="flex-1 flex items-center">
            <div class="w-full bg-slate-50 h-3 rounded-full overflow-hidden flex items-center">
              <div class="${barColor} h-2.5 rounded-full transition-all duration-500" style="width: ${Math.max(barWidth, 8)}%"></div>
            </div>
          </div>
          <div class="w-16 text-right font-bold ${isPositive ? 'text-clinipink-500' : 'text-clinipurple-900'} pl-2 font-mono">
            ${signPrefix}
          </div>
        </div>`;
    })
    .join("");

  // Mise à jour de la boîte conseil
  const hintEl = document.getElementById("shap-summary-hint");
  if (hintEl && contributions.length > 0) {
    const top = contributions[0];
    const effect = top.impact_percentage >= 0 ? "fait le plus monter" : "fait le plus baisser";
    hintEl.textContent = `« ${top.label} » (${top.patient_value}) est le facteur qui ${effect} le score. Le médecin peut vérifier ces valeurs avant de décider.`;
  }
}

// =====================================================================
// Décision Médicale (Slide 4)
// =====================================================================
async function handleDoctorValidation(decisionType) {
  if (!currentActivePatient || !currentToken) return;

  const note = document.getElementById("doctor-note-textarea")?.value || "Suivi validé.";

  try {
    const res = await fetch(`${API_BASE}/patients/${currentActivePatient.id}/decision`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${currentToken}`,
      },
      body: JSON.stringify({
        decision: decisionType === "VALIDE" ? "SUIVI_VALIDE" : "EXAMEN_COMPLEMENTAIRE",
        clinical_note: note,
      }),
    });

    if (!res.ok) throw new Error("Erreur d'enregistrement.");

    showToast(decisionType === "VALIDE" ? "Suivi médical validé." : "Examen complémentaire consigné.", "success");
  } catch (err) {
    showToast(err.message, "danger");
  }
}

// =====================================================================
// Import CSV (Slide 2 & Page dédiée)
// =====================================================================
function handleSideCSVSelected(event) {
  const file = event.target.files[0];
  if (file) {
    uploadCSVFile(file, currentSelectedDisease);
  }
}

function executeCSVUpload() {
  const fileInput = document.getElementById("main-csv-file-input");
  const disease = document.getElementById("main-csv-disease")?.value || "diabetes";
  if (!fileInput.files || fileInput.files.length === 0) {
    showToast("Veuillez sélectionner un fichier CSV.", "danger");
    return;
  }
  uploadCSVFile(fileInput.files[0], disease);
}

async function uploadCSVFile(file, disease) {
  if (!currentToken) {
    checkAuthState();
    return;
  }

  showToast("Audit et contrôle qualité du CSV en cours...", "info");

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API_BASE}/patients/import?disease_type=${disease}`, {
      method: "POST",
      headers: { Authorization: `Bearer ${currentToken}` },
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Échec de l'import.");

    showToast(`Succès : ${data.imported_count} patients importés.`, "success");

    // Remplir les indicateurs de contrôle qualité si visibles
    const resultsBox = document.getElementById("csv-audit-results");
    if (resultsBox) {
      resultsBox.classList.remove("hidden");
      document.getElementById("qc-total-rows").textContent = data.total_rows;
      document.getElementById("qc-duplicate-rows").textContent = `${data.data_quality_report.duplicate_rows} (${data.data_quality_report.duplicate_percentage} %)`;
      document.getElementById("qc-imported-count").textContent = data.imported_count;
    }

    loadDashboardPatients();
    navigate("dashboard");
  } catch (err) {
    showToast(err.message, "danger");
  }
}

// =====================================================================
// Registre d'Audit (Modèle & Fiabilité)
// =====================================================================
async function loadAuditLogs() {
  if (!currentToken) return;
  try {
    const res = await fetch(`${API_BASE}/analytics/audit?limit=20`, {
      headers: { Authorization: `Bearer ${currentToken}` },
    });
    if (!res.ok) return;

    const logs = await res.json();
    const tbody = document.getElementById("audit-logs-table-body");
    if (!tbody) return;

    tbody.innerHTML = logs
      .map(
        (l) => `
        <tr class="hover:bg-slate-50">
          <td class="px-4 py-2 font-mono text-slate-400">${new Date(l.timestamp).toLocaleTimeString("fr-FR")}</td>
          <td class="px-4 py-2 font-bold text-slate-800">${l.username}</td>
          <td class="px-4 py-2"><span class="bg-clinipurple-50 text-clinipurple-800 px-2 py-0.5 rounded font-mono">${l.action}</span></td>
          <td class="px-4 py-2 font-mono font-bold text-slate-700">${l.patient_code}</td>
          <td class="px-4 py-2 text-slate-500 truncate max-w-xs">${l.details}</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    console.error(err);
  }
}

// =====================================================================
// Notifications Toast
// =====================================================================
function showToast(message, type = "success") {
  const toast = document.getElementById("toast");
  const msgEl = document.getElementById("toast-message");
  const icon = document.getElementById("toast-icon");

  if (!toast || !msgEl || !icon) return;

  msgEl.textContent = message;
  if (type === "success") {
    icon.className = "fa-solid fa-circle-check text-emerald-400 text-lg";
  } else if (type === "danger") {
    icon.className = "fa-solid fa-circle-exclamation text-rose-400 text-lg";
  } else {
    icon.className = "fa-solid fa-circle-info text-clinipurple-200 text-lg";
  }

  toast.classList.remove("hidden");
  setTimeout(() => {
    toast.classList.add("hidden");
  }, 4000);
}
