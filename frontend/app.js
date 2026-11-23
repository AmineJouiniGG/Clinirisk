/**
 * Clinirisk — Logique Frontend SPA & Moteur de Visualisation SHAP
 */

const API_BASE = "/api";
let currentToken = localStorage.getItem("clinirisk_token") || null;
let currentUser = JSON.parse(localStorage.getItem("clinirisk_user") || "null");
let currentSelectedDisease = "diabetes";
let currentActivePatient = null;
let shapChartInstance = null;
let authMode = "login"; // "login" ou "register"

// =====================================================================
// Initialisation au chargement du document
// =====================================================================
document.addEventListener("DOMContentLoaded", async () => {
  updateAuthUI();
  
  // Si pas encore de token, tenter une auto-connexion avec le compte de démonstration
  if (!currentToken) {
    await autoLoginDemo();
  } else {
    loadPatients();
  }
});

// =====================================================================
// Gestion de l'Authentification (JWT + Approbation Admin)
// =====================================================================

async function autoLoginDemo() {
  try {
    // Essayer de se connecter avec le compte par défaut
    const res = await fetch(`${API_BASE}/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: "dr_amine", password: "Clinirisk2026!" }),
    });

    if (res.ok) {
      const data = await res.json();
      setAuth(data.access_token, data.user);
      loadPatients();
    } else {
      // Si l'utilisateur n'existe pas encore, l'inscrire automatiquement (il deviendra admin)
      const regRes = await fetch(`${API_BASE}/auth/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: "dr_amine",
          email: "dr.amine@clinirisk.tn",
          password: "Clinirisk2026!",
          full_name: "Dr. Amine Triki",
        }),
      });

      if (regRes.ok) {
        // Re-tenter la connexion
        const loginRes = await fetch(`${API_BASE}/auth/login`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username: "dr_amine", password: "Clinirisk2026!" }),
        });
        if (loginRes.ok) {
          const logData = await loginRes.json();
          setAuth(logData.access_token, logData.user);
          loadPatients();
        }
      }
    }
  } catch (err) {
    console.warn("Connexion automatique en arrière-plan ignorée :", err);
  }
}

function setAuth(token, user) {
  currentToken = token;
  currentUser = user;
  localStorage.setItem("clinirisk_token", token);
  localStorage.setItem("clinirisk_user", JSON.stringify(user));
  updateAuthUI();
  closeAuthModal();
}

function logout() {
  currentToken = null;
  currentUser = null;
  localStorage.removeItem("clinirisk_token");
  localStorage.removeItem("clinirisk_user");
  updateAuthUI();
  showToast("Vous avez été déconnecté.", "info");
  navigate("dashboard");
}

function updateAuthUI() {
  const authBtn = document.getElementById("btn-login-modal");
  const userBadge = document.getElementById("user-badge");
  const navLinks = document.getElementById("nav-links");

  if (currentToken && currentUser) {
    authBtn?.classList.add("hidden");
    userBadge?.classList.remove("hidden");
    navLinks?.classList.remove("hidden");
    const nameEl = document.getElementById("user-name-display");
    const roleEl = document.getElementById("user-role-display");
    if (nameEl) nameEl.textContent = currentUser.full_name || currentUser.username;
    if (roleEl) roleEl.textContent = currentUser.is_admin ? "Médecin Chef (Admin)" : "Médecin Triage";
  } else {
    authBtn?.classList.remove("hidden");
    userBadge?.classList.add("hidden");
  }
}

function toggleAuthMode(mode) {
  authMode = mode;
  const tabLogin = document.getElementById("btn-tab-login");
  const tabRegister = document.getElementById("btn-tab-register");
  const nameField = document.getElementById("auth-name-field");
  const emailField = document.getElementById("auth-email-field");
  const submitBtn = document.getElementById("btn-auth-submit");
  const title = document.getElementById("auth-title");

  if (mode === "register") {
    tabRegister.className = "flex-1 py-2 rounded-lg bg-white text-slate-900 shadow-sm transition";
    tabLogin.className = "flex-1 py-2 rounded-lg text-slate-500 hover:text-slate-800 transition";
    nameField.classList.remove("hidden");
    emailField.classList.remove("hidden");
    submitBtn.textContent = "Créer mon Compte Soignant";
    title.textContent = "Inscription Soignant Clinirisk";
  } else {
    tabLogin.className = "flex-1 py-2 rounded-lg bg-white text-slate-900 shadow-sm transition";
    tabRegister.className = "flex-1 py-2 rounded-lg text-slate-500 hover:text-slate-800 transition";
    nameField.classList.add("hidden");
    emailField.classList.add("hidden");
    submitBtn.textContent = "Se Connecter";
    title.textContent = "Espace Soignant Clinirisk";
  }
}

async function handleAuthSubmit(event) {
  event.preventDefault();
  const username = document.getElementById("auth-username").value;
  const password = document.getElementById("auth-password").value;

  try {
    if (authMode === "register") {
      const email = document.getElementById("auth-email").value;
      const fullName = document.getElementById("auth-fullname").value;

      const res = await fetch(`${API_BASE}/auth/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, email, password, full_name: fullName }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Erreur d'inscription.");

      if (data.is_active) {
        showToast("Compte administrateur créé et activé !", "success");
        // Connecter directement
        toggleAuthMode("login");
        document.getElementById("auth-username").value = username;
        document.getElementById("auth-password").value = password;
        handleAuthSubmit(new Event("submit"));
      } else {
        showToast("Compte créé. En attente de validation par l'administrateur.", "info");
        closeAuthModal();
      }
    } else {
      const res = await fetch(`${API_BASE}/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Identifiants invalides.");

      setAuth(data.access_token, data.user);
      showToast("Connexion réussie.", "success");
      loadPatients();
    }
  } catch (err) {
    showToast(err.message, "danger");
  }
}

function openAuthModal() {
  document.getElementById("modal-auth").classList.remove("hidden");
}

function closeAuthModal() {
  document.getElementById("modal-auth").classList.add("hidden");
}

// =====================================================================
// Navigation et Gestion des Vues
// =====================================================================

function navigate(viewName) {
  const views = ["dashboard", "new-patient", "patient-detail", "import-csv", "leakage-benchmark"];
  views.forEach((v) => {
    const el = document.getElementById(`view-${v}`);
    if (el) el.classList.add("hidden");
  });

  const target = document.getElementById(`view-${viewName}`);
  if (target) target.classList.remove("hidden");

  if (viewName === "dashboard") loadPatients();
  if (viewName === "leakage-benchmark") {
    loadLeakageData();
    loadAuditLogs();
  }
  if (viewName === "auth") openAuthModal();
}

function selectDiseaseTab(disease) {
  currentSelectedDisease = disease;
  const tabs = ["diabetes", "heart", "kidney"];
  tabs.forEach((d) => {
    const btn = document.getElementById(`tab-btn-${d}`);
    const fields = document.getElementById(`fields-${d}`);
    if (d === disease) {
      btn.className = "disease-tab py-2.5 px-4 font-semibold text-sm border-b-2 border-teal-600 text-teal-600 flex items-center space-x-2";
      fields.classList.remove("hidden");
    } else {
      btn.className = "disease-tab py-2.5 px-4 font-medium text-sm border-b-2 border-transparent text-slate-500 hover:text-slate-700 flex items-center space-x-2";
      fields.classList.add("hidden");
    }
  });
}

// =====================================================================
// Triage des Patients (Dashboard)
// =====================================================================

async function loadPatients() {
  const filter = document.getElementById("filter-disease")?.value || "";
  let url = `${API_BASE}/patients`;
  if (filter) url += `?disease_type=${filter}`;

  const headers = currentToken ? { Authorization: `Bearer ${currentToken}` } : {};

  try {
    const res = await fetch(url, { headers });
    if (!res.ok) {
      if (res.status === 401) {
        document.getElementById("patients-table-body").innerHTML = `
          <tr><td colspan="7" class="px-6 py-8 text-center text-slate-400">
            Veuillez vous <button onclick="openAuthModal()" class="text-teal-600 font-bold underline">connecter</button> pour consulter la file de triage.
          </td></tr>`;
        return;
      }
      throw new Error("Erreur de chargement des patients.");
    }

    const patients = await res.json();
    renderPatientsTable(patients);
    updateStats(patients);
  } catch (err) {
    console.error(err);
  }
}

function updateStats(patients) {
  let high = 0, mod = 0, low = 0;
  patients.forEach((p) => {
    if (p.risk_score >= 70) high++;
    else if (p.risk_score >= 30) mod++;
    else low++;
  });
  const elHigh = document.getElementById("stat-high-risk");
  const elMod = document.getElementById("stat-mod-risk");
  const elLow = document.getElementById("stat-low-risk");
  if (elHigh) elHigh.textContent = high;
  if (elMod) elMod.textContent = mod;
  if (elLow) elLow.textContent = low;
}

function renderPatientsTable(patients) {
  const tbody = document.getElementById("patients-table-body");
  if (!tbody) return;

  if (patients.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="7" class="px-6 py-12 text-center text-slate-400">
          <i class="fa-solid fa-folder-open text-2xl mb-2 block"></i>
          Aucun dossier patient dans la file de triage. Créez une nouvelle évaluation ou importez un CSV.
        </td>
      </tr>`;
    return;
  }

  tbody.innerHTML = patients
    .map((p) => {
      const riskClass =
        p.risk_score >= 70
          ? "bg-rose-50 text-rose-700 border-rose-200"
          : p.risk_score >= 30
          ? "bg-amber-50 text-amber-700 border-amber-200"
          : "bg-emerald-50 text-emerald-700 border-emerald-200";

      const barColor =
        p.risk_score >= 70 ? "bg-rose-500" : p.risk_score >= 30 ? "bg-amber-500" : "bg-emerald-500";

      const diseaseLabels = {
        diabetes: "Diabète Type 2",
        heart: "Cardiologie",
        kidney: "Insuffisance Rénale",
      };

      return `
      <tr class="hover:bg-slate-50 transition cursor-pointer" onclick="viewPatientDetail(${p.id})">
        <td class="px-6 py-4 font-mono font-bold text-xs text-slate-700">${p.patient_code}</td>
        <td class="px-6 py-4 font-semibold text-slate-900">${p.first_name} ${p.last_name}</td>
        <td class="px-6 py-4 text-slate-500">${p.age} ans • ${p.gender === "M" ? "H" : "F"}</td>
        <td class="px-6 py-4">
          <span class="text-xs font-medium text-slate-600 bg-slate-100 px-2.5 py-1 rounded-md">
            ${diseaseLabels[p.disease_type] || p.disease_type}
          </span>
        </td>
        <td class="px-6 py-4">
          <div class="flex items-center space-x-2">
            <span class="font-extrabold text-slate-900">${p.risk_score} %</span>
            <span class="text-xs text-slate-400 font-mono">${p.confidence_interval_display}</span>
          </div>
          <div class="w-28 bg-slate-100 rounded-full h-1.5 mt-1 overflow-hidden">
            <div class="${barColor} h-1.5 rounded-full" style="width: ${Math.min(p.risk_score, 100)}%"></div>
          </div>
        </td>
        <td class="px-6 py-4">
          <span class="text-xs px-2.5 py-1 rounded-full font-bold border ${riskClass}">
            ${p.risk_category}
          </span>
        </td>
        <td class="px-6 py-4 text-right">
          <button onclick="event.stopPropagation(); viewPatientDetail(${p.id})" class="text-xs font-semibold text-teal-600 hover:text-teal-800 bg-teal-50 hover:bg-teal-100 px-3 py-1.5 rounded-lg transition">
            Consulter Fiche <i class="fa-solid fa-chevron-right ml-1 text-[10px]"></i>
          </button>
        </td>
      </tr>`;
    })
    .join("");
}

// =====================================================================
// Évaluation & Inférence Patient (Calcul SHAP)
// =====================================================================

async function submitPatientAssessment(event) {
  event.preventDefault();
  if (!currentToken) {
    openAuthModal();
    return;
  }

  const btn = document.getElementById("btn-submit-eval");
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Inférence & Calcul SHAP...`;

  const firstName = document.getElementById("input-first-name").value;
  const lastName = document.getElementById("input-last-name").value;
  const age = parseInt(document.getElementById("input-age").value) || 45;
  const gender = document.getElementById("input-gender").value;

  // Extraire UNIQUEMENT les champs du conteneur actif de la pathologie
  const activeContainer = document.getElementById(`fields-${currentSelectedDisease}`);
  const inputs = activeContainer ? activeContainer.querySelectorAll("input, select") : [];

  const clinicalData = {
    age: age,
    sex: gender === "M" ? 1 : 0,
  };

  inputs.forEach((input) => {
    if (input.name) {
      const val = input.value;
      const num = parseFloat(val);
      clinicalData[input.name] = (isNaN(num) || val.trim() === "") ? val : num;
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
    if (!res.ok) throw new Error(data.detail || "Erreur lors de l'évaluation.");

    showToast("Évaluation clinique terminée avec succès !", "success");
    await viewPatientDetail(data.id);
  } catch (err) {
    showToast(err.message, "danger");
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-microchip mr-1.5"></i> Calculer le Risque & Générer SHAP`;
  }
}

// =====================================================================
// Fiche Patient Détaillée & Rendu Graphique SHAP (Slide 28)
// =====================================================================

async function viewPatientDetail(patientId) {
  if (!currentToken) {
    openAuthModal();
    return;
  }

  try {
    const res = await fetch(`${API_BASE}/patients/${patientId}`, {
      headers: { Authorization: `Bearer ${currentToken}` },
    });
    if (!res.ok) throw new Error("Impossible de charger la fiche patient.");

    const patient = await res.json();
    currentActivePatient = patient;

    // Remplir les informations démographiques
    document.getElementById("detail-code-badge").textContent = patient.patient_code;
    document.getElementById("detail-patient-name").textContent = `${patient.first_name} ${patient.last_name}`;
    document.getElementById("detail-patient-meta").textContent = `${patient.age} ans • ${patient.gender === "M" ? "Homme" : "Femme"} • ${patient.disease_type.toUpperCase()}`;

    // Remplir la jauge circulaire
    document.getElementById("detail-risk-pct").textContent = `${patient.risk_score} %`;
    document.getElementById("detail-ci-display").textContent = patient.confidence_interval_display;

    const circle = document.getElementById("detail-risk-circle");
    const badge = document.getElementById("detail-risk-badge");
    if (patient.risk_score >= 70) {
      circle.className = "w-36 h-36 rounded-full border-8 border-rose-500 flex flex-col items-center justify-center bg-white shadow-inner";
      badge.textContent = "Risque Élevé";
      badge.className = "text-[10px] uppercase font-bold text-rose-600 tracking-wider";
    } else if (patient.risk_score >= 30) {
      circle.className = "w-36 h-36 rounded-full border-8 border-amber-500 flex flex-col items-center justify-center bg-white shadow-inner";
      badge.textContent = "Risque Modéré";
      badge.className = "text-[10px] uppercase font-bold text-amber-600 tracking-wider";
    } else {
      circle.className = "w-36 h-36 rounded-full border-8 border-emerald-500 flex flex-col items-center justify-center bg-white shadow-inner";
      badge.textContent = "Risque Faible";
      badge.className = "text-[10px] uppercase font-bold text-emerald-600 tracking-wider";
    }

    // Afficher les paramètres biologiques
    const paramsDiv = document.getElementById("detail-clinical-params");
    paramsDiv.innerHTML = Object.entries(patient.clinical_data)
      .map(([k, v]) => `<div><span class="text-slate-400">${k}:</span> <strong class="text-slate-800">${v}</strong></div>`)
      .join("");

    // Rendu du graphique SHAP
    renderSHAPChart(patient.shap_summary);

    // Charger les décisions médicales
    loadPatientDecisions(patient.id);

    navigate("patient-detail");
  } catch (err) {
    showToast(err.message, "danger");
  }
}

function renderSHAPChart(shapSummary) {
  const canvas = document.getElementById("shap-chart");
  if (!canvas || !shapSummary) return;

  if (shapChartInstance) {
    shapChartInstance.destroy();
  }

  const allContribs = shapSummary.all_contributions || [];
  // Sélectionner les 8 variables les plus influentes
  const topContribs = allContribs.slice(0, 8);

  const labels = topContribs.map((c) => c.label || c.feature);
  const dataValues = topContribs.map((c) => c.impact_percentage);
  const backgroundColors = dataValues.map((v) => (v >= 0 ? "rgba(239, 68, 68, 0.85)" : "rgba(16, 185, 129, 0.85)"));

  shapChartInstance = new Chart(canvas, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Impact sur la probabilité de risque (%)",
          data: dataValues,
          backgroundColor: backgroundColors,
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: function (ctx) {
              const val = ctx.parsed.x;
              return `${val >= 0 ? "+" : ""}${val} % sur le risque global`;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: "rgba(226, 232, 240, 0.6)" },
          title: { display: true, text: "Contribution au Risque (+ Aggravant / - Protecteur)" },
        },
        y: {
          grid: { display: false },
        },
      },
    },
  });

  // Remplir les listes textuelles Top 5
  const topRiskUl = document.getElementById("shap-top-risk-list");
  const topProtUl = document.getElementById("shap-top-prot-list");

  if (topRiskUl) {
    topRiskUl.innerHTML = (shapSummary.top_5_risk_factors || [])
      .map((f) => `<li>• <strong>${f.label}</strong> (${f.patient_value}) : <span class="text-rose-600 font-bold">+${f.impact_percentage}%</span></li>`)
      .join("") || `<li class="text-slate-400">Aucun facteur aggravant majeur.</li>`;
  }

  if (topProtUl) {
    topProtUl.innerHTML = (shapSummary.top_5_protective_factors || [])
      .map((f) => `<li>• <strong>${f.label}</strong> (${f.patient_value}) : <span class="text-emerald-600 font-bold">${f.impact_percentage}%</span></li>`)
      .join("") || `<li class="text-slate-400">Aucun facteur protecteur majeur.</li>`;
  }
}

// =====================================================================
// Avis Médical & Validation Clinique
// =====================================================================

async function submitDoctorDecision(event) {
  event.preventDefault();
  if (!currentActivePatient || !currentToken) return;

  const decision = document.getElementById("select-doctor-decision").value;
  const clinicalNote = document.getElementById("textarea-doctor-note").value;

  try {
    const res = await fetch(`${API_BASE}/patients/${currentActivePatient.id}/decision`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${currentToken}`,
      },
      body: JSON.stringify({ decision, clinical_note: clinicalNote }),
    });

    if (!res.ok) throw new Error("Erreur d'enregistrement de l'avis médical.");

    showToast("Avis médical signé et consigné dans le dossier.", "success");
    document.getElementById("textarea-doctor-note").value = "";
    loadPatientDecisions(currentActivePatient.id);
  } catch (err) {
    showToast(err.message, "danger");
  }
}

async function loadPatientDecisions(patientId) {
  try {
    const res = await fetch(`${API_BASE}/patients/${patientId}/decisions`, {
      headers: { Authorization: `Bearer ${currentToken}` },
    });
    if (!res.ok) return;

    const decisions = await res.json();
    const container = document.getElementById("decisions-history");
    if (!container) return;

    if (decisions.length === 0) {
      container.innerHTML = `<span class="text-slate-400 block italic">Aucun avis médical n'a encore été signé pour ce patient.</span>`;
      return;
    }

    container.innerHTML = decisions
      .map(
        (d) => `
      <div class="bg-slate-50 p-3 rounded-xl border border-slate-200">
        <div class="flex items-center justify-between font-semibold text-slate-800">
          <span><i class="fa-solid fa-stamp text-teal-600 mr-1"></i> ${d.decision}</span>
          <span class="text-[10px] text-slate-400">${new Date(d.created_at).toLocaleString("fr-FR")}</span>
        </div>
        <p class="text-slate-600 mt-1 italic">"${d.clinical_note}"</p>
      </div>`
      )
      .join("");
  } catch (err) {
    console.error(err);
  }
}

// =====================================================================
// Import CSV & Contrôle Qualité
// =====================================================================

async function handleCSVUpload(event) {
  event.preventDefault();
  if (!currentToken) {
    openAuthModal();
    return;
  }

  const fileInput = document.getElementById("csv-file-input");
  const disease = document.getElementById("csv-disease-select").value;

  if (!fileInput.files || fileInput.files.length === 0) {
    showToast("Veuillez sélectionner un fichier CSV.", "danger");
    return;
  }

  const btn = document.getElementById("btn-upload-csv");
  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Contrôle Qualité & Traitement...`;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    const res = await fetch(`${API_BASE}/patients/import?disease_type=${disease}`, {
      method: "POST",
      headers: { Authorization: `Bearer ${currentToken}` },
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Échec de l'import CSV.");

    showToast(`Succès : ${data.imported_count} patients importés et évalués.`, "success");

    // Afficher le rapport qualité
    const resultsZone = document.getElementById("csv-results-zone");
    resultsZone.classList.remove("hidden");

    document.getElementById("csv-total-rows").textContent = data.total_rows;
    document.getElementById("csv-duplicate-rows").textContent = `${data.data_quality_report.duplicate_rows} (${data.data_quality_report.duplicate_percentage} %)`;
    document.getElementById("csv-imported-count").textContent = data.imported_count;

    const badge = document.getElementById("csv-quality-badge");
    badge.textContent = `Score Qualité : ${data.data_quality_report.quality_score}/100 (${data.data_quality_report.quality_status})`;

    const recoDiv = document.getElementById("csv-recommendations");
    recoDiv.innerHTML = data.data_quality_report.recommendations.map((r) => `<div>• ${r}</div>`).join("");
  } catch (err) {
    showToast(err.message, "danger");
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-file-arrow-up mr-1.5"></i> Auditer & Importer les Données`;
  }
}

// =====================================================================
// Benchmark Data Leakage & Registre d'Audit
// =====================================================================

async function loadLeakageData() {
  if (!currentToken) return;
  try {
    const res = await fetch(`${API_BASE}/analytics/data-leakage-benchmark`, {
      headers: { Authorization: `Bearer ${currentToken}` },
    });
    if (!res.ok) return;
    const bench = await res.json();
    console.log("Benchmark Data Leakage :", bench);
  } catch (err) {
    console.error(err);
  }
}

async function loadAuditLogs() {
  if (!currentToken) return;
  try {
    const res = await fetch(`${API_BASE}/analytics/audit?limit=25`, {
      headers: { Authorization: `Bearer ${currentToken}` },
    });
    if (!res.ok) return;

    const logs = await res.json();
    const tbody = document.getElementById("audit-table-body");
    if (!tbody) return;

    tbody.innerHTML = logs
      .map(
        (l) => `
      <tr class="hover:bg-slate-50">
        <td class="px-5 py-2.5 font-mono text-slate-500">${new Date(l.timestamp).toLocaleTimeString("fr-FR")}</td>
        <td class="px-5 py-2.5 font-semibold text-slate-800">${l.username}</td>
        <td class="px-5 py-2.5"><span class="bg-slate-100 text-slate-700 px-2 py-0.5 rounded font-mono">${l.action}</span></td>
        <td class="px-5 py-2.5 font-mono text-teal-600 font-bold">${l.patient_code}</td>
        <td class="px-5 py-2.5 text-slate-600 truncate max-w-xs" title="${l.details}">${l.details}</td>
      </tr>`
      )
      .join("");
  } catch (err) {
    console.error(err);
  }
}

// =====================================================================
// Utilitaires UI (Toast Notifications)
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
    icon.className = "fa-solid fa-circle-info text-teal-400 text-lg";
  }

  toast.classList.remove("hidden");
  setTimeout(() => {
    toast.classList.add("hidden");
  }, 4000);
}
