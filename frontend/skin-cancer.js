const form = document.getElementById("prediction-form");
const input = document.getElementById("lesion-image");
const preview = document.getElementById("image-preview");
const previewEmpty = document.getElementById("preview-empty");
const button = document.getElementById("submit-button");
const status = document.getElementById("status");
const scorePlaceholder = document.getElementById("score-placeholder");
const scoreResult = document.getElementById("score-result");
const scoreRing = document.getElementById("score-ring");
const scoresEmpty = document.getElementById("scores-empty");
const scoresContainer = document.getElementById("scores");
let previewUrl = null;

const classInfo = {
  akiec: "Actinique / intraépithélielle",
  bcc: "Basocellulaire",
  bkl: "Type kératose bénigne",
  df: "Dermatofibrome",
  mel: "Mélanome",
  nv: "Nævus mélanocytaire",
  vasc: "Vasculaire",
};

const modelNames = {
  cnn: "ResNet-18 CNN",
  random_forest: "Random Forest sur embeddings",
  xgboost: "XGBoost sur embeddings",
  stacking: "Stacking : Random Forest + XGBoost",
  catboost: "CatBoost sur embeddings",
};

function setStatus(message, state = "") {
  status.textContent = message;
  status.dataset.state = state;
}

function resetResults() {
  scorePlaceholder.hidden = false;
  scoreResult.hidden = true;
  scoreRing.style.setProperty("--score", "0%");
  scoresContainer.replaceChildren();
  scoresContainer.hidden = true;
  scoresEmpty.hidden = false;
}

input.addEventListener("change", () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  resetResults();
  setStatus("");

  const file = input.files[0];
  if (!file) {
    preview.removeAttribute("src");
    preview.hidden = true;
    previewEmpty.hidden = false;
    button.disabled = true;
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    input.value = "";
    preview.removeAttribute("src");
    preview.hidden = true;
    previewEmpty.hidden = false;
    button.disabled = true;
    setStatus("Le fichier dépasse la limite de 10 Mio.", "error");
    return;
  }

  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  preview.hidden = false;
  previewEmpty.hidden = true;
  button.disabled = false;
});

function renderScores(scores) {
  if (!scores || typeof scores !== "object") {
    throw new Error("La réponse du modèle ne contient pas les scores attendus.");
  }

  const rankedScores = Object.entries(scores)
    .filter(([label, value]) => classInfo[label] && Number.isFinite(Number(value)))
    .map(([label, value]) => [label, Math.min(1, Math.max(0, Number(value)))])
    .sort((left, right) => right[1] - left[1]);

  if (!rankedScores.length) {
    throw new Error("Aucun score de classe valide n’a été renvoyé.");
  }

  const [topLabel, topScore] = rankedScores[0];
  document.getElementById("top-class").textContent = topLabel.toUpperCase();
  document.getElementById("top-class-description").textContent =
    `Catégorie du jeu de données : ${classInfo[topLabel]}.`;
  document.getElementById("top-class-pill").textContent = "Classe HAM10000";
  document.getElementById("top-score").textContent = `${(topScore * 100).toFixed(1)}%`;
  scoreRing.style.setProperty("--score", `${topScore * 100}%`);
  document.getElementById("model-name").textContent =
    `Modèle sélectionné sur la validation : ${modelNames[document.getElementById("model-name").dataset.model] || "modèle de recherche"}.`;

  scoresContainer.replaceChildren();
  for (const [label, score] of rankedScores) {
    const row = document.createElement("div");
    row.className = "score-row";
    if (label === topLabel) row.classList.add("score-row--top");

    const name = document.createElement("div");
    name.className = "class-label";
    const code = document.createElement("strong");
    code.textContent = label.toUpperCase();
    const description = document.createElement("span");
    description.textContent = classInfo[label];
    name.append(code, description);

    const bar = document.createElement("div");
    bar.className = "bar-track";
    bar.setAttribute("role", "progressbar");
    bar.setAttribute("aria-label", `Score ${label.toUpperCase()}`);
    bar.setAttribute("aria-valuemin", "0");
    bar.setAttribute("aria-valuemax", "100");
    bar.setAttribute("aria-valuenow", String((score * 100).toFixed(1)));
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    fill.style.width = `${score * 100}%`;
    bar.append(fill);

    const value = document.createElement("span");
    value.className = "score-value-small";
    value.textContent = `${(score * 100).toFixed(1)}%`;
    row.append(name, bar, value);
    scoresContainer.append(row);
  }

  scorePlaceholder.hidden = true;
  scoreResult.hidden = false;
  scoresEmpty.hidden = true;
  scoresContainer.hidden = false;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = input.files[0];
  if (!file) {
    setStatus("Choisissez une image avant de lancer l’analyse.", "error");
    return;
  }

  const token = localStorage.getItem("clinirisk_token");
  if (!token) {
    setStatus("Connectez-vous à Clinirisk, puis revenez sur cette page.", "error");
    return;
  }

  button.disabled = true;
  resetResults();
  setStatus("Analyse de recherche en cours…");
  const body = new FormData();
  body.append("image", file);

  try {
    const response = await fetch("/api/skin-cancer/predict", {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
      body,
    });
    const data = await response.json();
    if (!response.ok) {
      if (response.status === 401) {
        throw new Error("Votre session a expiré. Reconnectez-vous à Clinirisk.");
      }
      throw new Error(data.detail || "La demande de prédiction a échoué.");
    }

    document.getElementById("model-name").dataset.model = data.selected_model || "";
    renderScores(data.scores);
    setStatus("Analyse terminée — résultat de recherche uniquement.", "success");
  } catch (error) {
    setStatus(
      error instanceof Error ? error.message : "Une erreur inattendue est survenue.",
      "error",
    );
  } finally {
    button.disabled = !input.files.length;
  }
});

window.addEventListener("beforeunload", () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
});
