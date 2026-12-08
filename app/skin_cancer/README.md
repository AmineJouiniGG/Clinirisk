# Skin-Cancer Research Interface

The upload interface is served from `frontend/skin-cancer.html` and posts an
authenticated image request to `/api/skin-cancer/predict`.

The endpoint accepts JPEG, PNG, and WebP images up to 10 MiB and does not save
uploaded image bytes. It returns probabilities from the selected research model.
Scores are uncalibrated and are not a diagnosis or a substitute for clinical
assessment. The default artifact directory is the inverse-frequency validation
experiment; deployments can override it with
`CLINIRISK_SKIN_CANCER_ARTIFACTS_DIR`.
