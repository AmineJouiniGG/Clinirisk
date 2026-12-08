# CKD research model integration assessment

**Status:** The research API and a separate CKD Research page are integrated.
Predictions remain ephemeral and are not part of patient history. This module
is research-only and does not replace the legacy kidney workflow.

## Current integration

The research pipeline expects the following 24 predictors, in this order:

`age, bp, bgr, bu, sc, sod, pot, hemo, pcv, wbcc, rbcc, sg, al, su, rbc,
pc, pcc, ba, htn, dm, cad, appet, pe, ane`

The target `class` is not an input. `ckd` is the positive class. The separate
CKD Research page collects these predictors and sends them to the authenticated
`POST /api/ckd/predictions` endpoint. `GET /api/ckd/readiness` reports
`ready`, `unavailable`, or `incompatible` and is public.

The legacy kidney tab remains on its existing `/api/patients` route. The
research interface does not redirect or persist those patient requests, and
the diabetes and heart workflows remain separate. The research service does
not use the legacy analytical fallback.

The deployable research artifact is
`ml/artifacts/ckd_research/ckd_logistic_regression_v1.joblib`; its companion
`manifest-v1.json` validates checksum, feature/class schema, and supported
runtime package versions before loading. The binary is Git-ignored and must
be provisioned externally. Compose mounts the artifact directory read-only.
The manifest is versioned and records the expected artifact SHA-256.

## Backend and artifact integration

- `POST /api/ckd/predictions` uses a dedicated authenticated router and
  service, requires all 24 predictors, and returns class, CKD-positive
  probability, model/schema versions, and a research disclaimer.
- `GET /api/ckd/readiness` distinguishes `ready`, `unavailable`, and
  `incompatible`. The CKD service load failure does not stop unrelated
  application startup.
- The service validates the manifest and model checksum before loading,
  checks feature order, class order, Python/package versions, and does not
  call the legacy analytical fallback.
- The deployable artifact is the selected fitted Logistic Regression
  pipeline at `ml/artifacts/ckd_research/ckd_logistic_regression_v1.joblib`,
  with `manifest-v1.json`. The artifact is ignored by Git and must be
  provisioned at the configured mounted path.
- Predictions are not persisted. The existing patient schema requires
  confidence bounds and a risk category that the research model does not
  provide; those fields are not fabricated or reused.
- A separate `CKD Research` page sends authenticated inference requests to the
  research endpoint and checks readiness before enabling submission. The
  legacy CKD tab still uses `/api/patients`; patient creation/history was not
  changed.
- The research result panel shows predicted class, model-estimated CKD
  probability, model/schema versions, and the backend disclaimer. It does not
  show the old risk categories, confidence intervals, or recommendations.
- The implemented backend response names the model field `model_name` (not
  `model`); the frontend renders the schema's actual `model_name` property.

## Previously recorded frontend verification

The following browser checks were recorded in an earlier integration report.
They were not rerun during the current documentation/data cleanup and should
not be interpreted as fresh Phase B verification.

- Browser login used the existing authentication flow. The UI then queried the
  real readiness endpoint and submitted all 24 predictors to the real research
  endpoint using the bearer token. The result rendered the returned
  `model_name`, class, probability, versions, and disclaimer.
- The legacy patient-list GET was stubbed during this browser check to avoid
  creating test history. No research prediction was sent to `/api/patients`.
- Diabetes and heart form submissions were smoke-tested with stubbed patient
  responses; both still targeted the existing `/api/patients` route.
- The legacy kidney form was smoke-tested separately; it still targeted
  `/api/patients` with `disease_type: "kidney"` and did not call the research
  endpoint.
- 401, 403, 422, 503, 500, and network-failure UI paths were exercised with
  simulated responses. Readiness-gated disabled states were checked.
- At a 390px mobile viewport, the page had no horizontal document overflow;
  the sidebar was 64px and the CKD form remained within the 326px content
  area. Desktop layout was also inspected and captured in the session.
- There is no repository frontend test runner. These checks used the browser
  automation available in the development session; the following manual
  regression steps are suitable for release verification:
  1. Sign in, open **CKD Research**, and check Ready, Unavailable, and
     Incompatible statuses.
  2. Submit the empty form and confirm browser validation blocks the request.
  3. Enter every predictor, submit, and confirm the result panel without a
     patient-history entry.
  4. Exercise authentication, validation, server, and network errors.
  5. Repeat at desktop and mobile widths; verify diabetes, heart, and legacy
     CKD paths still operate independently.

## Known boundaries and deployment checks

1. **Legacy kidney flow:** it remains on `/api/patients`; do not redirect it to
   the research endpoint or change its schema as part of this integration.
2. **Persistence:** research predictions are intentionally not stored. Any
   future history feature needs a dedicated schema and must not map the
   research probability into legacy confidence intervals or risk categories.
3. **CSV import:** the existing bulk import is not a CKD research input path.
   Do not route it to this model without a separate strict row-validation and
   preview flow.
4. **Deployment:** provision the Git-ignored model at the configured path,
   verify it against `manifest-v1.json`, and check readiness in the target
   environment. The accepted Phase 2 checks used isolated local containers;
   they did not validate a production deployment.

## Saved-model verification

During the Phase B audit, the run's source-row-indexed holdout features were
verified against the saved model bundle, canonical `test_predictions.csv`,
and canonical `test_metrics.csv`. All 100 rows and 24 predictors were checked;
source rows, classes, probabilities, metrics, and the standalone final model
matched. The maximum absolute probability difference was
`1.1102230246251565e-16`, within the `1e-12` tolerance. The candidate features
contain the same feature-row multiset as the old canonical file, but include
the `source_row` identifiers and ordering needed to align with predictions.

## Evidence

- Research feature and target contract:
  `src/ckd/data_loader.py`, `src/ckd/preprocessing.py`
- Existing backend schema and validation:
  `backend/app/schemas.py`, `backend/app/routers/patients.py`
- Existing kidney form and request payload:
  `frontend/index.html`, `frontend/app.js`
- Separate CKD Research form and request handling:
  `frontend/index.html`, `frontend/app.js`
- Existing artifact loading and fallback:
  `backend/app/services/ml_service.py`
- Phase 1 router and service:
  `backend/app/routers/ckd.py`,
  `backend/app/services/ckd_research_service.py`
- Versioned inference artifact manifest:
  `ml/artifacts/ckd_research/manifest-v1.json`
- Existing research-only separation note:
  `README.md`

The CKD research service, router, configuration, deployment wiring, and
separate research UI were added. The legacy patient and diabetes/heart
workflows remain distinct.
