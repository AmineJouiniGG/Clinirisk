# HAM10000 vs UCI Skin Cancer Dataset

## HAM10000

HAM10000 contains 10,015 dermoscopic lesion images and associated metadata.

Advantages:

- Larger sample count
- Direct visual lesion data
- Public benchmark suitable for CNN transfer learning
- Supports Grad-CAM image explanations

Disadvantages:

- Requires several GB of storage
- CPU training may be slow
- Requires careful image-to-label matching
- Multiple images may belong to the same lesion or patient
- Class imbalance requires careful metrics

## UCI Skin Cancer / Dermatology Dataset

The UCI dataset is smaller and tabular.

Advantages:

- CPU-friendly
- Faster classical experimentation
- Straightforward missing-value and categorical handling

Disadvantages:

- Very small
- Strong overfitting risk
- No raw-image Grad-CAM workflow
- Exact source and schema require verification

## Decision

The project uses HAM10000. The implementation uses transfer-learning CNN classification,
optional CNN embeddings plus ensemble learners, and patient/lesion-aware validation.

No dataset path or experimental result is invented.
