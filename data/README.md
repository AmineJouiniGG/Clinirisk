# Data Directory

Place no private or real patient data here.

HAM10000 is public benchmark data and must be obtained from Kaggle.

```text
data/raw/ham10000/
  HAM10000_metadata.csv
  HAM10000_images_part_1/
  HAM10000_images_part_2/
```

The loader searches recursively for metadata and image files.

Do not commit dataset archives or extracted images.
