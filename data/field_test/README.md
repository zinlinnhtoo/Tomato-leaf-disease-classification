# Field test images

Put your **own tomato leaf photos** in this folder: taken with your phone, or downloaded from the internet. Notebook
`notebooks/05c_field_test.ipynb` runs the best model on them, to see how a model trained on clean lab photos
(PlantVillage) copes with real-world images.

## File names = labels

Name each file `<class>_<anything>.jpg`. The **label is everything before the last underscore**:

| File name | Label read from it |
|---|---|
| `early_blight_01.jpg` | `early_blight` |
| `healthy_garden.png` | `healthy` |
| `yellow_leaf_curl_virus_3.jpeg` | `yellow_leaf_curl_virus` |
| `spider_mites_07.jpg` | `spider_mites` (short form, accepted) |
| `IMG_2041.jpg` | `IMG`, which is not a class, so the image is shown but not counted in the accuracy |

Valid labels (the 10 classes):

```
bacterial_spot        early_blight          healthy
late_blight           leaf_mold             mosaic_virus
septoria_leaf_spot    target_spot           yellow_leaf_curl_virus
spider_mites_two_spotted_spider_mite   (or the short form: spider_mites)
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp` (upper or lower case).

## Tips

- **One leaf per photo, filling most of the picture.** The notebook crops the centre square of each photo, so keep the
  leaf in the middle.
- Try **different conditions** on purpose: a leaf still on the plant, a hand or soil in the background, shade and sunlight,
  a dark table. The results are most informative when they show *where* the model breaks.
- Only use labels you are reasonably sure about (for example, from a plant-disease guide or an image whose source states the
  disease). A wrong label makes the model look worse than it is.
- If you download images, check that you're allowed to use them, and don't commit them. Everything in this folder except
  this README is ignored by git.

## Then

Re-run `notebooks/05c_field_test.ipynb` from the top (in PyCharm: *Run All*, or from the project root:
`venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/05c_field_test.ipynb`).
