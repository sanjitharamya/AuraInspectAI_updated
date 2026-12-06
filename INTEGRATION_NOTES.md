# Tomato U-Net integration notes

Changed files: vision/segmentation.py, vision/defect_model.py, requirements.txt
New folder: vision/tomato_unet/ (segmentation + defect_detection, INT8 checkpoints)

* Segmentation: create_final_mask() now asks the trained U-Net for the raw mask, then runs every
  existing cleanup step and quality gate unchanged. AURA_SEG_BACKEND=auto (default) | unet | rembg.
  Falls back to rembg automatically if torch / smp / checkpoint are unavailable.
* Defect: vision/defect_model.py uses models/defect_unet_best_20261008_174717.pth when present
  (your original FP32). Otherwise it uses the packaged INT8 copy. All post-processing, the colour
  cross-check and the review logic are untouched.
* Requirements: torch>=2.1,<3 and segmentation-models-pytorch==0.5.0 (pinned, needed by checkpoints).
* To restore old behaviour: AURA_SEG_BACKEND=rembg  (and AURA_DEFECT_MODEL=off for heuristic defects).
* Check: AURA_DEFECT_IMAGENET_NORM. MODEL_REPORT.md says the defect model was trained with /255 only
  (no mean/std); defect_model.py defaults to ImageNet norm (marked ASSUMPTION). Compare on a few
  labelled photos with AURA_DEFECT_IMAGENET_NORM=0 vs 1 and keep the better.
