# GalaxEye Submission Checklist

## Code and Repository
- [x] Source code: dataset.py, model.py, train.py, eval.py, utils.py
- [x] config.yaml with all hyperparameters (lr, batch size, epochs, optimizer, scheduler, loss, image size, augmentations, seed, label remap)
- [x] requirements.txt with pinned dependency versions and Python version comment
- [x] README.md with: project description, requirements, environment setup, dataset structure, training command, evaluation command, results table, references
- [x] Mandatory label remapping: 0,1 → 0 (no-change) and 2,3 → 1 (change) — implemented in dataset.py

## Evaluation
- [x] Validation metrics: outputs/eval/val_metrics.json (IoU, Precision, Recall, F1, confusion matrix)
- [x] Test metrics: outputs/eval/test_metrics.json (IoU, Precision, Recall, F1, confusion matrix)
- [x] Qualitative prediction visualizations: outputs/eval/prediction_visualizations.png

## Technical Report
- [x] Abstract
- [x] Literature survey (15 references covering U-Net, Siamese CD, transformers, EO-SAR fusion, loss functions)
- [x] Methodology (architecture, loss, augmentation, class imbalance handling)
- [x] Results (tables + confusion matrices + error analysis)
- [x] Future work (specific architectures and strategies named)
- [x] Conclusion
- [ ] **Convert technical_report.md to PDF** (use Pandoc, Word, or Google Docs — see note below)
- [ ] **Embed prediction visualization images into the PDF** (at least 5 examples of success and failure cases)

## Before Final Submission

### REQUIRED MANUAL STEPS:

1. **Upload model weights to a public URL**
   - Upload `outputs/best_model.pth` to Google Drive or HuggingFace Hub
   - Make the link publicly accessible (anyone with the link can download)
   - Replace `PUBLIC_MODEL_WEIGHTS_LINK_HERE` in README.md with the actual URL

2. **Fill in TIME_RESOURCE_LOG.txt**
   - Replace all `[FILL IN]` fields with your actual values
   - Include: total hours per activity, CPU/GPU model, RAM, VRAM, training time per epoch

3. **Rename the ZIP file**
   - Rename `FirstName_LastName_GalaxEye.zip` to `YourFirstName_YourLastName_GalaxEye.zip`
   - e.g., `Prashant_Sanjeev_GalaxEye.zip`

4. **Rebuild the ZIP with updated contents**
   The ZIP must contain:
   - [ ] Model weights checkpoint (best_model.pth)
   - [ ] Technical report (PDF — not .md)
   - [ ] TIME_RESOURCE_LOG.txt (filled in)

5. **Convert report to PDF**
   Option A (Pandoc): `pandoc technical_report.md -o technical_report.pdf --pdf-engine=wkhtmltopdf`
   Option B: Open technical_report.md in VS Code, copy to Google Docs, export as PDF
   Option C: Copy content into a Word document, export as PDF
   Make sure the PDF includes embedded prediction images (from outputs/eval/prediction_visualizations.png)

### Verify before submitting:
- [ ] GitHub repository is set to **public**
- [ ] Model weights link in README is accessible without login
- [ ] ZIP file is named with your actual name
- [ ] PDF report has embedded images (not just text)
- [ ] TIME_RESOURCE_LOG.txt has no [FILL IN] placeholders remaining
