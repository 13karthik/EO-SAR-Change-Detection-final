# GalaxEye Submission Checklist

## Code and Repository
- [x] Source code: dataset.py, model.py, train.py, eval.py, utils.py
- [x] config.yaml with all hyperparameters
- [x] requirements.txt with pinned dependency versions and Python version comment
- [x] README.md with project description, setup, dataset structure, commands, results, and references
- [x] Mandatory label remapping: 0,1 -> 0 (no-change) and 2,3 -> 1 (change), implemented in dataset.py
- [x] GitHub repository pushed: https://github.com/13karthik/EO-SAR-Change-Detection

## Evaluation
- [x] Validation metrics available locally: outputs/eval/val_metrics.json
- [x] Test metrics available locally: outputs/eval/test_metrics.json
- [x] Qualitative prediction visualizations available locally
- [x] Lightweight output artifacts committed for outputs_focal/ and outputs_siamese/

## Technical Report
- [x] Abstract
- [x] Literature survey
- [x] Methodology
- [x] Results
- [x] Future work
- [x] Conclusion
- [x] PDF report included: technical_report.pdf

## Final Submission Package
- [x] Model weights checkpoint included in ZIP: best_model.pth
- [x] Technical report included in ZIP: technical_report.pdf
- [x] TIME_RESOURCE_LOG.txt filled in
- [x] ZIP rebuilt with updated contents
- [x] ZIP renamed: Karthik_ND_GalaxEye.zip

## Notes
- Large .pth model files are intentionally not committed to GitHub because they are near or above normal GitHub file size limits.
- The final ZIP contains the baseline best_model.pth checkpoint for direct submission.
