# CBV processing code

| Folder | Function |
| --- | --- |
| [registration](registration/) | Register motion-corrected EPI through partial and whole-brain T2 images to the template. |
| [glm](glm/) | Calculate motion/PCA and eye regressors, fit run/session and second-level GLMs, and perform motion and activation QC. |
| [laminar](laminar/) | Generate 20 equidistant cortical-depth masks and project depth-specific CBV estimates onto the surface. |
| [roi_profiles](roi_profiles/) | Define surface ROIs and extract cortical-depth response profiles. |
| [analysis](analysis/) | Calculate H², depth contributions, depth-profile RSA and regional comparisons. |
