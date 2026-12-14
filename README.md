# BOLD and laminar CBV fMRI

| Folder | Function |
| --- | --- |
| [bold](bold/) | BOLD registration, GLM, quality control, ANOVA and RSA. |
| [cbv](cbv/) | CBV registration, GLM, quality control and cortical-depth analyses. |
| `example file/` | Downloaded example inputs for BOLD and CBV processing. |

Download `bold_data.rar` and `cbv_data.rar` from this repository's **Releases** and extract both into `example file/` at the repository root. This creates `example file/bold_data/` and `example file/cbv_data/`.

Before running a GLM demo, set `session_dir` at the beginning of `bold/glm/demo_bold_activation.m` or `cbv/glm/demo_cbv_activation.m` to the corresponding extracted folder. Example data and generated results remain outside Git version control.
