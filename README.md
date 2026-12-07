# Production Optimisation App

The Production Optimisation App provides an interactive workflow for experimental data processing, surrogate modelling, multi-objective optimisation, SHAP-based interpretability and Pareto solution analysis.

Developed by the National Technical University of Athens (NTUA) within the PINK project, the application is distributed as a standalone Windows desktop demonstration tool.

## Windows Desktop Application — v1.0.34

<p>
  <a href="https://github.com/ntua-unit-of-control-and-informatics/Production-Optimisation-App/releases/latest/download/Production.Optimisation.Demo.exe">
    <img src="https://img.shields.io/badge/Download-Windows%20App-0078D4?style=for-the-badge&logo=windows&logoColor=white" alt="Download Windows App">
  </a>
  <a href="https://github.com/ntua-unit-of-control-and-informatics/Production-Optimisation-App/releases/latest/download/Licences_v1.0.34.zip">
    <img src="https://img.shields.io/badge/Download-Licences-64748B?style=for-the-badge" alt="Download Licences">
  </a>
</p>

The desktop application is compiled using Nuitka and distributed as a single Windows executable. The required Python libraries and runtime dependencies are bundled with the executable. No separate installation of Python, Anaconda or additional packages is required.

If no release is listed yet, the executable is not yet available for download.

### Installation and usage

1. Click the **Download Windows App** button above.
2. Open the latest published release and download `Production Optimisation Demo.exe` from its Assets section.
3. Save the executable to a location of your choice and double-click it to launch the application.

No installation or manual extraction is required.

### Application functionality

- Experimental data import and optimisation domain configuration.
- Surrogate model training, loading and prediction.
- Visualisation of previously generated TS-EMO hypervolume coverage results.
- SHAP-based interpretation of surrogate model predictions.
- Interactive Pareto solution analysis and selection using parallel coordinates plots (PCPs).

Live TS-EMO optimisation is disabled in this demonstration version. Previously generated optimisation results can be loaded and analysed.

### Example case study

The [nitration process case study](nitration_process_case_study/) contains example experimental data, a saved domain, trained emulator files, hypervolume coverage results, SHAP results and Pareto solution data. These files can be downloaded from the repository and used to explore the application workflow without running a new optimisation.

### System requirements

- Windows 10 or Windows 11 (64-bit).
- Sufficient available disk space for the executable, temporary runtime files and application results.
- Sufficient RAM for surrogate model training and SHAP analysis.
- No dedicated GPU required.

### Release information

For available downloads, release notes, functionality and current limitations, visit the [GitHub Releases](https://github.com/ntua-unit-of-control-and-informatics/Production-Optimisation-App/releases) page.

## Licence

[![Licence: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE-CC-BY-NC-SA.txt)

The original application components developed by NTUA are licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International Licence (CC BY-NC-SA 4.0)](LICENSE-CC-BY-NC-SA.txt).

The third-party licences and notices associated with the Windows executable are available in the [Third-party licences — v1.0.34](Licences/v1.0.34/) directory.

## Acknowledgements

This work has been funded by the European Union’s Horizon Europe Research and Innovation programme under project PINK (Grant Agreement No. 101137809).
