# RBA Explorer v2.0

**Rule-based lung, liver and kidney labels for radiology reports, with the exact sentence and words behind every label.**

Live page: https://tusharlabratory.github.io/rba-explorer.github.io/

RBA Explorer runs the rule-based algorithm (RBA) of D'Anniballe, Tushar, Faryna et al. ([BMC Med Inform Decis Mak 2022](https://doi.org/10.1186/s12911-022-01843-4)) in the browser. Paste a CT report, or pick a made-up sample, to see:

- the lung, liver and kidney label (abnormal, normal or unknown);
- the disease word, organ word and sentence behind each label, highlighted in the report;
- sentences cancelled by a deny word such as "no";
- the word lists, which can be edited and downloaded (Dictionary).

Everything runs in the browser with Python compiled to WebAssembly ([Pyodide](https://pyodide.org)). **Report text is never uploaded.** Research demonstration, not for clinical use; non-commercial use only.

The Python package and command-line tool behind this page: https://github.com/tusharlabratory/rba-body-ct-v2

## Run locally

```bash
git clone https://github.com/tusharlabratory/rba-explorer.github.io.git
cd rba-explorer.github.io
python3 -m http.server 8000      # then open http://localhost:8000
```

## Files

| Path | Content |
|---|---|
| `index.html` | the page |
| `py/rba_core.py` | the rba-body-ct 2.0.0 core (same file as `rba_body_ct/core.py` in the package) |
| `py/rules/` | the version 1 rule scripts (code unchanged; Duke University, non-commercial use only) |
| `wheels/` | nltk 3.8.1 and its pure-Python dependencies, installed into Pyodide |
| `nltk_data/` | the punkt sentence model used by nltk 3.8.1 |
| `brand/` | Tushar Lab and Department of Radiology and Imaging Sciences logos |

Third-party components are listed in [NOTICE.md](NOTICE.md).

## Citation

> D'Anniballe VM, Tushar FI, Faryna K, Han S, Mazurowski MA, Rubin GD, Lo JY. Multi-label annotation of text reports from computed tomography of the chest, abdomen, and pelvis using deep learning. *BMC Med Inform Decis Mak.* 2022;22:102. https://doi.org/10.1186/s12911-022-01843-4

## Credits

The original rule-based algorithm was developed at the Center for Virtual Imaging Trials, Carl E. Ravin Advanced Imaging Laboratories, Department of Radiology, Duke University School of Medicine ([version 1](https://gitlab.oit.duke.edu/railabs/LoGroup/multi-label-annotation-text-reports-body-CT)). RBA Explorer and version 2 are maintained by the [Tushar Lab](https://tusharlabratory.github.io/), Department of Radiology and Imaging Sciences, University of Arizona.

## Acknowledgements

The work was supported in part by seed funding from Duke Cancer Institute as part of NIH/NCI P30–CA014236, Center for Virtual Imaging Trials NIH/NIBIB P41-EB028744, MAIA Erasmus + University of Girona, and a GPU equipment grant from Nvidia Corp. This work was supported by startup funding from the Department of Radiology and Imaging Sciences, University of Arizona.

## License

The page and the rba-body-ct core are released under the MIT License (see [LICENSE](LICENSE)). © 2026 Tushar's lab, UofA & Joseph Lo's Lab Duke. The version 1 rule scripts in `py/rules/` keep their original terms: © 2020-2021 Duke University, non-commercial use only (see the header of each file); they are not covered by the MIT License. The logos are the property of their owners.
