"""Apply the illustrated editorial revision to a BAC-PINN manuscript."""

import re
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent


def revise(doc):
    paragraphs = doc.paragraphs

    def locate(prefix):
        return next(p for p in paragraphs if p.text.startswith(prefix))

    def replace(prefix, new_text):
        p = locate(prefix)
        p.runs[0].text = new_text
        for run in p.runs[1:]:
            run.text = ""

    for p in paragraphs:
        for run in p.runs:
            if re.search(r"Figure [1-5]\b", run.text):
                run.text = re.sub(
                    r"Figure ([1-5])\b",
                    lambda match: f"Figure {int(match[1]) + 1}",
                    run.text,
                )

    replace("The attachment structure", (
        "Equations (1) and (2) treat attachment and detachment as exchange between mobile "
        "and surface-associated bacteria. The free and attached compartments draw on [1], "
        "the treatment of limited attachment capacity on [12], and the use of a spatial "
        "description on [2]. In Eq. (3), a saturating source represents recruitment in "
        "response to the combined bacterial burden [3,13]. Equation (4) balances damage "
        "associated with attached bacteria against tissue recovery [4,14]. The damage term "
        "contains no separate pathway for immune-mediated injury."
    ))
    anchor = locate("The relative damage indicator")
    anchor.insert_paragraph_before("3.1. Biological interpretation", style="Heading 2")
    lead = anchor.insert_paragraph_before(
        "Figure 1 relates the four benchmark variables to an illustrative tissue interface. "
        "In the upper panel, suspended and surface-associated bacteria represent B and A, "
        "respectively [1,12,24]. The lower panel uses an innate immune cell to represent the "
        "aggregate response I and a patch of altered epithelium to suggest reduced tissue "
        "integrity H [3,4,13,14]. The epithelium is illustrative. The model uses a single "
        "spatial coordinate and represents surface association through a local exchange "
        "term within the computational domain."
    )
    lead.paragraph_format.keep_with_next = True
    figure = anchor.insert_paragraph_before()
    figure.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure.paragraph_format.keep_with_next = True
    shape = figure.add_run().add_picture(
        str(ROOT / "figures" / "host_tissue_illustration.png"), width=Inches(4.85)
    )
    shape._inline.docPr.set(
        "descr",
        "Upper panel: free and attached bacteria above epithelial cells. Lower panel: "
        "an innate immune cell and a localized area of altered epithelium.",
    )
    caption = anchor.insert_paragraph_before(
        "Figure 1. Biological interpretation of the benchmark states. Upper panel: "
        "free and attached bacteria. Lower panel: innate response and reduced tissue "
        "integrity. Conceptual illustration, not to scale.",
        style="Caption",
    )
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    replace("3.1. Parameters", "3.2. Parameters and benchmark conditions")
    # Keep the full coefficient table together with its caption.
    for row in doc.tables[1].rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
    for cell in doc.tables[1].rows[-1].cells:
        cell.paragraphs[-1].paragraph_format.keep_with_next = False
    replace("The relative damage indicator", (
        "Equation (5) defines the relative damage indicator Q as the complement of H. "
        "Q tracks changes relative to the model's normalized intact state and has no "
        "calibration against a histological or clinical scale."
    ))
    replace("The study separates three properties", (
        "The standard PINN had the lowest aggregate forward error at the common training "
        "budget. One possible explanation is that the smooth solution and the exact initial "
        "and boundary conditions leave little room for adaptive sampling to improve the "
        "approximation. In addition, bounded output maps change the derivatives seen by "
        "the optimizer. In particular, sigmoid derivatives are small when initial A is "
        "small or H is close to one. The factorial contrasts describe the effects of "
        "enabling each training mechanism under the tested settings."
    ))
    replace("For tissue integrity", (
        "BAC-PINN reduced mean Q error from 1.019% to 0.325% relative to the standard "
        "PINN. The bounded PINN achieved a similar mean error of 0.320%. This result "
        "helps distinguish the performance of the complete method from the performance "
        "of the simpler constrained architecture. Since H stays close to one, reporting "
        "error in Q makes discrepancies in the small modeled loss of integrity easier to see."
    ))
    replace("The inverse results differ", (
        "The inverse ranking changes with measurement noise. Conventional least squares "
        "nearly recovered the coefficients from clean synthetic measurements. At 5% noise, "
        "BAC-PINN had 2.545% mean parameter error versus 3.003% for the best tested "
        "finite-volume penalty, a difference of 0.458 percentage points. The comparison "
        "with the unpenalized case from the same sweep (18.220%) shows how much this "
        "gap depends on the strength of the conventional baseline. Inverse methods also "
        "differed in parameter bounds and objective construction. The observed difference "
        "therefore characterizes the full pipelines under the tested conditions."
    ))
    replace("This work develops a reproducible", (
        "BAC-PINN combines admissible output transformations with residual-based adaptation "
        "for a four-state synthetic benchmark. Under the tested training budget, the standard "
        "PINN gave the lowest aggregate forward error, while the bounded variants approximated "
        "the modeled damage indicator more closely. Inverse fitting favored conventional "
        "least squares with clean observations and BAC-PINN at the two tested noise levels "
        "relative to the unregularized baseline. Adding finite-volume regularization narrowed "
        "the difference substantially. The results support evaluating state accuracy, "
        "admissibility, and coefficient recovery separately."
    ))
    replace("All numerical data", (
        "The BAC-PINN v2.2.0 reproducibility archive includes source scripts, the pinned "
        "Python dependencies, synthetic observations and predictions, figure files, and "
        "the CSV records supporting the tables. Appendix A maps each reported experiment "
        "to its entry point and outputs. The manuscript and biological illustrations "
        "were revised for this release. The numerical datasets are those of v2.0.0."
    ))
    appendix = doc.add_heading("Appendix A. Software and computational reproducibility", 1)
    appendix.paragraph_format.page_break_before = True
    doc.add_heading("A.1. Environment and execution order", 2)
    doc.add_paragraph(
        "Extract the archive and run the following commands from the directory containing "
        "requirements.txt. The recorded numerical runs used CPU PyTorch 2.10.0 and one "
        "Torch thread. The stored CSV and NPZ files are overwritten during a numerical rerun."
    )
    commands = doc.add_paragraph()
    commands.paragraph_format.keep_together = True
    run = commands.add_run(
        "python -m pip install -r requirements.txt\n"
        "python run.py\npython inverse.py\npython extra.py\n"
        "python extended.py\npython manuscript.py"
    )
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    doc.add_heading("A.2. Scripts and outputs", 2)
    for label, description in (
        ("Forward benchmark and mesh check", "run.py writes results/mesh.csv and "
         "results/forward.csv for Tables 3 and 5–6. It archives the reference and "
         "neural predictions in NPZ files and generates Figures 3–4."),
        ("Inverse estimation", "inverse.py writes results/observations.csv and "
         "results/inverse.csv for Table 7. Each seed supplies 60 coordinate–time "
         "pairs with two fields observed at each pair. Both methods use the same "
         "observations within a seed and noise level."),
        ("Architecture and damage observable", "extra.py reads the archived forward "
         "predictions and writes results/damage.csv for Table 6 and the architecture "
         "diagram in Figure 2."),
        ("Regularization and factorial comparisons", "extended.py writes "
         "results/regularization.csv and results/factorial.csv for Tables 8–10 and "
         "generates Figures 5–6."),
        ("Word manuscript", "manuscript.py assembles the numerical exhibits from the "
         "archived outputs and applies the editorial revision. The conceptual images "
         "for Figures 1 and 7–8 are included in the figures directory."),
    ):
        p = doc.add_paragraph()
        p.add_run(f"{label}. ").bold = True
        p.add_run(description)
    doc.add_heading("A.3. Checking a rerun", 2)
    doc.add_paragraph(
        "The archived results contain 12 original forward rows, 18 inverse rows, "
        "45 finite-volume regularization rows, and 24 factorial forward rows. "
        "The three seeds are 11, 22, and 33. Noise is paired across amplitudes "
        "within each seed. Timing depends on the hardware, and numerical differences "
        "can arise across software builds."
    )
