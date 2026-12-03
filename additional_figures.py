"""Insert the biological reading of the benchmark and its repository link."""
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def add_illustrations_and_repository(doc):
    anchor = next(p for p in doc.paragraphs if p.text.startswith("10.1. Limitations"))
    anchor.insert_paragraph_before("Reading the experiments in tissue terms", style="Heading 2")
    for filename, prose, caption in (
        (
            "virtual_sampling.png",
            "Figure 7 links the inverse protocol to the modeled tissue interface. The "
            "finite-volume reference generates the virtual fields. The magnified panel "
            "represents paired samples of free (B) and attached (A) bacteria at selected "
            "space–time coordinates. Noise is added to these numerical observations. "
            "The inverse solver estimates two exchange coefficients while reconstructing "
            "the coupled fields, including the unobserved host response I and tissue integrity H.",
            "Figure 7. Biological view of the computational workflow. From left to right, "
            "the virtual reference tissue, paired observations of free and attached bacteria, "
            "and reconstruction of the coupled fields.",
        ),
        (
            "tissue_integrity.png",
            "Figure 8 illustrates tissue integrity H and its complementary damage "
            "indicator Q in Eq. (5). The right panel uses altered cell contours to represent "
            "a larger Q. Table 6 shows how accurately each neural solver estimates this "
            "indicator against the finite-volume reference. A smaller error means closer "
            "agreement with the numerical reference. The drawings depict conceptual "
            "states rather than measured tissue changes or treatment effects.",
            "Figure 8. Conceptual interpretation of higher (left) and lower (right) "
            "modeled tissue integrity. Cell morphology is illustrative.",
        ),
    ):
        lead = anchor.insert_paragraph_before(prose)
        lead.paragraph_format.keep_with_next = True
        drawing = anchor.insert_paragraph_before()
        drawing.alignment = WD_ALIGN_PARAGRAPH.CENTER
        drawing.paragraph_format.keep_with_next = True
        shape = drawing.add_run().add_picture(str(ROOT / "figures" / filename), width=Inches(5.7))
        shape._inline.docPr.set("descr", caption.split(". ", 1)[1])
        cap = anchor.insert_paragraph_before(caption, style="Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p = next(p for p in doc.paragraphs if p.text.startswith("The BAC-PINN v2.2.0"))
    p.add_run(" The source code, synthetic data, and archived results are available at ")
    url = "https://github.com/hssnkd1/BAC-PINN"
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    props.append(color)
    run.append(props)
    label = OxmlElement("w:t")
    label.text = url
    run.append(label)
    link.append(run)
    p._p.append(link)
    p.add_run(".")
