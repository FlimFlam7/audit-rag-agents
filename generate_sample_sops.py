"""
Generates a few realistic sample SOPs so you can test the pipeline before
you have access to your real ones. Topics deliberately match
sample_data/sample_audit_notes.txt (ESD control, calibration, training
records) so a test run actually has something to find, not just empty
retrieval.

Usage (from inside your project's venv, python-docx already in requirements.txt):
    python generate_sample_sops.py
Then move the generated .docx files into sample_data/sops/ and run:
    python run_audit.py ingest
    python run_audit.py audit sample_data/sample_audit_notes.txt
"""
from pathlib import Path
from docx import Document

OUT_DIR = Path(__file__).parent


def make_sop_014():
    doc = Document()
    doc.add_heading("SOP-014: Electrostatic Discharge (ESD) Control", level=1)
    doc.add_paragraph(
        "This procedure defines ESD control requirements for all personnel "
        "handling electrostatic-sensitive devices (ESDs) on the production floor."
    )
    doc.add_heading("1. Scope", level=2)
    doc.add_paragraph(
        "Applies to all operators, technicians, and quality personnel who "
        "handle populated printed circuit boards or bare ESD-sensitive components."
    )
    doc.add_heading("2. Wrist Strap Requirements", level=2)
    doc.add_paragraph(
        "All personnel MUST wear a properly grounded ESD wrist strap at all "
        "times while handling ESD-sensitive devices at any workstation. Wrist "
        "straps must be tested for continuity at the start of each shift using "
        "the wrist strap tester located at each ESD workstation. Any wrist "
        "strap found to be damaged, broken, or failing continuity test must be "
        "removed from service and replaced immediately -- ESD-sensitive work "
        "must not continue until a functioning strap is in place."
    )
    doc.add_heading("3. Workstation Grounding", level=2)
    doc.add_paragraph(
        "ESD mats at each workstation must be connected to a common ground "
        "point and verified monthly per the facility ESD audit schedule."
    )
    doc.add_heading("4. Non-Conformance Handling", level=2)
    doc.add_paragraph(
        "Any instance of an operator handling ESD-sensitive devices without a "
        "functioning wrist strap shall be documented as a potential "
        "non-conformance and escalated to the Quality department."
    )
    doc.save(OUT_DIR / "SOP-014_ESD-Control_Rev-C.docx")


def make_sop_022():
    doc = Document()
    doc.add_heading("SOP-022: Calibration of Measurement Equipment", level=1)
    doc.add_paragraph(
        "This procedure governs the calibration schedule, labeling, and "
        "out-of-tolerance handling for all measurement and test equipment "
        "used in production and quality inspection."
    )
    doc.add_heading("1. Calibration Frequency", level=2)
    doc.add_paragraph(
        "All torque drivers, calipers, and digital multimeters used for "
        "in-process or final inspection shall be calibrated at intervals not "
        "to exceed six (6) months, per manufacturer recommendation and "
        "historical drift data."
    )
    doc.add_heading("2. Calibration Labeling", level=2)
    doc.add_paragraph(
        "Each piece of calibrated equipment must display a current "
        "calibration sticker showing the asset number, last calibration "
        "date, and next due date. Equipment with an expired or missing "
        "calibration sticker shall be immediately removed from service and "
        "tagged 'DO NOT USE' pending recalibration."
    )
    doc.add_heading("3. Out-of-Tolerance Equipment", level=2)
    doc.add_paragraph(
        "If equipment is found out of tolerance during calibration, Quality "
        "must assess and document the potential impact on any product "
        "measured with that equipment since its last known-good calibration."
    )
    doc.save(OUT_DIR / "SOP-022_Calibration_Rev-B.docx")


def make_sop_031():
    doc = Document()
    doc.add_heading("SOP-031: New Hire Training Records", level=1)
    doc.add_paragraph(
        "This procedure defines the training documentation requirements for "
        "all newly hired production and quality personnel."
    )
    doc.add_heading("1. Required Training Prior to Independent Work", level=2)
    doc.add_paragraph(
        "New hires must complete role-specific training, including ESD "
        "awareness, workstation-specific work instructions, and applicable "
        "safety training, before being permitted to work independently on "
        "the production floor."
    )
    doc.add_heading("2. Signed Acknowledgment Forms", level=2)
    doc.add_paragraph(
        "A signed training acknowledgment form (Form TM-102) must be "
        "completed for each new hire and each training module, and must be "
        "filed in the employee's training record within five (5) business "
        "days of training completion."
    )
    doc.add_heading("3. Retention and Availability", level=2)
    doc.add_paragraph(
        "Completed training records must be retained for the duration of "
        "employment plus three years, and must be available for review "
        "during internal or external audits upon request. Inability to "
        "produce a training record during an audit shall be documented as "
        "an observation pending follow-up; repeated inability to produce "
        "records for multiple employees may indicate a systemic "
        "non-conformance in training record control."
    )
    doc.save(OUT_DIR / "SOP-031_Training-Records_Rev-A.docx")


if __name__ == "__main__":
    make_sop_014()
    make_sop_022()
    make_sop_031()
    print(f"Wrote 3 sample SOPs to {OUT_DIR}/")
