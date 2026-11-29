"""
eval_dataset.py
================
5 labeled sample resumes (varied layouts) used to measure the
classifier's section-detection accuracy. Each entry is a list of
(line_text, ground_truth_section) tuples, one per resume line in
reading order. Section heading lines are labelled "HEADING": they
count for heading detection only, not for the line accuracy.

  Resume_01_Standard          standard ALL-CAPS headings
  Resume_02_Synonym_Headings  synonym headings (CORE COMPETENCIES, LICENSES, ...)
  Resume_03_Missing_Headings  no headings at all (NLP fallback)
  Resume_04_Mixed_Order       sections in an unusual order
  Resume_05_Sparse            few lines; the last one, a project, has no heading of its own

  python eval_dataset.py                    # check the labels and count the lines
  python resume_classifier.py --evaluate    # classifier accuracy on this dataset
"""

import collections
import sys

LABELS = ("HEADING", "Skills", "Work Experience", "Education", "Certifications", "Projects", "Other")

RESUMES = {
    "Resume_01_Standard": [
        ("SKILLS", "HEADING"),
        ("Python, Java, SQL, Machine Learning, NLP, Docker", "Skills"),
        ("WORK EXPERIENCE", "HEADING"),
        ("Software Engineer at TechCorp, 2022-2024", "Work Experience"),
        ("Managed a team of 4 developers, improved API latency by 30%", "Work Experience"),
        ("EDUCATION", "HEADING"),
        ("Bachelor of Technology in Computer Science, ABC University, 2022", "Education"),
        ("CERTIFICATIONS", "HEADING"),
        ("AWS Certified Solutions Architect, Amazon, 2023", "Certifications"),
        ("PROJECTS", "HEADING"),
        ("Built a resume parsing tool using Python and spaCy", "Projects"),
    ],
    "Resume_02_Synonym_Headings": [
        ("CORE COMPETENCIES", "HEADING"),
        ("Data Analysis, Excel, PowerBI, Communication", "Skills"),
        ("PROFESSIONAL EXPERIENCE", "HEADING"),
        ("Data Analyst at FinCorp, 2021-2023, analyzed sales trends", "Work Experience"),
        ("ACADEMIC QUALIFICATIONS", "HEADING"),
        ("MBA in Finance, XYZ Business School, 2021", "Education"),
        ("LICENSES", "HEADING"),
        ("Chartered Financial Analyst Level 2", "Certifications"),
        ("ACADEMIC PROJECTS", "HEADING"),
        ("Developed a stock price prediction model using LSTM", "Projects"),
    ],
    "Resume_03_Missing_Headings": [
        ("Proficient in Python, TensorFlow, Keras, and cloud deployment", "Skills"),
        ("Worked as a Machine Learning Engineer, managed model pipelines", "Work Experience"),
        ("Delivered improved accuracy for the recommendation system", "Work Experience"),
        ("Bachelor degree in Computer Science, State University, graduated 2020", "Education"),
        ("Certified AI Practitioner, issued by DeepLearning.AI in 2022", "Certifications"),
        ("Built and deployed a real time fraud detection application on GitHub", "Projects"),
    ],
    "Resume_04_Mixed_Order": [
        ("PROJECTS", "HEADING"),
        ("Designed a portfolio website using React and Tailwind", "Projects"),
        ("EDUCATION", "HEADING"),
        ("B.Sc in Information Technology, Delhi University, 2019", "Education"),
        ("SKILLS", "HEADING"),
        ("JavaScript, React, Node.js, MongoDB, Git", "Skills"),
        ("CERTIFICATES", "HEADING"),
        ("Full Stack Web Development Certificate, Coursera", "Certifications"),
        ("EMPLOYMENT HISTORY", "HEADING"),
        ("Frontend Developer at WebWorks, 2020-2023, built UI components", "Work Experience"),
    ],
    "Resume_05_Sparse": [
        ("TECHNICAL SKILLS", "HEADING"),
        ("C++, Embedded Systems, RTOS", "Skills"),
        ("CAREER HISTORY", "HEADING"),
        ("Firmware Engineer at ChipWorks, 2019-2022", "Work Experience"),
        ("EDUCATION", "HEADING"),
        ("Diploma in Electronics Engineering, Poly Institute, 2018", "Education"),
        ("Built a low power IoT sensor node as a personal project", "Projects"),
    ],
}


if __name__ == "__main__":
    problems = [f"{name} line {i}: {text!r} labelled {label!r}"
                for name, lines in RESUMES.items() for i, (text, label) in enumerate(lines, 1)
                if label not in LABELS or len(text.splitlines()) != 1 or not text.strip()]
    for name, lines in RESUMES.items():
        content = sum(label != "HEADING" for _, label in lines)
        print(f"{name:<28} {len(lines):>2} lines: {len(lines) - content} headings, {content} labelled content lines")
    counts = collections.Counter(label for lines in RESUMES.values() for _, label in lines)
    print(f"{len(RESUMES)} resumes, {sum(counts.values())} lines: "
          + ", ".join(f"{label} {counts[label]}" for label in LABELS if counts[label]))
    for problem in problems:
        print("bad line:", problem)
    sys.exit(1 if problems else 0)
