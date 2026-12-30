"""Lightweight offline NCERT curriculum concept anchors for Hindi and Kannada school queries.

Small 2B-3B offline models sometimes misinterpret transliterated or regional technical terms
(e.g. 'ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ' -> 'photosynthesis', 'ಒಂದು ಇಂದ ನೂರ' -> '1 to 100', 'बल के प्रकार' -> contact/non-contact forces).
Providing concise English + syllabus reference anchors prevents hallucinations at zero latency cost.
"""

from __future__ import annotations

import re

# Each entry: (tuple_of_lowercase_substrings_to_match, concise_curriculum_anchor)
_CONCEPT_ANCHORS: tuple[tuple[tuple[str, ...], str], ...] = (
    # Number ranges / basic math phrasing
    (("ಒಂದು ಇಂದ ನೂರ", "ಒಂದರಿಂದ ನೂರು", "ಒಂದು ರಿಂದ ನೂರು", "ಒಂದು ಇಂದ ನೂರು", "1 ಇಂದ 100", "1 ರಿಂದ 100"), "Numeric range: 1 to 100"),
    (("ಒಂದು ಇಂದ ಐವತ್ತು", "ಒಂದರಿಂದ ಐವತ್ತು", "1 ಇಂದ 50", "1 ರಿಂದ 50"), "Numeric range: 1 to 50"),
    (("ಒಂದು ಇಂದ ಹತ್ತು", "ಒಂದರಿಂದ ಹತ್ತು", "1 ಇಂದ 10", "1 ರಿಂದ 10"), "Numeric range: 1 to 10"),
    (("एक से सौ", "1 से 100"), "Numeric range: 1 to 100"),
    (("एक से पचास", "1 से 50"), "Numeric range: 1 to 50"),
    (
        ("ಪ್ರೈಮ್ ನಂಬರ್", "ಪ್ರೈಮ್ ಸಂಖ್ಯೆ", "ಅವಿಭಾಜ್ಯ ಸಂಖ್ಯೆ", "अभाज्य संख्या", "prime number"),
        "Prime numbers: whole numbers > 1 with exactly 2 factors (1 and itself); 1 is NOT prime. Primes 1–100 (25 total): 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97",
    ),
    (("ಸಮ ಸಂಖ್ಯೆ", "सम संख्या", "even number"), "Even numbers: integers divisible by 2 (0, 2, 4, 6, 8, ...)"),
    (("ಬೆಸ ಸಂಖ್ಯೆ", "विषम संख्या", "odd number"), "Odd numbers: integers not divisible by 2 (1, 3, 5, 7, 9, ...)"),
    (("ಪೈಥಾಗೊರಸ್", "ಪೈಥಾಗರಸ್", "पाइथागोरस", "pythagoras"), "Pythagoras theorem (right triangle): a^2 + b^2 = c^2"),
    (("ಕ್ಷೇತ್ರಫಲ", "क्षेत्रफल"), "Area (2D surface measure)"),
    (("ಸುತ್ತಳತೆ", "परिमाप"), "Perimeter (total boundary length)"),
    (("ಭಿನ್ನರಾಶಿ", "भिन्न"), "Fractions (numerator / denominator)"),
    (("ಶೇಕಡಾ", "प्रतिशत"), "Percentage (per 100)"),
    # Physics / Forces / Motion / Light / Energy
    (
        ("ಬಲದ ವಿಧ", "ಬಲಗಳು", "ಬಲ ಎಂದರೆ", "बल के कितने प्रकार", "बल के प्रकार", "बल क्या है", "types of force"),
        "Types of Force (NCERT Class 5–8 Science): 1) Contact Forces (संपर्क बल / ಸಂಪರ್ಕ ಬಲ): Muscular force (पेशीय बल) & Frictional force (घर्षण बल); 2) Non-Contact Forces (असंपर्क बल / ಸಂಪರ್ಕ ರಹಿತ ಬಲ): Gravitational force (गुरुत्वाकर्षण बल), Magnetic force (चुंबकीय बल), Electrostatic force (स्थिर वैद्युत बल)",
    ),
    (("ಘರ್ಷಣೆ", "ಘರ್ಷಣ", "घर्षण"), "Friction (contact force opposing motion between surfaces)"),
    (("ಗುರುತ್ವಾಕರ್ಷಣೆ", "गुरुत्वाकर्षण", "गुरुत्व बल"), "Gravitation / Gravity (attractive pull exerted by Earth/masses)"),
    (("ನ್ಯೂಟನ್", "ಚಲನೆಯ ನಿಯಮ", "गति के नियम", "न्यूटन"), "Newton's Laws of Motion (1st: inertia, 2nd: F = ma, 3rd: equal & opposite action-reaction)"),
    (("ಪ್ರತಿಫಲನ", "परावर्तन"), "Reflection of light (angle of incidence = angle of reflection)"),
    (("ವಕ್ರೀಭವನ", "अपवर्तन"), "Refraction of light (bending of light between different optical media)"),
    (("ವಿದ್ಯುತ್", "विद्युत", "धारा"), "Electricity / Electric current"),
    (("ಕಾಂತ", "ಚುಂಬಕ", "चुंबक"), "Magnetism / Magnetic field"),
    (("ಒತ್ತಡ", "दाब"), "Pressure (Force / Area, measured in Pascal)"),
    (("ಶಕ್ತಿ", "ऊर्जा"), "Energy (capacity to do work; kinetic, potential, heat, light, electrical)"),
    (("ಧ್ವನಿ", "ध्वनि"), "Sound (mechanical wave produced by vibrations; needs a medium to travel)"),
    # Biology & Chemistry
    (
        ("ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ", "ದ್ಯುತಿ ಸಂಶ್ಲೇಷಣೆ", "प्रकाश संश्लेषण", "प्रकाशसंश्लेषण"),
        "Photosynthesis (प्रकाश संश्लेषण / ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ): green plants use sunlight, water, and CO2 via chlorophyll in leaves to synthesize glucose (food) and release oxygen (O2)",
    ),
    (("ಪತ್ರಹರಿತ್ತು", "ಕ್ಲೋರೋಫಿಲ್", "हरितलवक", "क्लोरोफिल"), "Chlorophyll (green pigment in chloroplasts that traps sunlight)"),
    (("ಸ್ಟೊಮಾಟಾ", "ಪತ್ರರಂಧ್ರ", "रंध्र", "स्टोमेटा"), "Stomata (tiny pores on leaves for CO2 intake and transpiration)"),
    (("ಜೀವಕೋಶ", "ಕೋಶ", "कोशिका"), "Cell (basic structural and functional unit of living organisms)"),
    (("ಉಸಿರಾಟ", "ಶ್ವಾಸಕ್ರಿಯೆ", "श्वसन"), "Respiration (breaking down glucose with oxygen to release cellular energy + CO2)"),
    (("ಜೀರ್ಣಕ್ರಿಯೆ", "ಪಚನ", "पाचन"), "Digestion (breaking complex food into absorbable nutrients)"),
    (("ರಕ್ತ ಪರಿಚಲನೆ", "ಹೃದಯ", "परिसंचरण"), "Circulatory system (heart pumps oxygenated & deoxygenated blood through blood vessels)"),
    (("ಅಮ್ಲ", "आम्ल", "अम्ल"), "Acid (sour taste, turns blue litmus red, pH < 7)"),
    (("ಕ್ಷಾರ", "ಪ್ರತ್ಯಾಮ್ಲ", "क्षार"), "Base / Alkali (bitter/soapy, turns red litmus blue, pH > 7)"),
    (("ಲೋಹ", "ಅಲೋಹ", "धातु", "अधातु"), "Metals & Non-metals"),
    (("ಅಣು", "ಪರಮಾಣು", "परमाणु", "अणु"), "Atoms & Molecules (smallest units of elements/compounds)"),
    (("ಜಲಚಕ್ರ", "ನೀರಿನ ಚಕ್ರ", "जल चक्र"), "Water cycle (evaporation, condensation, precipitation, collection)"),
    (("ಸೌರಮಂಡಲ", "ಗ್ರಹಗಳು", "सौरमंडल", "ग्रह"), "Solar system (Sun and 8 planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune)"),
)


def detect_query_script(text: str) -> str | None:
    """Detect non-Latin script in the student's message when clearly written/spoken in Hindi or Kannada."""
    raw = text or ""
    deva = sum(1 for c in raw if "\u0900" <= c <= "\u097f")
    kann = sum(1 for c in raw if "\u0c80" <= c <= "\u0cff")
    tamil = sum(1 for c in raw if "\u0b80" <= c <= "\u0bff")
    telugu = sum(1 for c in raw if "\u0c00" <= c <= "\u0c7f")
    mal = sum(1 for c in raw if "\u0d00" <= c <= "\u0d7f")
    counts = {
        "Hindi": deva,
        "Kannada": kann,
        "Tamil": tamil,
        "Telugu": telugu,
        "Malayalam": mal,
    }
    best_lang, best_count = max(counts.items(), key=lambda kv: kv[1])
    return best_lang if best_count >= 3 else None


def find_curriculum_hints(question: str, max_hints: int = 4) -> list[str]:
    """Return concise factual anchors matched by keywords in the question."""
    q_norm = re.sub(r"\s+", " ", (question or "").strip().lower())
    if not q_norm:
        return []
    hits: list[str] = []
    for keywords, anchor in _CONCEPT_ANCHORS:
        if any(kw in q_norm for kw in keywords):
            hits.append(anchor)
            if len(hits) >= max_hints:
                break
    return hits
