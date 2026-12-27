"""Track 5 domain templates. Gold graphs are scoring-only."""

from __future__ import annotations

DOMAINS = (
    "fintech_compliance",
    "corporate_org",
    "legal_amendments",
    "healthcare_policy",
    "incident_timeline",
)

DOMAIN_COPY = {
    "fintech_compliance": {
        "org": "Northbridge Bank",
        "people": ["Priya Shah", "P. Shah", "the CRO"],
        "event": "APPROVED_TRANSFER",
        "nary": ["Priya Shah", "Northbridge Bank", "Helios Fund", "OCC Desk"],
    },
    "corporate_org": {
        "org": "Helios Robotics",
        "people": ["Mateo Alvarez", "M. Alvarez", "the CEO"],
        "event": "APPOINTED",
        "nary": ["Mateo Alvarez", "Helios Robotics", "EMEA", "2024-03-01"],
    },
    "legal_amendments": {
        "org": "Vesper LLP",
        "people": ["Ines Cho", "I. Cho", "counsel"],
        "event": "AMENDED_CLAUSE",
        "nary": ["Ines Cho", "Vesper LLP", "Clause 12", "Master Agreement"],
    },
    "healthcare_policy": {
        "org": "Lumen Clinic",
        "people": ["Nora Feld", "N. Feld", "the attending"],
        "event": "UPDATED_PROTOCOL",
        "nary": ["Nora Feld", "Lumen Clinic", "ICU", "Sepsis Protocol"],
    },
    "incident_timeline": {
        "org": "Gridwatch",
        "people": ["Omar Haddad", "O. Haddad", "on-call"],
        "event": "DECLARED_INCIDENT",
        "nary": ["Omar Haddad", "Gridwatch", "us-east", "SEV-1"],
    },
}
