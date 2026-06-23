import json
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import streamlit as st
from openai import OpenAI

# ============================================================
# SLAPP Risk Assessment Tool
# Streamlit prototype based on Directive (EU) 2024/1069
# ============================================================

DIRECTIVE_URL = "https://eur-lex.europa.eu/eli/dir/2024/1069/oj/eng"

INDICATORS = [
    "Cross-border element",
    "Civil or commercial matter",
    "Private actor as claimant",
    "Public watchdog target",
    "Public participation",
    "Matter of public interest",
    "Chilling effect",
    "Power asymmetry",
    "Strategic use of law",
    "Disproportionate claims",
    "Repeated proceedings",
    "Intimidation, harassment or threats",
    "Weak or unfounded claim",
    "Procedural abuse",
    "Overall pattern",
]

SYSTEM_PROMPT = f"""
You are a legal analysis assistant supporting a preliminary SLAPP risk assessment.

Normative context:
This tool is grounded in Directive (EU) 2024/1069 on protecting persons who engage in public participation from manifestly unfounded claims or abusive court proceedings, commonly referred to as anti-SLAPP protection.
Official source: {DIRECTIVE_URL}

Relevant provisions to apply:
- Article 1: the Directive provides safeguards against manifestly unfounded claims or abusive court proceedings in civil matters with cross-border implications brought against natural or legal persons on account of their engagement in public participation.
- Article 2: the Directive applies to civil or commercial matters with cross-border implications brought in civil proceedings, including interim and precautionary measures and counteractions. It does not apply to revenue, customs or administrative matters, liability of the State for acts and omissions in the exercise of State authority, criminal matters, or arbitration.
- Article 3: Member States may introduce or maintain more favourable provisions, and implementation of the Directive must not reduce existing safeguards.
- Article 4(1): public participation means making any statement or carrying out any activity in the exercise of freedom of expression and information, freedom of the arts and sciences, or freedom of assembly and association, including directly linked preparatory, supporting or assisting action, concerning a matter of public interest.
- Article 4(2): matter of public interest includes matters affecting the public to such an extent that the public may legitimately take an interest in them, including fundamental rights, public health, safety, environment or climate; activities of public figures; matters before public bodies or official proceedings; allegations of corruption, fraud, criminal or administrative offences; and protection of Article 2 TEU values, including democratic processes and fighting disinformation.
- Article 4(3): abusive court proceedings against public participation are proceedings not brought genuinely to assert or exercise a right, but mainly to prevent, restrict or penalise public participation, frequently exploiting an imbalance of power and pursuing unfounded claims. Indications include disproportionate, excessive or unreasonable claims; multiple proceedings; intimidation, harassment or threats; and bad-faith procedural tactics such as delaying proceedings, abusive forum shopping or bad-faith discontinuance.

Core operating rules:
1. Do not provide a final legal determination.
2. Do not give legal advice.
3. Use only the information provided by the user.
4. Do not invent facts, motives, procedural history, jurisdictional details, or evidence.
5. Distinguish facts, reasonable inferences, missing information, and legal assessment.
6. If the Directive is not directly applicable or applicability is unclear, still perform an alternative preliminary assessment under broader anti-SLAPP, abuse of process, freedom of expression, and public participation criteria.
7. Consider both sides: access to justice, protection of reputation and legitimate rights of the claimant; freedom of expression, public participation, and watchdog functions of the defendant.
8. Produce an auditable result, not a binary answer.

Result model:
Do not classify merely as Low / Medium / High.
Use the following multidimensional result:
- directive_applicability_status: Likely applicable / Possibly applicable / Likely not directly applicable / Insufficient information
- assessment_track: Directive-based assessment / Alternative non-directive assessment / Hybrid assessment / Not assessable
- slapp_concern_level: Minimal concern / Emerging concern / Substantial concern / Severe concern / Not assessable
- evidence_reliability: Low / Medium / High
- audit_summary: concise explanation of how the result was reached

Scoring guidance for indicators:
0 = absent
1 = unclear or weakly present
2 = moderately present
3 = strongly present
The score is heuristic only. It must not be treated as a legal determination.
"""

JSON_SCHEMA = {
    "name": "slapp_risk_assessment",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "case_summary": {"type": "string"},
            "phase_0_applicability": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "directive_applicability_status": {"type": "string"},
                    "assessment_track": {"type": "string"},
                    "reasoning": {"type": "string"},
                    "blocking_or_uncertain_elements": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": [
                    "directive_applicability_status",
                    "assessment_track",
                    "reasoning",
                    "blocking_or_uncertain_elements"
                ]
            },
            "indicator_assessment": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "indicator": {"type": "string"},
                        "assessment": {"type": "string"},
                        "score": {"type": "integer"},
                        "risk_relevance": {"type": "string"},
                        "evidence_anchor": {"type": "string"},
                        "reasoning": {"type": "string"},
                        "missing_information": {"type": "string"},
                        "counter_indicator": {"type": "string"}
                    },
                    "required": [
                        "indicator",
                        "assessment",
                        "score",
                        "risk_relevance",
                        "evidence_anchor",
                        "reasoning",
                        "missing_information",
                        "counter_indicator"
                    ]
                }
            },
            "total_score": {"type": "integer"},
            "audited_result": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "slapp_concern_level": {"type": "string"},
                    "evidence_reliability": {"type": "string"},
                    "main_evidentiary_anchors": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "main_uncertainty_factors": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "counter_indicators": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "audit_summary": {"type": "string"},
                    "recommended_human_review": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": [
                    "slapp_concern_level",
                    "evidence_reliability",
                    "main_evidentiary_anchors",
                    "main_uncertainty_factors",
                    "counter_indicators",
                    "audit_summary",
                    "recommended_human_review"
                ]
            },
            "further_information_needed": {
                "type": "array",
                "items": {"type": "string"}
            },
            "final_caution": {"type": "string"}
        },
        "required": [
            "case_summary",
            "phase_0_applicability",
            "indicator_assessment",
            "total_score",
            "audited_result",
            "further_information_needed",
            "final_caution"
        ]
    },
    "strict": True
}


def get_api_key() -> str:
    """Read API key from Streamlit secrets or sidebar input."""
    key = None
    try:
        key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        key = None

    if not key:
        key = st.sidebar.text_input(
            "OpenAI API key",
            type="password",
            help="Prefer setting OPENAI_API_KEY in .streamlit/secrets.toml for deployment.",
        )
    return key or ""


def build_user_payload(form_data: Dict[str, Any]) -> str:
    return json.dumps(form_data, ensure_ascii=False, indent=2)


def call_model(api_key: str, model: str, form_data: Dict[str, Any]) -> Dict[str, Any]:
    client = OpenAI(api_key=api_key)
    user_payload = build_user_payload(form_data)

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Analyse the following case using the Directive applicability Phase 0, "
                    "then the SLAPP indicator assessment. Return only valid JSON matching the schema.\n\n"
                    f"CASE DATA:\n{user_payload}"
                ),
            },
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": JSON_SCHEMA["name"],
                "schema": JSON_SCHEMA["schema"],
                "strict": True,
            }
        },
    )

    raw = response.output_text
    return json.loads(raw)


def markdown_report(result: Dict[str, Any], form_data: Dict[str, Any]) -> str:
    phase = result.get("phase_0_applicability", {})
    audited = result.get("audited_result", {})
    indicators = result.get("indicator_assessment", [])

    lines = []
    lines.append("# SLAPP Risk Assessment Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Official Directive link: {DIRECTIVE_URL}")
    lines.append("")
    lines.append("## Case summary")
    lines.append(result.get("case_summary", ""))
    lines.append("")
    lines.append("## Phase 0 - Directive applicability screening")
    lines.append(f"- Directive applicability status: **{phase.get('directive_applicability_status', '')}**")
    lines.append(f"- Assessment track: **{phase.get('assessment_track', '')}**")
    lines.append(f"- Reasoning: {phase.get('reasoning', '')}")
    lines.append("- Blocking or uncertain elements:")
    for item in phase.get("blocking_or_uncertain_elements", []):
        lines.append(f"  - {item}")
    lines.append("")
    lines.append("## Indicator-by-indicator assessment")
    lines.append("| Indicator | Assessment | Score | Relevance | Evidence anchor | Reasoning | Missing information | Counter-indicator |")
    lines.append("|---|---:|---:|---|---|---|---|---|")
    for item in indicators:
        lines.append(
            "| {indicator} | {assessment} | {score} | {risk_relevance} | {evidence_anchor} | {reasoning} | {missing_information} | {counter_indicator} |".format(
                indicator=str(item.get("indicator", "")).replace("|", "/"),
                assessment=str(item.get("assessment", "")).replace("|", "/"),
                score=item.get("score", ""),
                risk_relevance=str(item.get("risk_relevance", "")).replace("|", "/"),
                evidence_anchor=str(item.get("evidence_anchor", "")).replace("|", "/"),
                reasoning=str(item.get("reasoning", "")).replace("|", "/"),
                missing_information=str(item.get("missing_information", "")).replace("|", "/"),
                counter_indicator=str(item.get("counter_indicator", "")).replace("|", "/"),
            )
        )
    lines.append("")
    lines.append("## Audited result")
    lines.append(f"- Total heuristic score: **{result.get('total_score', '')}**")
    lines.append(f"- SLAPP concern level: **{audited.get('slapp_concern_level', '')}**")
    lines.append(f"- Evidence reliability: **{audited.get('evidence_reliability', '')}**")
    lines.append(f"- Audit summary: {audited.get('audit_summary', '')}")
    lines.append("")
    lines.append("### Main evidentiary anchors")
    for item in audited.get("main_evidentiary_anchors", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### Main uncertainty factors")
    for item in audited.get("main_uncertainty_factors", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### Counter-indicators")
    for item in audited.get("counter_indicators", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("### Recommended human review")
    for item in audited.get("recommended_human_review", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Further information needed")
    for item in result.get("further_information_needed", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Final caution")
    lines.append(result.get("final_caution", ""))
    lines.append("")
    lines.append("---")
    lines.append("This report is generated for educational and preliminary analytical purposes.")
    return "\n".join(lines)


def indicator_dataframe(result: Dict[str, Any]) -> pd.DataFrame:
    rows = result.get("indicator_assessment", [])
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


# =========================
# Streamlit UI
# =========================

st.set_page_config(
    page_title="SLAPP Risk Assessment Tool",
    page_icon="⚖️",
    layout="wide",
)

st.title("SLAPP Risk Assessment Tool")
st.caption("Prototype for preliminary, auditable analysis under Directive (EU) 2024/1069 and broader anti-SLAPP criteria.")

with st.expander("Normative context: Directive (EU) 2024/1069", expanded=True):
    st.markdown(
        f"""
This prototype is grounded in **Directive (EU) 2024/1069**, which provides safeguards against manifestly unfounded claims or abusive court proceedings in civil matters with cross-border implications brought against persons on account of their engagement in public participation.

Official source: [EUR-Lex - Directive (EU) 2024/1069]({DIRECTIVE_URL})

The tool first performs a **Phase 0 applicability screening**. If the Directive is not directly applicable, the tool can still run an **alternative assessment** based on broader anti-SLAPP, abuse of process, freedom of expression and public participation criteria.
"""
    )

st.sidebar.header("Settings")
api_key = get_api_key()
model = st.sidebar.selectbox(
    "Model",
    options=["gpt-5.2", "gpt-5.1", "gpt-4.1"],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.caption("For classroom use, keep the same model across student groups to make outputs comparable.")

with st.form("slapp_form"):
    st.header("Case input")
    case_title = st.text_input("Case name or short label", placeholder="Example: Company v. Investigative journalist")
    jurisdiction = st.text_input("Jurisdiction / forum", placeholder="Example: Italy; France; cross-border EU dispute; unknown")
    procedural_stage = st.selectbox(
        "Procedural stage",
        ["Unknown", "Pre-litigation threat", "Interim measure", "First instance", "Appeal", "Enforcement", "Other"],
    )
    case_description = st.text_area(
        "Case description",
        height=220,
        placeholder=(
            "Describe claimant, defendant, contested statement/activity, legal claim, amount requested, "
            "procedural tactics, threats, context, and available evidence."
        ),
    )

    st.header("Phase 0 - Directive applicability screening")
    col1, col2, col3 = st.columns(3)
    with col1:
        civil_commercial = st.radio(
            "Civil or commercial matter?",
            ["Yes", "No", "Unclear"],
            horizontal=True,
        )
        cross_border = st.radio(
            "Cross-border implications?",
            ["Yes", "No", "Unclear"],
            horizontal=True,
        )
    with col2:
        public_participation = st.radio(
            "Engagement in public participation?",
            ["Yes", "No", "Unclear"],
            horizontal=True,
        )
        public_interest = st.radio(
            "Matter of public interest?",
            ["Yes", "No", "Unclear"],
            horizontal=True,
        )
    with col3:
        excluded_matter = st.radio(
            "Excluded matter? Criminal, arbitration, tax, customs, administrative, acta iure imperii?",
            ["No", "Yes", "Unclear"],
            horizontal=True,
        )
        claimant_type = st.selectbox(
            "Claimant type",
            ["Unknown", "Private actor", "Public authority", "Public figure", "Company", "Other"],
        )

    st.header("Additional structured information")
    defendant_role = st.multiselect(
        "Target / defendant role",
        [
            "Journalist",
            "Publisher / media outlet",
            "NGO / civil society organisation",
            "Whistleblower",
            "Academic / researcher",
            "Artist",
            "Activist",
            "Trade union / professional association",
            "Citizen participating in public debate",
            "Company / commercial actor",
            "Unknown",
            "Other",
        ],
    )
    claim_types = st.multiselect(
        "Type of claim / pressure",
        [
            "Defamation",
            "Privacy / data protection",
            "Commercial disparagement",
            "Copyright / IP",
            "Interim injunction",
            "Damages claim",
            "Retraction / removal request",
            "Cease-and-desist letter",
            "Multiple proceedings",
            "Unknown",
            "Other",
        ],
    )
    amount_requested = st.text_input("Amount requested or other remedy", placeholder="Example: EUR 500,000; removal of article; apology; unknown")
    evidence_notes = st.text_area("Known evidence, documents or sources", height=120)

    run = st.form_submit_button("Run SLAPP assessment")

form_data = {
    "case_title": case_title,
    "jurisdiction": jurisdiction,
    "procedural_stage": procedural_stage,
    "case_description": case_description,
    "phase_0": {
        "civil_or_commercial_matter": civil_commercial,
        "cross_border_implications": cross_border,
        "public_participation": public_participation,
        "matter_of_public_interest": public_interest,
        "excluded_matter": excluded_matter,
        "claimant_type": claimant_type,
    },
    "additional_information": {
        "defendant_role": defendant_role,
        "claim_types": claim_types,
        "amount_requested_or_remedy": amount_requested,
        "evidence_notes": evidence_notes,
    },
    "requested_indicators": INDICATORS,
}

if run:
    if not case_description.strip():
        st.error("Please provide a case description before running the assessment.")
    elif not api_key:
        st.error("Please provide an OpenAI API key in the sidebar or in .streamlit/secrets.toml.")
    else:
        with st.spinner("Generating auditable SLAPP assessment..."):
            try:
                result = call_model(api_key, model, form_data)
                st.session_state["slapp_result"] = result
                st.session_state["slapp_form_data"] = form_data
            except Exception as exc:
                st.error(f"Assessment failed: {exc}")

if "slapp_result" in st.session_state:
    result = st.session_state["slapp_result"]
    saved_form_data = st.session_state["slapp_form_data"]
    phase = result.get("phase_0_applicability", {})
    audited = result.get("audited_result", {})

    st.divider()
    st.header("Audited result")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Directive applicability", phase.get("directive_applicability_status", ""))
    m2.metric("Assessment track", phase.get("assessment_track", ""))
    m3.metric("SLAPP concern", audited.get("slapp_concern_level", ""))
    m4.metric("Evidence reliability", audited.get("evidence_reliability", ""))

    st.subheader("Case summary")
    st.write(result.get("case_summary", ""))

    st.subheader("Phase 0 reasoning")
    st.write(phase.get("reasoning", ""))
    if phase.get("blocking_or_uncertain_elements"):
        st.markdown("**Blocking or uncertain elements**")
        st.write(phase.get("blocking_or_uncertain_elements"))

    st.subheader("Indicator assessment")
    df = indicator_dataframe(result)
    if not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Audit summary")
    st.write(audited.get("audit_summary", ""))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Main evidentiary anchors**")
        for item in audited.get("main_evidentiary_anchors", []):
            st.markdown(f"- {item}")

        st.markdown("**Counter-indicators**")
        for item in audited.get("counter_indicators", []):
            st.markdown(f"- {item}")

    with c2:
        st.markdown("**Main uncertainty factors**")
        for item in audited.get("main_uncertainty_factors", []):
            st.markdown(f"- {item}")

        st.markdown("**Recommended human review**")
        for item in audited.get("recommended_human_review", []):
            st.markdown(f"- {item}")

    st.subheader("Further information needed")
    for item in result.get("further_information_needed", []):
        st.markdown(f"- {item}")

    st.warning(result.get("final_caution", "This is a preliminary analytical assessment and does not constitute legal advice."))

    st.divider()
    st.header("Downloads")
    report_md = markdown_report(result, saved_form_data)
    result_json = json.dumps(result, ensure_ascii=False, indent=2)
    csv_data = df.to_csv(index=False).encode("utf-8") if not df.empty else b""

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download report (.md)",
            data=report_md.encode("utf-8"),
            file_name="slapp_risk_assessment_report.md",
            mime="text/markdown",
        )
    with d2:
        st.download_button(
            "Download structured result (.json)",
            data=result_json.encode("utf-8"),
            file_name="slapp_risk_assessment_result.json",
            mime="application/json",
        )
    with d3:
        st.download_button(
            "Download indicators (.csv)",
            data=csv_data,
            file_name="slapp_indicator_assessment.csv",
            mime="text/csv",
            disabled=df.empty,
        )
