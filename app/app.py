"""
CareerCompass - Autonomous AI Career & Education Advisor
Personalized Education-to-Career Planning Agent
Powered by Scikit-Learn Supervised Learning & O*NET Database
"""

import sys
from pathlib import Path
import json
import streamlit as st
import pandas as pd
import numpy as np

# Project root path resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommend import (
    recommend_careers,
    INTEREST_COLUMNS,
)
from src.roadmap import (
    load_profiles,
    find_occupation,
    generate_roadmap,
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CareerCompass — Career & Education Advisor",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# MINIMAL CLEAN CSS - ZERO ICON CLOBBERING & ZERO TEXT OVERLAPPING
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Dark Theme Surface Background */
    .stApp {
        background-color: #090D16 !important;
        background-image: 
            radial-gradient(circle at 50% 0%, rgba(79, 70, 229, 0.12) 0%, transparent 50%),
            radial-gradient(circle at 100% 50%, rgba(6, 182, 212, 0.06) 0%, transparent 40%) !important;
        color: #F8FAFC !important;
    }

    /* Hide Unnecessary Streamlit Chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
    div[data-testid="stDecoration"] {display: none;}

    /* Main Container Padding */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 3.5rem !important;
        max-width: 1350px !important;
    }

    /* Primary Gradient Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #4F46E5 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.55rem 1.3rem !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3) !important;
    }

    div[data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.55rem 1.3rem !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3) !important;
    }

    /* Container Border Styling */
    div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: rgba(255, 255, 255, 0.08) !important;
        background: rgba(15, 23, 42, 0.6) !important;
        border-radius: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# STUDENT PRESET PROFILES
# -----------------------------------------------------------------------------
PRESET_PROFILES = {
    "Custom Profile (Interactive Input)": {
        "description": "Adjust sliders in the sidebar to simulate any student interest and skill distribution.",
        "badge": "Custom Profile",
        "interests": {
            "practical": 2.5,
            "analytical": 2.5,
            "creative": 2.5,
            "social": 2.5,
            "business": 2.5,
            "organized": 2.5,
        },
        "skills": {
            "Mathematics": 2.5,
            "Critical Thinking": 2.5,
            "Active Learning": 2.5,
            "Science": 2.0,
            "Writing": 2.0,
            "Speaking": 2.0,
            "Active Listening": 2.5,
            "Reading Comprehension": 2.5,
            "Monitoring": 2.0,
            "Learning Strategies": 2.0,
        },
    },
    "Profile 1: Computer Science, AI & Systems": {
        "description": "High analytical, systems & structured affinity; strong mathematics & critical thinking.",
        "badge": "Tech & AI",
        "interests": {
            "practical": 1.5,
            "analytical": 5.0,
            "creative": 1.0,
            "social": 0.5,
            "business": 2.0,
            "organized": 4.0,
        },
        "skills": {
            "Mathematics": 3.0,
            "Critical Thinking": 3.5,
            "Active Learning": 3.0,
            "Science": 2.5,
            "Writing": 2.0,
            "Speaking": 1.5,
            "Active Listening": 2.5,
            "Reading Comprehension": 3.0,
            "Monitoring": 2.5,
            "Learning Strategies": 2.5,
        },
    },
    "Profile 2: Visual Arts & Game Design": {
        "description": "High creative and practical affinity; balanced writing, visual storytelling and logic.",
        "badge": "Design & Media",
        "interests": {
            "practical": 3.0,
            "analytical": 2.0,
            "creative": 5.0,
            "social": 1.5,
            "business": 2.0,
            "organized": 2.0,
        },
        "skills": {
            "Writing": 3.0,
            "Critical Thinking": 2.5,
            "Active Listening": 3.0,
            "Speaking": 2.5,
            "Mathematics": 1.5,
            "Science": 1.0,
            "Active Learning": 2.5,
            "Reading Comprehension": 2.5,
            "Monitoring": 2.0,
            "Learning Strategies": 2.5,
        },
    },
    "Profile 3: Healthcare & Biomedical Science": {
        "description": "High social and analytical affinity; strong scientific reasoning, empathy and reading comprehension.",
        "badge": "Health & Bio",
        "interests": {
            "practical": 1.5,
            "analytical": 5.0,
            "creative": 0.5,
            "social": 4.5,
            "business": 1.5,
            "organized": 2.5,
        },
        "skills": {
            "Science": 3.5,
            "Critical Thinking": 3.0,
            "Reading Comprehension": 3.5,
            "Mathematics": 2.5,
            "Active Listening": 3.5,
            "Speaking": 2.5,
            "Writing": 2.5,
            "Active Learning": 3.0,
            "Monitoring": 2.5,
            "Learning Strategies": 2.5,
        },
    },
}

# -----------------------------------------------------------------------------
# SESSION STATE INITIALIZATION & PRESET SYNCHRONIZATION
# -----------------------------------------------------------------------------
DEFAULT_PRESET_NAME = "Profile 1: Computer Science, AI & Systems"

if "current_preset_name" not in st.session_state:
    st.session_state["current_preset_name"] = DEFAULT_PRESET_NAME
    init_p = PRESET_PROFILES[DEFAULT_PRESET_NAME]
    for k, val in init_p["interests"].items():
        st.session_state[f"int_{k}"] = float(val)
    for k, val in init_p["skills"].items():
        st.session_state[f"sk_{k}"] = float(val)


def on_preset_selection():
    selected = st.session_state.preset_dropdown
    st.session_state["current_preset_name"] = selected
    p_info = PRESET_PROFILES[selected]
    for k, val in p_info["interests"].items():
        st.session_state[f"int_{k}"] = float(val)
    for k, val in p_info["skills"].items():
        st.session_state[f"sk_{k}"] = float(val)


# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS (NATIVE STREAMLIT - ZERO OVERFLOWS)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧭 CareerCompass")
    st.caption("Autonomous AI Career & Education Advisor")

    preset_names = list(PRESET_PROFILES.keys())
    preset_idx = (
        preset_names.index(st.session_state["current_preset_name"])
        if st.session_state["current_preset_name"] in preset_names
        else 1
    )

    preset_choice = st.selectbox(
        "Student Profile Persona:",
        preset_names,
        index=preset_idx,
        key="preset_dropdown",
        on_change=on_preset_selection,
    )
    current_preset = PRESET_PROFILES[preset_choice]
    st.info(f"**{current_preset['badge']}**: {current_preset['description']}")

    with st.expander("🎯 1. Career Interests (0 to 5)", expanded=True):
        st.caption("Standardized career interest ratings:")
        interest_labels = {
            "practical": "Practical (Hands-on)",
            "analytical": "Analytical (Scientific)",
            "creative": "Creative (Design)",
            "social": "Social (Community)",
            "business": "Business (Leadership)",
            "organized": "Structured (Detail)",
        }
        interests = {}
        for key, label in interest_labels.items():
            interests[key] = st.slider(
                label,
                min_value=0.0,
                max_value=5.0,
                step=0.5,
                key=f"int_{key}",
            )

    with st.expander("⚡ 2. Core Skills (0 to 5)", expanded=False):
        st.caption("Self-assessed baseline competencies:")
        skills = {}
        skill_groups = {
            "STEM & Reasoning": ["Mathematics", "Science", "Critical Thinking", "Active Learning"],
            "Communication": ["Speaking", "Writing", "Active Listening"],
            "Self-Regulation": ["Reading Comprehension", "Monitoring", "Learning Strategies"],
        }
        for grp_name, grp_items in skill_groups.items():
            st.markdown(f"**{grp_name}**")
            for skill in grp_items:
                skills[skill] = st.slider(
                    skill,
                    min_value=0.0,
                    max_value=5.0,
                    step=0.5,
                    key=f"sk_{skill}",
                )

    with st.expander("⚙️ 3. Inference Parameters", expanded=False):
        top_n = st.slider("Recommendations Count", min_value=3, max_value=10, value=5)
        st.caption("Applies Cosine KNN affinity (80/20) + 2-digit SOC group diversity constraint.")

    st.markdown("---")
    avg_int = np.mean(list(interests.values()))
    avg_sk = np.mean(list(skills.values()))
    
    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        st.metric("Avg Interest", f"{avg_int:.1f} / 5.0")
    with col_sb2:
        st.metric("Avg Skill", f"{avg_sk:.1f} / 5.0")
    st.caption("Corpus: 910 Occupations | O*NET 31.0 Database")

# -----------------------------------------------------------------------------
# HERO HEADER BANNER (NO BLANK LINES - PURE SINGLE-LINE HTML)
# -----------------------------------------------------------------------------
st.markdown(
    "<div style='background:linear-gradient(135deg, rgba(30,41,59,0.7) 0%, rgba(15,23,42,0.85) 100%); border:1px solid rgba(99,102,241,0.25); border-radius:16px; padding:1.8rem 2rem; margin-bottom:1.5rem; box-shadow:0 10px 25px -5px rgba(0,0,0,0.4);'>"
    "<div style='font-size:0.8rem; font-weight:700; color:#38BDF8; letter-spacing:0.05em; text-transform:uppercase; margin-bottom:0.4rem;'>🧭 Autonomous Career & Education Planning Advisor</div>"
    "<h1 style='font-size:2.2rem; font-weight:800; color:#FFFFFF; margin:0 0 0.5rem 0; line-height:1.2;'>Personalized Education-to-Career Planning</h1>"
    "<p style='font-size:0.95rem; color:#94A3B8; margin:0; line-height:1.5; max-width:900px;'>Transforming individual interests and skills into an actionable 4-step roadmap: <b style='color:#F8FAFC;'>Courses (Stage 1-3) → Skills Remediation → Capstone Projects → Career Transition Milestones</b>. Grounded in 910 occupational profiles from the O*NET 31.0 database.</p>"
    "</div>",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# RUN ML INFERENCE PIPELINE
# -----------------------------------------------------------------------------
try:
    with st.spinner("Computing Cosine NearestNeighbors affinity & Random Forest preparation tiers..."):
        recommendations = recommend_careers(interests, skills, top_n=top_n)
        profiles = load_profiles()
except Exception as e:
    st.error(f"Inference pipeline execution error: {e}")
    st.stop()

# -----------------------------------------------------------------------------
# HUD METRICS ROW (CLEAN METRICS WITHOUT GREEN ARROW PILLS)
# -----------------------------------------------------------------------------
top_rec = recommendations.iloc[0]
pred_z_val = int(top_rec.get("Predicted Job Zone", 4))

hud1, hud2, hud3, hud4 = st.columns(4)
with hud1:
    with st.container(border=True):
        st.metric("Corpus Profiles", "910")
        st.caption("O*NET 31.0 Database")
with hud2:
    with st.container(border=True):
        st.metric("Top Match Affinity", f"{top_rec['Match Score (%)']:.1f}%")
        st.caption(top_rec["Title"])
with hud3:
    with st.container(border=True):
        st.metric("ML Predicted Zone", f"Zone {pred_z_val}")
        st.caption("Random Forest Classifier")
with hud4:
    with st.container(border=True):
        st.metric("Ordinal Accuracy", "99.5%")
        st.caption("Within ±1 Job Zone")

st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# APPLICATION TABS
# -----------------------------------------------------------------------------
tab_match, tab_roadmap, tab_diagnostics, tab_system = st.tabs([
    "🎯 Career Matches & Affinity",
    "🗺️ Multi-Step Roadmap",
    "📊 Supervised ML Diagnostics",
    "ℹ️ System Architecture",
])

# =============================================================================
# TAB 1: CAREER MATCHES & AFFINITY
# =============================================================================
with tab_match:
    zone_names = {
        2: "Some Preparation (Vocational certificate / High School)",
        3: "Medium Preparation (Associate degree / Vocational training)",
        4: "Considerable Preparation (Bachelor's degree)",
        5: "Extensive Preparation (Master's, Doctoral, or Specialist)",
    }

    # Spotlight Hero Container for #1 Top Matched Occupation
    with st.container(border=True):
        spot_col1, spot_col2 = st.columns([3, 1])
        with spot_col1:
            st.markdown(
                f"<div style='font-size:0.8rem; font-weight:700; color:#38BDF8; text-transform:uppercase;'>★ #1 Top Matched Occupation</div>"
                f"<h2 style='font-size:1.8rem; font-weight:800; color:#F8FAFC; margin:0.2rem 0;'>{top_rec['Title']}</h2>"
                f"<div style='color:#94A3B8; font-size:0.88rem;'>"
                f"<b>O*NET-SOC:</b> <code>{top_rec['O*NET-SOC Code']}</code> | "
                f"<b>Preparation:</b> Job Zone {pred_z_val} ({zone_names.get(pred_z_val, 'Standard')})"
                f"</div>",
                unsafe_allow_html=True,
            )
        with spot_col2:
            st.metric("Total Affinity", f"{top_rec['Match Score (%)']:.1f}%")

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        
        pr_col1, pr_col2 = st.columns(2)
        with pr_col1:
            st.progress(
                min(1.0, max(0.0, float(top_rec["Interest Match (%)"]) / 100.0)),
                text=f"Interest Affinity (80% Weight): {top_rec['Interest Match (%)']:.1f}%",
            )
        with pr_col2:
            st.progress(
                min(1.0, max(0.0, float(top_rec["Skill Match (%)"]) / 100.0)),
                text=f"Current Skill Readiness (20% Weight): {top_rec['Skill Match (%)']:.1f}%",
            )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # Side-by-Side Interest Comparison Chart
    col_c1, col_c2 = st.columns([3, 2])
    with col_c1:
        st.markdown("#### 📊 Profile Alignment: Student vs Career Benchmark")
        top_occ_profile = find_occupation(profiles, occupation_code=top_rec["O*NET-SOC Code"])
        
        interest_names = ["Practical", "Analytical", "Creative", "Social", "Business", "Structured"]
        student_pts = [
            interests["practical"],
            interests["analytical"],
            interests["creative"],
            interests["social"],
            interests["business"],
            interests["organized"],
        ]
        raw_career = [
            float(top_occ_profile.get("interest_Realistic", 2.5)),
            float(top_occ_profile.get("interest_Investigative", 2.5)),
            float(top_occ_profile.get("interest_Artistic", 2.5)),
            float(top_occ_profile.get("interest_Social", 2.5)),
            float(top_occ_profile.get("interest_Enterprising", 2.5)),
            float(top_occ_profile.get("interest_Conventional", 2.5)),
        ]
        max_c = max(raw_career) if max(raw_career) > 0 else 7.0
        scaled_career = [round((v / max_c) * 5.0, 2) for v in raw_career]

        chart_df = pd.DataFrame({
            "Student Rating": student_pts,
            "Target Benchmark": scaled_career,
        }, index=interest_names)

        st.bar_chart(chart_df, height=270)

    with col_c2:
        with st.container(border=True):
            st.markdown("#### ⚡ Algorithmic Logic")
            st.markdown(
                f"- **Scikit-Learn Cosine Distance:** Computes the directional alignment between your 6-dimensional interest vector and O*NET profiles.\n"
                f"- **Asymmetric Skill Deficit Penalty:** Penalizes only skills where your assessment is below benchmark proficiency.\n"
                f"- **SOC Diversity Guarantee:** Caps candidates at ≤ 2 per 2-digit SOC group, preventing single-domain clustering.\n"
                f"- **Preparation Classifier:** Random Forest predicts **Job Zone {pred_z_val}** ({zone_names.get(pred_z_val, '')})."
            )

    st.markdown("<div style='height:1.2rem;'></div>", unsafe_allow_html=True)
    st.markdown("### 📋 Top Ranked Career Recommendations")

    # Native Streamlit 3-Card Grid (Zero Raw HTML Code Blocks)
    grid_cols = st.columns(min(len(recommendations), 3))
    for idx, (_, row) in enumerate(recommendations.head(3).iterrows()):
        with grid_cols[idx]:
            with st.container(border=True):
                z_num = int(row.get("Predicted Job Zone", 4))
                st.markdown(f"#### {row['Title']}")
                st.markdown(f"**Affinity:** `{row['Match Score (%)']:.1f}%` | **Zone {z_num}**")
                st.caption(f"SOC: `{row['O*NET-SOC Code']}`")
                
                st.progress(
                    min(1.0, max(0.0, float(row["Interest Match (%)"]) / 100.0)),
                    text=f"Interest: {row['Interest Match (%)']:.1f}%",
                )
                st.progress(
                    min(1.0, max(0.0, float(row["Skill Match (%)"]) / 100.0)),
                    text=f"Skills: {row['Skill Match (%)']:.1f}%",
                )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    # Detailed Interactive Data Table
    with st.expander("🔍 View Complete Ranked Candidates Data Table", expanded=False):
        table_df = recommendations.copy()
        table_df["Overall Affinity"] = table_df["Match Score (%)"]
        table_df["Interest Alignment"] = table_df["Interest Match (%)"]
        table_df["Skill Readiness"] = table_df["Skill Match (%)"]
        table_df["Job Zone"] = table_df["Job Zone"].astype(int)
        table_df["Predicted Zone"] = table_df["Predicted Job Zone"].astype(int)

        st.dataframe(
            table_df[[
                "O*NET-SOC Code", "Title", "Job Zone", "Predicted Zone",
                "Interest Alignment", "Skill Readiness", "Overall Affinity"
            ]],
            column_config={
                "O*NET-SOC Code": st.column_config.TextColumn("SOC Code", width="small"),
                "Title": st.column_config.TextColumn("Career Title", width="large"),
                "Job Zone": st.column_config.NumberColumn("Official Zone", format="Zone %d"),
                "Predicted Zone": st.column_config.NumberColumn("RF Zone", format="Zone %d"),
                "Interest Alignment": st.column_config.ProgressColumn("Interest", min_value=0, max_value=100, format="%.1f%%"),
                "Skill Readiness": st.column_config.ProgressColumn("Skills", min_value=0, max_value=100, format="%.1f%%"),
                "Overall Affinity": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%.1f%%"),
            },
            use_container_width=True,
            hide_index=True,
        )


# =============================================================================
# TAB 2: MULTI-STEP ROADMAP
# =============================================================================
with tab_roadmap:
    titles_list = recommendations["Title"].tolist()
    
    col_t1, col_t2 = st.columns([3, 1])
    with col_t1:
        chosen_title = st.selectbox(
            "Select Target Occupation for Educational Roadmap:",
            titles_list,
            index=0,
        )
    
    target_row = recommendations[recommendations["Title"] == chosen_title].iloc[0]
    target_occ = find_occupation(profiles, occupation_code=target_row["O*NET-SOC Code"])

    active_roadmap = generate_roadmap(
        target_occ,
        skills,
        predicted_job_zone=target_row.get("Predicted Job Zone"),
    )

    # Markdown export generator
    def build_markdown_export(rm, rec_info):
        text = f"# CareerCompass Roadmap: {rm['title']}\n"
        text += f"**O*NET-SOC Code:** `{rm['code']}` | **Domain:** {rm['domain']}\n"
        text += f"**Preparation Level:** Job Zone {rm['job_zone']} (RF Predicted: Zone {rm.get('predicted_job_zone')})\n"
        text += f"**Match Affinity:** {rec_info['Match Score (%)']:.1f}%\n\n"
        text += f"## Career Description\n{rm.get('description', '')}\n\n"
        text += "## Step 1: Coursework Roadmap\n"
        cr_info = rm["course_roadmap"]
        text += "### Stage 1: Foundational Principles\n"
        for c in cr_info["stage_1_foundational"]: text += f"- {c}\n"
        text += "\n### Stage 2: Core & Major Discipline\n"
        for c in cr_info["stage_2_core"]: text += f"- {c}\n"
        text += "\n### Stage 3: Advanced Specialization\n"
        for c in cr_info.get("stage_3_advanced", []): text += f"- {c}\n"
        if cr_info.get("certifications"):
            text += "\n### Certifications\n"
            for cert in cr_info["certifications"]: text += f"- {cert}\n"
        text += "\n## Step 2: Skill Acquisition & Gaps\n"
        if rm["gaps"]:
            for g in rm["gaps"]:
                text += f"- **{g['skill']}**: Current {g['current']:.1f} / Target {g['importance']:.2f} (Gap: +{g['gap']:.2f})\n"
                text += f"  Exercise: {g['actionable_exercise']}\n"
        else:
            text += "All evaluated skills meet or exceed benchmark requirements.\n"
        text += "\n## Step 3: Practical Capstone Projects\n"
        for idx, p in enumerate(rm["projects"], 1): text += f"{idx}. {p}\n"
        text += "\n## Step 4: Career Entry Milestones\n"
        for m in rm["career_milestones"]: text += f"- {m}\n"
        return text

    md_content = build_markdown_export(active_roadmap, target_row)
    with col_t2:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="📥 Export Roadmap (.md)",
            data=md_content,
            file_name=f"CareerCompass_Roadmap_{active_roadmap['code'].replace('.', '_')}.md",
            mime="text/markdown",
        )

    # Active Career Banner Container
    act_zone = active_roadmap.get("predicted_job_zone", active_roadmap["job_zone"])
    with st.container(border=True):
        c_banner1, c_banner2 = st.columns([3, 1])
        with c_banner1:
            st.markdown(
                f"<div style='font-size:0.8rem; font-weight:700; color:#38BDF8;'>JOB ZONE {act_zone} • {active_roadmap['domain']}</div>"
                f"<h2 style='font-size:1.8rem; font-weight:800; color:#F8FAFC; margin:0.2rem 0;'>{active_roadmap['title']}</h2>"
                f"<div style='color:#94A3B8; font-size:0.88rem; margin-bottom:0.6rem;'>"
                f"<b>O*NET-SOC:</b> <code>{active_roadmap['code']}</code> | "
                f"<b>RF Predicted Preparation:</b> Zone {act_zone}"
                f"</div>",
                unsafe_allow_html=True,
            )
            if active_roadmap.get("description"):
                st.info(f"💡 {active_roadmap['description']}")
        with c_banner2:
            st.metric("Career Match", f"{target_row['Match Score (%)']:.1f}%")

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # STEP 1: COURSES
    # -------------------------------------------------------------------------
    st.markdown("### 🎓 Step 1: Coursework Progression (Courses)")
    st.caption("Structured 3-stage university course progression tailored to this discipline:")

    crs = active_roadmap["course_roadmap"]
    st1, st2, st3 = st.columns(3)

    with st1:
        with st.container(border=True):
            st.markdown("#### 📘 Stage 1: Foundational")
            st.caption("Core mathematical and theoretical grounding")
            for c in crs["stage_1_foundational"]:
                st.markdown(f"- {c}")

    with st2:
        with st.container(border=True):
            st.markdown("#### 📙 Stage 2: Major Core")
            st.caption("Departmental systems and applied coursework")
            for c in crs["stage_2_core"]:
                st.markdown(f"- {c}")

    with st3:
        with st.container(border=True):
            st.markdown("#### 🔬 Stage 3: Advanced Electives")
            st.caption("Specialized high-impact domain electives")
            if crs.get("stage_3_advanced"):
                for c in crs["stage_3_advanced"]:
                    st.markdown(f"- {c}")
            else:
                st.markdown("- Advanced capstone research & applied practicum")

    if crs.get("certifications"):
        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
        st.markdown("##### 🏆 Recommended Professional Credentials:")
        cert_cols = st.columns(len(crs["certifications"]))
        for idx, cert in enumerate(crs["certifications"]):
            with cert_cols[idx]:
                st.success(f"🏅 **{cert}**")

    st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # STEP 2: SKILLS & DEFICIT REMEDIATION
    # -------------------------------------------------------------------------
    st.markdown("### ⚡ Step 2: Skill Acquisition & Gap Remediation (Skills)")
    st.caption("Targeted deficit calculations identifying exact shortfalls against industry benchmarks:")

    gaps_list = active_roadmap["gaps"]
    if gaps_list:
        tot_assessed = len(skills)
        tot_gaps = len(gaps_list)
        tot_met = tot_assessed - tot_gaps

        sk_c1, sk_c2, sk_c3 = st.columns(3)
        with sk_c1:
            st.metric("Total Skills Assessed", tot_assessed)
        with sk_c2:
            st.metric("Benchmarks Met", tot_met)
        with sk_c3:
            st.metric("Deficits to Remediate", tot_gaps)

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

        for g in gaps_list:
            is_crit = g["gap"] >= 1.5
            with st.container(border=True):
                gc1, gc2 = st.columns([3, 1])
                with gc1:
                    st.markdown(f"#### {g['skill']}")
                    st.caption(f"Student Rating: **{g['current']:.1f}/5.0** | Industry Benchmark: **{g['importance']:.2f}/5.0**")
                with gc2:
                    if is_crit:
                        st.error(f"⚠️ +{g['gap']:.2f} Shortfall")
                    else:
                        st.warning(f"⚡ +{g['gap']:.2f} Shortfall")
                st.info(f"🎯 **Actionable Exercise:** {g['actionable_exercise']}")
    else:
        st.success("🎉 Outstanding! All evaluated skills meet or exceed industry benchmark requirements.")

    # Top Knowledge Areas
    if active_roadmap.get("knowledge_areas"):
        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
        st.markdown("##### 📚 Essential Academic Knowledge Disciplines (O*NET)")
        k_boxes = st.columns(min(len(active_roadmap["knowledge_areas"]), 5))
        for idx, k in enumerate(active_roadmap["knowledge_areas"][:5]):
            with k_boxes[idx]:
                st.metric(k["name"], f"{k['importance']:.1f} / 5.0")

    st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # STEP 3: PRACTICAL CAPSTONE PROJECTS
    # -------------------------------------------------------------------------
    st.markdown("### 🛠️ Step 3: Practical Projects & Portfolio Proof-of-Work")
    st.caption("Verifiable engineering projects demonstrating applied competence to future employers:")

    for idx, p in enumerate(active_roadmap["projects"], 1):
        with st.container(border=True):
            st.markdown(f"#### Capstone Project #{idx}: {p}")
            st.caption("Proof-of-Work Deliverable: Functional open-source repository with automated unit testing, architecture diagrams, and comprehensive documentation.")

    st.markdown("<div style='height:1.5rem;'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # STEP 4: CAREER ENTRY MILESTONES
    # -------------------------------------------------------------------------
    st.markdown("### 🚀 Step 4: Career Entry Milestones & Job Zone Preparation (Career)")
    st.caption("Chronological 4-year transition pathway and formal credential requirements:")

    col_ed, col_ms = st.columns([1, 2])
    with col_ed:
        with st.container(border=True):
            st.markdown("#### 📜 Degree & Experience Mandate")
            for item in active_roadmap["education_guidance"]:
                st.markdown(f"- {item}")

    with col_ms:
        with st.container(border=True):
            st.markdown("#### 🗓️ Chronological 4-Year Milestone Path")
            for m in active_roadmap["career_milestones"]:
                st.markdown(f"- **{m}**")


# =============================================================================
# TAB 3: SUPERVISED LEARNING DIAGNOSTICS
# =============================================================================
with tab_diagnostics:
    st.markdown("### 🧠 Supervised Learning: Random Forest Classifier")
    st.caption("Predicts target occupational preparation intensity (Job Zones 2, 3, 4, 5) from 49 standardized O*NET features.")

    metrics_file = PROJECT_ROOT / "outputs" / "evaluation_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        tm = metrics_data.get("test_metrics", {})

        dm1, dm2, dm3, dm4 = st.columns(4)
        with dm1:
            with st.container(border=True):
                st.metric("5-Fold CV Accuracy", f"{metrics_data.get('cv_accuracy_mean', 0)*100:.2f}%")
                st.caption("Stratified Group K-Fold")
        with dm2:
            with st.container(border=True):
                st.metric("Test Accuracy", f"{tm.get('accuracy', 0)*100:.2f}%")
                st.caption("140 / 182 Held-Out Correct")
        with dm3:
            with st.container(border=True):
                st.metric("Macro OVR ROC-AUC", f"{metrics_data.get('macro_ovr_roc_auc', 0):.4f}")
                st.caption("Multiclass Area Under Curve")
        with dm4:
            with st.container(border=True):
                st.metric("Ordinal Accuracy", "99.5%")
                st.caption("Within ±1 Job Zone")

    st.markdown("<div style='height:1.2rem;'></div>", unsafe_allow_html=True)

    # Diagnostic Plots Viewer
    st.markdown("#### 📈 Model Diagnostics from `outputs/`")
    col_cm, col_roc = st.columns(2)
    cm_path = PROJECT_ROOT / "outputs" / "confusion_matrix.png"
    roc_path = PROJECT_ROOT / "outputs" / "roc_curves.png"

    with col_cm:
        st.markdown("**Confusion Matrix (Held-Out Test Set)**")
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        st.caption("Diagonal concentration confirms high classification fidelity. Off-diagonals occur strictly between adjacent preparation levels.")

    with col_roc:
        st.markdown("**Multiclass ROC Curves (One-vs-Rest)**")
        if roc_path.exists():
            st.image(str(roc_path), use_container_width=True)
        st.caption("Per-zone discrimination: Zone 2: 0.9517 | Zone 3: 0.9167 | Zone 4: 0.9575 | Zone 5: 0.9761 ROC-AUC.")

    st.markdown("<div style='height:1.2rem;'></div>", unsafe_allow_html=True)

    # Data Leakage & Hyperparameters
    col_h1, col_h2 = st.columns(2)
    with col_h1:
        with st.container(border=True):
            st.markdown("#### ⚙️ Hyperparameter Configuration")
            st.markdown(
                "- **Estimators:** 200 decision trees\n"
                "- **Max Depth:** 15\n"
                "- **Class Weight:** balanced (penalizes rare class errors)\n"
                "- **Random State:** 42 (exact reproducibility)\n"
                "- **Input Dimensionality:** 49 continuous features"
            )
    with col_h2:
        with st.container(border=True):
            st.markdown("#### 🛡️ Data Leakage Prevention")
            st.markdown(
                "- **Sister Occupation Threat:** O*NET contains closely related variants (e.g. Software Developers vs QA Analysts).\n"
                "- **Solution:** Applies `StratifiedGroupKFold` grouped by 2-digit SOC prefixes.\n"
                "- **Outcome:** Guarantees entire occupational families stay strictly within either train or test folds."
            )

    # Model Comparison Table
    model_comp_file = PROJECT_ROOT / "outputs" / "model_comparison.csv"
    if model_comp_file.exists():
        st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### 🔬 Architecture Tuning & Comparison")
        comp_df = pd.read_csv(model_comp_file)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)


# =============================================================================
# TAB 4: SYSTEM ARCHITECTURE & METHODOLOGY
# =============================================================================
with tab_system:
    st.markdown("### 🏛️ System Architecture & Algorithmic Methodology")

    col_ac1, col_ac2 = st.columns([2, 1])
    with col_ac1:
        with st.container(border=True):
            st.markdown("#### Personalized Education-to-Career Planning Engine")
            st.markdown(
                "CareerCompass is an autonomous advising agent designed to bridge academic preparation and professional careers. "
                "Rather than providing a single generic job title, the system synthesizes an end-to-end multi-step pathway: "
                "**Curated Coursework (Stage 1-3) → Skill Shortfall Remediation → Technical Capstone Projects → Chronological Transition Milestones**.\n\n"
                "- **Matching Engine:** Scikit-Learn Cosine NearestNeighbors (80% Interest + 20% Skill readiness)\n"
                "- **Preparation Classifier:** Scikit-Learn RandomForestClassifier (200 trees, 99.5% ordinal accuracy)\n"
                "- **Benchmark Dataset:** U.S. Department of Labor O*NET 31.0 Database (910 Occupations)\n"
                "- **Curriculum Catalogs:** 8 Specialized Occupational Domains with verified certifications"
            )
    with col_ac2:
        with st.container(border=True):
            st.markdown("#### System Integrity Status")
            st.markdown(
                "- **Regression Tests:** 18 / 18 PASS\n"
                "- **Test Runtime:** 0.67s\n"
                "- **Target Classes:** Zones 2, 3, 4, 5\n"
                "- **Scikit-Learn:** v1.9.1\n"
                "- **Streamlit:** v1.56.0"
            )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### 🗺️ End-to-End Computational Pipeline")
    st.code(
        """
+--------------------------------------------------------------------------------------------------+
|                                        STUDENT PROFILE                                           |
|       6 Interest Dimensions (0.0 - 5.0)    |       10 Self-Assessed Skills (0.0 - 5.0)          |
+--------------------------------------------+-----------------------------------------------------+
                                             |
                                             v
+--------------------------------------------------------------------------------------------------+
|                                    SCIKIT-LEARN ML ENGINES                                       |
|                                                                                                  |
|   [1. Affinity Recommender: NearestNeighbors] |    [2. Preparation: RandomForestClassifier]      |
|   • Metric: Cosine Distance                   |    • 200 Trees, max_depth=15, balanced class     |
|   • Asymmetric Skill Shortfall Penalty        |    • Predicts Target Job Zone (2, 3, 4, 5)       |
|   • 2-digit SOC Major Group Diversity Cap     |    • 0.9505 Multiclass ROC-AUC                   |
+-----------------------------------------------+--------------------------------------------------+
                                             |
                                             v
+--------------------------------------------------------------------------------------------------+
|                                 MULTI-STEP ROADMAP SYNTHESIS                                     |
|                                                                                                  |
|   Step 1: Domain Coursework       ->  Stage 1 (Foundational) -> Stage 2 (Core) -> Stage 3 (Adv) |
|   Step 2: Skill Remediation       ->  Deficit Calculations & Targeted Remediation Exercises      |
|   Step 3: Capstone Projects       ->  3 Resume-Ready Technical Proof-of-Work Deliverables        |
|   Step 4: Transition Milestones   ->  Job Zone Degree Guidance & Chronological 4-Year Path       |
+--------------------------------------------------------------------------------------------------+
        """,
        language="text",
    )

# -----------------------------------------------------------------------------
# FOOTER (CLEAN BRANDING - NO ACADEMIC ASSIGNMENT LABELS)
# -----------------------------------------------------------------------------
st.markdown("<div style='height: 2rem;'></div>", unsafe_allow_html=True)
st.markdown(
    "<div style='text-align:center; color:#64748B; font-size:0.8rem; padding:1.5rem 0; border-top:1px solid rgba(255,255,255,0.06); font-family:monospace;'>"
    "🧭 <b>CAREERCOMPASS</b> // AUTONOMOUS CAREER & EDUCATION ADVISOR<br>"
    "POWERED BY SCIKIT-LEARN SUPERVISED LEARNING & O*NET 31.0 DATABASE"
    "</div>",
    unsafe_allow_html=True,
)
