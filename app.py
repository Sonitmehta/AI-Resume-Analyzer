"""AI Resume Analyzer - 3D Streamlit Web Application with User Authentication.

A modern, AI-powered Resume Analyzer using NLP, Scikit-learn Machine Learning,
PyPDF text extraction, interactive WebGL / Three.js 3D Visualizations, and secure User Authentication.
"""

import os
import io
import json
import textwrap
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont

# Import custom core modules
from auth import AuthManager
from resume_parser import ResumeParser
from skill_match import SkillMatcher, SKILL_TAXONOMY
from ats_score import ATSScoreCalculator
from model import get_classifier, ResumeClassifier, SAMPLE_RESUME_DATA
from recommendations import RecommendationEngine
from utils.text_processing import (
    clean_text,
    extract_keywords,
    extract_contact_info,
    calculate_text_metrics,
    ACTION_VERBS
)
from utils.visuals_3d import (
    get_3d_hero_header_html,
    get_3d_score_orb_html,
    get_3d_skill_constellation_html,
    get_3d_login_portal_html,
    plot_3d_category_vector_space,
    plot_3d_capability_mesh
)

# Page configuration
st.set_page_config(
    page_title="AI Resume Analyzer 3D",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Dark Glassmorphic & 3D CSS Theme (Compatible with all theme settings)
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    /* Global base styling */
    .stApp {
        background-color: #0B0F19 !important;
        color: #E2E8F0 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    /* Enforce universal text color visibility */
    .stApp, .stApp *, .stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown li,
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] span, [data-testid="stMarkdownContainer"] li,
    [data-testid="stSidebar"] *, .stText {
        color: #E2E8F0 !important;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3, [data-testid="stMarkdownContainer"] h4 {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        color: #FFFFFF !important;
        letter-spacing: -0.4px !important;
    }

    /* Form labels & descriptions */
    label, [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] span {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
    }

    /* Text inputs & textareas */
    input, textarea, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
        color: #FFFFFF !important;
        background-color: #111827 !important;
        border-color: rgba(255, 255, 255, 0.12) !important;
    }
    input::placeholder, textarea::placeholder {
        color: #64748B !important;
    }

    /* Selectbox dropdowns */
    [data-baseweb="select"] *, [data-baseweb="popover"] * {
        color: #FFFFFF !important;
    }
    [data-baseweb="select"] > div {
        background-color: #111827 !important;
        border-color: rgba(255, 255, 255, 0.12) !important;
    }
    [data-baseweb="menu"] {
        background-color: #111827 !important;
    }
    [data-baseweb="menu"] li {
        background-color: #111827 !important;
        color: #E2E8F0 !important;
    }
    [data-baseweb="menu"] li:hover {
        background-color: #1E293B !important;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background-color: rgba(17, 24, 39, 0.75) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] details summary span, [data-testid="stExpander"] details summary p {
        color: #FFFFFF !important;
    }

    /* Alerts (info, success, warning, error) */
    [data-testid="stAlert"], [data-testid="stAlert"] * {
        color: #FFFFFF !important;
    }

    /* Tables & Dataframes */
    table, [data-testid="stTable"], [data-testid="stDataFrame"] {
        color: #E2E8F0 !important;
    }
    th, td {
        color: #E2E8F0 !important;
        background-color: #111827 !important;
    }

    /* Captions & small subtitles */
    .stCaption, [data-testid="stCaptionContainer"] p, small {
        color: #94A3B8 !important;
    }

    /* Glassmorphic 3D Card */
    .glass-card {
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.85) 0%, rgba(15, 23, 42, 0.70) 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        padding: 22px !important;
        backdrop-filter: blur(18px) !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45), inset 0 0 15px rgba(99, 102, 241, 0.04) !important;
        margin-bottom: 20px !important;
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease !important;
    }
    .glass-card:hover {
        transform: translateY(-2px) !important;
        border-color: rgba(99, 102, 241, 0.35) !important;
        box-shadow: 0 15px 40px rgba(99, 102, 241, 0.12) !important;
    }

    /* Metric card */
    .metric-box {
        background: rgba(15, 23, 42, 0.85) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 14px !important;
        padding: 16px 18px !important;
        text-align: center !important;
        backdrop-filter: blur(10px) !important;
        transition: transform 0.2s ease, border-color 0.2s ease !important;
    }
    .metric-box:hover {
        transform: translateY(-1px) !important;
        border-color: rgba(255, 255, 255, 0.15) !important;
    }
    .metric-value {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        font-size: 28px !important;
        font-weight: 800 !important;
        line-height: 1.1 !important;
    }
    .metric-label {
        font-size: 11px !important;
        font-weight: 600 !important;
        letter-spacing: 1px !important;
        text-transform: uppercase !important;
        color: #94A3B8 !important;
        margin-top: 5px !important;
    }

    /* Badges */
    .skill-chip {
        display: inline-block !important;
        padding: 5px 13px !important;
        margin: 3px 4px !important;
        border-radius: 9999px !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
    }
    .skill-chip-matched {
        background: rgba(16, 185, 129, 0.12) !important;
        color: #10B981 !important;
        border: 1px solid rgba(16, 185, 129, 0.35) !important;
        box-shadow: 0 0 10px rgba(16, 185, 129, 0.12) !important;
    }
    .skill-chip-missing {
        background: rgba(239, 68, 68, 0.12) !important;
        color: #EF4444 !important;
        border: 1px solid rgba(239, 68, 68, 0.35) !important;
        box-shadow: 0 0 10px rgba(239, 68, 68, 0.12) !important;
    }
    .skill-chip-bonus {
        background: rgba(56, 189, 248, 0.12) !important;
        color: #38BDF8 !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
    }

    /* Streamlit tabs customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        background-color: rgba(17, 24, 39, 0.65) !important;
        padding: 8px 12px !important;
        border-radius: 14px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        color: #94A3B8 !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.25) 0%, rgba(59, 130, 246, 0.25) 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(99, 102, 241, 0.45) !important;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #6366F1 0%, #4F46E5 50%, #3B82F6 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 14.5px !important;
        border-radius: 12px !important;
        border: none !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.35) !important;
        transition: all 0.25s ease !important;
    }
    .stButton>button:hover {
        box-shadow: 0 6px 28px rgba(99, 102, 241, 0.55) !important;
        transform: translateY(-1px) !important;
        color: #FFFFFF !important;
    }

    /* Progress bar */
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #6366F1, #38BDF8, #10B981) !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def render_resume_text_image(resume_text: str, title: str = "Extracted Resume Text"):
    """Render resume text into a clean image preview for better readability."""
    if not resume_text or not resume_text.strip():
        return None

    base_width = 1200
    margin = 60
    line_spacing = 22
    title_height = 90
    wrap_width = 92

    wrapped_lines = []
    for para in resume_text.splitlines():
        if not para.strip():
            wrapped_lines.append("")
            continue
        wrapped_lines.extend(textwrap.wrap(para, width=wrap_width, break_long_words=False, replace_whitespace=False))

    line_count = max(1, len(wrapped_lines) + 4)
    height = max(500, title_height + (line_count * line_spacing) + margin)

    img = Image.new("RGB", (base_width, height), color="white")
    draw = ImageDraw.Draw(img)

    try:
        title_font = ImageFont.truetype("arial.ttf", 30)
        body_font = ImageFont.truetype("arial.ttf", 20)
    except Exception:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    draw.rounded_rectangle(
        [20, 20, base_width - 20, height - 20],
        radius=20,
        fill=(248, 250, 252),
        outline=(148, 163, 184),
        width=2,
    )

    draw.text((margin, 30), title, fill=(15, 23, 42), font=title_font)

    current_y = title_height
    for line in wrapped_lines:
        draw.text((margin, current_y), line, fill=(15, 23, 42), font=body_font)
        current_y += line_spacing

# Preset Job Roles Taxonomy (25+ Industry Roles + Custom Option)
CAREER_ROLES = [
    "Python Backend Developer",
    "Full Stack Web Developer",
    "Frontend Engineer (React / Next.js / TypeScript)",
    "Backend Engineer (Java / Spring Boot / Go / Node)",
    "Data Scientist",
    "Machine Learning Engineer / AI Engineer",
    "DevOps & Cloud Engineer (AWS / GCP / Azure)",
    "Site Reliability Engineer (SRE)",
    "Data Analyst / BI Specialist",
    "Data Engineer (Spark / ETL / SQL)",
    "Cybersecurity Analyst / InfoSec Specialist",
    "Mobile App Developer (iOS / Android / Flutter)",
    "Software QA & Automation Engineer",
    "Product Manager (Technical)",
    "UI/UX Designer & Product Designer",
    "System Architect / Solutions Architect",
    "Database Administrator (DBA / PostgreSQL / MySQL)",
    "Blockchain Developer / Web3 Engineer",
    "Embedded Systems / IoT Engineer",
    "Network & Systems Engineer",
    "Business Analyst / Operations Analyst",
    "Technical Project Manager / Scrum Master",
    "AI Prompt & NLP Specialist",
    "IT Support & Systems Administrator",
    "Other (Custom Career Role)"
]

# Preset Job Description Templates
JD_TEMPLATES = {
    "Select a Preset Template or Paste Custom JD...": "",
    "Python Backend Developer": """We are looking for a skilled Python Backend Developer to join our engineering team.
Requirements:
- Strong proficiency in Python, Django, FastAPI, or Flask.
- Experience with relational databases such as PostgreSQL or MySQL and caching with Redis.
- Solid understanding of RESTful APIs, microservices architecture, and asynchronous programming.
- Hands-on experience with Docker, Git, CI/CD pipelines, and AWS cloud deployment.
- Familiarity with unit testing frameworks like PyTest.
- Bachelor's degree in Computer Science, Engineering, or related technical field.""",

    "Data Scientist": """We are seeking an experienced Data Scientist to build predictive models and analytics solutions.
Requirements:
- Proficient in Python, R, SQL, Pandas, NumPy, Scikit-Learn, and PyTorch or TensorFlow.
- Experience in statistical modeling, machine learning, deep learning, NLP, and feature engineering.
- Ability to build data pipelines and deploy ML models using FastAPI, Docker, and AWS SageMaker.
- Strong data visualization skills with Matplotlib, Seaborn, or Tableau.
- Master's or Bachelor's degree in Data Science, Statistics, Computer Science, or Mathematics.""",

    "Full Stack Web Developer": """Seeking a talented Full Stack Web Developer to build scalable, responsive web applications.
Requirements:
- Strong hands-on experience with React, Next.js, TypeScript, JavaScript, HTML5, CSS3, and Tailwind CSS.
- Backend proficiency in Node.js, Express.js, GraphQL, and REST APIs.
- Experience with databases including MongoDB, PostgreSQL, and Redis.
- Knowledge of Docker, Git, GitHub Actions, AWS S3, and modern frontend testing (Jest, Cypress).
- Passion for responsive design, web performance optimization, and accessibility.""",

    "DevOps & Cloud Engineer": """Looking for a Cloud & DevOps Engineer to design and maintain automated cloud infrastructure.
Requirements:
- Extensive experience with AWS or Azure cloud environments.
- Deep expertise in Docker, Kubernetes, Terraform, Ansible, and Helm.
- Proven experience building CI/CD pipelines using Jenkins, GitHub Actions, or GitLab CI.
- Strong Linux system administration and Bash / Python scripting skills.
- Knowledge of Prometheus, Grafana, and ELK monitoring stacks.""",

    "Cybersecurity Analyst": """We are hiring a Cybersecurity Analyst to strengthen enterprise security operations.
Requirements:
- Experience in vulnerability assessment, penetration testing, network security, and SIEM tools (Splunk).
- Hands-on knowledge of OWASP Top 10, ethical hacking, Wireshark, and Metasploit.
- Understanding of Identity & Access Management (IAM), Firewalls, and Zero Trust architecture.
- Industry certifications such as CEH, CompTIA Security+, or CISSP preferred.""",

    "Mobile App Developer (Flutter/React Native)": """Looking for a Mobile App Developer to build next-generation cross-platform mobile apps.
Requirements:
- Experience developing iOS and Android applications with Flutter (Dart) or React Native.
- Strong understanding of mobile UI/UX, state management (Bloc, Provider, Redux), and REST APIs.
- Experience integrating Firebase authentication, push notifications, and local SQLite caching.
- Familiarity with Google Play Store and Apple App Store deployment procedures."""
}

# Preset Sample Resume Options
SAMPLE_RESUME_PATHS = {
    "Select or Upload your own PDF...": None,
    "Sample 1: Python Backend Developer": os.path.join(os.path.dirname(__file__), "resumes", "sample_python_developer.txt"),
    "Sample 2: Senior Data Scientist": os.path.join(os.path.dirname(__file__), "resumes", "sample_data_scientist.txt"),
    "Sample 3: Full Stack Web Developer": os.path.join(os.path.dirname(__file__), "resumes", "sample_web_developer.txt")
}

# Initialize Application State
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = False
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None
if "reset_stage" not in st.session_state:
    st.session_state.reset_stage = 1
if "reset_user" not in st.session_state:
    st.session_state.reset_user = ""
if "sample_content" not in st.session_state:
    st.session_state.sample_content = ""

classifier = get_classifier()


# ==============================================================================
# VIEW 1: 3D LOGIN & REGISTRATION SCREEN (WHEN NOT AUTHENTICATED)
# ==============================================================================
if not st.session_state.authenticated:
    # 3D Quantum Login Portal Header
    components.html(get_3d_login_portal_html(), height=360, scrolling=False)

    col_left, col_center, col_right = st.columns([1, 1.9, 1])

    with col_center:
        login_tab, register_tab = st.tabs(["🔐 Sign In", "✨ Create Account"])

        # TAB 1: Sign In (with Forgot Password Workflow)
        with login_tab:
            st.markdown("#### Welcome Back")
            st.caption("Sign in to scan resumes, track ATS compatibility, and access line-by-line recommendations.")
            
            with st.form("login_form"):
                login_identifier = st.text_input("Username or Email", placeholder="e.g. alexrivers or alex@example.com")
                login_password = st.text_input("Password", type="password", placeholder="Enter your password")
                submit_login = st.form_submit_button("Sign In to Workspace", use_container_width=True)

            if submit_login:
                success, msg, profile = AuthManager.authenticate_user(login_identifier, login_password)
                if success and profile:
                    st.session_state.authenticated = True
                    st.session_state.current_user = profile
                    st.toast(f"Welcome back, {profile['full_name']}!", icon="👋")
                    st.rerun()
                else:
                    st.error(f"❌ {msg}")

            # Forgot Password Expander
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("🔑 Forgot your password? Reset it here", expanded=False):
                st.markdown("##### Password Recovery")
                st.caption("Enter your registered username or email to receive a 6-digit verification code.")

                reset_identifier = st.text_input("Username or Registered Email", key="forgot_email_input", placeholder="e.g. alex@example.com")
                
                if st.button("📧 Send Verification Code", use_container_width=True):
                    res_ok, res_msg, otp_code, masked_mail = AuthManager.request_password_reset(reset_identifier)
                    if res_ok:
                        st.session_state.reset_user = reset_identifier
                        st.session_state.reset_code_demo = otp_code
                        st.session_state.masked_email = masked_mail
                        st.success(f"✅ {res_msg}")
                    else:
                        st.error(f"❌ {res_msg}")

                if "reset_code_demo" in st.session_state and st.session_state.reset_code_demo:
                    st.markdown(f"""
                    <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 10px; padding: 14px 16px; margin: 12px 0;">
                        <div style="color: #10B981; font-weight: 700; font-size: 13px;">📬 SECURE DISPATCH TO {st.session_state.get('masked_email', 'YOUR EMAIL')}</div>
                        <div style="font-size: 20px; font-weight: 900; letter-spacing: 4px; color: #FFFFFF; margin: 6px 0;">{st.session_state.reset_code_demo}</div>
                        <div style="color: #94A3B8; font-size: 11px;">Enter this 6-digit verification code below along with your new password. Valid for 15 minutes.</div>
                    </div>
                    """, unsafe_allow_html=True)

                    with st.form("reset_password_form"):
                        entered_otp = st.text_input("Enter 6-Digit Code", max_chars=6, placeholder="e.g. 123456")
                        new_pwd = st.text_input("New Password (min 6 characters)", type="password", placeholder="Enter your new password")
                        confirm_new_pwd = st.text_input("Confirm New Password", type="password", placeholder="Re-enter your new password")
                        submit_reset = st.form_submit_button("Reset & Save Password", use_container_width=True)

                    if submit_reset:
                        if new_pwd != confirm_new_pwd:
                            st.error("❌ Passwords do not match. Please re-check.")
                        else:
                            ok_reset, msg_reset = AuthManager.reset_password_with_code(
                                username_or_email=st.session_state.reset_user,
                                reset_code=entered_otp,
                                new_password=new_pwd
                            )
                            if ok_reset:
                                st.success(f"🎉 {msg_reset}")
                                del st.session_state["reset_code_demo"]
                                st.toast("Password reset! You can now sign in.", icon="✅")
                            else:
                                st.error(f"❌ {msg_reset}")

        # TAB 2: Create Account (With Auto-Login and Expanded Roles)
        with register_tab:
            st.markdown("#### New User Registration")
            st.caption("Create an account and immediately start optimizing your resume with AI.")
            
            with st.form("register_form"):
                reg_name = st.text_input("Full Name", placeholder="e.g. Alex Rivers")
                reg_username = st.text_input("Username", placeholder="e.g. alexrivers")
                reg_email = st.text_input("Email Address", placeholder="e.g. alex@example.com")
                
                selected_role = st.selectbox("Primary Career Target", CAREER_ROLES, index=0)
                custom_role_text = ""
                if selected_role == "Other (Custom Career Role)":
                    custom_role_text = st.text_input("Specify Your Custom Career Role", placeholder="e.g. Bioinformatics Engineer or Robotics Programmer")

                reg_password = st.text_input("Password (min 6 characters)", type="password", placeholder="Choose a secure password")
                submit_register = st.form_submit_button("Create Account & Start Scanning", use_container_width=True)

            if submit_register:
                final_target_role = custom_role_text.strip() if selected_role == "Other (Custom Career Role)" and custom_role_text.strip() else selected_role
                success, msg, profile = AuthManager.register_user(
                    username=reg_username,
                    email=reg_email,
                    password=reg_password,
                    full_name=reg_name,
                    target_role=final_target_role
                )
                if success and profile:
                    # Auto-login immediately
                    st.session_state.authenticated = True
                    st.session_state.current_user = profile
                    st.toast(f"Welcome {profile['full_name']}! You are now logged in.", icon="🚀")
                    st.rerun()
                else:
                    st.error(f"❌ {msg}")

    # Footer note
    st.markdown("<br><div style='text-align: center; color: #64748B; font-size: 12px;'>AI Resume Doctor & ATS Optimizer • Powered by NLP & Scikit-Learn</div>", unsafe_allow_html=True)
    st.stop()


# ==============================================================================
# VIEW 2: AUTHENTICATED RESUME DOCTOR & ATS WORKSPACE
# ==============================================================================

current_user = st.session_state.current_user or {"full_name": "Candidate", "username": "user", "scans_count": 0, "target_role": "Developer"}

# Sidebar: Profile, Presets & Quick Actions
with st.sidebar:
    # User Profile Card
    st.markdown(f"""
    <div class="glass-card" style="padding: 14px 16px; margin-bottom: 15px; border-left: 3px solid #6366F1;">
        <div style="display: flex; align-items: center; gap: 10px;">
            <div style="width: 38px; height: 38px; border-radius: 50%; background: linear-gradient(135deg, #6366F1, #3B82F6); display: flex; align-items: center; justify-content: center; font-weight: 800; color: #FFFFFF; font-size: 16px;">
                {current_user['full_name'][0].upper()}
            </div>
            <div>
                <div style="font-weight: 700; font-size: 14px; color: #FFFFFF;">{current_user['full_name']}</div>
                <div style="font-size: 11px; color: #A5B4FC;">@{current_user['username']} • {current_user.get('target_role', 'Engineer')}</div>
            </div>
        </div>
        <div style="margin-top: 10px; font-size: 11px; color: #94A3B8; display: flex; justify-content: space-between;">
            <span>Resumes Analyzed:</span>
            <b style="color: #10B981;">{current_user.get('scans_count', 0)} scans</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔒 Sign Out", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.current_user = None
        st.session_state.analysis_complete = False
        st.session_state.analysis_results = None
        st.toast("Signed out successfully.")
        st.rerun()

    st.markdown("---")
    st.markdown("#### ⚡ Quick Presets")
    selected_sample = st.selectbox("Load Sample Resume", list(SAMPLE_RESUME_PATHS.keys()))
    if selected_sample != "Select or Upload your own PDF..." and SAMPLE_RESUME_PATHS[selected_sample]:
        with open(SAMPLE_RESUME_PATHS[selected_sample], "r", encoding="utf-8") as f:
            st.session_state.sample_content = f.read()
            st.success(f"Loaded {selected_sample.split(':')[1].strip()}!")
    
    selected_jd_template = st.selectbox("Load Job Description Template", list(JD_TEMPLATES.keys()))
    
    st.markdown("---")
    st.markdown("#### 🛡️ Privacy & In-Memory Processing")
    st.caption("Your resume is processed strictly in-memory and is never stored permanently or shared with third parties.")


# Top Value Proposition & 3-Step Guide
st.markdown("""
<div style="background: linear-gradient(135deg, rgba(17, 24, 39, 0.85) 0%, rgba(15, 23, 42, 0.70) 100%); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 16px; padding: 22px 26px; margin-bottom: 25px; box-shadow: 0 10px 30px rgba(0,0,0,0.4);">
    <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
        <h2 style="margin: 0; font-size: 24px; font-weight: 800;">🩺 AI Resume Doctor & ATS Optimizer</h2>
        <span style="background: rgba(99, 102, 241, 0.2); color: #818CF8; border: 1px solid rgba(99, 102, 241, 0.4); padding: 4px 12px; border-radius: 20px; font-size: 11px; font-weight: 700; letter-spacing: 0.8px; text-transform: uppercase;">
            Applicant Tracking System Engine
        </span>
    </div>
    <p style="color: #94A3B8; font-size: 13.5px; margin-bottom: 18px; line-height: 1.6;">
        Upload your resume and compare it against your target job. The AI will scan what employers' automated ATS filters see, flag formatting errors and passive phrasing, and show you exact side-by-side line improvements.
    </p>
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;">
        <div style="background: rgba(15, 23, 42, 0.8); padding: 12px 14px; border-radius: 10px; border-left: 3px solid #6366F1;">
            <b style="color: #FFFFFF; font-size: 13px;">1. Upload Resume</b>
            <div style="color: #94A3B8; font-size: 11.5px; margin-top: 2px;">Extracts text (with OCR fallback for scanned PDFs)</div>
        </div>
        <div style="background: rgba(15, 23, 42, 0.8); padding: 12px 14px; border-radius: 10px; border-left: 3px solid #38BDF8;">
            <b style="color: #FFFFFF; font-size: 13px;">2. Target Your Dream Role</b>
            <div style="color: #94A3B8; font-size: 11.5px; margin-top: 2px;">Select from 25+ templates or paste custom requirements</div>
        </div>
        <div style="background: rgba(15, 23, 42, 0.8); padding: 12px 14px; border-radius: 10px; border-left: 3px solid #10B981;">
            <b style="color: #FFFFFF; font-size: 13px;">3. Side-by-Side Fixes</b>
            <div style="color: #94A3B8; font-size: 11.5px; margin-top: 2px;">See highlighted errors on the left & solutions on the right</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# INPUT SECTION: 2-COLUMN UPLOAD & JOB TARGETING
# ==============================================================================
col_input_left, col_input_right = st.columns([1, 1], gap="large")

with col_input_left:
    st.markdown("### 📄 1. Your Resume")
    uploaded_file = st.file_uploader("Upload PDF Resume", type=["pdf"], help="Standard PDF format. Scanned PDFs are automatically processed with OCR.")
    
    resume_raw_text = ""
    resume_source_name = "Uploaded Resume"
    
    if uploaded_file is not None:
        with st.spinner("Parsing resume text..."):
            pdf_bytes = uploaded_file.getvalue()
            parse_res = ResumeParser.parse(pdf_bytes)
            if not parse_res["success"]:
                st.error(f"⚠️ {parse_res['error']}")
            else:
                resume_raw_text = parse_res["text"]
                resume_source_name = uploaded_file.name
                method_label = "OCR Engine" if parse_res.get("extraction_method") == "ocr" else "Native PDF Text"
                st.success(f"✅ Successfully loaded {uploaded_file.name} ({parse_res['metrics']['word_count']} words via {method_label})")
                
                if parse_res.get("extraction_method") == "ocr":
                    st.info("ℹ️ Scanned PDF detected and processed with OCR. Please verify your contact information.")
    elif "sample_content" in st.session_state and st.session_state.sample_content:
        resume_raw_text = st.session_state.sample_content
        resume_source_name = "Loaded Preset Sample"
        st.info("ℹ️ Using selected Sample Resume. You can also upload your own PDF above.")

    if resume_raw_text:
        with st.expander("👁️ View Extracted Resume Text", expanded=False):
            st.text_area("Resume Content", resume_raw_text, height=180, disabled=True)

with col_input_right:
    st.markdown("### 🎯 2. Target Job Requirements")
    
    initial_jd_text = JD_TEMPLATES.get(selected_jd_template, "")
    jd_input = st.text_area(
        "Paste Target Job Description (JD)",
        value=initial_jd_text,
        height=210,
        placeholder="Paste the job description or role requirements here (e.g. required skills, technologies, experience)..."
    )

# Scan Action Button
st.markdown("<br>", unsafe_allow_html=True)
col_btn, _ = st.columns([1, 2])
with col_btn:
    analyze_clicked = st.button("⚡ Scan Resume & Run ATS Diagnosis", use_container_width=True)

if analyze_clicked:
    if not resume_raw_text.strip():
        st.warning("⚠️ Please upload your PDF resume or select a sample resume first.")
    elif not jd_input.strip():
        st.warning("⚠️ Please enter or select a target Job Description before analyzing.")
    else:
        with st.spinner("🔍 Running ATS Scoring, Skill Extraction & Error Diagnostics..."):
            new_scan_count = AuthManager.increment_user_scans(current_user["username"])
            st.session_state.current_user["scans_count"] = new_scan_count

            resume_parsed = ResumeParser.parse(resume_raw_text.encode('utf-8'))
            if not resume_parsed["success"]:
                resume_parsed = {
                    "text": resume_raw_text,
                    "cleaned_text": clean_text(resume_raw_text),
                    "contacts": extract_contact_info(resume_raw_text),
                    "metrics": calculate_text_metrics(resume_raw_text),
                    "section_status": {"has_contact_info": True, "has_skills_section": True, "has_experience_section": True, "has_education_section": True, "has_projects_section": True},
                    "structure_health_score": 85
                }

            ats_data = ATSScoreCalculator.calculate_ats_score(resume_raw_text, jd_input)
            pred_data = classifier.predict_category(resume_raw_text)
            rec_data = RecommendationEngine.generate_recommendations(ats_data, resume_parsed)

            st.session_state.analysis_results = {
                "resume_parsed": resume_parsed,
                "ats_data": ats_data,
                "pred_data": pred_data,
                "rec_data": rec_data,
                "jd_text": jd_input,
                "resume_text": resume_raw_text,
                "source_name": resume_source_name
            }
            st.session_state.analysis_complete = True
            st.toast("Resume Diagnostics Complete!", icon="✨")


# ==============================================================================
# RESULTS DASHBOARD: SIDE-BY-SIDE RESUME DOCTOR & ATS OPTIMIZER
# ==============================================================================
if st.session_state.analysis_complete and st.session_state.analysis_results:
    res = st.session_state.analysis_results
    ats = res["ats_data"]
    pred = res["pred_data"]
    rec = res["rec_data"]
    parsed = res["resume_parsed"]
    skill_det = ats["skill_details"]
    kw_det = ats["keyword_details"]

    st.markdown("<hr style='border: 1px solid rgba(255, 255, 255, 0.08); margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align: center; margin-bottom: 25px;'>📊 RESUME DIAGNOSTIC & ATS REPORT</h2>", unsafe_allow_html=True)

    # TOP ROW: 3D Holographic Score Orb + Quick Stats
    col_orb, col_stats = st.columns([1, 1.2], gap="large")

    with col_orb:
        components.html(
            get_3d_score_orb_html(
                ats_score=ats["ats_score"],
                rating_label=ats["rating_label"],
                rating_color=ats["rating_color"],
                rating_grade=ats["rating_grade"]
            ),
            height=325,
            scrolling=False
        )

    with col_stats:
        # Predicted Category Box
        st.markdown(f"""
        <div class="glass-card" style="margin-bottom: 12px; padding: 16px 20px; border-left: 3px solid #6366F1;">
            <div style="font-size: 11px; font-weight: 700; color: #818CF8; letter-spacing: 1.5px; text-transform: uppercase;">
                AI IDENTIFIED CAREER CATEGORY
            </div>
            <div style="font-size: 24px; font-weight: 800; color: #FFFFFF; margin: 4px 0;">
                💼 {pred['predicted_category']}
            </div>
            <div style="font-size: 12px; color: #94A3B8;">
                Classification Alignment: <b style="color: #10B981;">{pred['confidence_score']}%</b> • Based on Resume Content
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 4 Metric Highlights Grid
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value" style="color: #10B981;">{len(skill_det['matched_skills'])}</div>
                <div class="metric-label">Matched Skills</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value" style="color: #EF4444;">{len(skill_det['missing_skills'])}</div>
                <div class="metric-label">Missing Skills</div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value" style="color: #38BDF8;">{int(kw_det['score'])}%</div>
                <div class="metric-label">Keyword Match</div>
            </div>
            """, unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value" style="color: #818CF8;">{parsed.get('structure_health_score', 85)}%</div>
                <div class="metric-label">Format Health</div>
            </div>
            """, unsafe_allow_html=True)

        # Score Breakdown Bars
        st.markdown("<div style='margin-top: 15px;'>", unsafe_allow_html=True)
        b = ats["breakdown"]
        st.write(f"**Skill Match Coverage (50% weight):** {int(b['skills']['score'])}%")
        st.progress(min(int(b['skills']['score']), 100))

        st.write(f"**Keyword & Terminology Match (20% weight):** {int(b['keywords']['score'])}%")
        st.progress(min(int(b['keywords']['score']), 100))

        st.write(f"**Experience & Action Verbs (15% weight):** {int(b['education_experience']['score'])}%")
        st.progress(min(int(b['education_experience']['score']), 100))
        st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================================================
    # SIDE-BY-SIDE SPLIT VIEW: RESUME DOCTOR (LEFT) VS JOB FIXES (RIGHT)
    # ==========================================================================
    st.markdown("<br><hr style='border: 1px solid rgba(255, 255, 255, 0.08); margin: 25px 0;'>", unsafe_allow_html=True)
    st.markdown("### 🔍 Side-by-Side Resume Doctor & Upgrade Plan")
    st.caption("See what is wrong or missing in your resume on the left, and exact actionable upgrades for this job on the right.")

    col_doctor, col_upgrades = st.columns([1.1, 1.2], gap="large")

    # LEFT COLUMN: RESUME DOCTOR (ERRORS & WEAKNESSES)
    with col_doctor:
        st.markdown("#### 🚨 1. Resume Flaws & Weaknesses Detected")

        detected_errors = rec.get("detected_errors", [])
        if detected_errors:
            for err in detected_errors:
                is_err = err["type"] == "error"
                border_col = "#EF4444" if is_err else "#F59E0B"
                tag_label = "CRITICAL ISSUE" if is_err else "WARNING"
                
                st.markdown(f"""
                <div class="glass-card" style="border-left: 4px solid {border_col}; padding: 16px; margin-bottom: 14px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                        <span style="font-weight: 700; font-size: 14px; color: #FFFFFF;">⚠️ {err['tag']}</span>
                        <span style="font-size: 10px; font-weight: 800; background: rgba(0,0,0,0.5); color: {border_col}; padding: 2px 8px; border-radius: 8px; border: 1px solid {border_col};">{tag_label}</span>
                    </div>
                    <div style="font-size: 12.5px; color: #CBD5E1; margin-bottom: 8px;"><b>Diagnosis:</b> {err['issue']}</div>
                    <div style="font-size: 12px; color: #38BDF8; margin-bottom: 8px;"><b>Fix:</b> {err['fix']}</div>
                    <div style="background: rgba(0,0,0,0.35); padding: 10px 12px; border-radius: 8px; font-size: 11.5px;">
                        <div style="color: #EF4444; margin-bottom: 4px;">❌ <b>Weak:</b> {err['example_bad']}</div>
                        <div style="color: #10B981;">✅ <b>Improved:</b> {err['example_good']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("🎉 Great job! No major structural or phrasing errors detected in your resume.")

        # Formatting & Contact Health Check
        st.markdown("<br>##### 📋 Structure & Contact Checklist", unsafe_allow_html=True)
        contacts = parsed.get("contacts", {})
        sec_status = parsed.get("section_status", {})
        
        c_check1, c_check2 = st.columns(2)
        with c_check1:
            st.write("📧 **Email:** " + ("✅ Found" if contacts.get("email") else "❌ Missing"))
            st.write("📞 **Phone:** " + ("✅ Found" if contacts.get("phone") else "❌ Missing"))
            st.write("💼 **LinkedIn:** " + ("✅ Found" if contacts.get("linkedin") else "⚠️ Recommended"))
        with c_check2:
            st.write("🛠️ **Skills Section:** " + ("✅ Detected" if sec_status.get("has_skills_section", True) else "❌ Missing"))
            st.write("🏢 **Experience:** " + ("✅ Detected" if sec_status.get("has_experience_section", True) else "❌ Missing"))
            st.write("🎓 **Education:** " + ("✅ Detected" if sec_status.get("has_education_section", True) else "❌ Missing"))

    # RIGHT COLUMN: JOB UPGRADES & MISSING SKILLS
    with col_upgrades:
        st.markdown("#### 🎯 2. Missing Skills & Step-by-Step Upgrades")

        # Missing Skills (Crucial for passing ATS)
        st.markdown("##### ❌ Missing Skills Required by Employer")
        if skill_det["missing_skills"]:
            chips_html = "".join([f"<span class='skill-chip skill-chip-missing'>✗ {s}</span>" for s in skill_det["missing_skills"]])
            st.markdown(f"<div style='line-height: 2.2; margin-bottom: 12px;'>{chips_html}</div>", unsafe_allow_html=True)
            st.caption("💡 Add these technologies into your Skills section and project bullet points if you have experience with them.")
        else:
            st.success("🎉 Outstanding! Your resume covers all required skills detected in the JD.")

        # Matched Skills
        st.markdown("##### ✅ Matched Skills (Your Strengths)")
        if skill_det["matched_skills"]:
            chips_html = "".join([f"<span class='skill-chip skill-chip-matched'>✓ {s}</span>" for s in skill_det["matched_skills"]])
            st.markdown(f"<div style='line-height: 2.2; margin-bottom: 14px;'>{chips_html}</div>", unsafe_allow_html=True)
        else:
            st.info("No direct skill matches detected. Consider aligning your terminology with the job description.")

        # Actionable Suggestions
        st.markdown("##### 💡 Actionable Improvement Recommendations")
        for sug in rec["suggestions"]:
            badge_color = "#EF4444" if sug["priority"] == "HIGH" else ("#F59E0B" if sug["priority"] == "MEDIUM" else "#10B981")
            st.markdown(f"""
            <div class="glass-card" style="border-left: 4px solid {badge_color}; margin-bottom: 12px; padding: 14px 16px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <span style="font-weight: 700; font-size: 13.5px; color: #FFFFFF;">{sug['icon']} {sug['title']}</span>
                    <span style="font-size: 10px; font-weight: 800; background: rgba(0,0,0,0.5); color: {badge_color}; padding: 2px 8px; border-radius: 8px; border: 1px solid {badge_color};">{sug['priority']} PRIORITY</span>
                </div>
                <p style="font-size: 12.5px; color: #CBD5E1; margin-bottom: 6px;">{sug['description']}</p>
                <div style="font-size: 12px; color: #818CF8; font-weight: 600;">🎯 Action: {sug['action']}</div>
            </div>
            """, unsafe_allow_html=True)

        st.info(rec["ethical_note"])

        # DOWNLOAD REPORT BUTTON
        st.markdown("<br>", unsafe_allow_html=True)
        report_text = f"""# AI Resume Doctor & ATS Optimization Report
Date: 2026-08-28
Candidate: {current_user['full_name']} (@{current_user['username']})
Resume Source: {res['source_name']}

==================================================
1. ATS COMPATIBILITY SCORE
==================================================
Overall ATS Score: {ats['ats_score']}% ({ats['rating_grade']} - {ats['rating_label']})
Predicted Role: {pred['predicted_category']} (Alignment: {pred['confidence_score']}%)

==================================================
2. SKILL GAP ANALYSIS
==================================================
Matched Skills ({len(skill_det['matched_skills'])}):
{', '.join(skill_det['matched_skills']) if skill_det['matched_skills'] else 'None'}

Missing Skills from Job Description ({len(skill_det['missing_skills'])}):
{', '.join(skill_det['missing_skills']) if skill_det['missing_skills'] else 'None'}

==================================================
3. SCORE BREAKDOWN
==================================================
- Skill Match Coverage: {ats['breakdown']['skills']['score']}%
- Keyword Alignment: {ats['breakdown']['keywords']['score']}%
- Experience & Action Verbs: {ats['breakdown']['education_experience']['score']}%
- Resume Format Health: {ats['breakdown']['structure']['score']}%

==================================================
4. DETECTED ERRORS & LINE-BY-LINE FIXES
==================================================
{chr(10).join(['[!] ' + e['tag'] + ': ' + e['issue'] + ' -> Fix: ' + e['fix'] for e in rec.get('detected_errors', [])])}

==================================================
5. ACTION CHECKLIST
==================================================
{chr(10).join(['[ ] ' + item for item in rec.get('action_checklist', [])])}

{rec['ethical_note']}
"""
        st.download_button(
            label="📥 Download Full Resume Action Plan (.txt)",
            data=report_text,
            file_name=f"Resume_Optimization_Plan_{current_user['username']}.txt",
            mime="text/plain",
            use_container_width=True
        )

