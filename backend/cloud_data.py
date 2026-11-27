
import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download


REPO_ID = "vishwas8787/careercompass-data"


@st.cache_data
def load_csv(filename):

    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        token=st.secrets["HF_TOKEN"]
    )

    return pd.read_csv(path)


# ==========================================
# RAW DATASETS
# ==========================================

def load_raw_datasets():

    return {
        "career_interest_types": load_csv(
            "data/raw/career_interest_types.csv"
        ),
        "education": load_csv(
            "data/raw/education.csv"
        ),
        "essential_skills": load_csv(
            "data/raw/essential_skills.csv"
        ),
        "job_zones": load_csv(
            "data/raw/job_zones.csv"
        ),
        "knowledge": load_csv(
            "data/raw/knowledge.csv"
        ),
        "occupation_data": load_csv(
            "data/raw/occupation_data.csv"
        )
    }


# ==========================================
# PROCESSED DATASETS
# ==========================================

def load_processed_datasets():

    return {
        "occupation_profiles": load_csv(
            "data/processed/occupation_profiles.csv"
        ),
        "occupation_features": load_csv(
            "data/processed/occupation_features.csv"
        )
    }


# ==========================================
# LOAD ALL DATASETS
# ==========================================

def load_all_datasets():

    return {
        **load_raw_datasets(),
        **load_processed_datasets()
    }
