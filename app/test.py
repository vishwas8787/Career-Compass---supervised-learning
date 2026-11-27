from backend.cloud_data import load_all_datasets

data = load_all_datasets()

for name, df in data.items():
    st.write(name, df.shape)