import streamlit as st

from app_pages import about, dataset, detect, home, model

st.set_page_config(
    page_title="AVDCS - Acoustic Vehicle Detection",
    page_icon="\U0001F50A",
    layout="wide",
)

PAGES = {
    "Home": home,
    "Detect": detect,
    "Model": model,
    "Dataset": dataset,
    "About": about,
}


def main():
    st.sidebar.title("\U0001F50A AVDCS")
    st.sidebar.caption("Acoustic Vehicle Detection & Classification")
    choice = st.sidebar.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption("Built at DEAL, DRDO")

    PAGES[choice].render()


if __name__ == "__main__":
    main()
