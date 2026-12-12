import sys
from streamlit.web import cli as stcli

sys.argv = ["streamlit", "run", "KITG.py"]
sys.exit(stcli.main())
