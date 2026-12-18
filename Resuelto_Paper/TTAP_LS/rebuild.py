"""Regenerate all publication graphics, CSV and LaTeX fragments without any optimization."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import study,figures,paper_tables
if __name__=='__main__':
    out=Path(__file__).resolve().parent/'build'
    d=study.load()
    study.export_csv(d,out/'tables')
    tex=paper_tables.export(d,out/'tex')
    files=figures.export(d,figures.Style(),out/'figures')
    print(len(d['paired']),'scenarios;',len(tex),'LaTeX files;',len(files),'plots including all formats.',out)
