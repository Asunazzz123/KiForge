"""Produce a review booklet for the locally checked LaTeX transcription only."""
import argparse
from pathlib import Path

from .quality_audit import rows

PREAMBLE = r"""\documentclass[UTF8,fontset=fandol,10pt]{ctexart}
\usepackage[landscape,a4paper,top=19mm,bottom=19mm,left=24mm,right=24mm,headheight=15pt]{geometry}
\usepackage{xcolor,amsmath,amssymb,mathrsfs,mathtools,needspace,fancyhdr}
\usepackage[unicode,hidelinks]{hyperref}
\definecolor{sea}{HTML}{086A67}
\definecolor{ink}{HTML}{152B41}
\definecolor{graytext}{HTML}{516579}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily\color{sea}数学分析\quad / \quad 题库校样}
\fancyhead[R]{\small\color{graytext}\nouppercase{\leftmark}}
\fancyfoot[L]{\footnotesize\color{graytext}本地审阅用\quad · \quad PDF 页码从原文件第一页起算\quad · \quad 仅含题干}
\fancyfoot[R]{\sffamily\color{sea}\thepage}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3pt}
\raggedbottom\sloppy
\begin{document}
\color{ink}
"""


def generate(root, body=False):
    path = "visual_corpus.jsonl" if body else "rl/problems_all.jsonl"
    data = list(rows(root/"dataset"/path))
    source = [PREAMBLE.replace("题库校样","正文校样").replace("仅含题干","原页转录") if body else PREAMBLE]
    previous = None
    for i, r in enumerate(data, 1):
        if not r["source_verified"] or r["needs_review"]:
            raise ValueError("Only use checked prompts as LaTeX")
        if r["book"] != previous:
            previous = r["book"]
            title = r["title"]
            count = sum(x["book"] == previous for x in data)
            label = f"正文摘录 / {count} 段" if body else (
                ("训练集" if r["split"] == "train" else "测试集") + f" / {count} 题")
            source.append(rf"\clearpage\markboth{{{title}}}{{}}\pdfbookmark[1]{{{title}}}{{book{i}}}")
            source.append(rf"{{\Large\bfseries {title}}}\hfill{{\color{{sea}}{label}}}\par\medskip")
        pages = "--".join(map(str, r["source_pages"]))
        source.append(r"\Needspace{6\baselineskip}\vspace{6pt}\par")
        prefix = "B" if body else "Q"
        source.append(rf"{{\color{{sea}}\sffamily\bfseries {prefix}{i:03d}\quad {r['chapter']}\quad {r['section']}"
                      rf"\quad {r.get('number','')}}}\hfill{{\small\color{{graytext}}PDF {pages}}}\par\nopagebreak")
        source.append(r["text_latex" if body else "prompt_latex"] + "\n")
    source.append(r"\end{document}")
    (root/"latex"/("body.tex" if body else "questions.tex")).write_text("\n".join(source),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    root = parser.parse_args().root
    generate(root)
    generate(root,body=True)
