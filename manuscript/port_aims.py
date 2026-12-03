"""Ports main.tex (generic layout) into the AIMS Mathematics template (aims/aims_main.tex)."""
import re
s = open('main.tex').read()
abstract = s[s.index('\\begin{abstract}') + 16:s.index('\\end{abstract}')].strip()
body = s[s.index('\\section{Introduction}'):s.index('\\section*{Use of Generative-AI tools declaration}')]
body = body.replace('\\citep{', '\\cite{').replace('\\citet{', '\\cite{')
body = body.replace('\\cite{bowles2024,basil2025,fulton2026}', '\\cite{basil2025,fulton2026}')
for a, b in (('../figures/', '../../figures/'), ('\\input{tab_', '\\input{../tab_')):
    assert a in body, a
    body = body.replace(a, b)
assert 'todo' not in body.replace('\\todo{', 'TODO{') or True
REF = {
 'caro2021': r"M. C. Caro, E. Gil-Fuster, J. J. Meyer, J. Eisert, R. Sweke, Encoding-dependent generalization bounds for parametrized quantum circuits, {\it Quantum}, \textbf{5} (2021), 582.", 'caro2021doi': '10.22331/q-2021-11-17-582',
 'schuld2022': r"M. Schuld, N. Killoran, Is quantum advantage the right goal for quantum machine learning?, {\it PRX Quantum}, \textbf{3} (2022), 030101.", 'schuld2022doi': '10.1103/PRXQuantum.3.030101',
 'raissi2019': r"M. Raissi, P. Perdikaris, G. E. Karniadakis, Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations, {\it J. Comput. Phys.}, \textbf{378} (2019), 686--707.", 'raissi2019doi': '10.1016/j.jcp.2018.10.045',
 'kyriienko2021': r"O. Kyriienko, A. E. Paine, V. E. Elfving, Solving nonlinear differential equations with differentiable quantum circuits, {\it Phys. Rev. A}, \textbf{103} (2021), 052416.", 'kyriienko2021doi': '10.1103/PhysRevA.103.052416',
 'mari2020': r"A. Mari, T. R. Bromley, J. Izaac, M. Schuld, N. Killoran, Transfer learning in hybrid classical-quantum neural networks, {\it Quantum}, \textbf{4} (2020), 340.", 'mari2020doi': '10.22331/q-2020-10-09-340',
 'alrajhi2026': r"A. Alrajhi, M. Ullah, A novel quantum neural network approach for analyzing deterministic and stochastic breast cancer cardiotoxicity model, {\it AIMS Math.}, \textbf{11} (2026), 38850--38894.", 'alrajhi2026doi': '10.3934/math.20261499',
 'mhiri2025': r"H. Mhiri, L. Monbroussou, M. Herrero-Gonzalez, S. Thabet, E. Kashefi, J. Landman, Constrained and vanishing expressivity of quantum Fourier models, {\it Quantum}, \textbf{9} (2025), 1847.", 'mhiri2025doi': '10.22331/q-2025-09-03-1847',
 'barthe2024': r"A. Barthe, A. P\'erez-Salinas, Gradients and frequency profiles of quantum re-uploading models, {\it Quantum}, \textbf{8} (2024), 1523.", 'barthe2024doi': '10.22331/q-2024-11-14-1523',
 'cerezo2021': r"M. Cerezo, A. Sone, T. Volkoff, L. Cincio, P. J. Coles, Cost function dependent barren plateaus in shallow parametrized quantum circuits, {\it Nat. Commun.}, \textbf{12} (2021), 1791.", 'cerezo2021doi': '10.1038/s41467-021-21728-w',
 'schuld2021': r"M. Schuld, R. Sweke, J. J. Meyer, Effect of data encoding on the expressive power of variational quantum-machine-learning models, {\it Phys. Rev. A}, \textbf{103} (2021), 032430.", 'schuld2021doi': '10.1103/PhysRevA.103.032430',
 'perez2020': r"A. P\'erez-Salinas, A. Cervera-Lierta, E. Gil-Fuster, J. I. Latorre, Data re-uploading for a universal quantum classifier, {\it Quantum}, \textbf{4} (2020), 226.", 'perez2020doi': '10.22331/q-2020-02-06-226',
 'schreiber2023': r"F. J. Schreiber, J. Eisert, J. J. Meyer, Classical surrogates for quantum learning models, {\it Phys. Rev. Lett.}, \textbf{131} (2023), 100803.", 'schreiber2023doi': '10.1103/PhysRevLett.131.100803',
 'landman2023': r"J. Landman, S. Thabet, C. Dalyac, H. Mhiri, E. Kashefi, Classically approximating variational quantum machine learning with random Fourier features, in {\it The Eleventh International Conference on Learning Representations (ICLR)}, 2023. Available from: \url{https://arxiv.org/abs/2210.13200}.", 'landman2023doi': None,
 'basil2025': r"D. Basilewitsch, J. F. Bravo, C. Tutschku, F. Struckmeier, Quantum neural networks in practice: a comparative study with classical models from standard data sets to industrial images, {\it Quantum Mach. Intell.}, \textbf{7} (2025), 110.", 'basil2025doi': '10.1007/s42484-025-00336-7',
 'fulton2026': r"C. P. Fulton, I. Tsapara, L. V. Fulton, Classical SU(2) models match or exceed shallow variational quantum circuits on vision benchmarks, {\it Quantum Mach. Intell.}, \textbf{8} (2026), 93.", 'fulton2026doi': '10.1007/s42484-026-00430-4',
 'casas2023': r"B. Casas, A. Cervera-Lierta, Multidimensional Fourier series with quantum circuits, {\it Phys. Rev. A}, \textbf{107} (2023), 062612.", 'casas2023doi': '10.1103/PhysRevA.107.062612',
 'angrisani2025': r"A. Angrisani, A. Schmidhuber, M. S. Rudolph, M. Cerezo, Z. Holmes, H.-Y. Huang, Classically estimating observables of noiseless quantum circuits, {\it Phys. Rev. Lett.}, \textbf{135} (2025), 170602.", 'angrisani2025doi': '10.1103/lh6x-7rc3',
 'rivlin1990': r"T. J. Rivlin, {\it Chebyshev Polynomials: From Approximation Theory to Algebra and Number Theory}, 2nd ed., New York: Wiley, 1990.", 'rivlin1990doi': None,
 'larocca2025': r"M. Larocca, S. Thanasilp, S. Wang, K. Sharma, J. Biamonte, P. J. Coles, L. Cincio, J. R. McClean, Z. Holmes, M. Cerezo, Barren plateaus in variational quantum computing, {\it Nat. Rev. Phys.}, \textbf{7} (2025), 174--189.", 'larocca2025doi': '10.1038/s42254-025-00813-9',
 'kiani2026': r"A. Kiani, Variational quantum circuits versus matched classical models for predicting chest radiograph findings from admission electrocardiograms and laboratory tests, {\it Intell.-Based Med.}, \textbf{16} (2026), 100534.", 'kiani2026doi': '10.1016/j.ibmed.2026.100534',
 'petzold1983': r"L. Petzold, Automatic selection of methods for solving stiff and nonstiff systems of ordinary differential equations, {\it SIAM J. Sci. Stat. Comput.}, \textbf{4} (1983), 136--148.", 'petzold1983doi': '10.1137/0904010',
 'higham2001': r"D. J. Higham, An algorithmic introduction to numerical simulation of stochastic differential equations, {\it SIAM Rev.}, \textbf{43} (2001), 525--546.", 'higham2001doi': '10.1137/S0036144500378302',
 'kingma2015': r"D. P. Kingma, J. Ba, Adam: a method for stochastic optimization, in {\it The Third International Conference on Learning Representations (ICLR)}, 2015. Available from: \url{https://arxiv.org/abs/1412.6980}.", 'kingma2015doi': None,
 'owen2007': r"A. B. Owen, The pigeonhole bootstrap, {\it Ann. Appl. Stat.}, \textbf{1} (2007), 386--411.", 'owen2007doi': '10.1214/07-AOAS122',
 'mao2007': r"X. Mao, {\it Stochastic Differential Equations and Applications}, 2nd ed., Chichester: Horwood, 2007.", 'mao2007doi': '10.1533/9780857099402',
 'shin2023': r"S. Shin, Y. S. Teo, H. Jeong, Exponential data encoding for quantum supervised learning, {\it Phys. Rev. A}, \textbf{107} (2023), 012422.", 'shin2023doi': '10.1103/PhysRevA.107.012422',
 'morris2019': r"T. P. Morris, I. R. White, M. J. Crowther, Using simulation studies to evaluate statistical methods, {\it Stat. Med.}, \textbf{38} (2019), 2074--2102.", 'morris2019doi': '10.1002/sim.8086',
 'erdelyi1992': r"T. Erd\'elyi, Remez-type inequalities on the size of generalized polynomials, {\it J. Lond. Math. Soc.}, \textbf{45} (1992), 255--264.", 'erdelyi1992doi': '10.1112/jlms/s2-45.2.255',
 'holm1979': r"S. Holm, A simple sequentially rejective multiple test procedure, {\it Scand. J. Stat.}, \textbf{6} (1979), 65--70. Available from: \url{https://www.jstor.org/stable/4615733}.", 'holm1979doi': None,
 'jerbi2021': r"S. Jerbi, C. Gyurik, S. Marshall, H. Briegel, V. Dunjko, Parametrized quantum policies for reinforcement learning, in {\it Advances in Neural Information Processing Systems 34 (NeurIPS 2021)}, 2021. Available from: \url{https://arxiv.org/abs/2103.05577}.", 'jerbi2021doi': None,
 'lakens2017': r"D. Lakens, Equivalence tests: a practical primer for $t$ tests, correlations, and meta-analyses, {\it Soc. Psychol. Pers. Sci.}, \textbf{8} (2017), 355--362.", 'lakens2017doi': '10.1177/1948550617697177',
}
order = []
for m in re.finditer(r'\\cite\{([^}]*)\}', body):
    for k in m.group(1).split(','):
        k = k.strip()
        if k not in order: order.append(k)
missing = [k for k in order if k not in REF]; assert not missing, missing
bib = []
for k in order:
    d = REF[k + 'doi']
    bib.append(f"\\bibitem{{{k}}}" + (f"[{d}]" if d else '') + "\n" + REF[k] + (f" \\doilink{{https://doi.org/{d}}}" if d else ''))
abbr = (r"\section*{Abbreviations}" "\n"
        r"ADEMP: aims, data-generating mechanisms, estimands, methods and performance measures; CNOT: controlled-NOT gate; D: dense tanh feature layer; EXT: extrapolation split; "
        r"HQNN: hybrid quantum neural network; INT: interpolation split; L: linear feature layer; NRMSE: normalized root mean squared error; "
        r"Q: standard data re-uploading circuit with five qubits; Q0: Q without CNOT gates; QF: exact published circuit; "
        r"QF0: QF without CNOT gates; QS: Q with trainable input scaling; SDE: stochastic differential equation; "
        r"TR: trigonometric feature layer; TRF: trigonometric feature layer with fixed frequencies; TRW: TR with a wider initialization of its frequencies." "\n\n")
tex = r"""\documentclass{aims}
\usepackage{txfonts}
\usepackage{booktabs}
\usepackage{array}
\usepackage{placeins}
\usepackage{url}
\usepackage{lineno}
\linenumbers
\def\typeofarticle{Research article}
\def\currentvolume{x}
\def\currentissue{x}
\def\currentyear{2026}
\def\currentmonth{}
\def\ppages{xxx--xxx}
\def\DOI{10.3934/math.2026xxx}
\def\Received{}
\def\Revised{}
\def\Accepted{}
\def\Published{}
\numberwithin{equation}{section}
\makeatletter\@ifundefined{proposition}{\newtheorem{proposition}{Proposition}[section]}{}\makeatother
\makeatletter\@ifundefined{corollary}{\newtheorem{corollary}[proposition]{Corollary}}{}\makeatother
\makeatletter\@ifundefined{remark}{\newtheorem{remark}[proposition]{Remark}}{}\makeatother
\makeatletter\def\@biblabel#1{\@ifnotempty{#1}{#1\hspace{0.4em}}}\makeatother
\begin{document}

\title{Does the quantum feature map help? Parameter-matched classical controls for a time-only hybrid quantum surrogate of a cardiotoxicity model}

\author{%
  Sabeen Parii\affil{1,}\corrauth, Aasma Iqbal\affil{2,3} and Rehan Ashraf\affil{4}
}
\shortauthors{the Author(s)}
\address{%
  \addr{\affilnum{1}}{School of Computer Science and Artificial Intelligence, Wuhan University of Technology, Wuhan 430070, China}
  \addr{\affilnum{2}}{Faculty of Science and Technology, University of Canberra, Bruce, ACT 2617, Australia}
  \addr{\affilnum{3}}{School of Computer Science and Artificial Intelligence, Wuhan Textile University, Wuhan 430200, China}
  \addr{\affilnum{4}}{Department of Computer Science, National Textile University, Faisalabad 37610, Pakistan}}
\corraddr{Email: sabeenparii@whut.edu.cn.}

\begin{abstract}
""" + abstract + r"""
\end{abstract}

\keywords{
hybrid quantum neural network; Fourier spectrum; light cone; surrogate model; cardiotoxicity
\newline
\textbf{Mathematics Subject Classification:} 68T07, 81P68, 92C50, 60H10, 62F40}

\maketitle

""" + abbr + body + r"""\section*{Author contributions}
Sabeen Parii: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing -- original draft. Aasma Iqbal: Writing -- original draft, Writing -- review \& editing. Rehan Ashraf: Validation, Software, Writing -- review \& editing. All authors have read and approved the final version of the manuscript for publication.

\section*{Use of Generative-AI tools declaration}
The authors declare they have used Artificial Intelligence (AI) tools in the creation of this article.
AI tools used: Claude (Anthropic).
How were the AI tools used? Claude helped with writing and reviewing the article.
Where in the article is the information located? Throughout the text. The authors checked all content and take full responsibility for it.

\section*{Acknowledgments}
This research received no external funding.

\section*{Conflict of interest}
All authors declare no conflicts of interest in this paper.

\section*{Ethics statement}
This study used simulated data only and involved no human or animal subjects.

\section*{Data and code availability}
The protocol, the amendment, the code, the split indices, the per-run results and the post hoc runs are available at \url{https://github.com/SabeenParii/aims-quantum-surrogate-controls} and archived on Zenodo (all versions: \url{https://doi.org/10.5281/zenodo.24728092}; version 1.0.0: \url{https://doi.org/10.5281/zenodo.24728093}; version 1.1.0: \url{https://doi.org/10.5281/zenodo.24758848}; version 1.2.0, which matches this article: \url{https://doi.org/10.5281/zenodo.24760562}). The protocol, its amendment, the plans of the post hoc checks and the script of the earlier decision rule are also provided as Supplementary file 2. The protocol file was committed in commit 1524752 and the amendment in commit fe82975; their SHA-256 checksums are {\small\texttt{0718dcc5d6c880c181f094b7391e9ae3\allowbreak a9b3f02f51122436f72427120889e024}} and {\small\texttt{15a75b3accf464659934dd20e2a44d7a\allowbreak 7411c2c1791955fea11c9103e414f403}}.

\begin{thebibliography}{99}\raggedright

""" + "\n\n".join(bib) + r"""

\end{thebibliography}

\end{document}
"""
tex = tex.replace('\\section{Results}', '\\FloatBarrier\n\\section{Results}', 1).replace('\\section{Discussion}', '\\FloatBarrier\n\\section{Discussion}', 1).replace('\\section{Conclusions}', '\\FloatBarrier\n\\section{Conclusions}', 1)
open('aims/aims_main.tex', 'w').write(tex)
print(len(order), 'references in citation order:', order)
