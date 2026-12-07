
\NeedsTeXFormat{LaTeX2e}[1996/12/01]
\ProvidesClass{cklthesis}
              [2007/22/02 v1.0
   LaTeX document class]
\newcommand{\baseclass}{book}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{\baseclass}}
\def\@checkoptions#1#2{
  \edef\@curroptions{\@ptionlist{\@currname.\@currext}}
  \@tempswafalse
  \@tfor\@this:=#2\do{
    \@expandtwoargs\in@{,\@this,}{,\@curroptions,}
    \ifin@ \@tempswatrue \@break@tfor \fi}
  \let\@this\@empty
  \if@tempswa \else \PassOptionsToClass{#1}{\baseclass}\fi
}
\@checkoptions{11pt}{{10pt}{11pt}{12pt}}
\PassOptionsToClass{a4paper}{\baseclass}
\ProcessOptions\relax
\LoadClass{\baseclass}
\newcommand\bhrule{\typeout{------------------------------------------------------------------------------}}

\newcommand\btypeout[1]{\bhrule\typeout{\space #1}\bhrule}
\renewcommand{\today}{\ifcase\month\or
  January\or February\or March\or April\or May\or June\or
  July\or August\or September\or October\or November\or December\fi
  \space \number\year}
\RequirePackage{setspace}
\newcommand{\thesisleading}{1.25}
\newlength{\thesisparskip}
\setlength{\thesisparskip}{1.3ex plus0.4ex minus0.2ex}
\newcommand{\thesislistscale}{1}
\edef\thesislistleading{\fpeval{\thesisleading*\thesislistscale}}
\setstretch{\thesisleading}
\setlength{\parindent}{0pt}
\setlength{\parskip}{\thesisparskip}

\RequirePackage[a4paper, includehead, includefoot,
                top=25mm, bottom=25mm, textwidth=140mm,
                headheight=15pt, headsep=8mm, footskip=15mm]{geometry}
\newlength{\thesisfootskip}
\AtBeginDocument{%
  \settoheight{\@tempdima}{\rmfamily 0123456789}%
  \settodepth{\@tempdimb}{\rmfamily gjpqy}%
  \setlength{\thesisfootskip}{\dimexpr 2\baselineskip+\@tempdima+\@tempdimb\relax}%
  \geometry{footskip=\thesisfootskip}%
}
\raggedbottom
\setlength{\topskip}{1\topskip \@plus 5\p@}
\doublehyphendemerits=10000
\brokenpenalty=10000
\widowpenalty=9999
\clubpenalty=9999
\interfootnotelinepenalty=9999
\RequirePackage{fancyhdr}
\newcommand{\thesisrunningheadfont}{\itshape}
\fancyhf{}
\fancyhead[L]{\thesisrunningheadfont\rightmark}
\fancyfoot[C]{\rmfamily\thepage}
\pagestyle{fancy}
\fancypagestyle{plain}{%
  \fancyhf{}%
  \renewcommand{\headrulewidth}{0pt}%
  \fancyfoot[C]{\rmfamily\thepage}%
}
\renewcommand{\chaptermark}[1]{\btypeout{\thechapter\space #1}\markboth{\@chapapp\ \thechapter\ #1}{\@chapapp\ \thechapter\ #1}}
\renewcommand{\sectionmark}[1]{}
\renewcommand{\subsectionmark}[1]{}
\renewcommand{\cleardoublepage}{\clearpage\if@twoside \ifodd\c@page\else
\hbox{}
\thispagestyle{empty}
\newpage
\if@twocolumn\hbox{}\newpage\fi\fi\fi}
\RequirePackage{amsmath,amsthm,xspace}
\theoremstyle{plain}
\RequirePackage[centerlast,small,sc]{caption}
\newlength{\thesisindent}
\setlength{\thesisindent}{1.5em}
\setlength{\captionmargin}{\thesisindent}
\newcommand{\tocnumwidth}{2.3em}
\newcommand{\tocsubnumwidth}{2.6em}

\newcommand{\thesislistparskip}{0pt}
\newcommand{\thesislistgroupskip}{1.0em}
\newcommand{\thesislistgroupsep}{0.3ex}
\newcommand{\thesislistgrouphead}[1]{%
  \par\removelastskip\vskip\thesislistgroupskip
  \begingroup
    \leftskip\z@ \rightskip\z@ \hangindent\z@ \parindent\z@
    \setlength\@tempdima{\thesisindent}%
    \noindent\bfseries #1\par
  \endgroup
  \nobreak\vskip\thesislistgroupsep}
\renewcommand{\topfraction}{0.85}
\renewcommand{\bottomfraction}{0.85}
\renewcommand{\textfraction}{0.1}
\renewcommand{\dbltopfraction}{0.85}
\renewcommand{\floatpagefraction}{0.75}
\renewcommand{\dblfloatpagefraction}{0.75}
\setcounter{topnumber}{9}
\setcounter{bottomnumber}{9}
\setcounter{totalnumber}{20}
\setcounter{dbltopnumber}{9}
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{listings}
\lstset{captionpos=b,
        frame=tb,
        basicstyle=\scriptsize\ttfamily,
        showstringspaces=false,
        keepspaces=true}
\lstdefinestyle{matlab} {
        language=Matlab,
        keywordstyle=\color{blue},
        commentstyle=\color[rgb]{0.13,0.55,0.13}\em,
        stringstyle=\color[rgb]{0.7,0,0} }
\RequirePackage[pdfpagemode={UseOutlines},bookmarks=true,bookmarksopen=true,
   bookmarksopenlevel=0,bookmarksnumbered=true,hypertexnames=false,
   colorlinks,linkcolor={black},citecolor={black},urlcolor={blue!55!black},
   pdfstartview={FitV},unicode,breaklinks=true]{hyperref}
\pdfstringdefDisableCommands{
   \let\\\space
}

\RequirePackage{xcolor}
\definecolor{thesisrule}{HTML}{BDBDBD}
\definecolor{thesisband}{HTML}{F5F5F5}
\definecolor{beirquery}{HTML}{1C5CAB}
\definecolor{beircode}{rgb}{0.70,0.25,0.05}
\definecolor{beirgray}{gray}{0.45}
\lstdefinestyle{beir}{
        basicstyle=\footnotesize\ttfamily,
        frame=single,
        rulecolor=\color{thesisrule},
        backgroundcolor=\color{thesisband},
        framesep=6pt,
        xleftmargin=7pt,
        xrightmargin=7pt,
        breaklines=true,
        moredelim=**[is][\color{beirquery}\bfseries]{|}{|},
        moredelim=**[is][\color{beircode}\bfseries]{@}{@},
}
\lstdefinestyle{render}{
        basicstyle=\footnotesize\ttfamily,
        frame=single,
        rulecolor=\color{thesisrule},
        backgroundcolor=\color{thesisband},
        framesep=6pt,
        xleftmargin=7pt,
        xrightmargin=7pt,
        breaklines=true,
        moredelim=**[is][\color{beircode}\bfseries]{@}{@},
}
\newenvironment{datalisting}{%
        \par\addvspace{\intextsep}%
        \noindent\begin{minipage}{\linewidth}%
}{%
        \end{minipage}\par\addvspace{\intextsep}%
}
\newcommand*{\thesistitle}[1]{\def\ttitle{#1}}
\newcommand*{\authors}[1]{\def\authornames{#1}}
\newcommand*{\subject}[1]{\def\subjectname{#1}}
\newcommand*{\keywords}[1]{\def\keywordnames{#1}}

\thesistitle{Semantic Search for German Medical Terminology: A Zero-Shot Benchmark}
\authors{Conrad Yosemite Klaus}
\subject{Semantic search for German medical terminology}
\keywords{semantic search, dense retrieval, sentence embeddings, German medical terminology, ICD-10-GM, OPS, FHIR, BEIR benchmark, zero-shot evaluation, BM25, information retrieval}

\addtocounter{secnumdepth}{1}
\setcounter{tocdepth}{2}
\newcounter{dummy}
\newcommand\addtotoc[1]{
\refstepcounter{dummy}
\addcontentsline{toc}{chapter}{#1}}
\renewcommand{\chaptername}{Chapter}
\renewcommand{\contentsname}{Table of Contents}
\renewcommand\tableofcontents{
\begin{listpage}{
    \if@twocolumn
      \@restonecoltrue\onecolumn
    \else
      \@restonecolfalse
    \fi
    \chapter*{\contentsname
        \@mkboth{
           \MakeUppercase\contentsname}{\MakeUppercase\contentsname}}
    \@starttoc{toc}
    \if@restonecol\twocolumn\fi
   \markboth{}{}%
   \clearpage
}\end{listpage}
}

\renewcommand\frontmatter{
	\clearpage
	\pagenumbering{roman}
}

\newenvironment{listpage}{%
  \setstretch{\thesislistleading}%
  \setlength{\parskip}{\thesislistparskip}%
}{}
\newcommand{\frontmatterlist}[2]{%
  \clearpage
  \lhead{\thesisrunningheadfont #1}%
  \addtotoc{#1}%
  #2%
}

\renewcommand\backmatter{
  \if@openright
    \cleardoublepage
  \else
    \clearpage
  \fi
  \addtotoc{\bibname}
  \btypeout{\bibname}
  \@mainmatterfalse}

\renewcommand*\l@section{\@dottedtocline{1}{\thesisindent}{\tocnumwidth}}
\renewcommand*\l@subsection{\@dottedtocline{2}{\dimexpr2\thesisindent\relax}{\tocsubnumwidth}}
\renewcommand*\l@chapter[2]{%
  \ifnum \c@tocdepth >\m@ne
    \addpenalty{-\@highpenalty}%
    \removelastskip\vskip\thesislistgroupskip
    \begingroup
      \parindent\z@ \rightskip\@pnumwidth
      \parfillskip-\@pnumwidth
      \leavevmode \bfseries
      \setlength\@tempdima{\thesisindent}%
      \advance\leftskip\@tempdima
      \hskip -\leftskip
      #1\nobreak\hfil \nobreak\hb@xt@\@pnumwidth{\hss #2}\par
      \penalty\@highpenalty
    \endgroup
    \nobreak\vskip\thesislistgroupsep
  \fi}

\newcounter{secabs}
\AtBeginDocument{%
\let\origsection\section
\renewcommand{\section}[1]{%
  \stepcounter{secabs}%
  \stepcounter{section}%
  \edef\@runningsecnum{\thesection}%
  \addtocounter{section}{-1}%
  \edef\@runningsecabs{\arabic{secabs}}%
  \mark{\@runningsecabs @\@runningsecnum\enspace #1}%
  \origsection{#1}%
}
\renewcommand{\sectionmark}[1]{}
\renewcommand{\chaptermark}[1]{\stepcounter{secabs}\mark{\arabic{secabs}@\thechapter\enspace #1}}
\def\@splitsecmark#1@#2\@endsecmark{\def\@cmpabs{#1}\def\@cmpdisp{#2}}
\newcommand{\smartsectionhead}{%
  \let\@headresult\@empty
  \if\relax\detokenize\expandafter{\topmark}\relax
    \if\relax\detokenize\expandafter{\firstmark}\relax\else
      \expandafter\@splitsecmark\firstmark\@endsecmark
      \let\@headresult\@cmpdisp
    \fi
  \else
    \expandafter\@splitsecmark\topmark\@endsecmark
    \let\@topabs\@cmpabs \let\@headresult\@cmpdisp
    \if@fcolmade\else
      \if\relax\detokenize\expandafter{\firstmark}\relax\else
        \expandafter\@splitsecmark\firstmark\@endsecmark
        \ifnum\@cmpabs<\@topabs \let\@headresult\@cmpdisp \fi
      \fi
    \fi
  \fi
  \@headresult}%
}

\endinput
