\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{tubslides}[2026/11/29 TU Berlin slides (corporate design 2021)]

\newif\iftub@sublogo
\DeclareOption{sublogo}{\tub@sublogotrue}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{beamer}}
\ProcessOptions\relax

\LoadClass[t]{beamer}

\RequirePackage{fontspec}
\RequirePackage{tikz}
\usefonttheme{professionalfonts}

\geometry{paperwidth=33.8667cm, paperheight=19.05cm}
\setbeamersize{text margin left=1.53cm, text margin right=5.3316cm}%
\setbeamertemplate{navigation symbols}{}

\definecolor{tubred}{HTML}{C40D1E}
\definecolor{tuborange}{HTML}{FF6C00}
\definecolor{tubgray}{HTML}{434343}
\definecolor{tublightgray}{HTML}{B2B2B2}%

\setbeamercolor{normal text}{fg=tubgray, bg=white}
\setbeamercolor{structure}{fg=tubred}
\setbeamercolor{frametitle}{fg=tubred}
\setbeamercolor{alerted text}{fg=tubred}
\setbeamercolor{itemize item}{fg=tubgray}
\setbeamercolor{itemize subitem}{fg=tubgray}
\setbeamercolor{itemize subsubitem}{fg=tubgray}
\setbeamercolor{enumerate item}{fg=tubgray}
\setbeamercolor{enumerate subitem}{fg=tubgray}
\setbeamercolor{enumerate subsubitem}{fg=tubgray}

\setsansfont{Arial}[WordSpace={1,0,0}]
\setmainfont{Arial}[WordSpace={1,0,0}]
\setmonofont{DejaVuSansMono.ttf}[Scale=MatchLowercase, BoldFont=DejaVuSansMono-Bold.ttf]
\renewcommand\Huge{\fontsize{44bp}{50bp}\selectfont}
\renewcommand\huge{\fontsize{36bp}{42bp}\selectfont}
\renewcommand\LARGE{\fontsize{30bp}{36bp}\selectfont}
\renewcommand\Large{\fontsize{24bp}{28bp}\selectfont}
\renewcommand\large{\fontsize{20bp}{24bp}\selectfont}
\renewcommand\normalsize{\fontsize{18bp}{24bp}\selectfont}
\renewcommand\small{\fontsize{16bp}{21bp}\selectfont}
\renewcommand\footnotesize{\fontsize{14bp}{18bp}\selectfont}
\renewcommand\scriptsize{\fontsize{12bp}{15bp}\selectfont}
\renewcommand\tiny{\fontsize{10bp}{12bp}\selectfont}
\normalsize
\setlength\parskip{0pt}
\setlength\parindent{0pt}

\IfFontExistsTF{Symbol}
  {\newfontfamily\tub@symbol{Symbol}\newcommand\tubdash{{\tub@symbol\char"2212}}}
  {\newcommand\tubdash{\char"2212}}
\newcommand\tub@bullet{\makebox[0.635cm][l]{\char"2022}}
\setbeamertemplate{itemize item}{\tub@bullet}
\setbeamertemplate{enumerate item}{\makebox[\leftmargini][l]{\usebeamercolor[fg]{enumerate item}\insertenumlabel.}}
\setbeamertemplate{itemize subitem}{\tub@bullet}
\setbeamertemplate{itemize subsubitem}{\tub@bullet}
\setlength\leftmargini{0.635cm}
\setlength\leftmarginii{1.27cm}
\setlength\leftmarginiii{1.27cm}
\setlength\labelsep{0pt}
\def\@listi{\leftmargin\leftmargini \labelwidth\leftmargini
  \topsep10bp \partopsep\z@ \parsep\z@ \itemsep10bp}
\let\@listI\@listi
\def\@listii{\leftmargin\leftmarginii \labelwidth0.635cm
  \topsep5bp \partopsep\z@ \parsep\z@ \itemsep5bp}
\def\@listiii{\leftmargin\leftmarginiii \labelwidth0.635cm
  \topsep5bp \partopsep\z@ \parsep\z@ \itemsep5bp}
\@listi
\setbeamerfont{itemize/enumerate body}{size=\normalsize}
\setbeamerfont{itemize/enumerate subbody}{size=\normalsize}
\setbeamerfont{itemize/enumerate subsubbody}{size=\normalsize}
\setbeamerfont{itemize item}{size=\normalsize}
\setbeamerfont{itemize subitem}{size=\normalsize}
\setbeamerfont{itemize subsubitem}{size=\normalsize}

\AtBeginDocument{\raggedright\frenchspacing\hyphenpenalty=10000 \exhyphenpenalty=50}
\setbeamertemplate{frame begin}{\raggedright\frenchspacing\hyphenpenalty=10000
  \global\@minipagetrue\everypar{\global\@minipagefalse\everypar{}}}

\newcommand\tub@info{}
\newcommand\tubinfo[1]{\renewcommand\tub@info{#1}}
\newcommand\tubpagename{Seite}
\newcommand\tubimagename{Platzhalter: Bild}
\newcommand\tubtitlewidth{23.1336cm}
\newcommand\tub@logolong{assets/tu/logo-long.pdf}
\newcommand\tub@logoshort{assets/tu/logo-short.pdf}
\newcommand\tub@sublogo{assets/tu/sublogo-placeholder.jpg}
\newcommand\tub@partners{}
\newcommand\tubpartners[1]{\renewcommand\tub@partners{#1}}
\newcommand\tublogo[2]{$\vcenter{\hbox{\includegraphics[height=#1]{#2}}}$}

\definecolor{tub@g0}{rgb}{1.0000,0.4235,0.0000}
\definecolor{tub@g1}{rgb}{0.9964,0.4200,0.0191}
\definecolor{tub@g2}{rgb}{0.9907,0.4146,0.0291}
\definecolor{tub@g3}{rgb}{0.9824,0.4065,0.0389}
\definecolor{tub@g4}{rgb}{0.9708,0.3950,0.0487}
\definecolor{tub@g5}{rgb}{0.9559,0.3798,0.0585}
\definecolor{tub@g6}{rgb}{0.9374,0.3604,0.0682}
\definecolor{tub@g7}{rgb}{0.9160,0.3369,0.0775}
\definecolor{tub@g8}{rgb}{0.8926,0.3095,0.0861}
\definecolor{tub@g9}{rgb}{0.8684,0.2789,0.0938}
\definecolor{tub@g10}{rgb}{0.8451,0.2459,0.1003}
\definecolor{tub@g11}{rgb}{0.8238,0.2118,0.1057}
\definecolor{tub@g12}{rgb}{0.8057,0.1775,0.1099}
\definecolor{tub@g13}{rgb}{0.7914,0.1440,0.1130}
\definecolor{tub@g14}{rgb}{0.7807,0.1118,0.1152}
\definecolor{tub@g15}{rgb}{0.7732,0.0808,0.1167}
\definecolor{tub@g16}{rgb}{0.7686,0.0510,0.1176}
\pgfdeclarehorizontalshading{tub@grad}{100bp}{color(0.00bp)=(tub@g0); color(6.27bp)=(tub@g1); color(12.55bp)=(tub@g2); color(18.82bp)=(tub@g3); color(25.10bp)=(tub@g4); color(31.37bp)=(tub@g5); color(37.65bp)=(tub@g6); color(43.92bp)=(tub@g7); color(50.20bp)=(tub@g8); color(56.47bp)=(tub@g9); color(62.75bp)=(tub@g10); color(69.02bp)=(tub@g11); color(75.29bp)=(tub@g12); color(81.57bp)=(tub@g13); color(87.84bp)=(tub@g14); color(94.12bp)=(tub@g15); color(100.00bp)=(tub@g16)}

\newcommand\tub@gradient[5]{%
  \begin{scope}
    \clip #1;
    \pgfmathsetmacro\tub@gl{(#4+#5)/sqrt(2)}%
    \pgftransformshift{\pgfpointxy{#2}{#3+#5}}%
    \pgftransformrotate{45}%
    \pgftransformxscale{\tub@gl/3.514598}%
    \pgftransformyscale{4*\tub@gl/3.514598}%
    \pgflowlevelsynccm
    \pgftext[left]{\pgfuseshading{tub@grad}}%
  \end{scope}}

\newsavebox\tub@imgbox
\newlength\tub@imgw
\newlength\tub@imgh
\newcommand\tub@trimmed[7]{%
  \sbox\tub@imgbox{\includegraphics{#1}}%
  \setlength\tub@imgw{\wd\tub@imgbox}%
  \setlength\tub@imgh{\ht\tub@imgbox}%
  \includegraphics[clip, width=#6, height=#7,
    trim={#2\tub@imgw} {#5\tub@imgh} {#3\tub@imgw} {#4\tub@imgh}]{#1}}

\newcommand\tub@contentcanvas{%
  \begin{tikzpicture}[x=1cm, y=-1cm, every node/.style={outer sep=0pt}]\frenchspacing
    \useasboundingbox (0,0) rectangle (33.8667,19.05);
    \tub@gradient{(0,17.14) -- (33.8755,15.967) -- (33.8667,19.05) -- (0,19.05) -- cycle}%
      {0}{15.967}{33.8755}{3.083}
    \node[anchor=north west, inner sep=0] at (29.485,1.05)
      {\includegraphics[width=2.79cm, height=2.128cm]{\tub@logoshort}};
    \iftub@sublogo
      \node[anchor=north west, inner sep=0] at (26.2065,16.6298)
        {\tub@trimmed{\tub@sublogo}{.00344}{.00344}{0}{0}{6.25cm}{1.6cm}};
    \fi
    \node[anchor=base west, inner sep=0, text=white] at (1.53,\tub@pagebase)
      {\fontsize{12bp}{12bp}\selectfont\tubpagename\ \insertframenumber};
    \node[anchor=base west, inner sep=0, text=white] at (4.5156,\tub@footbase)
      {\fontsize{12bp}{12bp}\selectfont\tub@info};
    \node[anchor=base west, inner sep=0] at (1.5441,\tub@headbase)
      {\parbox[b]{23.0886cm}{\raggedright\color{tubred}\fontsize{24bp}{28bp}\selectfont
        \insertframetitle\par}};
  \end{tikzpicture}}
\setbeamertemplate{background canvas}{\tub@contentcanvas}

\setbeamertemplate{frametitle}{}
\setbeamertemplate{headline}{\vbox to \tub@bodytop{}}
\setbeamertemplate{footline}{\vbox to 3.083cm{}}

\pgfkeys{/tub/title/.cd,
  photo/.store in=\tub@photo,
  credit/.store in=\tub@credit,
  phototop/.store in=\tub@phototop,
  photobottom/.store in=\tub@photobottom,
  creditcolor/.store in=\tub@creditcolor}
\newsavebox\tub@creditbox
\newcommand\tub@titlecanvas{%
  \sbox\tub@creditbox{\color{\tub@creditcolor}\fontsize{6bp}{6bp}\selectfont\tub@credit}%
  \begin{tikzpicture}[x=1cm, y=-1cm, every node/.style={outer sep=0pt}]\frenchspacing
    \useasboundingbox (0,0) rectangle (33.8667,19.05);
    \tub@gradient{(0,5.8252) -- (33.8667,4.6346) -- (33.8667,19.05) -- (0,19.05) -- cycle}%
      {0}{4.6346}{33.8667}{14.4154}
    \ifx\tub@photo\@empty\else
      \begin{scope}
        \clip (0.0106,12.5949) .. controls (0.0042,9.7027) and (-0.0116,7.3331)
          .. (-0.018,4.4409) -- (24.6636,3.5016) -- (24.6212,11.6304) -- cycle;
        \node[anchor=north west, inner sep=0] at (-0.018,3.5016)
          {\tub@trimmed{\tub@photo}{0}{0}{\tub@phototop}{\tub@photobottom}{24.6816cm}{9.0933cm}};
      \end{scope}
      \ifdim\wd\tub@creditbox>\dimexpr\tub@credity cm-3.8cm\relax
        \node[anchor=base east, inner sep=0, rotate=90]
          at (\tub@creditx,3.8) {\usebox\tub@creditbox};
      \else
        \node[anchor=base west, inner sep=0, rotate=90]
          at (\tub@creditx,\tub@credity) {\usebox\tub@creditbox};
      \fi
    \fi
    \node[anchor=west, inner sep=0] at (26.0782,1.0521+1.075)
      {\includegraphics[width=6.25cm]{\tub@logolong}};
    \ifx\tub@partners\@empty\else
      \node[anchor=west, inner sep=0] at (1.53,1.0521+1.075) {\tub@partners};
    \fi
    \iftub@sublogo
      \node[anchor=north west, inner sep=0] at (26.0782,15.9242)
        {\tub@trimmed{\tub@sublogo}{.00344}{.00344}{0}{0}{6.25cm}{1.6cm}};
    \fi
    \node[anchor=base west, inner sep=0, text=white] at (1.53,\tub@titlebase)
      {\parbox[t]{\tubtitlewidth}{\raggedright\fontsize{30bp}{36bp}\selectfont\inserttitle\par}};
    \node[anchor=base west, inner sep=0, text=white] at (1.53,\tub@infobase)
      {\parbox[t]{23.1336cm}{\raggedright\fontsize{18bp}{24bp}\selectfont\tub@info\par}};
  \end{tikzpicture}}
\newcommand\tub@phototop{.38334}
\newcommand\tub@photobottom{.06404}

\newcommand\TitleSlide[1][]{%
  \begingroup
  \let\tub@photo\@empty \let\tub@credit\@empty
  \def\tub@phototop{.38334}\def\tub@photobottom{.06404}\def\tub@creditcolor{white}%
  \pgfkeys{/tub/title/.cd, #1}%
  \setbeamertemplate{background canvas}{\tub@titlecanvas}%
  \begin{frame}[plain]\end{frame}%
  \endgroup}

\IfFileExists{/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/Calibrib.ttf}
  {\newfontfamily\tub@phfont{Calibrib.ttf}[Path={/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/}]}
  {\newcommand\tub@phfont{\bfseries}}
\newcommand\tub@imageph{%
  \begin{tikzpicture}
    \fill[tubgray] (0,0) rectangle (15.4032cm,11.3711cm);
    \node[text=white, inner sep=0, font=\tub@phfont\fontsize{28bp}{28bp}\selectfont]
      at (7.7016cm+1.6pt,5.68555cm+0.025cm) {\tubimagename};%
  \end{tikzpicture}}
\newlength\tub@boxw \newlength\tub@textw
\newenvironment{imagetext}[2][15.4032cm]
  {\tub@imagetext{#1}{\ifx\relax#2\relax\tub@imageph
     \else\includegraphics[width=\tub@boxw, height=11.3711cm, keepaspectratio]{#2}\fi}}
  {\endtub@imagetext}
\newenvironment{imagetext*}[2][15.4032cm]{\tub@imagetext{#1}{#2}}{\endtub@imagetext}
\newenvironment{tub@imagetext}[2]{%
  \setlength\tub@boxw{#1}%
  \ifdim\tub@boxw=15.4032cm \setlength\tub@textw{11.0637cm}%
  \else \setlength\tub@textw{\dimexpr 33.8667cm-1.5302cm-1.5302cm-\tub@boxw-1.1766cm\relax}\fi
  \par\vspace*{\tub@imagetextskip}\noindent
  \begin{tikzpicture}[remember picture, overlay]
    \node[anchor=center, inner sep=0] at
      ([xshift=1.5302cm+0.5\tub@boxw, yshift=-3.8372cm-5.68555cm]current page.north west)
      {#2};
  \end{tikzpicture}%
  \hspace*{\dimexpr\tub@boxw+1.1768cm\relax}%
  \begin{minipage}[t]{\tub@textw}\raggedright\vspace{0pt}\hbox{}\vskip-\baselineskip}
  {\end{minipage}%
   \kern\dimexpr 28.5351cm-1.5302cm-\tub@boxw-1.1766cm-\tub@textw\relax\par}

\newcommand\tub@titlebase{14.845}
\newcommand\tub@infobase{17.540}
\newcommand\tub@headbase{2.900}
\newcommand\tub@pagebase{18.200}
\newcommand\tub@footbase{18.189}
\newcommand\tub@bodytop{3.238cm}%
\newcommand\tub@imagetextskip{0.03cm}%
\newcommand\tub@creditx{24.4199}%
\newcommand\tub@credity{5.4379}%

\endinput
