$out_dir = 'out';
$aux_dir = 'out';
$silent = 1;
$pdf_mode = 1;
$pdflatex = 'lualatex -interaction=nonstopmode -synctex=1 %O %S';
$lualatex = $pdflatex;

$ENV{'TEXINPUTS'} = '.:' . ($ENV{'TEXINPUTS'} // '');

$ENV{'SOURCE_DATE_EPOCH'} = 1796083200;   # 2026-12-01 00:00:00 UTC, ODS Research Seminar
$ENV{'FORCE_SOURCE_DATE'} = 1;

$success_cmd = 'cp out/presentation.pdf Abschlusspraesentation.pdf';
