$out_dir = 'out';
$aux_dir = 'out';
$pdf_mode = 1;  # use pdflatex
$silent = 1;    # suppress intermediate-pass warnings
$pdflatex = 'pdflatex --shell-escape %O %S';  # enable shell-escape for svg package

$success_cmd = 'cp out/expose.pdf expose.pdf';
