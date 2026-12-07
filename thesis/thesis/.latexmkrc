$out_dir = 'out';
$aux_dir = 'out';
$silent = 1;    # suppress intermediate-pass warnings

$ENV{'TEXINPUTS'} = '.:' . ($ENV{'TEXINPUTS'} // '');

my $thesis_final = $ENV{'THESIS_FINAL'} ? 1 : 0;

if ($thesis_final) {
    delete $ENV{'SOURCE_DATE_EPOCH'};
    delete $ENV{'FORCE_SOURCE_DATE'};
} else {
    my $DRAFT_EPOCH = 1767225600;            # 2026-01-01 00:00:00 UTC
    $ENV{'SOURCE_DATE_EPOCH'} = $DRAFT_EPOCH;
    $ENV{'FORCE_SOURCE_DATE'} = 1;
}

$pdf_mode = 1;
my $mode_def     = $thesis_final ? '\def\FINALSUBMISSION{}' : '';
$pdflatex = "lualatex %O -jobname=thesis \"$mode_def\\input{%S}\"";
$lualatex = "lualatex %O -jobname=thesis \"$mode_def\\input{%S}\"";

mkdir $out_dir unless -d $out_dir;
{
    my $modefile = "$out_dir/.thesis_buildmode";
    my $last = '';
    if (open my $fh, '<', $modefile) { local $/; $last = <$fh>; close $fh; }
    if ($last ne $thesis_final) {
        unlink "$out_dir/thesis.pdf";
        if (open my $fh, '>', $modefile) { print $fh $thesis_final; close $fh; }
    }
}


push @generated_exts, 'glstex', 'glg';
$clean_ext .= ' %R.glstex %R.glg';
add_cus_dep('aux', 'glstex', 0, 'run_bib2gls');
sub run_bib2gls {
    my ($base, $dir) = fileparse($_[0]);   # e.g. ("thesis", "out/")
    $dir =~ s{/$}{};
    my $dirarg = ($dir && $dir ne '.') ? "--dir \"$dir\"" : '';
    rdb_ensure_file($rule, 'bib/abbreviations.bib');
    return system("bib2gls --group $dirarg \"$base\"");
}

my $out_pdf = $thesis_final ? 'Abschlussarbeit.pdf' : 'draft_Abschlussarbeit.pdf';
$success_cmd = "cp out/thesis.pdf $out_pdf";
