package de.conradklaus.semanticsearch.tools;

import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.util.Version;

/**
 * Runs text through the analyzers the index is built and searched with, and prints the tokens.
 *
 * <p>The analyzer is {@link LuceneConfig#getAnalyzer()} -- the same per-field wrapper the
 * lucene-index-builder writes documents with and the search-service parses queries with -- so a
 * token printed here is exactly a token Lucene matches on. Only the lexical fields are
 * analysed: every analysed text field {@link ConceptField} declares, except {@code text_raw} (the
 * stored display). The list is read off the enum, not written here, so this class compiles and
 * runs against core-lib at any commit and reports exactly the fields that commit indexes.
 *
 * <p>The retrieval-benchmark calls this to measure per-query lexical overlap the way the deployed
 * lexical retrievers see it. It is compiled against core-lib checked out at the index's own
 * core-lib commit, so the analyzers are that commit's code, not an equivalent of it. For that
 * reason it uses only {@link LuceneConfig} and {@link ConceptField}, which every commit has.
 *
 * <pre>
 *   java -cp ... AnalyzeCli --in texts.tsv --out tokens.tsv
 *       in:  id TAB text                        (one per line, UTF-8)
 *       out: id TAB field TAB tok US tok US ... (US = U+001F, one line per id and field)
 *   java -cp ... AnalyzeCli --describe --out describe.tsv
 *       out: key TAB value -- the Lucene version and a behavioural fingerprint per field
 * </pre>
 *
 * <p>Output goes to a file, never stdout: {@link LuceneConfig} logs through logback, which
 * writes to the console.
 */
public final class AnalyzeCli {

  static final List<ConceptField> FIELDS =
      java.util.Arrays.stream(ConceptField.values())
          .filter(f -> "TextField".equals(f.getFieldType()))
          .filter(f -> !"text_raw".equals(f.getFieldName()))
          .toList();

  static final char TOKEN_SEPARATOR = '\u001f';

  /**
   * Fixed probe texts. A field's fingerprint is the digest of their tokens, so two analyzers with
   * the same fingerprint split, fold and n-gram these texts identically.
   */
  static final List<String> PROBES =
      List.of(
          "Rückenschmerzen",
          "Rückenschmerz",
          "Essentielle (primäre) Hypertonie",
          "Bluthochdruck",
          "Akute Pharyngitis o.n.A.",
          "Laparoskopische Resektion des Colon ascendens mit Coecum",
          "Grauer Star",
          "Zustand nach Myokardinfarkt [Herzinfarkt]",
          "Größenwachstum, Übergewicht und Ödeme",
          "B18.00 chronische Virushepatitis B",
          "Hexenschuss",
          "ein der die und mit bei");


  private AnalyzeCli() {}

  public static void main(String[] args) throws Exception {
    Path in = null;
    Path out = null;
    boolean describe = false;
    for (int i = 0; i < args.length; i++) {
      switch (args[i]) {
        case "--in" -> in = Path.of(args[++i]);
        case "--out" -> out = Path.of(args[++i]);
        case "--describe" -> describe = true;
        default -> throw new IllegalArgumentException("unknown argument: " + args[i]);
      }
    }
    if (out == null || (!describe && in == null)) {
      throw new IllegalArgumentException(
          "usage: AnalyzeCli --in <tsv> --out <tsv> | AnalyzeCli --describe --out <tsv>");
    }

    Path scratch = Files.createTempDirectory("analyze-cli");
    try (Analyzer analyzer = new LuceneConfig(scratch).getAnalyzer()) {
      if (describe) {
        describe(analyzer, out);
      } else {
        analyze(analyzer, in, out);
      }
    } finally {
      Files.deleteIfExists(scratch);
    }
  }

  static List<String> tokens(Analyzer analyzer, String field, String text) throws IOException {
    List<String> out = new ArrayList<>();
    try (TokenStream stream = analyzer.tokenStream(field, text)) {
      CharTermAttribute term = stream.addAttribute(CharTermAttribute.class);
      stream.reset();
      while (stream.incrementToken()) {
        out.add(term.toString());
      }
      stream.end();
    }
    return out;
  }

  static void analyze(Analyzer analyzer, Path in, Path out) throws IOException {
    try (BufferedReader reader = Files.newBufferedReader(in, StandardCharsets.UTF_8);
        BufferedWriter writer = Files.newBufferedWriter(out, StandardCharsets.UTF_8)) {
      String line;
      int lineNo = 0;
      while ((line = reader.readLine()) != null) {
        lineNo++;
        int tab = line.indexOf('\t');
        if (tab < 0) {
          throw new IllegalArgumentException("line " + lineNo + ": expected id TAB text");
        }
        String id = line.substring(0, tab);
        String text = line.substring(tab + 1);
        for (ConceptField field : FIELDS) {
          writer.write(id);
          writer.write('\t');
          writer.write(field.getFieldName());
          writer.write('\t');
          writer.write(String.join(String.valueOf(TOKEN_SEPARATOR),
              tokens(analyzer, field.getFieldName(), text)));
          writer.write('\n');
        }
      }
    }
  }

  static void describe(Analyzer analyzer, Path out) throws IOException {
    try (BufferedWriter writer = Files.newBufferedWriter(out, StandardCharsets.UTF_8)) {
      writer.write("lucene_version\t" + Version.LATEST + "\n");
      writer.write("java_version\t" + System.getProperty("java.version") + "\n");
      for (ConceptField field : FIELDS) {
        MessageDigest digest = sha256();
        digest.update(("lucene " + Version.LATEST + "\n").getBytes(StandardCharsets.UTF_8));
        for (String probe : PROBES) {
          String line = probe + "\t"
              + String.join(String.valueOf(TOKEN_SEPARATOR),
                  tokens(analyzer, field.getFieldName(), probe)) + "\n";
          digest.update(line.getBytes(StandardCharsets.UTF_8));
        }
        writer.write("field\t" + field.getFieldName() + "\t"
            + HexFormat.of().formatHex(digest.digest()) + "\n");
      }
    }
  }


  static MessageDigest sha256() {
    try {
      return MessageDigest.getInstance("SHA-256");
    } catch (NoSuchAlgorithmException e) {
      throw new IllegalStateException(e);
    }
  }
}
