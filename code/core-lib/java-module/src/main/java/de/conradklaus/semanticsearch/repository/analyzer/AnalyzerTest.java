package de.conradklaus.semanticsearch.repository.analyzer;

import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.analysis.tokenattributes.OffsetAttribute; // Optional: Für Start/End-Offset
import org.apache.lucene.analysis.tokenattributes.TypeAttribute;   // Optional: Für Token-Typ

import java.io.IOException;
import java.io.StringReader;
import java.util.ArrayList;
import java.util.List;

public class AnalyzerTest {

    /**
     * Testet einen Lucene Analyzer und gibt die generierten Tokens aus.
     *
     * @param analyzer Die zu testende Analyzer-Instanz.
     * @param fieldName Der Feldname, für den der Analyzer angewendet wird (relevant für PerFieldAnalyzerWrapper).
     * @param text Der Text, der analysiert werden soll.
     * @throws IOException Falls ein Fehler beim Lesen des Textes auftritt.
     */
    public static void testAnalyzer(Analyzer analyzer, String fieldName, String text) throws IOException {
        System.out.println("--- Testing Analyzer: " + analyzer.getClass().getSimpleName() + " for field '" + fieldName + "' ---");
        System.out.println("Input Text: \"" + text + "\"");
        System.out.print("Tokens: [");

        // try-with-resources stellt sicher, dass der TokenStream korrekt geschlossen wird
        try (TokenStream tokenStream = analyzer.tokenStream(fieldName, new StringReader(text))) {
            // Attribute abrufen
            CharTermAttribute charTermAttr = tokenStream.addAttribute(CharTermAttribute.class);
            // OffsetAttribute offsetAttr = tokenStream.addAttribute(OffsetAttribute.class); // Optional
            // TypeAttribute typeAttr = tokenStream.addAttribute(TypeAttribute.class);       // Optional

            tokenStream.reset(); // Wichtig: Zurücksetzen des Streams vor der Iteration

            boolean first = true;
            while (tokenStream.incrementToken()) {
                if (!first) {
                    System.out.print(", ");
                }
                System.out.print(charTermAttr.toString());
                // Optional: Weitere Attribute ausgeben
                // System.out.print(" (" + offsetAttr.startOffset() + "-" + offsetAttr.endOffset() + ")");
                // System.out.print(" [" + typeAttr.type() + "]");
                first = false;
            }
            tokenStream.end(); // Wichtig: Signalisiert das Ende des Streams
        }
        System.out.println("]");
        System.out.println("------------------------------------------------------------------");
    }
}
