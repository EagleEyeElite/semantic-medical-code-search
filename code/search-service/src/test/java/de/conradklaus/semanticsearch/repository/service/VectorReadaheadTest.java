package de.conradklaus.semanticsearch.repository.service;

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.NoMergePolicy;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.store.ByteBuffersDirectory;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FilterDirectory;
import org.apache.lucene.store.FilterIndexInput;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.ReadAdvice;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The reader opens the vector data with readahead, as its own file and as a slice of a compound
 * file; everything else as Lucene asks (ConceptRepository.withReadahead: a cold exhaustive scan
 * otherwise reads 4 KiB a fault).
 */
class VectorReadaheadTest {

  @ParameterizedTest(name = "compound file: {0}")
  @ValueSource(booleans = {false, true})
  void vectorDataIsReadNormalTheRestAsLuceneAsks(boolean compound) throws IOException {
    Directory index = new ByteBuffersDirectory();
    IndexWriterConfig iwc =
        new IndexWriterConfig().setUseCompoundFile(compound).setMergePolicy(NoMergePolicy.INSTANCE);
    try (IndexWriter w = new IndexWriter(index, iwc)) {
      for (int i = 0; i < 10; i++) {
        Document d = new Document();
        d.add(new KnnFloatVectorField("v", new float[] {i, 1f, 0f, 2f}));
        w.addDocument(d);
      }
    }
    Map<String, ReadAdvice> opened = new LinkedHashMap<>();
    Map<String, ReadAdvice> sliced = new LinkedHashMap<>();
    Directory recording =
        new FilterDirectory(index) {
          @Override
          public IndexInput openInput(String name, IOContext context) throws IOException {
            opened.put(name, context.readAdvice());
            IndexInput input = in.openInput(name, context);
            return new FilterIndexInput(name, input) {
              @Override
              public IndexInput slice(String d, long offset, long length, ReadAdvice advice)
                  throws IOException {
                sliced.put(d, advice);
                return in.slice(d, offset, length, advice);
              }
            };
          }
        };
    try (DirectoryReader reader = DirectoryReader.open(ConceptRepository.withReadahead(recording))) {
      assertEquals(10, reader.numDocs());
      // And it still searches.
      assertEquals(
          3,
          new IndexSearcher(reader)
              .search(new KnnFloatVectorQuery("v", new float[] {1f, 1f, 0f, 2f}, 3), 3)
              .scoreDocs
              .length);
    }
    Map<String, ReadAdvice> files = compound ? sliced : opened;
    assertTrue(files.keySet().stream().anyMatch(n -> n.endsWith(".vec")), "no .vec in " + files);
    files.forEach(
        (name, advice) -> {
          if (name.endsWith(".vec")) {
            assertEquals(ReadAdvice.NORMAL, advice, name);
          }
          // The graph stays as Lucene opens it.
          if (name.endsWith(".vex")) {
            assertEquals(ReadAdvice.RANDOM, advice, name);
          }
        });
  }
}
