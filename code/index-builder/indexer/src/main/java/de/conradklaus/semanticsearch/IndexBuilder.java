package de.conradklaus.semanticsearch;

import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.indexer.DocumentFieldMapper;
import de.conradklaus.semanticsearch.repository.indexer.LuceneIndexer;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Properties;
import lombok.extern.slf4j.Slf4j;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexNotFoundException;
import org.apache.lucene.index.IndexReader;

/**
 * Standalone utility for building the Lucene index.
 * This class reads configuration from application.properties and builds the index
 * if the index directory is empty or missing.
 *
 * <p>Usage:
 * <pre>
 * // Run from command line (from project root):
 * java -cp target/classes:target/dependency/* de.conradklaus.semanticsearch.IndexBuilder
 * </pre>
 */
@Slf4j
public class IndexBuilder {

  /**
   * Reads configuration from application.properties and builds the Lucene index if needed.
   *
   * @throws IOException If there's an error reading config or building the index
   */
  public static void buildLuceneIndexIfNeeded() throws IOException {
    Properties properties = loadApplicationProperties();

    String workingDir = properties.getProperty("ssb.working-dir");
    String indexInputDirectory = properties.getProperty("ssb.index-input-directory");

    if (workingDir == null || indexInputDirectory == null) {
      throw new IllegalStateException(
          "Required properties not found: ssb.working-dir and/or ssb.index-input-directory");
    }

    buildLuceneIndexIfNeeded(workingDir, indexInputDirectory);
  }

  /**
   * Loads application.properties from the classpath.
   *
   * @return Properties object with loaded configuration
   * @throws IOException If the properties file cannot be read
   */
  private static Properties loadApplicationProperties() throws IOException {
    Properties properties = new Properties();

    // Try to load from classpath first
    try (InputStream input =
        IndexBuilder.class.getClassLoader().getResourceAsStream("application.properties")) {
      if (input != null) {
        properties.load(input);
        log.info("Loaded configuration from classpath:application.properties");
        return properties;
      }
    }

    // Try to load from file system as fallback
    String propertiesPath = "src/main/resources/application.properties";
    try (FileInputStream input = new FileInputStream(propertiesPath)) {
      properties.load(input);
      log.info("Loaded configuration from: {}", propertiesPath);
      return properties;
    } catch (IOException e) {
      throw new IOException("Could not find application.properties in classpath or at: " + propertiesPath, e);
    }
  }

  /**
   * Checks if the index directory is empty or missing, and if the input directory
   * has CSV files. If both conditions are met, builds the Lucene index from the CSV files.
   *
   * @param workingDir The directory where the Lucene index will be stored
   * @param indexInputDirectory The directory containing CSV files to index
   * @throws IOException If there's an error reading/writing files or building the index
   */
  public static void buildLuceneIndexIfNeeded(String workingDir, String indexInputDirectory)
      throws IOException {

    Path workingPath = Paths.get(workingDir);
    Path inputPath = Paths.get(indexInputDirectory);

    log.info("=================================================================");
    log.info("Checking if Lucene index needs to be built...");
    log.info("=================================================================");
    log.info("Working directory (index location): {}", workingPath);
    log.info("Input directory (CSV files): {}", inputPath);

    // Check if input directory exists and contains files
    if (!Files.exists(inputPath)) {
      log.error("Input directory does not exist: {}", inputPath);
      throw new IOException("Input directory does not exist: " + inputPath);
    }

    if (!Files.isDirectory(inputPath)) {
      log.error("Input path is not a directory: {}", inputPath);
      throw new IOException("Input path is not a directory: " + inputPath);
    }

    // Check if the index exists and has data
    boolean needsToBuild = false;
    Path indexPath = workingPath.resolve("index");
    LuceneConfig config = new LuceneConfig(indexPath);

    try (IndexReader reader = DirectoryReader.open(config.getIndex())) {
      int numDocs = reader.numDocs();
      log.info("Existing index found with {} documents", numDocs);

      if (numDocs == 0) {
        log.warn("Index exists but is empty. Will rebuild.");
        needsToBuild = true;
      } else {
        log.info("=================================================================");
        log.info("Index already exists with data. No rebuild needed.");
        log.info("=================================================================");
      }
    } catch (IndexNotFoundException e) {
      // The normal case for a build into a fresh working directory, not a fault.
      log.info("No index at the target yet; building a new one.");
      needsToBuild = true;
    }

    if (needsToBuild) {
      buildLuceneIndex(workingPath, inputPath);
    }
  }

  /**
   * Creates an empty Lucene index at the specified location.
   *
   * @param workingPath The directory where the Lucene index will be created
   * @throws IOException If there's an error creating the index
   */
  private static void createEmptyIndex(Path workingPath) throws IOException {
    Path indexPath = workingPath.resolve("index");
    log.info("Creating empty Lucene index at: {}", indexPath);
    LuceneConfig config = new LuceneConfig(indexPath);
    LuceneIndexer luceneIndexer = new LuceneIndexer(config, null);
    luceneIndexer.close();
    log.info("Empty index created successfully");
  }

  /**
   * Builds the Lucene index from CSV files in the input directory.
   *
   * @param workingPath The directory where the Lucene index will be stored
   * @param inputPath The directory containing CSV files to index
   * @throws IOException If there's an error during indexing
   */
  private static void buildLuceneIndex(Path workingPath, Path inputPath) throws IOException {
    log.info("=================================================================");
    log.info("Building Lucene index...");
    log.info("=================================================================");
    log.info("Index location: {}", workingPath);
    log.info("CSV source directory: {}", inputPath);

    // First create an empty index if it doesn't exist
    Path indexPath = workingPath.resolve("index");
    LuceneConfig config = new LuceneConfig(indexPath);

    try (IndexReader reader = DirectoryReader.open(config.getIndex())) {
      log.info("Index already exists, will add documents to it");
    } catch (IndexNotFoundException e) {
      log.info("Index does not exist, creating new index first");
      createEmptyIndex(workingPath);
    }

    // Now load data from CSV files
    LuceneIndexer luceneIndexer = new LuceneIndexer(config, new DocumentFieldMapper());
    log.info("Loading data from CSV directory: {}", inputPath);
    luceneIndexer.indexPreparedData(inputPath);
    luceneIndexer.forceMergeIfConfigured();
    // Read from the live writer before closing it: this is what wrote the index.
    double ramBufferMb = luceneIndexer.ramBufferSizeMB();
    luceneIndexer.close();

    log.info("=================================================================");
    log.info("Lucene index built successfully!");
    log.info("=================================================================");

    // Verify the index. The count was already being read and logged; a log is not a check,
    // and zero is the one value that must stop the build. Every row gets dropped by something
    // silent -- a filter testing a column a rename removed, for instance -- and none of it
    // raises: the writer commits, the result tars, uploads and deploys as a working artifact
    // that answers every query with nothing.
    //
    // Asserted here rather than in LuceneIndexer.close(), because createEmptyIndex() opens and
    // closes a writer with no documents on purpose, and a check there fails that legitimate
    // step instead of the one that matters.
    try (IndexReader reader = DirectoryReader.open(config.getIndex())) {
      int docs = reader.numDocs();
      int segments = reader.leaves().size();
      log.info("Index verification: {} documents indexed in {} segment(s)", docs, segments);
      if (docs == 0) {
        throw new IOException(
            "Indexing produced 0 documents — refusing to publish an empty index. Every input "
                + "row was dropped before indexing; check the vector columns in the embedded "
                + "CSVs against what LuceneIndexer's row filter requires.");
      }
      writeIndexStats(ramBufferMb);
    }
  }

  /**
   * Records how the index was WRITTEN, for index-metadata.json to pick up.
   *
   * <p>The RAM buffer is the point. It decides how many documents accumulate before a flush,
   * so it decides how many HNSW graphs get built and how large each one is -- worth about 3.3
   * points of ANN recall@10 between the 16 MB default and 1024 MB (see
   * LuceneConfig.getIndexWriterConfig for the measurements). And unlike the segment count, it
   * cannot be recovered from a finished index: it exists only in the code that wrote it.
   *
   * <p>Without this, changing the buffer and rebuilding moves every ANN number in the benchmark
   * by far more than the usual rebuild noise, with nothing in either index saying why.
   *
   * <p>The value comes from the writer that produced the index, not from a fresh LuceneConfig,
   * so changing the buffer changes what is recorded without anyone having to remember to update
   * this.
   *
   * <p>Only what the writer was told. The segment count it produced is NOT recorded: that is derived data,
   * recomputable from the index whenever anyone wants it, and a stored copy is a claim that can
   * stop being true without anything noticing. search-service counts it live on
   * /api/v1/index instead.
   *
   * <p>Written beside the index rather than into it, so the orchestrator can fold it into the
   * metadata without a stray file ending up in the published tarball.
   */
  /** JSON null for an unset property: "Lucene's default" is a moving target across
   * versions, and writing the number this version happens to use would claim the build
   * chose it. */
  private static String orNull(String value) {
    return (value == null || value.isBlank()) ? "null" : value;
  }

  private static void writeIndexStats(double ramBufferMb) throws IOException {
    // The mode and the commit interval belong here for the same reason the buffer does:
    // all three decide segment layout, none of them is recoverable from a finished index,
    // and layout is what approximate recall is a property of. An index built in parallel
    // mode has document ids in completion order and its vectors in different HNSW graphs
    // than an ordered build of the identical input -- a difference that shows up as a
    // recall number and, without this, as nothing else.
    // max_merged_segment_mb is null when unset, because "Lucene's default" is a moving
    // target across versions and writing 5120.0 would claim this build chose it.
    String maxMerged = System.getProperty("ssb.max-merged-segment-mb");
    String json =
        String.format(
            java.util.Locale.ROOT,
            "{\"ram_buffer_mb\": %.1f, \"indexing_mode\": \"%s\", \"commit_interval\": %d,"
                + " \"max_merged_segment_mb\": %s, \"hnsw_max_conn\": %s,"
                + " \"hnsw_beam_width\": %s, \"hnsw_merge_workers\": %d,"
                + " \"merge_threads\": %s, \"force_merge_segments\": %s}%n",
            ramBufferMb,
            System.getProperty("ssb.indexing-mode", "ordered"),
            Integer.getInteger("ssb.commit-interval", 1000),
            orNull(maxMerged),
            orNull(System.getProperty("ssb.hnsw-max-conn")),
            orNull(System.getProperty("ssb.hnsw-beam-width")),
            // Workers and threads decide which merges run when, so the layout, as the mode
            // does; the forced merge decides it outright. null = not set, Lucene's behaviour.
            LuceneIndexer.hnswMergeWorkers(),
            LuceneIndexer.mergeThreads() > 0 ? LuceneIndexer.mergeThreads() : "null",
            LuceneIndexer.forceMergeSegments() > 0 ? LuceneIndexer.forceMergeSegments() : "null");
    Path statsFile = Path.of("/tmp/lucene-index-stats.json");
    Files.writeString(statsFile, json);
    log.info("Index writer stats: {}", json.trim());
  }

  /**
   * Force rebuild the index regardless of its current state.
   * This will add documents to the existing index.
   *
   * @param workingDir The directory where the Lucene index is stored
   * @param indexInputDirectory The directory containing CSV files to index
   * @throws IOException If there's an error during rebuild
   */
  public static void rebuildLuceneIndex(String workingDir, String indexInputDirectory)
      throws IOException {

    Path workingPath = Paths.get(workingDir);
    Path inputPath = Paths.get(indexInputDirectory);

    log.info("Force rebuilding Lucene index...");
    buildLuceneIndex(workingPath, inputPath);
  }

  /**
   * Main method for standalone execution.
   * Reads configuration from application.properties and builds the index if needed.
   *
   * @param args Command line arguments (not used)
   */
  public static void main(String[] args) {
    try {
      log.info("IndexBuilder starting...");
      buildLuceneIndexIfNeeded();
      log.info("IndexBuilder completed successfully.");
    } catch (IOException e) {
      log.error("Error building Lucene index", e);
      System.exit(1);
    }
  }
}
