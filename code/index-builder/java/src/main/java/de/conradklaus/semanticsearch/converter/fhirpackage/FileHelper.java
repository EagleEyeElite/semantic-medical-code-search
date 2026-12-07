package de.conradklaus.semanticsearch.converter.fhirpackage;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;
import java.util.function.Function;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import lombok.extern.slf4j.Slf4j;

@Slf4j
public class FileHelper {

  private static final Pattern ILLEGAL_FILE_CHARS_PATTERN = Pattern.compile("[\\\\/:\"*?<>|]");
  private static final String TEMPORARY_FILE_PREFIX = "profile-loader";

  private FileHelper() {}

  /**
   * Creates a temporary directory. Will throw an unchecked IOException, if the directory can not be
   * created.
   *
   * @return A path to the created temporary directory.
   */
  public static Path createTemporaryDirectory() {
    return createTemporaryDirectory(TEMPORARY_FILE_PREFIX);
  }

  /**
   * Creates a temporary directory. Will throw an unchecked IOException, if the directory can not be
   * created.
   *
   * @param prefix File name prefix of the created temporary directory. Characters in this string
   *     that are illegal in file names will be replaced by the '{@code _}' character.
   * @return A path to the created temporary directory.
   */
  public static Path createTemporaryDirectory(String prefix) {
    try {
      String actualPrefix = ILLEGAL_FILE_CHARS_PATTERN.matcher(prefix).replaceAll("_");
      return Files.createTempDirectory(actualPrefix);
    } catch (IOException e) {
      throw new UncheckedIOException("Failed during creation of a temporary directory.", e);
    }
  }

  /**
   * Creates a temporary file. Will throw an unchecked IOException, if the file can not be created.
   *
   * @param suffix The suffix that will be attached to the file, such as {@code .zip} or {@code
   *     .json}.
   * @return A path to the created temporary file.
   */
  public static Path createTemporaryFile(String suffix) {
    try {
      return Files.createTempFile(TEMPORARY_FILE_PREFIX, suffix);
    } catch (IOException e) {
      throw new UncheckedIOException("Failed during creation of a temporary file.", e);
    }
  }


  public static void closeQuietly(Closeable closeable) {
    if (closeable != null) {
      try {
        closeable.close();
      } catch (IOException e) {
      }
    }
  }

  public static void requireDirectory(Path destination)
      throws IllegalArgumentException, IOException {
    if (Files.isRegularFile(destination)) {
      throw new IllegalArgumentException(
          destination + " exists and is a file, directory or path expected.");
    } else if (!Files.exists(destination)) {
      Files.createDirectories(destination);
    }

    if (!Files.isWritable(destination)) {
      throw new IllegalArgumentException("Can not write to destination " + destination);
    }
  }

  public static long copy(final InputStream input, final OutputStream output) throws IOException {
    final byte[] buffer = new byte[8024];
    int n;
    long count = 0;
    while (-1 != (n = input.read(buffer))) {
      output.write(buffer, 0, n);
      count += n;
    }
    return count;
  }

  public static void copy(InputStream source, Path destination) throws IOException {
    OutputStream output = null;

    try {
      output = Files.newOutputStream(destination);
      copy(source, output);
    } finally {
      closeQuietly(output);
    }
  }

  public static void deleteFiles(Path fileToBeDeleted) throws IOException {

    Path rootPath = fileToBeDeleted.toAbsolutePath();

    try (Stream<Path> walk = Files.walk(rootPath)) {
      walk.sorted(Comparator.reverseOrder())
          .map(Path::toFile)
          //                    .peek(System.out::println)
          .forEach(File::delete);
    }
  }

  private static <T> List<T> mapChildrenAbsolute(Path dir, Function<Path, T> mapper) {
    if (!Files.isDirectory(dir)) {
      return List.of();
    }
    var absRoot = dir.toAbsolutePath();
    try (var children = Files.walk(absRoot)) {
      return children.filter(Files::isRegularFile).map(Path::toAbsolutePath).map(mapper).toList();
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  public static Path copy(Path targetDir, Path file) throws IOException {
    Files.createDirectories(targetDir);
    Path targetPath = targetDir.resolve(file.getFileName());
    return Files.copy(file, targetPath);
  }

}

