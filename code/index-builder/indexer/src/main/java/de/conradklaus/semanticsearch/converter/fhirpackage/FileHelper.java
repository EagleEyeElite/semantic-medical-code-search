package de.conradklaus.semanticsearch.converter.fhirpackage;

import static java.util.function.Function.identity;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.Comparator;
import java.util.List;
import java.util.function.Function;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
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

  public static String relativePath(File root, File node) throws IOException {
    String rootPath = root.getCanonicalPath();
    String nodePath = node.getCanonicalPath();

    return nodePath.substring(rootPath.length() + 1);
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

  public static File[] filesContainedIn(File source) {
    if (source.isDirectory()) {
      return source.listFiles();
    } else {
      return new File[] {source};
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

  /**
   * Finds regular files in the given directory {@code dir}. If the given path is not a directory,
   * the method will return an empty list. Note that the returned paths will be relative to the
   * given {@code dir}.
   *
   * @param dir
   * @return
   * @throws UncheckedIOException if reading children fails
   */
  public static List<Path> findChildren(Path dir) {
    if (!Files.isDirectory(dir)) {
      return List.of();
    }
    var absRoot = dir.toAbsolutePath();
    return mapChildrenAbsolute(absRoot, absRoot::relativize);
  }

  public static List<Path> findChildrenAbsolute(Path dir) {
    return mapChildrenAbsolute(dir, identity());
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

  public static Stream<Path> toAbsolute(Path root, List<Path> relativeToRoot) {
    return relativeToRoot.stream().map(root::resolve);
  }

  public static void copyFilesToDestination(File directory, List<File> allFiles)
      throws IOException {

    for (File currentFile : allFiles) {

      // copy file to destination dir
      Path sourceFile = Paths.get(currentFile.getAbsolutePath());
      Path destinationFile = Paths.get(directory.getAbsolutePath() + "/" + currentFile.getName());
      Files.copy(sourceFile, destinationFile, StandardCopyOption.REPLACE_EXISTING);
    }
  }

  public static Path copy(Path targetDir, Path file) throws IOException {
    Files.createDirectories(targetDir);
    Path targetPath = targetDir.resolve(file.getFileName());
    return Files.copy(file, targetPath);
  }

  public static void unzip(Path zipFile, Path outputDirectory) {

    byte[] buffer = new byte[1024];
    ZipInputStream zis = null;
    try {
      zis = new ZipInputStream(new FileInputStream(zipFile.toFile()));

      ZipEntry zipEntry = zis.getNextEntry();
      while (zipEntry != null) {
        File newFile = newFile(outputDirectory.toFile(), zipEntry);
        if (zipEntry.isDirectory()) {
          if (!newFile.isDirectory() && !newFile.mkdirs()) {
            throw new IOException("Failed to create directory " + newFile);
          }
        } else {
          // fix for Windows-created archives
          File parent = newFile.getParentFile();
          if (!parent.isDirectory() && !parent.mkdirs()) {
            throw new IOException("Failed to create directory " + parent);
          }

          // write file content
          FileOutputStream fos = new FileOutputStream(newFile);
          int len;
          while ((len = zis.read(buffer)) > 0) {
            fos.write(buffer, 0, len);
          }
          fos.close();
        }
        zipEntry = zis.getNextEntry();
      }

      zis.closeEntry();
      zis.close();
    } catch (IOException e) {
      log.error("failed to unzip {} to destination {}", zipFile.getFileName(), outputDirectory);
    }
  }

  public static File newFile(File destinationDir, ZipEntry zipEntry) throws IOException {
    File destFile = new File(destinationDir, zipEntry.getName());

    String destDirPath = destinationDir.getCanonicalPath();
    String destFilePath = destFile.getCanonicalPath();

    if (!destFilePath.startsWith(destDirPath + File.separator)) {
      throw new IOException("Entry is outside of the target dir: " + zipEntry.getName());
    }

    return destFile;
  }

  public static boolean moveFile(Path source, Path target) {

    try {

      // make sure target parent directory exists
      Files.createDirectories(target.getParent());

      // move file
      Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);

      return true;
    } catch (IOException e) {
      return false;
    }
  }
}
