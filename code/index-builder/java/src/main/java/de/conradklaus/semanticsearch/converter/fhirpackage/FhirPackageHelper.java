package de.conradklaus.semanticsearch.converter.fhirpackage;

import java.io.*;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.compress.archivers.ArchiveEntry;
import org.apache.commons.compress.archivers.ArchiveInputStream;
import org.apache.commons.compress.archivers.ArchiveOutputStream;
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream;
import org.apache.commons.compress.archivers.tar.TarArchiveOutputStream;
import org.apache.commons.compress.compressors.CompressorInputStream;
import org.apache.commons.compress.compressors.CompressorOutputStream;
import org.apache.commons.compress.compressors.gzip.GzipCompressorInputStream;
import org.apache.commons.compress.compressors.gzip.GzipCompressorOutputStream;

@Slf4j
public class FhirPackageHelper {

  private FhirPackageHelper() {}

  public static void compress(Path source, Path destination)
      throws IllegalArgumentException, IOException {

    FhirPackageHelper.assertSource(source);
    FhirPackageHelper.assertDestination(destination);

    if (Files.isDirectory(destination)) {
      throw new IllegalArgumentException("Destination is directory");
    }

    CompressorOutputStream compressed = null;
    BufferedInputStream input = null;
    try {
      input = new BufferedInputStream(Files.newInputStream(source));
      compressed = new GzipCompressorOutputStream(Files.newOutputStream(destination));

      FileHelper.copy(input, compressed);
    } finally {
      FileHelper.closeQuietly(compressed);
      FileHelper.closeQuietly(input);
    }
  }

  public static Path decompress(Path source, Path destination) throws IOException {
    FhirPackageHelper.assertSource(source);
    FhirPackageHelper.assertDestination(destination);

    if (Files.isDirectory(destination)) {
      String decompressedFilename = FhirPackageHelper.getDecompressedFilename(source);
      destination = destination.resolve(decompressedFilename);
    }

    CompressorInputStream compressed = null;
    OutputStream output = null;
    try {
      compressed = new GzipCompressorInputStream(Files.newInputStream(source));
      output = Files.newOutputStream(destination);
      FileHelper.copy(compressed, output);
      return destination;
    } finally {
      FileHelper.closeQuietly(compressed);
      FileHelper.closeQuietly(output);
    }
  }

  private static String getDecompressedFilename(Path source) {
    // TODO find a more elegant solution
    String fileName = source.getFileName().toString();
    return fileName.substring(0, fileName.length() - ".tgz".length());
  }

  public static void unTar(Path archive, Path destination) throws IOException {

    FhirPackageHelper.assertUntarSource(archive);
    FileHelper.requireDirectory(destination);

    ArchiveInputStream input = null;
    try {
      input = new TarArchiveInputStream(new BufferedInputStream(Files.newInputStream(archive)));
      FhirPackageHelper.unTar(input, destination);
    } finally {
      FileHelper.closeQuietly(input);
    }
  }

  private static void unTar(ArchiveInputStream input, Path destination) throws IOException {
    ArchiveEntry entry;
    while ((entry = input.getNextEntry()) != null) {
      Path file = destination.resolve(entry.getName());

      if (entry.isDirectory()) {
        Files.createDirectories(file);
      } else {
        Files.createDirectories(file.getParent());
        FileHelper.copy(input, file);
      }
      //            FileModeMapper.map(entry, file);
    }
  }

  public static Path createTarArchive(String archive, Path destination, Path... sourceFiles)
      throws IOException {

    // check if destination is a directory
    FileHelper.requireDirectory(destination);

    // create new file in destination directory
    Path archiveFile = destination.resolve(archive);
    ensureExists(archiveFile);

    TarArchiveOutputStream outputStream = null;
    try {
      outputStream = new TarArchiveOutputStream(Files.newOutputStream(archiveFile));
      outputStream.setLongFileMode(TarArchiveOutputStream.LONGFILE_POSIX);

      writeToArchive(sourceFiles, outputStream);

      outputStream.flush();
    } finally {
      FileHelper.closeQuietly(outputStream);
    }

    return archiveFile;
  }

  private static void ensureExists(Path archiveFile) throws IOException {
    try {
      Files.createFile(archiveFile);
    } catch (FileAlreadyExistsException e) {
      // swallowing exception, we don't care
    }
  }

  private static void writeToArchive(Path[] sourceFiles, TarArchiveOutputStream tarArchive)
      throws IOException {

    for (Path sourceFile : sourceFiles) {
      if (!Files.exists(sourceFile)) {
        throw new FileNotFoundException(sourceFile.toString());
      } else if (!Files.isReadable(sourceFile)) {
        throw new FileNotFoundException(sourceFile.toString() + " (Permission denied)");
      }

      writeToArchive(sourceFile.getParent(), Stream.of(sourceFile), tarArchive);
    }
  }

  private static void writeToArchive(Path parent, Stream<Path> sources, ArchiveOutputStream archive)
      throws IOException {
    for (Path source : sources.collect(Collectors.toList())) {

      String relativePath = parent.relativize(source).toString();

      createArchiveEntry(source, relativePath, archive);

      if (Files.isDirectory(source)) {
        writeToArchive(parent, Files.list(source), archive);
      }
    }
  }

  private static void createArchiveEntry(Path file, String entryName, ArchiveOutputStream archive)
      throws IOException {
    ArchiveEntry entry = archive.createArchiveEntry(file, entryName);
    archive.putArchiveEntry(entry);

    if (!entry.isDirectory()) {
      InputStream input = null;
      try {
        input = Files.newInputStream(file);
        FileHelper.copy(input, archive);
      } finally {
        FileHelper.closeQuietly(input);
      }
    }

    archive.closeArchiveEntry();
  }

  private static void assertSource(Path source)
      throws IllegalArgumentException, FileNotFoundException {
    if (source == null) {
      throw new IllegalArgumentException("Source is null");
    } else if (Files.isDirectory(source)) {
      throw new IllegalArgumentException("Source " + source + " is a directory.");
    } else if (!Files.exists(source)) {
      throw new FileNotFoundException(source.toString());
    } else if (!Files.isReadable(source)) {
      throw new IllegalArgumentException("Can not read from source " + source);
    }
  }

  private static void assertDestination(Path destination) {
    if (destination == null) {
      throw new IllegalArgumentException("Destination is null");
    } else if (Files.isDirectory(destination)) {
      if (!Files.isWritable(destination)) {
        throw new IllegalArgumentException("Can not write to destination " + destination);
      }
    } else if (Files.exists(destination) && !Files.isWritable(destination)) {
      throw new IllegalArgumentException("Can not write to destination " + destination);
    }
  }

  private static void assertUntarSource(Path tarArchive)
      throws FileNotFoundException, IllegalArgumentException {
    if (Files.isDirectory(tarArchive)) {
      throw new IllegalArgumentException(
          "Unable to untar " + tarArchive + ". Source is a directory.");
    } else if (!Files.exists(tarArchive)) {
      throw new FileNotFoundException(tarArchive.toString());
    } else if (!Files.isReadable(tarArchive)) {
      throw new IllegalArgumentException(
          "Unable to untar " + tarArchive + ". Can not read from source.");
    }
  }
}
