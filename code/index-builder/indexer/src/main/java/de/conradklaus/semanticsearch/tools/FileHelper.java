package de.conradklaus.semanticsearch.tools;

import lombok.extern.slf4j.Slf4j;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.nio.file.FileVisitOption;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

@Slf4j
public class FileHelper {
  public static List<Path> selectCsvFiles(Path verzeichnis) throws IOException {
    try (var stream = Files.list(verzeichnis)) {
      return stream
          .filter(p -> !Files.isDirectory(p))
          .filter(p -> p.toString().toLowerCase().endsWith(".csv"))
          .collect(Collectors.toList());
    }
  }

  public static long countLines(Path file) {
    long lines = 0;
    try {
      BufferedReader reader = new BufferedReader(new FileReader(file.toFile()));
      lines = 0;
      while (reader.readLine() != null) {
        lines++;
      }
      reader.close();
      return lines;
    } catch (IOException e) {
      throw new RuntimeException(e);
    }
  }

  public static boolean directoryExists(Path path) {
    if (!Files.exists(path)) {
      log.debug("Directory '{}' does not exist.", path);
      return false;
    }
    if (!Files.isDirectory(path)) {
      log.debug("'{}' is not a directory.", path);
      return false;
    }
    return true;
  }

  public static List<Path> getFilePathListByPattern(Path path, String fileNamePattern)  {
    try {

      List<Path> selectedFileList = new ArrayList<>();

      log.debug("Checking: {}", path.toString());

      List<Path> fileList =
              Files.walk(path, FileVisitOption.FOLLOW_LINKS).filter(Files::isRegularFile).toList();

      log.debug("Found {} files in {}", fileList.size(), path.toString());

      for (Path file : fileList) {
        log.debug("Checking file '{}' against pattern '{}'", file.toString(), fileNamePattern);
        if (file.toString().matches(fileNamePattern)) {
          log.debug("Found matching file: {}", file.toString());
          selectedFileList.add(file);
        }
      }

      if (selectedFileList.size() == 0) {
        throw new IOException("No file found for pattern: " + fileNamePattern);
      } else {
        return selectedFileList;
      }

    } catch (IOException e) {
      log.error(e.getMessage());
      return List.of();
    }
  }
}
