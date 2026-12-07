package de.conradklaus.semanticsearch.converter.fhirpackage.npm;


import com.fasterxml.jackson.annotation.*;
import com.fasterxml.jackson.annotation.JsonInclude.Include;
import com.fasterxml.jackson.core.exc.StreamWriteException;
import com.fasterxml.jackson.databind.DatabindException;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import lombok.*;
import lombok.extern.slf4j.Slf4j;

import static de.conradklaus.semanticsearch.converter.fhirpackage.FhirPackageConstants.PACKAGE_FILE_NAME;

@Getter
@Setter
@AllArgsConstructor
@NoArgsConstructor
@ToString
@JsonIgnoreProperties(ignoreUnknown = true)
@JsonInclude(Include.NON_NULL)
@Slf4j
public class NpmPackage {

  public static NpmPackage load(Path packageJsonPath) throws IOException {
    ObjectMapper mapper = new ObjectMapper();

    NpmPackage p = mapper.readValue(packageJsonPath.toFile(), NpmPackage.class);
    return p;
  }

  public static Path write(Path outputDirectory, NpmPackage packageManifest)
      throws IOException, StreamWriteException, DatabindException {
    // create temporary package manifest file from object
    ObjectMapper mapper = new ObjectMapper();
    Path packageManifestFile = outputDirectory.resolve(PACKAGE_FILE_NAME);
    log.debug("Writing package manifest to: " + packageManifestFile.toAbsolutePath());
    mapper
        .writerWithDefaultPrettyPrinter()
        .writeValue(packageManifestFile.toFile(), packageManifest);
    return packageManifestFile;
  }

  private String name;
  // TODO maybe use SemanticVersion4PublicPackage instead and teach Jackson to parse it
  private String version;

  @JsonSetter(nulls = Nulls.AS_EMPTY)
  private Map<String, String> dependencies;

  private String canonical;
  private String homepage;
  private String url;
  private String title;
  private String description;
  private String date;
  private String tfcVersion;

  @JsonSetter(nulls = Nulls.AS_EMPTY)
  @JsonInclude(Include.NON_EMPTY)
  private List<String> fhirVersions;

  private String author;

  @JsonSetter(nulls = Nulls.AS_EMPTY)
  @JsonInclude(Include.NON_EMPTY)
  private List<Maintainer> maintainers;

  private String license;
  private FhirPackageType type;
  private String jurisdiction;

}

