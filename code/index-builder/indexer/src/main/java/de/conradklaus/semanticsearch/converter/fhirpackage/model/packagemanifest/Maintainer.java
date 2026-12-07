package de.conradklaus.semanticsearch.converter.fhirpackage.model.packagemanifest;

import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Getter;
import lombok.Setter;

/**
 * Represents the maintainer that are listed in the package.json of an NPM package. This class is
 * used in {@link PackageManifest}.
 */
@Getter
@Setter
public class Maintainer {

  @JsonProperty("name")
  String name;

  @JsonProperty("email")
  String email;
}
