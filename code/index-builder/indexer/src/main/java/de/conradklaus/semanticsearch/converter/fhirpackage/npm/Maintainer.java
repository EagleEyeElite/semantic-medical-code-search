package de.conradklaus.semanticsearch.converter.fhirpackage.npm;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonInclude.Include;
import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;

/**
 * Represents the maintainer that are listed in the package.json of an NPM package. This class is
 * used in {@link PackageManifest}.
 */
@Getter
@Setter
@AllArgsConstructor
@NoArgsConstructor
@JsonInclude(Include.NON_NULL)
public class Maintainer {

  @JsonProperty("name")
  String name;

  @JsonProperty("email")
  String email;

  @JsonProperty("url")
  String url;
}
