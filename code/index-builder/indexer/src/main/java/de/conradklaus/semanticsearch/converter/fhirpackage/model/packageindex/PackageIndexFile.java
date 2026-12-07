package de.conradklaus.semanticsearch.converter.fhirpackage.model.packageindex;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Getter;
import lombok.Setter;

/**
 * An entry for a file in the {@code .index.json} of an NPM package.
 * 
 * @see {@link PackageIndex}
 */
@Getter
@Setter
@JsonInclude(JsonInclude.Include.NON_NULL)
public class PackageIndexFile {

  @JsonProperty("filename")
  String filename;

  @JsonProperty("resourceType")
  String resourceType;

  @JsonProperty("id")
  String id;

  @JsonProperty("url")
  String url;

  @JsonProperty("version")
  String version;

  @JsonProperty("kind")
  String kind;

  @JsonProperty("type")
  String type;

  @Override
  public String toString() {
    return filename;
  }
}