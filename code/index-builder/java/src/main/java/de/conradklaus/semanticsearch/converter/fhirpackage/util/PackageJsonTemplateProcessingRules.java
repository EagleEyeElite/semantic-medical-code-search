package de.conradklaus.semanticsearch.converter.fhirpackage.util;


import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import lombok.Getter;
import lombok.Setter;

import static de.conradklaus.semanticsearch.converter.fhirpackage.FhirPackageConstants.*;

@Getter
@Setter
public class PackageJsonTemplateProcessingRules {
  @JsonProperty("overrideFields")
  private List<String> overrideFields;

  @JsonIgnore
  static PackageJsonTemplateProcessingRules defaults() {
    var rules = new PackageJsonTemplateProcessingRules();
    rules.setOverrideFields(
        List.of(
            PACKAGE_JSON_FIELD_AUTHOR,
            PACKAGE_JSON_FIELD_DESCRIPTION,
            PACKAGE_JSON_FIELD_TITLE,
            PACKAGE_JSON_FIELD_CANONICAL,
            PACKAGE_JSON_FIELD_URL,
            PACKAGE_JSON_FIELD_TYPE));
    return rules;
  }
}
