package de.conradklaus.semanticsearch.converter.fhirpackage.util;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Iterator;
import java.util.List;

import de.conradklaus.semanticsearch.converter.fhirpackage.exception.PackageGenerationException;
import lombok.Builder;
import lombok.extern.slf4j.Slf4j;

import static de.conradklaus.semanticsearch.converter.fhirpackage.FhirPackageConstants.*;

@Slf4j
@Builder
public class PackageJsonTemplateProcessor {

  private final Path packageJsonPath;
  private final Path templateRulesPath;
  private final Path templateDirectory;

  private void ensureFileExistence(Path path) {
    if (!Files.exists(path)) {
      throw new PackageGenerationException(String.format("File does not exist %s", path));
    }
  }

  public boolean process() {

    Path packageTemplateDirectory = templateDirectory.resolve(PACKAGE_DIR_NAME);
    if (!Files.exists(packageTemplateDirectory)) {
      log.info("Package template directory does not exist in {}", templateDirectory);
      log.info("Package templating will not be applied");
      return false;
    }

    Path packageJsonTemplatePath = packageTemplateDirectory.resolve(PACKAGE_TEMPLATE_FILE_NAME);

    if (!Files.exists(packageJsonTemplatePath)) {
      log.warn("Could not find {} in {}", PACKAGE_TEMPLATE_FILE_NAME, templateDirectory);
      log.warn("Package templating will not be applied");
      return false;
    }

    try {

      ensureFileExistence(packageJsonPath);
      ensureFileExistence(packageJsonTemplatePath);
      // Load package.json
      ObjectMapper mapper = new ObjectMapper();
      JsonNode packageJson = mapper.readTree(packageJsonPath.toFile());

      // Load template.json
      JsonNode templateJson = mapper.readTree(packageJsonTemplatePath.toFile());

      PackageJsonTemplateProcessingRules rules;
      // a path for rules has been specified
      if (templateRulesPath != null) {
        ensureFileExistence(templateRulesPath);
        // Load rules.json
        rules =
            mapper.readValue(templateRulesPath.toFile(), PackageJsonTemplateProcessingRules.class);
      }
      // try to load rules from template.rules.json from the template directory
      else if (Files.exists(packageTemplateDirectory.resolve(TEMPLATE_RULES_FILENAME))) {
        rules =
            mapper.readValue(
                packageTemplateDirectory.resolve(TEMPLATE_RULES_FILENAME).toFile(),
                PackageJsonTemplateProcessingRules.class);
      } else {
        // no rules specified, load default rules
        rules = PackageJsonTemplateProcessingRules.defaults();
      }

      // Override, retain and add fields based on rules
      JsonNode modifiedPackageJson = overrideAndAddFields(packageJson, templateJson, rules);

      // Save modified package.json
      mapper
          .writerWithDefaultPrettyPrinter()
          .writeValue(packageJsonPath.toFile(), modifiedPackageJson);

      return true;

    } catch (IOException e) {
      log.error("failed to process template for {} - error {}", packageJsonPath, e.getMessage());
    }
    return false;
  }

  private static JsonNode overrideAndAddFields(
      JsonNode original, JsonNode template, PackageJsonTemplateProcessingRules rules) {
    // Override fields based on rules
    List<String> overrideFields = rules.getOverrideFields();
    for (String fieldName : overrideFields) {
      // the field is present in the template and in the original
      if (template.has(fieldName) && original.has(fieldName)) {
        // overwrite value
        ((ObjectNode) original).set(fieldName, template.get(fieldName));
      }
    }

    // Add additional fields from the template that are not in the original
    Iterator<String> templateFieldNames = template.fieldNames();
    while (templateFieldNames.hasNext()) {
      String fieldName = templateFieldNames.next();
      if (!original.has(fieldName)) {
        ((ObjectNode) original).set(fieldName, template.get(fieldName));
      }
    }

    return original;
  }
}
