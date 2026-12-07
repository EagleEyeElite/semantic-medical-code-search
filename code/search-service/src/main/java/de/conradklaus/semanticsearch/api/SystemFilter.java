package de.conradklaus.semanticsearch.api;

/**
 * One entry of the {@code systems} filter, in FHIR canonical form: {@code <url>} or
 * {@code <url>|<version>}.
 *
 * <p>The previous {@code urlFilterSet} could only name a CodeSystem, never a release of one — but
 * a single index carries several releases side by side (ICD-10-GM across years, LOINC 2.82, a
 * pinned SNOMED edition), so "ICD-10-GM" was never specific enough to describe what was searched.
 * The pipe form is the one FHIR already uses for canonical references, and the one the terminology
 * facade already speaks, so it costs callers no new concept.
 *
 * <p>A bare URL matches every version of that system in the index. That is the permissive reading
 * on purpose: it is what the old parameter did, so existing filters keep their meaning.
 *
 * @param url the CodeSystem canonical URL
 * @param version the exact version, or null for "any version present"
 */
public record SystemFilter(String url, String version) {

  public static SystemFilter parse(String canonical) {
    if (canonical == null || canonical.isBlank()) {
      throw new IllegalArgumentException("a systems entry must not be empty");
    }
    String trimmed = canonical.trim();
    int pipe = trimmed.indexOf('|');
    if (pipe < 0) {
      return new SystemFilter(trimmed, null);
    }
    String url = trimmed.substring(0, pipe).trim();
    String version = trimmed.substring(pipe + 1).trim();
    if (url.isEmpty()) {
      throw new IllegalArgumentException(
          "'" + canonical + "' has no CodeSystem URL before the '|'");
    }
    if (version.isEmpty()) {
      throw new IllegalArgumentException(
          "'"
              + canonical
              + "' ends in '|' with no version; drop the '|' to match any version of "
              + url);
    }
    // SNOMED versions are themselves URIs and legitimately contain no further pipe; more than one
    // pipe is a caller error, not a version with a pipe in it.
    if (version.indexOf('|') >= 0) {
      throw new IllegalArgumentException(
          "'" + canonical + "' has more than one '|'; expected <url> or <url>|<version>");
    }
    return new SystemFilter(url, version);
  }

  @Override
  public String toString() {
    return version == null ? url : url + "|" + version;
  }
}
