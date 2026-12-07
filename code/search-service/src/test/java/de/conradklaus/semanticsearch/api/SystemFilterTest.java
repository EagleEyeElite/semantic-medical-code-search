package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

/**
 * The {@code system|version} filter syntax.
 *
 * <p>FHIR canonical form, because a single index carries several releases of the same CodeSystem
 * side by side (ICD-10-GM across years, a pinned LOINC release, a SNOMED edition) and the previous
 * url-only filter could not distinguish them. It is also the form the terminology facade already
 * speaks, so it costs callers no new concept.
 */
class SystemFilterTest {

  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";

  @Test
  void bareUrlMatchesAnyVersion() {
    SystemFilter filter = SystemFilter.parse(ICD);
    assertEquals(ICD, filter.url());
    assertNull(filter.version(), "no version means every version present in the index");
  }

  @Test
  void pipeSeparatesTheVersion() {
    SystemFilter filter = SystemFilter.parse(ICD + "|2025");
    assertEquals(ICD, filter.url());
    assertEquals("2025", filter.version());
  }

  @Test
  void snomedVersionsAreThemselvesUris() {
    // SNOMED's version is a URI, which is why the version half cannot be validated as a token.
    SystemFilter filter =
        SystemFilter.parse("http://snomed.info/sct|http://snomed.info/sct/11000274103");
    assertEquals("http://snomed.info/sct", filter.url());
    assertEquals("http://snomed.info/sct/11000274103", filter.version());
  }

  @Test
  void whitespaceIsTolerated() {
    SystemFilter filter = SystemFilter.parse("  " + ICD + " | 2025 ");
    assertEquals(ICD, filter.url());
    assertEquals("2025", filter.version());
  }

  @Test
  void roundTripsThroughToString() {
    assertEquals(ICD, SystemFilter.parse(ICD).toString());
    assertEquals(ICD + "|2025", SystemFilter.parse(ICD + "|2025").toString());
  }

  /**
   * A trailing pipe is far more likely to be a broken string interpolation than a deliberate
   * "any version", and silently reading it as the permissive form would widen a filter someone
   * meant to narrow.
   */
  @Test
  void trailingPipeIsRejectedWithTheFix() {
    IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> SystemFilter.parse(ICD + "|"));
    assertTrue(e.getMessage().contains("drop the '|'"), e.getMessage());
  }

  @Test
  void missingUrlIsRejected() {
    assertThrows(IllegalArgumentException.class, () -> SystemFilter.parse("|2025"));
  }

  @Test
  void moreThanOnePipeIsRejected() {
    assertThrows(IllegalArgumentException.class, () -> SystemFilter.parse(ICD + "|2025|extra"));
  }

  @Test
  void emptyIsRejected() {
    assertThrows(IllegalArgumentException.class, () -> SystemFilter.parse(""));
    assertThrows(IllegalArgumentException.class, () -> SystemFilter.parse(null));
  }
}
