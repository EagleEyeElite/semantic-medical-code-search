package de.conradklaus.semanticsearch.converter.fhirpackage.exception;

/** Universal exception for package generation, to catch RuntimeException. */
public class PackageGenerationException extends RuntimeException {


  public PackageGenerationException(String msg) {
    super(msg);
  }

  public PackageGenerationException(String msg, Exception e) {
    super(msg, e);
  }

  private static final long serialVersionUID = 1L;
}
