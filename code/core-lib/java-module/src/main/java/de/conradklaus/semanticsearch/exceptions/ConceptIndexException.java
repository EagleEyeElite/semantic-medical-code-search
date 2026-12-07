package de.conradklaus.semanticsearch.exceptions;

public class ConceptIndexException extends RuntimeException {
  public ConceptIndexException(String message) {
    super(message);
  }

  public ConceptIndexException(String message, Throwable cause) {
    super(message, cause);
  }

  public ConceptIndexException(Throwable cause) {
    super(cause);
  }
}
