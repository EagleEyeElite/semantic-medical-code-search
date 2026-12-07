package de.conradklaus.semanticsearch.api;

/**
 * A request the service will not serve, with the reason a caller can act on.
 *
 * <p>Rendered as RFC 9457 {@code application/problem+json} by {@link
 * de.conradklaus.semanticsearch.controller.ApiExceptionHandler}. The predecessor of this
 * class was returning HTTP 500 with a {@code null} body for an unparsable query, which told the
 * caller neither what was wrong nor whether retrying could help.
 */
public class ApiException extends RuntimeException {

  private final String title;

  public ApiException(String title, String detail) {
    super(detail);
    this.title = title;
  }

  public String getTitle() {
    return title;
  }
}
