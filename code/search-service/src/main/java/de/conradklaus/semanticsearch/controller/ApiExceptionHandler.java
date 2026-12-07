package de.conradklaus.semanticsearch.controller;

import de.conradklaus.semanticsearch.api.ApiException;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.HttpStatus;
import java.util.Map;

import com.fasterxml.jackson.databind.ObjectMapper;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import org.springframework.http.ProblemDetail;
import org.springframework.http.converter.HttpMessageNotReadableException;
import org.springframework.web.bind.MissingServletRequestParameterException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

/**
 * Errors as RFC 9457 {@code application/problem+json}.
 *
 * <p>What this replaces: an unparsable query produced HTTP 500 with a {@code null} body, and an
 * empty request produced HTTP 400 with an empty JSON array — neither of which told a caller what
 * was wrong or whether a retry would help. Every failure now carries a title and a detail, and
 * caller mistakes are 4xx so they stop looking like outages.
 */
@Slf4j
@RestControllerAdvice
public class ApiExceptionHandler {

  @ExceptionHandler(ApiException.class)
  ProblemDetail onApiException(ApiException e) {
    return problem(HttpStatus.BAD_REQUEST, e.getTitle(), e.getMessage());
  }

  /** A malformed body, including the pipeline-shape errors from PipelineSpec's deserializer. */
  @ExceptionHandler(HttpMessageNotReadableException.class)
  ProblemDetail onUnreadableBody(HttpMessageNotReadableException e) {
    Throwable cause = e.getMostSpecificCause();
    return problem(HttpStatus.BAD_REQUEST, "Malformed request body", cause.getMessage());
  }

  @ExceptionHandler(MissingServletRequestParameterException.class)
  ProblemDetail onMissingParameter(MissingServletRequestParameterException e) {
    return problem(
        HttpStatus.BAD_REQUEST,
        "Missing parameter",
        "'" + e.getParameterName() + "' is required");
  }

  /**
   * The embed service refused a query because its core-lib is not the index's. Normally caught
   * before any query by the registry (the vector stages are listed as unavailable with this
   * reason); should one slip through, it is a 409 with the guard's own sentence -- not a 500
   * with "CoreLibMismatchException: {"detail": ...}" in the message, which is what a reader
   * saw on stage on 2026-09-06.
   */
  @ExceptionHandler(EmbedAndRerankClient.CoreLibMismatchException.class)
  ProblemDetail onCoreLibMismatch(EmbedAndRerankClient.CoreLibMismatchException e) {
    String detail = e.getMessage();
    try {
      Map<?, ?> body = new ObjectMapper().readValue(detail, Map.class);
      if (body.get("detail") != null) detail = String.valueOf(body.get("detail"));
    } catch (Exception ignored) {
      // Not JSON: the message is the sentence.
    }
    return problem(HttpStatus.CONFLICT, "core-lib mismatch", detail);
  }

  /**
   * Anything unforeseen. Logged with its stack trace and reported without one: the caller gets a
   * usable message, the details stay in the logs where they belong.
   */
  @ExceptionHandler(Exception.class)
  ProblemDetail onUnexpected(Exception e) {
    log.error("Unhandled exception serving request", e);
    return problem(
        HttpStatus.INTERNAL_SERVER_ERROR,
        "Internal error",
        e.getClass().getSimpleName() + ": " + e.getMessage());
  }

  private static ProblemDetail problem(HttpStatus status, String title, String detail) {
    ProblemDetail problem = ProblemDetail.forStatus(status);
    problem.setTitle(title);
    problem.setDetail(detail);
    return problem;
  }
}
