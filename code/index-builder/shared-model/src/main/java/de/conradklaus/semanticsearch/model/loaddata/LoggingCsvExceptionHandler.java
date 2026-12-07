package de.conradklaus.semanticsearch.model.loaddata;

import com.opencsv.bean.exceptionhandler.CsvExceptionHandler;
import com.opencsv.bean.exceptionhandler.ExceptionHandlerIgnore;
import com.opencsv.exceptions.CsvException;
import lombok.extern.slf4j.Slf4j;

@Slf4j
public class LoggingCsvExceptionHandler implements CsvExceptionHandler {

  @Override
  public CsvException handleException(CsvException e) throws CsvException {
    log.warn("Fehler in Zeile {}: {}", e.getLineNumber(), e.getMessage());
    return null;
  }
}
