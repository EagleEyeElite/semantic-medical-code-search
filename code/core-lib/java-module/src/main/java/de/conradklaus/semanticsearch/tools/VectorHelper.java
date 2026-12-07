package de.conradklaus.semanticsearch.tools;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Base64;
import java.util.zip.GZIPInputStream;

public class VectorHelper {

  public static float[] deriveVector(String embedding) {

    // Base64 decode
    byte[] gzippedBytes = Base64.getDecoder().decode(embedding);

    // GZIP decompress
    byte[] npyBytes;
    try (ByteArrayInputStream bais = new ByteArrayInputStream(gzippedBytes);
        GZIPInputStream gzis = new GZIPInputStream(bais);
        ByteArrayOutputStream baos = new ByteArrayOutputStream()) {

      byte[] buffer = new byte[1024];
      int len;
      while ((len = gzis.read(buffer)) > 0) {
        baos.write(buffer, 0, len);
      }
      npyBytes = baos.toByteArray();
      return extractFloatArrayFromNPY(npyBytes);

    } catch (Exception e) {
      throw new RuntimeException("Error decompressing embedding", e);
    }
  }

  // Hinweis: Nur für reine Float32-NPY-Dateien ohne Pickle-Unterstützung
  private static float[] extractFloatArrayFromNPY(byte[] npyBytes) throws IOException {
    // NPY Format-Dokumentation:
    // https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html
    // Diese Methode liest direkt den Payload eines einfachen NPY-Arrays (ohne Komplexität).

    // 1. Skip the header, and CHECK WHAT IT SAYS THE DATA IS.
    //
    // This used to assume float32 and skip straight to the payload. A model
    // whose checkpoint declares float16 (intfloat/multilingual-e5-large-instruct
    // is one) produces a float16 .npy, and reading those 2048 bytes as float32
    // yielded 512 values of reinterpreted bit pairs -- silently, with no error,
    // indexed as a 512-dimensional field of noise. It surfaced only when a
    // query vector arrived at the true 1024 dimensions and Lucene rejected the
    // mismatch; matching dtypes on both sides would have ranked on garbage
    // without anything looking wrong.
    //
    // core-lib's writer now always emits float32, so a non-float32 array here
    // means the producer is older or not ours. Either way it must fail loudly
    // rather than be reinterpreted.
    int headerOffset;
    if (npyBytes[6] == 1) {
      headerOffset = 128; // Version 1.0 (typical)
    } else if (npyBytes[6] == 2) {
      headerOffset = 256; // Version 2.0
    } else {
      throw new IOException("Unsupported NPY format version");
    }

    String header = new String(npyBytes, 10, headerOffset - 10, java.nio.charset.StandardCharsets.US_ASCII);
    if (!header.contains("'descr': '<f4'") && !header.contains("\"descr\": \"<f4\"")) {
      throw new IOException(
          "Embedding is not little-endian float32. NPY header says: "
              + header.trim()
              + " -- reading it as float32 would silently produce a wrong-length vector of "
              + "reinterpreted bytes. Re-embed with a core-lib that writes float32.");
    }

    int dataOffset = headerOffset;

    // 2. Float32-Werte lesen
    int floatSize = 4;
    int count = (npyBytes.length - dataOffset) / floatSize;
    float[] result = new float[count];

    ByteBuffer buffer = ByteBuffer.wrap(npyBytes, dataOffset, npyBytes.length - dataOffset);
    buffer.order(java.nio.ByteOrder.LITTLE_ENDIAN); // NPY uses little-endian

    for (int i = 0; i < count; i++) {
      result[i] = buffer.getFloat();
    }

    return result;
  }
}
